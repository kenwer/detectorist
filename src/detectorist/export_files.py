"""The files an Export writes besides the images.

The settings file and the detections and classification CSV files with
their names, rows and columns, and the checks of the folder they go to.
Turns detections and taxonomies into CSV cells, without running a detector
or classifier.
"""

import csv
import os
from contextlib import ExitStack, suppress
from enum import StrEnum
from typing import IO, Any, NamedTuple

from .classifier import identified_ranks
from .export_planner import ExportOptions, ImageFiles
from .structures import RANK_COUNT, Box, Detection, Taxonomy
from .utils import long_path, same_folder

CSV_ENCODING = "utf-8-sig"
DETECTIONS_CSV_HEADER = ["Filename", "Highest confidence score", "Class name", "Number of detected objects", "cropped"]
DETECTIONS_CSV_NAME = "detectorist-detections.csv"
CLASSIFICATION_CSV_NAME = "detectorist-classification.csv"
SETTINGS_JSON_NAME = "detectorist-settings.json"
OUTPUT_DIR_NAME = "processed"  # default export folder in the image folder
CLASSIFICATION_CSV_HEADER = ["Filename", "Detection", "Class name", "Confidence score", "x", "y", "w", "h",
                             "Family", "Family score", "Genus", "Genus score", "Species", "Species score",
                             "List fit"]
_CSV_HEADERS = {DETECTIONS_CSV_NAME: DETECTIONS_CSV_HEADER, CLASSIFICATION_CSV_NAME: CLASSIFICATION_CSV_HEADER}


def default_output_dir(image_folder: str) -> str:
    return os.path.join(image_folder, OUTPUT_DIR_NAME)


def data_file_names(options: ExportOptions) -> list[str]:
    """The names of the files DataFiles writes."""
    csv_names = [DETECTIONS_CSV_NAME, CLASSIFICATION_CSV_NAME] if options.has_classifier else [DETECTIONS_CSV_NAME]
    return [*(csv_names if options.write_csv else []), SETTINGS_JSON_NAME]


def export_problem(options: ExportOptions, output_dir: str, image_folder: str) -> str:
    """Why an export of images in image_folder into output_dir is refused, empty if it is not."""
    if options.image_files is ImageFiles.NONE and not options.write_csv:
        return "Nothing to export. Choose image files, CSV files or both."
    if same_folder(output_dir, image_folder):
        return "Choose an output folder other than the image folder, so the originals stay untouched."
    return ""


def export_warning(options: ExportOptions, output_dir: str) -> str:
    """What to know before an export into output_dir, empty if nothing."""
    if not options.write_csv and has_csv_files(output_dir):
        return "The CSV files already in the output folder are kept, but may not match the new settings file."
    return ""


class Cropped(StrEnum):
    """The cropped column of the detections CSV."""

    YES = "yes"
    NO = "no"  # the whole image was copied
    SKIPPED = "skipped"  # the options leave the image out
    CSV_ONLY = "csv-only"  # the export writes no image files
    FAILED = "n/a"  # the image could not be loaded or processed


class Failure(StrEnum):
    """Why an image failed, in the class name column of the detections CSV."""

    LOAD = "load-error"
    PROCESS = "process-error"  # not detected, planned or written


class DetectionsRow(NamedTuple):
    """One detections.csv row, its fields in the order of DETECTIONS_CSV_HEADER."""
    filename: str
    highest_score: float
    class_name: str
    object_count: int
    cropped: Cropped

    @classmethod
    def from_detections(cls, file_name: str, detections: list[Detection], cropped: Cropped) -> DetectionsRow:
        """
        The row of one image: its top detection and how many there are. "N/A"
        for the class name when nothing was detected.
        """
        if not detections:
            return cls(file_name, 0, "N/A", 0, cropped)
        top_detection = max(detections, key=lambda d: d.score)
        return cls(file_name, top_detection.score, top_detection.class_name, len(detections), cropped)


class ClassificationRow(NamedTuple):
    """
    One classification.csv row, its fields in the order of
    CLASSIFICATION_CSV_HEADER. A rank below the taxon confidence has an
    empty name and score. The list fit is empty without a species list (see
    Taxonomy).
    """
    filename: str
    detection: int  # Numbered from 1 among the detections the export keeps, gaps are those of other classes
    class_name: str
    score: float
    x: int
    y: int
    w: int
    h: int
    family: str
    family_score: float | str
    genus: str
    genus_score: float | str
    species: str
    species_score: float | str
    list_fit: float | str

    @classmethod
    def from_taxonomy(cls, file_name: str, number: int, detection: Detection, box: Box,
                      taxonomy: Taxonomy | None, taxon_confidence: float) -> ClassificationRow:
        """
        The row of one named detection, with its number within its image and box
        as its (x1, y1, x2, y2) corners. A rank scoring below
        taxon_confidence is left empty, and so is every rank below it, as in
        the tooltip (see identified_ranks). Without a taxonomy, because the
        classifier failed, the family reads "classify-error".
        """
        x1, y1, x2, y2 = box
        head = (file_name, number, detection.class_name, detection.score, x1, y1, x2 - x1, y2 - y1)
        if taxonomy is None:
            return cls(*head, "classify-error", "", "", "", "", "", "")
        ranks: list[tuple[str, float | str]] = [*identified_ranks(taxonomy, taxon_confidence)]
        family, genus, species = ranks + [("", "")] * (RANK_COUNT - len(ranks))
        list_fit = "" if taxonomy.list_fit is None else taxonomy.list_fit
        return cls(*head, *family, *genus, *species, list_fit)


def has_csv_files(output_dir: str) -> bool:
    """Whether output_dir holds the CSV files of an earlier export."""
    return os.path.isfile(long_path(os.path.join(output_dir, DETECTIONS_CSV_NAME)))


def _open_to_write(path: str, mode: str, encoding: str | None = None) -> IO[str]:
    """Opens a data file, with an error that says what may keep it from being written."""
    try:
        return open(path, mode, newline="", encoding=encoding)
    except FileNotFoundError:
        raise
    except OSError as e:
        # Windows reports a file open in another program and a read-only folder alike
        raise OSError(f"Cannot write {os.path.basename(path)}. Check that the folder is writable and "
                      "the file is not open in another program.") from e


class DataFiles:
    """
    The settings and CSV files of one Export, which replace those of an
    earlier run. The settings file is written at once, the CSV files are
    open until closed. If the detections CSV is written without the
    classification CSV, that of an earlier run is removed, as it would not
    belong to this run. Without CSV files, those of an earlier run are kept.
    """

    def __init__(self, output_dir: str, options: ExportOptions, settings_json: str):
        """
        Args:
            output_dir: The folder the files go to, which exists.
            options: Which CSV files are written.
            settings_json: The contents of the settings file.

        Raises:
            OSError: If a file cannot be written. If it is locked, the files
                of an earlier run stay as they are.
        """
        def path(name: str) -> str:
            return long_path(os.path.join(output_dir, name))

        names = data_file_names(options)
        stale = [CLASSIFICATION_CSV_NAME] if options.write_csv and CLASSIFICATION_CSV_NAME not in names else []
        # All are checked before any is emptied or removed, so a locked one leaves the others as they are.
        # One that does not exist yet is not created here, so a failed check leaves no empty file behind.
        for name in names + stale:
            with suppress(FileNotFoundError):
                _open_to_write(path(name), "r+").close()
        for name in stale:
            with suppress(FileNotFoundError):
                os.remove(path(name))
        with _open_to_write(path(SETTINGS_JSON_NAME), "w", "utf-8") as f:
            f.write(settings_json)
        with ExitStack() as files:
            self._csv_writers = {name: self._csv_writer(files, path(name), header)
                                 for name, header in _CSV_HEADERS.items() if name in names}
            self._files = files.pop_all()

    @staticmethod
    def _csv_writer(files: ExitStack, path: str, header: list[str]) -> Any:
        writer = csv.writer(files.enter_context(_open_to_write(path, "w", CSV_ENCODING)))
        writer.writerow(header)
        return writer

    def write(self, detections_row: DetectionsRow, classification_rows: list[ClassificationRow]) -> None:
        """Writes the rows of one image to the CSV files there are."""
        rows = {DETECTIONS_CSV_NAME: [detections_row], CLASSIFICATION_CSV_NAME: classification_rows}
        for name, writer in self._csv_writers.items():
            writer.writerows(rows[name])

    def close(self) -> None:
        self._files.close()
