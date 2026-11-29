"""The Export: one pass of a detector (and a classifier) over a set of images.

Owns the per-image rules (filter, classify, export, log). An ExportRun
decides which job an export needs next and the ExportWriter writes what it
produces, while the Pipeline sends the jobs to its lanes, overlapping
decoding, inference and the writing of the image files. The rows and the CSV
files they go into are export_files's. Qt-free.
"""

import logging
import os
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from typing import Literal

from .cache import ImageStore
from .classifier import detections_to_classify
from .export_files import (
    CLASSIFICATION_CSV_HEADER,
    CLASSIFICATION_CSV_NAME,
    DETECTIONS_CSV_HEADER,
    DETECTIONS_CSV_NAME,
    ClassificationRow,
    DetectionsRow,
    csv_writer,
)
from .export_planner import ExportOptions
from .image_object import ImageObject
from .jobs import CancelToken, ClassifyJob, DecodeJob, DetectJob, Job, WriteJob
from .model_loader import Models
from .structures import Box, Detection, PlannedFile, Taxonomy, clamp_box
from .utils import long_path

logger = logging.getLogger(__name__)

# Images through inference whose files are not written yet, the one being written included.
# Two let the next image's inference run while one is written, more would only hold
# decoded images of hundreds of MB each.
MAX_UNWRITTEN = 2


def classification_rows(image: ImageObject, named: list[Detection], taxonomy_by_box: Mapping[Box, Taxonomy],
                        taxon_confidence: float) -> list[ClassificationRow]:
    """
    The classification CSV rows of one image: one per named detection,
    numbered from 1 in the order of named (see detections_to_classify). A
    detection without any identified rank still gets its row, so it is
    counted. So does one missing from taxonomy_by_box because the classifier
    failed (see ClassificationRow.from_taxonomy).

    The box is clamped to the image (see clamp_box).
    """
    file_name = os.path.basename(image.image_path)
    return [ClassificationRow.from_taxonomy(file_name, number, detection,
                                            clamp_box(detection.box, image.width, image.height),
                                            taxonomy_by_box.get(detection.box), taxon_confidence)
            for number, detection in enumerate(named, start=1)]


@dataclass
class ExportResult:
    """
    The outcome an Export reports back, so callers can react without
    re-reading the output directory. DetectoristApp uses it to export the
    settings alongside the CSV, reveal output_dir, and show finished vs.
    cancelled (a cancelled export also keeps the images in the image
    list). Tests assert on the rows instead of parsing the CSV files.
    """

    output_dir: str
    cancelled: bool
    detections_rows: list[DetectionsRow]
    failed: list[str] = field(default_factory=list[str])  # Filenames of the images that could not be loaded or processed
    skipped: list[str] = field(default_factory=list[str])  # Filenames of the images the options wrote no file for
    classification_rows: list[ClassificationRow] = field(default_factory=list[ClassificationRow])


@dataclass(frozen=True)
class DetectionFilter:
    """Which of an image's detections an Export keeps: those at or above the threshold, of class_filter if given."""
    detection_threshold: float
    class_filter: str | None  # keep only this class, None keeps all

    def keep(self, detections: list[Detection]) -> list[Detection]:
        return [d for d in detections
                if d.score >= self.detection_threshold and self.class_filter in (None, d.class_name)]


@dataclass(frozen=True, eq=False)
class PlannedImage:
    """The files planned for one image and the rows it gets once they are written (see ExportWriter.plan)."""
    image: ImageObject
    files: list[PlannedFile]  # empty if the options skip the image
    detections_row: DetectionsRow
    rows: list[ClassificationRow]


class ExportWriter:
    """
    Plans what an Export writes for each image, its crops or a copy of the
    whole image as the options say, and writes the rows of both CSV files.
    Images are written in the order given. Images without detections are
    copied too, unless the options skip them, and every input image gets
    its detections row, "skipped" in its cropped column if no file was written.

    The CSV files only ever hold this run's rows. CSV files from an earlier
    run are replaced, as are image files of the same name. Files an earlier
    export named otherwise are left in place. Without classification, an earlier run's classification
    CSV is removed, as it would not belong to this run. Other files in the
    output directory are left alone. Rows are written as each image is, so
    a cancelled or failed run keeps the rows of the images it got through.

    An image that failed to load gets a "load-error" row, one that could not
    be exported a "process-error" row, and both are listed in the result's
    failed, so one corrupt file cannot end an export of thousands. A box
    missing from the names marks its classification row with
    "classify-error" (see classification_rows).

    An image is written in three steps, so its files are written on the
    write lane: plan, then the WriteJob of write_job, then finish, which
    writes its rows, or write_failure if the job failed. The writer itself
    stays on the GUI thread.
    """

    def __init__(self, output_dir: str, options: ExportOptions, exposure_correction: bool, with_classification: bool,
                 patterns: Sequence[str], taxon_confidence: float):
        """
        Args:
            output_dir: Created if missing. Receives the exported images
                alongside the CSV files.
            options: How the images are cropped and named.
            exposure_correction: Whether the exported images are exposure corrected.
            with_classification: Whether a classifier names the detections,
                which writes the classification CSV.
            patterns: The detection classes the classifier names (see class_matches).
            taxon_confidence: Minimum score of a rank for its name to be written.
        """
        self._output_dir = output_dir
        self._options = options
        self._exposure_correction = exposure_correction
        self._with_classification = with_classification
        self._patterns = tuple(patterns)
        self._taxon_confidence = taxon_confidence
        self._csv_files = ExitStack()
        self._detections_csv = None
        self._classification_csv = None
        self._detections_rows: list[DetectionsRow] = []
        self._classification_rows: list[ClassificationRow] = []
        self._failed: list[str] = []  # names of the images that could not be loaded or processed
        self._skipped: list[str] = []  # names of the images the options wrote no file for

    def open(self) -> None:
        """
        Creates the output directory and opens both CSV files before the
        first image, so a locked one fails the run before anything is written.
        """
        os.makedirs(long_path(self._output_dir), exist_ok=True)
        self._detections_csv = self._csv_files.enter_context(
            csv_writer(os.path.join(self._output_dir, DETECTIONS_CSV_NAME), DETECTIONS_CSV_HEADER))
        if self._with_classification:
            self._classification_csv = self._csv_files.enter_context(
                csv_writer(os.path.join(self._output_dir, CLASSIFICATION_CSV_NAME), CLASSIFICATION_CSV_HEADER))
        else:
            with suppress(FileNotFoundError):
                os.remove(long_path(os.path.join(self._output_dir, CLASSIFICATION_CSV_NAME)))

    def plan(self, image_path: str, image: ImageObject, detections: list[Detection],
             names: Mapping[Box, Taxonomy]) -> PlannedImage | None:
        """
        Plans the files of one image and its rows. detections are those the
        run keeps (see DetectionFilter), names what the classifier said about
        them, empty without one. Returns None if that failed, which takes a
        "process-error" row (see write_failure).
        """
        file_name = os.path.basename(image_path)
        try:
            rows: list[ClassificationRow] = []
            if self._with_classification:
                named = detections_to_classify(detections, 0.0, self._patterns)
                rows = classification_rows(image, named, names, self._taxon_confidence)
            files = self._options.plan(file_name, detections, image.height, image.width, names)
            if not files:
                cropped = "skipped"
            else:
                cropped = "no" if files[0].rect is None else "yes"
            detections_row = DetectionsRow.from_detections(file_name, detections, cropped)
        except Exception:
            logger.exception("%s: could not process image", file_name)
            return None
        if cropped == "no" and self._options.crop and detections:
            logger.warning("%s: no usable crop rectangle, copying the image", file_name)
        return PlannedImage(image, files, detections_row, rows)

    def write_job(self, planned: PlannedImage, token: CancelToken) -> WriteJob:
        """The job writing the planned files of an image with this writer's settings."""
        return WriteJob(planned.image, planned.files, self._output_dir, self._exposure_correction, token)

    def finish(self, planned: PlannedImage) -> None:
        """Writes the rows of a planned image whose files are written."""
        if not planned.files:
            self._skipped.append(planned.detections_row.filename)
        self._add_rows(planned.detections_row, planned.rows)

    def write_failure(self, image_path: str, kind: str = "load-error") -> None:
        """
        Writes the row of an image that could not be loaded, or with kind
        "process-error" not detected, planned or written. It gets no
        classification rows, as they would list detections its row does not.
        """
        file_name = os.path.basename(image_path)
        self._failed.append(file_name)
        self._add_rows(DetectionsRow(file_name, 0, kind, 0, "n/a"), [])

    def _add_rows(self, detections_row: DetectionsRow, rows: list[ClassificationRow]) -> None:
        self._detections_rows.append(detections_row)
        assert self._detections_csv is not None, "open() was not called"
        self._detections_csv.writerow(detections_row)
        if self._classification_csv is not None:
            self._classification_rows += rows
            self._classification_csv.writerows(rows)

    def close(self, cancelled: bool) -> ExportResult:
        """Closes the CSV files and returns the rows written."""
        self._csv_files.close()
        return ExportResult(output_dir=self._output_dir, cancelled=cancelled, detections_rows=self._detections_rows,
                           failed=self._failed, skipped=self._skipped, classification_rows=self._classification_rows)


@dataclass(eq=False)
class _ExportImage:
    """One image of an Export on its way from the decode lane to the writer."""
    index: int
    path: str  # kept apart from image, as an image that failed to load still gets its row
    image: ImageObject | None  # None if it failed to load
    detections: list[Detection] | None = None  # the ones kept, None until detected or if detection failed
    names: dict[Box, Taxonomy] = field(default_factory=dict[Box, Taxonomy])


class ExportRun:
    """
    Decides which job an Export needs next and hands its images to the
    writer, in order. The Pipeline sends the jobs and reports back what came
    of them, one decode, one inference and one write at a time. Images go
    through strictly in order: at most one decoded image waits while another
    is in inference, and inference waits while MAX_UNWRITTEN images are not
    written yet, as each decoded image takes hundreds of MB.

    Its results go into the ImageStore it shares with Browsing, so an image
    already detected is not detected again, and one exported is shown
    without inference. The decoded images stay out of the store, so an
    export does not evict the images browsed.
    """

    def __init__(self, paths: list[str], detection_filter: DetectionFilter, writer: ExportWriter, store: ImageStore):
        self.paths = list(paths)
        self._store = store
        self.detection_filter = detection_filter
        self.writer = writer
        self.token = CancelToken()  # carried by every job of the run, cancelled when the run ends
        self.failure: str | None = None  # why the run cannot go on, write_pending raises it after the images before
        self._next_decode = 0  # index of the next path to decode
        self._ready: _ExportImage | None = None  # decoded, waiting for inference
        self._current: _ExportImage | None = None  # in inference
        self._events: deque[tuple[Literal["start", "write"], _ExportImage]] = deque()  # what write_pending reports, in order
        self._written = 0  # images whose rows are written
        self._writing: PlannedImage | None = None  # its files are on the write lane or about to go there
        self._wrote: tuple[PlannedImage, bool] | None = None  # answered by the write lane, its rows not written yet

    def owns(self, job: Job) -> bool:
        return job.token is self.token

    @property
    def done(self) -> bool:
        return self._written == len(self.paths)

    @property
    def _unwritten(self) -> int:
        """Images through inference whose files are not written yet, see MAX_UNWRITTEN."""
        queued = sum(kind == "write" for kind, _ in self._events)
        return queued + (self._writing is not None)

    def next_decode(self) -> DecodeJob | None:
        if self._ready is not None or self._next_decode >= len(self.paths):
            return None
        self._next_decode += 1
        return DecodeJob(self.paths[self._next_decode - 1], self.token)

    def on_decoded(self, image: ImageObject | None) -> None:
        """Takes the image the decode lane loaded last, None if it failed to load."""
        index = self._next_decode - 1
        self._ready = _ExportImage(index, self.paths[index], image)

    def on_detected(self, job: DetectJob, detections: list[Detection], detection_time_ms: float,
                    models: Models) -> None:
        # Dropped if the detector was replaced meanwhile, as the run fails without one
        if not job.token.cancelled and job.model_id == models.detector_id:
            self._store.put_detections(job.image, detections, detection_time_ms)

    def on_classified(self, job: ClassifyJob, names: dict[Box, Taxonomy], classification_time_ms: float,
                      models: Models) -> None:
        results = self._store.results_for(job.image)
        if job.model_id == models.classifier_id and results is not None:
            results.add_names(names, classification_time_ms)

    def on_detect_failed(self) -> None:
        self._finish_current()

    def on_classify_failed(self, job: ClassifyJob, models: Models) -> None:
        """Marks the boxes failed, so the image moves on to the writer with "classify-error" rows."""
        results = self._store.results_for(job.image)
        if job.model_id == models.classifier_id and results is not None:
            results.failed_boxes.update(job.boxes)

    def next_inference(self, models: Models) -> DetectJob | ClassifyJob | None:
        """
        The next inference job, or None while waiting for a decode or the
        classifier. Images that need none (no boxes to name, or failed) move
        on to the writer here, in order. The detector must be loaded. The
        detections the run keeps are named if a classifier is loaded or
        loading.
        """
        while True:
            if self._current is None:
                if self._ready is None or self._unwritten >= MAX_UNWRITTEN:
                    return None
                self._current, self._ready = self._ready, None
                self._events.append(("start", self._current))
            item = self._current
            if item.image is not None:
                cached = self._store.results_for(item.image)
                if cached is None:
                    assert models.detector_id is not None, "the detector must be loaded"
                    return DetectJob(item.image, models.detector_id, self.token)
                item.detections = self.detection_filter.keep(cached.detections)
                if models.classifier_state.is_loaded_or_loading:
                    if models.classifier_id is None:
                        return None
                    kept = {d.box for d in item.detections}
                    boxes = [box for box in cached.unnamed_boxes(0.0, models.patterns) if box in kept]
                    if boxes:
                        return ClassifyJob(item.image, boxes, models.classifier_id, self.token)
                    item.names = {box: cached.names[box] for box in kept if box in cached.names}
            self._finish_current()

    def write_pending(self) -> Iterator[tuple[int, int, str]]:
        """
        Hands the images through inference to the writer, in order, yielding
        (index, total, file name) as each image starts. An image with files
        to write holds up the ones after it until the write lane has written
        them (see next_write). A caller that stops iterating on a progress
        report, e.g. to cancel the run, therefore finds every image before
        the reported one written, and nothing after it.

        The only place rows are written, so a failing CSV write ends the run
        through the Pipeline's handling of it. Raises the run's failure once
        the images before it are written.
        """
        if self._wrote is not None:
            planned, written = self._wrote
            if written:
                self.writer.finish(planned)
            else:
                self.writer.write_failure(planned.image.image_path, "process-error")
            self._wrote = None
            self._written += 1
        while self._events and self._writing is None:
            kind, item = self._events.popleft()
            if kind == "start":
                yield item.index, len(self.paths), os.path.basename(item.path)
                continue
            if item.image is None:
                self.writer.write_failure(item.path)
            elif (item.detections is None
                  or (planned := self.writer.plan(item.path, item.image, item.detections, item.names)) is None):
                self.writer.write_failure(item.path, "process-error")
            elif planned.files:
                self._writing = planned
                continue
            else:
                self.writer.finish(planned)
            self._written += 1
        if self.failure is not None and self._writing is None:
            raise RuntimeError(self.failure)

    def next_write(self) -> WriteJob | None:
        """
        The job writing the files of the image write_pending holds up at,
        else None. Also while that job is under way, which the Pipeline
        knows from the write lane being busy.
        """
        if self._writing is None:
            return None
        return self.writer.write_job(self._writing, self.token)

    def on_written(self, job: WriteJob, written: bool) -> None:
        """
        Takes whether the write lane wrote the files of job, for write_pending
        to write the rows. Makes room for the next inference right away, as
        the Pipeline asks for it before it writes.
        """
        assert self._writing is not None and job.image is self._writing.image
        self._wrote, self._writing = (self._writing, written), None

    def _finish_current(self) -> None:
        assert self._current is not None
        self._events.append(("write", self._current))
        self._current = None
