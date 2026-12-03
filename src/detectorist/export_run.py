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
from dataclasses import dataclass, field
from typing import Literal

from .cache import ImageStore
from .classifier import class_matches
from .export_files import ClassificationRow, Cropped, DataFiles, DetectionsRow, Failure
from .export_planner import ExportOptions, ImageFiles
from .image_object import ImageObject
from .jobs import CancelToken, ClassifyJob, DecodeJob, DetectJob, Job, WriteJob
from .model_loader import Models
from .structures import Box, Detection, PlannedFile, Taxonomy, clamp_box
from .utils import count_noun, long_path

logger = logging.getLogger(__name__)

# Images through inference whose files are not written yet, the one being written included.
# Two let the next image's inference run while one is written, more would only hold
# decoded images of hundreds of MB each.
MAX_UNWRITTEN = 2


def classification_rows(image: ImageObject, detections: list[Detection], patterns: Sequence[str],
                        taxonomy_by_box: Mapping[Box, Taxonomy], taxon_confidence: float) -> list[ClassificationRow]:
    """
    The classification CSV rows of one image: one per detection whose class
    the classifier names (see class_matches). Rows are numbered from 1 by
    position in detections, which come sorted by score, so the detections of
    other classes leave gaps. The same number is in the names of the crops
    (see ExportOptions.plan). A detection without any identified rank still
    gets its row. So does one missing from taxonomy_by_box because the
    classifier failed (see ClassificationRow.from_taxonomy).

    The box is clamped to the image (see clamp_box).
    """
    file_name = os.path.basename(image.image_path)
    return [ClassificationRow.from_taxonomy(file_name, number, detection,
                                            clamp_box(detection.box, image.width, image.height),
                                            taxonomy_by_box.get(detection.box), taxon_confidence)
            for number, detection in enumerate(detections, start=1) if class_matches(patterns, detection.class_name)]


@dataclass
class ExportResult:
    """
    The outcome an Export reports back, so callers can react without
    re-reading the output directory. The detections rows are collected even
    if no CSV file was written.
    """

    output_dir: str
    cancelled: bool
    detections_rows: list[DetectionsRow]
    wrote_csv: bool

    @property
    def exported(self) -> list[str]:
        """The names of the images neither failed nor skipped."""
        return self._names(Cropped.YES, Cropped.NO, Cropped.CSV_ONLY)

    @property
    def failed(self) -> list[str]:
        """The names of the images that could not be loaded or processed."""
        return self._names(Cropped.FAILED)

    @property
    def skipped(self) -> list[str]:
        """The names of the images the options leave out."""
        return self._names(Cropped.SKIPPED)

    def summary(self) -> str:
        """How many images went which way, like "Exported 7 images, 2 skipped, 1 failed"."""
        text = f"Exported {count_noun(len(self.exported), 'image')}"
        if self.skipped:
            text += f", {len(self.skipped)} skipped"
        if self.failed:
            text += f", {len(self.failed)} failed"
        return text

    def _names(self, *cropped: Cropped) -> list[str]:
        return [row.filename for row in self.detections_rows if row.cropped in cropped]


@dataclass(frozen=True, eq=False)
class PlannedImage:
    """The files planned for one image and the rows it gets once they are written (see ExportWriter.plan)."""
    image: ImageObject
    files: list[PlannedFile]  # empty if the export writes no image file for it
    detections_row: DetectionsRow
    rows: list[ClassificationRow]


class ExportWriter:
    """
    Plans what an Export writes for each image, as its ExportOptions say, and
    writes the rows and the settings file (see DataFiles). Images are written
    in the order given, and every one gets its detections row, its cropped
    column saying why if no file was written (see Cropped). Image files of
    the same name are replaced, other files are left alone. Rows are written
    as each image is, so a cancelled or failed run keeps the rows of the
    images it got through.

    An image that fails gets a row saying how (see Failure) and is listed in
    the result's failed, so one corrupt file cannot end an export of
    thousands.

    An image is written in three steps, so its files are written on the
    write lane: plan, then the WriteJob of write_job, then finish, which
    writes its rows, or write_failure if the job failed. The writer itself
    stays on the GUI thread.
    """

    def __init__(self, output_dir: str, options: ExportOptions, exposure_correction: bool,
                 patterns: Sequence[str], settings_json: str):
        """
        Creates the output directory and the data files, so a locked one fails
        the run before any image is processed.

        Args:
            output_dir: Created if missing. Receives the exported images
                alongside the CSV files.
            options: What is written and how it is named. With a classifier, the
                classification CSV lists what it names at the taxon confidence.
            exposure_correction: Whether the exported images are exposure corrected.
            patterns: The detection classes the classifier names (see class_matches).
            settings_json: The contents of the settings file (see Settings.to_json).

        Raises:
            OSError: If the output directory cannot be created or a file not written.
        """
        self._output_dir = output_dir
        self._options = options
        self._exposure_correction = exposure_correction
        self._patterns = tuple(patterns)
        self._detections_rows: list[DetectionsRow] = []
        os.makedirs(long_path(output_dir), exist_ok=True)
        self._data_files = DataFiles(output_dir, options, settings_json)

    def plan(self, image_path: str, image: ImageObject, detections: list[Detection],
             names: Mapping[Box, Taxonomy]) -> PlannedImage | None:
        """
        Plans the files of one image and its rows. detections are those at or
        above the run's detection threshold, names what the classifier said
        about them, empty without one. Returns None if that failed, which takes a
        Failure.PROCESS row (see write_failure).
        """
        file_name = os.path.basename(image_path)
        try:
            rows: list[ClassificationRow] = []
            if self._options.has_classifier:
                rows = classification_rows(image, detections, self._patterns, names,
                                           self._options.crop_settings.taxon_confidence)
            files = self._options.plan(file_name, detections, image.height, image.width, names)
            if self._options.image_files is ImageFiles.NONE:
                cropped = Cropped.CSV_ONLY
            elif not files:
                cropped = Cropped.SKIPPED
            else:
                cropped = Cropped.NO if files[0].rect is None else Cropped.YES
            detections_row = DetectionsRow.from_detections(file_name, detections, cropped)
        except Exception:
            logger.exception("%s: could not process image", file_name)
            return None
        if cropped is Cropped.NO and self._options.image_files is ImageFiles.CROPS and detections:
            logger.warning("%s: no usable crop rectangle, copying the image", file_name)
        return PlannedImage(image, files, detections_row, rows)

    def write_job(self, planned: PlannedImage, token: CancelToken) -> WriteJob:
        """The job writing the planned files of an image with this writer's settings."""
        return WriteJob(planned.image, planned.files, self._output_dir, self._exposure_correction, token)

    def finish(self, planned: PlannedImage) -> None:
        """Writes the rows of a planned image whose files are written."""
        self._add_rows(planned.detections_row, planned.rows)

    def write_failure(self, image_path: str, failure: Failure) -> None:
        """
        Writes the row of an image that failed. It gets no classification
        rows, as they would list detections its row does not.
        """
        file_name = os.path.basename(image_path)
        self._add_rows(DetectionsRow(file_name, 0, failure, 0, Cropped.FAILED), [])

    def _add_rows(self, detections_row: DetectionsRow, rows: list[ClassificationRow]) -> None:
        self._detections_rows.append(detections_row)
        self._data_files.write(detections_row, rows)

    def close(self, cancelled: bool) -> ExportResult:
        """Closes the CSV files and returns the outcome."""
        self._data_files.close()
        return ExportResult(output_dir=self._output_dir, cancelled=cancelled, detections_rows=self._detections_rows,
                            wrote_csv=self._options.write_csv)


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

    def __init__(self, paths: list[str], detection_threshold: float, writer: ExportWriter, store: ImageStore):
        self.paths = list(paths)
        self._store = store
        self.detection_threshold = detection_threshold  # detections below it are left out of the export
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
                item.detections = [d for d in cached.detections if d.score >= self.detection_threshold]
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
                self.writer.write_failure(planned.image.image_path, Failure.PROCESS)
            self._wrote = None
            self._written += 1
        while self._events and self._writing is None:
            kind, item = self._events.popleft()
            if kind == "start":
                yield item.index, len(self.paths), os.path.basename(item.path)
                continue
            if item.image is None:
                self.writer.write_failure(item.path, Failure.LOAD)
            elif (item.detections is None
                  or (planned := self.writer.plan(item.path, item.image, item.detections, item.names)) is None):
                self.writer.write_failure(item.path, Failure.PROCESS)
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
