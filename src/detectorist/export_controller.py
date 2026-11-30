"""Runs an export from the window: the Export dialog, the progress dialog and the report of how it went."""

import logging

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QDialog, QMainWindow, QProgressDialog

from .export_dialog import ExportDialog, ExportRequest
from .export_files import DETECTIONS_CSV_NAME
from .export_run import ExportResult, ExportWriter
from .pipeline import Pipeline
from .settings import Settings
from .toasts import show_error_toast, show_success_toast, show_warning_toast
from .utils import file_manager_name, reveal_in_file_manager, some_of

logger = logging.getLogger(__name__)

MAX_FAILED_NAMES = 5  # failed images the export toast names
_MESSAGE_MS = 5000  # how long the status bar shows how an export went


class ExportController(QObject):
    """
    Asks in the Export dialog what to export and has the Pipeline export it.
    Active from the dialog's opening until the export has ended, while the
    models and settings must not change, so the export uses what the dialog
    names and the settings file records.
    """

    active_changed = Signal(bool)
    finished = Signal(str)  # the output folder of an export that ran to its end or was cancelled

    def __init__(self, pipeline: Pipeline, settings: Settings, window: QMainWindow):
        super().__init__(window)
        self._pipeline = pipeline
        self._settings = settings
        self._window = window
        self._active = False
        self._progress_dialog: QProgressDialog | None = None  # set while the Pipeline runs the export
        # Queued, so the progress dialog cannot re-enter the Pipeline
        pipeline.export_progress.connect(self._on_progress, Qt.ConnectionType.QueuedConnection)
        pipeline.export_finished.connect(self._on_finished)
        pipeline.export_failed.connect(self._on_failed)

    @property
    def active(self) -> bool:
        return self._active

    def _set_active(self, active: bool) -> None:
        self._active = active
        self.active_changed.emit(active)

    def export(self, request: ExportRequest) -> None:
        """Asks what to export and starts it. Returns once it has started, or will not."""
        self._set_active(True)
        started = False
        try:
            started = self._ask_and_start(request)
        finally:
            if not started:
                self._set_active(False)

    def _ask_and_start(self, request: ExportRequest) -> bool:
        """Whether the export was started, rather than cancelled in the dialog or unable to write its files."""
        dialog = ExportDialog(request, self._settings.export_options(has_classifier=bool(request.classifier)),
                              self._window)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        # Its parent would keep it. The choices stay readable until the event loop runs.
        dialog.deleteLater()
        if not accepted:
            return False
        images = dialog.images()
        options = dialog.options()
        self._settings.save_export_options(options)
        # A classifier or class set aside for the loaded model is still the choice, but this run goes without it
        settings_json = self._settings.to_json({
            Settings.classification_model: request.classifier,
            Settings.export_detection_class: request.class_filter,
        })
        try:
            writer = ExportWriter(dialog.output_dir(), options,
                                  exposure_correction=self._settings.image_correct_exposure,
                                  patterns=request.patterns, settings_json=settings_json)
        except OSError as e:
            logger.exception("Export failed")
            self._report_failure(str(e))
            return False

        self._progress_dialog = QProgressDialog("Starting export...", "Cancel", 0, len(images), self._window)
        self._progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        # By default it would stay invisible for 4s, with the window underneath fully clickable
        self._progress_dialog.setMinimumDuration(0)
        self._progress_dialog.canceled.connect(self._pipeline.cancel_export)
        self._progress_dialog.show()
        self._pipeline.start_export(images, self._settings.detection_filter(request.class_filter), writer)
        return True

    def _on_progress(self, index: int, total: int, file_name: str) -> None:
        dialog = self._progress_dialog
        if dialog is not None:
            dialog.setLabelText(f"Processing {index + 1}/{total}: {file_name}")
            # Last, as it processes events, during which the export may end
            dialog.setValue(index)

    def _on_finished(self, result: ExportResult) -> None:
        """Reports how the export went."""
        self._end()
        # A cancelled export keeps the files it wrote
        self.finished.emit(result.output_dir)
        if result.cancelled:
            self._window.statusBar().showMessage("Export cancelled.", _MESSAGE_MS)
            return
        self._window.statusBar().showMessage("Export finished.", _MESSAGE_MS)
        text = result.summary()
        link_text = f"Reveal in {file_manager_name()}"

        def reveal() -> None:
            reveal_in_file_manager(result.output_dir)

        if result.failed:
            text += f": {some_of(result.failed, MAX_FAILED_NAMES)}."
            if result.wrote_csv:
                text += f" See {DETECTIONS_CSV_NAME} for details."
            # Kept up, as the user may not be watching a long run
            show_warning_toast(self._window, "Detectorist", text, link_text=link_text, on_link=reveal, duration=0)
        else:
            show_success_toast(self._window, "Detectorist", f"{text}.", link_text=link_text, on_link=reveal)

    def _on_failed(self, message: str) -> None:
        """Reports an export that could not go on, e.g. because the disk is full."""
        self._end()
        self._report_failure(message)

    def _end(self) -> None:
        if self._progress_dialog is not None:
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None
        self._set_active(False)

    def _report_failure(self, message: str) -> None:
        self._window.statusBar().showMessage(f"Export failed: {message}", _MESSAGE_MS)
        show_error_toast(self._window, "Export failed", message, duration=0)
