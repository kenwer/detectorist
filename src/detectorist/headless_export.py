"""The headless export: an Export run from the command line, without a window.

Drives the same Pipeline and ExportWriter as the window, on a
QCoreApplication, and writes the same files, the settings file included.
The settings start from the app defaults, then a settings file, then the
options given (see resolve_settings), and live in a scratch store, so the
user's own settings are neither read nor changed.
"""

import logging
import os
import signal
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType
from typing import Any, TextIO

from PySide6.QtCore import QCoreApplication, QEventLoop, QSettings, QTimer

from . import species_list_file
from .classifier import Classifier, class_matches
from .cli import ALL, NO_CLASSIFIER, PROG, ExitStatus, ExportArgs
from .detector import Detector
from .export_files import default_output_dir, export_problem, export_warning
from .export_planner import CropMode, ExportOptions, Require
from .export_run import ExportResult, ExportWriter
from .image_object import OpenedPaths, list_supported_images
from .model_downloader import ModelDownloader
from .pipeline import Pipeline
from .settings import Settings
from .species_lists import SpeciesLists
from .utils import count_noun, get_model_path, list_model_files, long_path

logger = logging.getLogger(__name__)

# How often the Qt event loop hands control back to Python, so Ctrl+C is noticed
_SIGNAL_POLL_MS = 200


class ExportError(Exception):
    """Why a headless export cannot start or go on. It ends with ExitStatus.ERROR."""


def resolve_settings(args: ExportArgs, settings: Settings) -> None:
    """
    Applies the settings file of args, then the options it sets, to
    settings, which should hold nothing yet, so the rest stay the defaults.

    Raises:
        OSError: If the settings file cannot be read.
        ValueError: If it is not a settings file.
    """
    if args.settings_file is not None:
        settings.import_from_file(Path(args.settings_file))
    for setting, value in args.overrides.items():
        settings.set(setting, value)


def collect_images(paths: Sequence[str]) -> tuple[list[str], int]:
    """
    The supported images among paths, sorted, and how many unsupported
    files were left out. A folder gives its images, not those of its
    subfolders. As in the window, the images must come from one folder,
    which also keeps two images of the same name from overwriting each
    other's files.

    Raises:
        ExportError: If a path does not exist, a folder cannot be read, or
            the paths span several folders.
    """
    opened = OpenedPaths.from_paths(os.path.abspath(p) for p in paths)
    if opened.missing:
        raise ExportError(f"No such file or folder: {opened.missing[0]}")
    if not opened.in_one_folder:
        raise ExportError("The images must be in one folder.")
    images = set(opened.images)
    if opened.folder is not None:
        try:
            images.update(os.path.join(opened.folder, name) for name in list_supported_images(opened.folder))
        except OSError as e:
            raise ExportError(f"Cannot read folder {opened.folder}: {e.strerror or e}") from e
    return sorted(images), opened.unsupported


def installed_list(installed: Sequence[str], names: dict[str, str], kind: str) -> str:
    """A sentence naming the installed models of a kind, for error messages."""
    if not installed:
        return f"No {kind}s are installed, download them in the app's Manage Models dialog."
    listed = ", ".join(f"{names[f]} ({f})" if f in names else f for f in installed)
    return f"Installed {kind}s: {listed}."


class _Console:
    """Where a headless export reports, as plain lines on a text stream."""

    def __init__(self, stream: TextIO, quiet: bool):
        self._stream = stream
        self._quiet = quiet

    def info(self, text: str) -> None:
        if not self._quiet:
            print(text, file=self._stream, flush=True)

    def warning(self, text: str) -> None:
        if not self._quiet:
            print(f"Warning: {text}", file=self._stream, flush=True)

    def error(self, text: str) -> None:
        print(f"Error: {text}", file=self._stream, flush=True)


class _HeadlessExport:
    """One headless export, from resolving the settings to the summary."""

    def __init__(self, args: ExportArgs, console: _Console, models_dir: str,
                 detector_factory: Callable[[str], Detector],
                 classifier_factory: Callable[[str, Sequence[str]], Classifier]):
        self._args = args
        self._console = console
        self._models_dir = models_dir
        self._downloader = ModelDownloader(models_dir)
        self._pipeline = Pipeline(detector_factory, classifier_factory)
        # Quits the wait under way, see _wait
        self._quit_wait: Callable[[], None] | None = None

    def on_interrupt(self) -> None:
        """Ends the wait under way. An export is cancelled, keeping what was written."""
        # First, as a cancelled export reports its result to the wait right away
        self._pipeline.cancel_export()
        if self._quit_wait is not None:
            self._quit_wait()

    def shutdown(self) -> None:
        self._pipeline.shutdown()

    def run(self, settings: Settings) -> ExitStatus:
        try:
            resolve_settings(self._args, settings)
        except (OSError, ValueError) as e:
            raise ExportError(f"Cannot read the settings file: {e}") from e

        images, unsupported = collect_images(self._args.paths)
        if unsupported:
            self._console.warning(f"Skipped {count_noun(unsupported, 'unsupported file')}.")
        if not images:
            raise ExportError("No supported images found.")
        image_folder = os.path.dirname(images[0])
        output_dir = os.path.abspath(self._args.output or default_output_dir(image_folder))

        detector_file = self._choose_detector(settings)
        classifier_file = self._choose_classifier(settings)
        if classifier_file is None:
            self._check_options_without_classifier()
        options = settings.export_options(has_classifier=classifier_file is not None)
        if problem := export_problem(options, output_dir, image_folder):
            raise ExportError(problem)
        if warning := export_warning(options, output_dir):
            self._console.warning(warning)
        class_names = self._load_detector(detector_file)
        if (class_filter := settings.export_detection_class) is not None and class_filter not in class_names:
            raise ExportError(f"The detection model has no class {class_filter!r}. "
                              f"Its classes: {', '.join(class_names)}.")
        patterns: list[str] = []
        if classifier_file is not None:
            patterns = self._downloader.classifies(classifier_file)
            if not any(class_matches(patterns, name) for name in class_names):
                raise ExportError(f"The classification model {classifier_file} names none of the detection model's classes.")
            self._load_classifier(settings, classifier_file, patterns)

        settings.detection_model = detector_file
        settings.classification_model = classifier_file
        result = self._export(settings, images, output_dir, options, patterns)
        return self._finish(result)

    def _resolve(self, name: str, installed: list[str], kind: str) -> str:
        """The installed model file name refers to (see ModelDownloader.resolve)."""
        filename = self._downloader.resolve(name, installed)
        if filename is None:
            names = self._downloader.filename_to_name
            raise ExportError(f"No {kind} named {name!r} is installed. {installed_list(installed, names, kind)}")
        return filename

    def _choose_detector(self, settings: Settings) -> str:
        installed = list_model_files(self._models_dir)
        name = self._args.detection_model if self._args.detection_model is not None else settings.detection_model
        if name is not None:
            return self._resolve(name, installed, "detection model")
        if len(installed) == 1:
            return installed[0]
        listed = installed_list(installed, self._downloader.filename_to_name, "detection model")
        raise ExportError(f"Choose a detection model with --detection-model. {listed}" if installed else listed)

    def _choose_classifier(self, settings: Settings) -> str | None:
        name = self._args.classification_model if self._args.classification_model is not None else settings.classification_model
        if name is None or name == NO_CLASSIFIER:
            return None
        return self._resolve(name, list_model_files(self._downloader.classifiers_dir), "classification model")

    def _check_options_without_classifier(self) -> None:
        """
        Refuses the options that cannot do what they ask for without a
        classifier, and warns about a crop mode that falls back. Only those
        given on the command line, as a settings file keeps such choices for
        the next export with a classifier.
        """
        if self._args.species_list not in (None, ALL):
            raise ExportError("--species-list takes a classification model, choose one with --classification-model.")
        if self._args.overrides.get(Settings.export_require) == Require.FAMILY:
            raise ExportError(f"--require {Require.FAMILY} takes a classification model, choose one with "
                              "--classification-model.")
        if self._args.overrides.get(Settings.crop_mode) == CropMode.BEST_CLASSIFICATION:
            self._console.warning(f"Without a classification model, --crop-mode {CropMode.BEST_CLASSIFICATION} "
                                  "crops the most confident detection.")

    def _wait(self, *signals: Any) -> tuple[Any, ...]:
        """The arguments of the first of signals emitted. Raises KeyboardInterrupt on Ctrl+C."""
        loop = QEventLoop()
        outcome: list[tuple[Any, ...]] = []

        def done(*args: Any) -> None:
            outcome.append(args)
            loop.quit()

        for sig in signals:
            sig.connect(done)
        self._quit_wait = loop.quit
        try:
            # A signal emitted directly, like the result of a cancelled export, may have come already
            if not outcome:
                loop.exec()
        finally:
            for sig in signals:
                sig.disconnect(done)
            self._quit_wait = None
        if not outcome:
            raise KeyboardInterrupt
        return outcome[0]

    def _model_name(self, filename: str) -> str:
        return self._downloader.filename_to_name.get(filename, filename)

    def _load_detector(self, filename: str) -> list[str]:
        """Loads the detection model and returns its class names."""
        self._console.info(f"Loading {self._model_name(filename)}...")
        self._pipeline.load_detector(os.path.join(self._models_dir, filename))
        success, message, class_names, _ = self._wait(self._pipeline.model_loaded)
        if not success:
            raise ExportError(message)
        return list(class_names)

    def _load_classifier(self, settings: Settings, filename: str, patterns: list[str]) -> None:
        """Loads the classifier and restricts it to the species list that applies (see _species_for)."""
        self._console.info(f"Loading {self._model_name(filename)}...")
        # A loaded classifier comes back on classifier_loaded, the message of a failed load on classifier_error
        self._pipeline.load_classifier(os.path.join(self._downloader.classifiers_dir, filename), patterns)
        (outcome,) = self._wait(self._pipeline.classifier_loaded, self._pipeline.classifier_error)
        if isinstance(outcome, str):
            raise ExportError(outcome)
        classifier: Classifier = outcome
        self._pipeline.set_species(self._species_for(settings, filename, classifier))

    def _species_for(self, settings: Settings, filename: str, classifier: Classifier) -> list[str]:
        """
        The species the classifier names: those of --species-list, else of
        the settings' list for it while switched on, unless
        --species-list is all. The settings record the list used, so the
        settings file repeats the run.
        """
        lists = SpeciesLists(settings, self._downloader.successor_of)
        lists.adopt_superseded(filename)
        path = self._args.species_list
        if path == ALL:
            lists.set_on(filename, False)
        elif path is not None:
            try:
                with open(long_path(path), encoding="utf-8") as f:
                    text = f.read()
            except (OSError, UnicodeDecodeError) as e:
                raise ExportError(f"Cannot read the species list {path}: {e}") from e
            matches = species_list_file.match(species_list_file.parse(text), classifier.taxa)
            if matches.unmatched:
                self._console.warning(f"The classification model knows none of these species list entries: "
                                      f"{', '.join(matches.unmatched)}.")
            if not matches.species:
                raise ExportError(f"The species list {path} names no species the classification model knows.")
            lists.set(filename, matches.species, on=True)
        if unknown := lists.fit_to(filename, classifier.species):
            self._console.warning(f"Left out the species the classification model does not know: {', '.join(unknown)}.")
        species = lists.applied(filename)
        if species:
            self._console.info(f"Naming only the {len(species)} species of the species list.")
        return species

    def _export(self, settings: Settings, images: list[str], output_dir: str, options: ExportOptions,
                patterns: list[str]) -> ExportResult | str:
        """
        Runs the export and returns its result, or why it failed. patterns
        are those of the classifier (see class_matches), empty without one.
        """
        try:
            writer = ExportWriter(output_dir, options, exposure_correction=settings.image_correct_exposure,
                                  patterns=patterns, settings_json=settings.to_json())
        except OSError as e:
            raise ExportError(f"Cannot write to {output_dir}: {e.strerror or e}") from e

        def progress(index: int, total: int, file_name: str) -> None:
            self._console.info(f"[{index + 1}/{total}] {file_name}")

        self._pipeline.export_progress.connect(progress)
        self._pipeline.start_export(images, settings.detection_filter(settings.export_detection_class), writer)
        # Ctrl+C cancels the export, which reports what it wrote as a cancelled result
        (outcome,) = self._wait(self._pipeline.export_finished, self._pipeline.export_failed)
        return outcome

    def _finish(self, result: ExportResult | str) -> ExitStatus:
        if isinstance(result, str):
            raise ExportError(f"Export failed: {result}")
        if result.failed:
            # Also when quiet or interrupted
            self._console.error(f"Could not export {', '.join(result.failed)}.")
        if result.cancelled:
            self._console.error(f"Interrupted after {count_noun(len(result.detections_rows), 'image')}, "
                                f"written to {result.output_dir}.")
            return ExitStatus.INTERRUPTED
        self._console.info(f"{result.summary()}. Output folder: {result.output_dir}")
        return ExitStatus.IMAGES_FAILED if result.failed else ExitStatus.OK


def run_export(args: ExportArgs, *, detector_factory: Callable[[str], Detector] = Detector,
               classifier_factory: Callable[[str, Sequence[str]], Classifier] = Classifier,
               stream: TextIO | None = None) -> ExitStatus:
    """
    Runs a headless export and returns its exit status. Reports progress and
    errors on stream, stderr by default. The models are those of
    args.models_dir, or of the app.

    Args:
        detector_factory: Called with a model path to build a detector.
        classifier_factory: Called with a model path and the classes it names to build a classifier.
    """
    console = _Console(stream if stream is not None else sys.stderr, args.quiet)
    # The window's QApplication, in tests, does as well
    _app = QCoreApplication.instance() or QCoreApplication([PROG])
    export = _HeadlessExport(args, console, args.models_dir or get_model_path(), detector_factory, classifier_factory)

    def on_sigint(_signum: int, _frame: FrameType | None) -> None:
        export.on_interrupt()

    # Python runs signal handlers between bytecodes only, so the timer wakes it up while Qt waits
    poll = QTimer()
    poll.start(_SIGNAL_POLL_MS)
    poll.timeout.connect(lambda: None)
    previous = signal.signal(signal.SIGINT, on_sigint)
    try:
        with tempfile.TemporaryDirectory() as scratch:
            return export.run(Settings(QSettings(os.path.join(scratch, "settings.ini"), QSettings.Format.IniFormat)))
    except ExportError as e:
        console.error(str(e))
        return ExitStatus.ERROR
    except KeyboardInterrupt:
        console.error("Interrupted.")
        return ExitStatus.INTERRUPTED
    finally:
        export.shutdown()
        signal.signal(signal.SIGINT, previous)
        poll.stop()
