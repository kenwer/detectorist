# Not strict: onnxruntime has no stubs, and its inline annotations leave most of its API untyped
# pyright: standard
import copy
import logging
import os
import sys
from pathlib import Path

# Disable onnxruntime telemetry on macOS and Linux
# Windows is covered below by disable_telemetry_events() in main()
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import onnxruntime as ort
from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

import detectorist.resources_rc  # noqa: F401  registers :/icons/* resources
from detectorist import __version__
from detectorist.cli import PROG, ExitStatus, is_export, parse_export_args, parse_gui_args
from detectorist.detectorist_app import DetectoristApp
from detectorist.headless_export import run_export
from detectorist.running_mutex import hold_running_mutex
from detectorist.toasts import show_warning_toast
from detectorist.update.controller import UpdateController, UpdateState
from detectorist.update.feed import DEFAULT_FEED_URL, release_asset_name
from detectorist.update.install import detect_install


def attach_updater(window: DetectoristApp, compiled: bool) -> UpdateController:
    """Give window the in-app updater.

    A source run gets no install, so it only reports new versions.
    DETECTORIST_UPDATE_FEED_URL points the check at another feed, for testing.
    """
    install = detect_install(sys.platform, Path(sys.executable), os.environ) if compiled else None
    feed_url = os.environ.get("DETECTORIST_UPDATE_FEED_URL", DEFAULT_FEED_URL)
    updater = UpdateController(window, __version__, install, feed_url, release_asset_name())
    window.ui.menu_help.insertAction(window.ui.about_action, updater.action)
    window.ui.status_bar.addPermanentWidget(updater.status_link)
    # An app update link takes priority. The model hint also waits out CHECKING,
    # so it does not flash up at startup only to give way to an app update.
    hint = window.model_update_hint
    hint.set_suppressed(True)
    updater.state_changed.connect(lambda state: hint.set_suppressed(state is not UpdateState.IDLE))
    return updater


class OneLineFormatter(logging.Formatter):
    """Ends the message of a logged exception with the exception, in place of its traceback."""

    def format(self, record: logging.LogRecord) -> str:
        if not record.exc_info:
            return super().format(record)
        error = record.exc_info[1]
        # A copy, as other handlers share the record
        record = copy.copy(record)
        record.exc_info = record.exc_text = None
        # Not every exception has a message, and some have several lines
        return f"{super().format(record)}: {' '.join(str(error).split()) or type(error).__name__}"


def run_headless_export(argv: list[str]) -> ExitStatus:
    """Runs the export command line, without a window."""
    args = parse_export_args(argv)
    # Only warnings by default, as progress and errors already go to stderr as plain lines
    handler = logging.StreamHandler()
    formatter = logging.Formatter if args.verbose else OneLineFormatter
    handler.setFormatter(formatter("%(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, handlers=[handler], force=True)
    return run_export(args)


def open_paths(window: DetectoristApp, paths: list[str]) -> None:
    """Loads the paths given on the command line into the window, as if dropped."""
    if not window.open_paths(paths):
        show_warning_toast(window, "Could not open images", "Give a folder, or images in one folder.")


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv

    # Disable onnxruntime telemetry on Windows
    ort.disable_telemetry_events()

    if is_export(argv):
        sys.exit(run_headless_export(argv[1:]))
    if any(arg in ("-h", "--help", "--version") for arg in argv):
        parse_gui_args(argv)  # prints and exits, before a window or display is needed

    # Handlers are configured only here at the entry point; library modules
    # just create loggers so embedding or testing them stays quiet.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    app = QApplication([sys.argv[0] if sys.argv else PROG, *argv])
    # Parsed from what QApplication left, as the values of its own options, like -platform offscreen, would read as paths
    gui_args = parse_gui_args(app.arguments()[1:])
    app.setApplicationName("detectorist")
    app.setWindowIcon(QIcon(":/icons/icon.svg"))
    hold_running_mutex()
    window = DetectoristApp()
    # Nuitka defines __compiled__ in every compiled module
    updater = attach_updater(window, compiled="__compiled__" in globals())
    window.show()
    if gui_args.paths:
        QTimer.singleShot(0, lambda: open_paths(window, list(gui_args.paths)))
    QTimer.singleShot(0, updater.check)
    QTimer.singleShot(0, window.model_update_hint.check)
    exit_code = app.exec()
    # Only reached once the window closed, so a refused close applies nothing
    updater.apply_pending_update()
    if updater.running():
        # A check or download blocked on the network. Destroying its QThread on
        # the way out would abort the process, so leave without waiting for it.
        window.settings.sync()
        logging.shutdown()
        os._exit(exit_code)
    sys.exit(exit_code)

if __name__ == '__main__':
    main()
