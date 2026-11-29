"""Shared fixtures.

qtbot and qapp come from pytest-qt. The offscreen platform is forced so a
developer machine and headless CI behave the same.
"""

import json
import os
import shutil
import socketserver
import subprocess
import threading
from http.server import BaseHTTPRequestHandler
from typing import Any

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt, QUrl
from PySide6.QtQuick import QQuickWindow, QSGRendererInterface
from PySide6.QtTest import QTest

from detectorist import model_downloader
from detectorist import toasts as toasts_module
from detectorist.model_downloader import ModelDownloader
from detectorist.settings import Settings
from tests.fakes import FakeClassifierFactory, FakeDetectorFactory
from tests.tiny_models import CLASSIFY_MODEL, DETECT_MODEL

# Assigned, not setdefault: on a real platform the window tests would open
# windows and the clipboard tests would overwrite the developer's clipboard.
os.environ["QT_QPA_PLATFORM"] = "offscreen"
# The offscreen platform has no GPU API for Qt Quick, so the image view's scene renders in software
QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Software)


@pytest.fixture(autouse=True)
def toasts(monkeypatch) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Record (kind, title, text, kwargs) per toast instead of showing one.

    kind is the preset name in lower case ("success", "error", "warning"). A
    real pyqttoast keeps class-level queues and timers alive past the test.
    """
    shown: list[tuple[str, str, str, dict[str, Any]]] = []

    def record(_parent, title, text, preset, **kwargs):
        shown.append((preset.name.lower(), title, text, kwargs))

    monkeypatch.setattr(toasts_module, "_show_toast", record)
    return shown


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, tmp_path) -> None:
    """Point both manifest URLs at a missing local file.

    A test that forgets to set up its own manifest then gets a quick local
    error instead of a request to GitHub. Only the manifest fetch is covered:
    a test that starts a model download must supply its own local URLs.
    """
    missing = QUrl.fromLocalFile(str(tmp_path / "no-manifest.json")).toString()
    monkeypatch.setattr(model_downloader, "DETECTION_MODELS_MANIFEST_URL", missing)
    monkeypatch.setattr(model_downloader, "CLASSIFICATION_MODELS_MANIFEST_URL", missing)


@pytest.fixture
def settings_file(tmp_path):
    return tmp_path / "settings.ini"


@pytest.fixture
def settings(qapp, settings_file) -> Settings:
    """A Settings backed by an INI file in tmp_path.

    The default Settings() uses QSettings(organization, application), which Qt
    pins to the native store (the real preferences on macOS) no matter what
    setDefaultFormat says. Injecting a file-backed QSettings is the only way
    to keep tests off the developer's own configuration.
    """
    return Settings(QSettings(str(settings_file), QSettings.Format.IniFormat))


@pytest.fixture
def make_downloader(qapp):
    """Build ModelDownloaders that stay alive until their replies are gone.

    A finished reply is handed to deleteLater(). If the downloader, and with
    it the QNetworkAccessManager, is garbage-collected before that deferred
    delete runs, Qt crashes. The app never gets there because its downloader
    lives as long as the main window, but a test's local variable does not.
    """
    created = []

    def _make(models_dir) -> ModelDownloader:
        downloader = ModelDownloader(str(models_dir))
        created.append(downloader)
        return downloader

    yield _make
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def spawned(monkeypatch) -> list[list[str]]:
    """Record the commands the app would launch (the native file manager)."""
    commands: list[list[str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, *a, **kw: commands.append(list(args)))
    return commands


@pytest.fixture
def models_dir(tmp_path):
    """A models folder holding one model file and the manifest that names it."""
    path = tmp_path / "models"
    path.mkdir()
    shutil.copy(DETECT_MODEL, path / "tiny-detect.onnx")
    manifest = [{
        "name": "Tiny Detect",
        "url": "https://example.invalid/tiny-detect.onnx",
        "size_mb": 1,
        "release_date": "2026-01-01",
    }]
    (path / "models.json").write_text(json.dumps(manifest))
    return path


@pytest.fixture
def detector_factory() -> FakeDetectorFactory:
    return FakeDetectorFactory(class_names={1: "Fish", 2: "Crab"})


@pytest.fixture
def classifier_factory() -> FakeClassifierFactory:
    return FakeClassifierFactory()


@pytest.fixture
def species_model(models_dir) -> str:
    """Adds a classifier file to the classifiers folder and to its manifest. Returns the filename."""
    filename = "tiny-classify.onnx"
    classifiers = models_dir / "classifiers"
    classifiers.mkdir()
    shutil.copy(CLASSIFY_MODEL, classifiers / filename)
    (classifiers / "models.json").write_text(json.dumps([{
        "name": "Tiny Species",
        "url": f"https://example.invalid/{filename}",
        "size_mb": 1,
        "release_date": "2026-01-01",
    }]))
    return filename


@pytest.fixture
def make_window(qtbot, spawned, settings, models_dir, detector_factory, classifier_factory):
    """Build a real DetectoristApp on test doubles.

    The Pipeline and its QThreads are real. qtbot closes each window on
    teardown, and closeEvent shuts the Pipeline down, so no thread outlives its test.
    """
    # Imported here so the pure tests do not need the generated ui_*.py files
    from detectorist.detectorist_app import DetectoristApp

    windows = []

    def _make(*, wait_for_model=True, **overrides):
        kwargs: dict[str, Any] = {"settings": settings, "models_dir": str(models_dir), "detector_factory": detector_factory,
                  "classifier_factory": classifier_factory}
        window = DetectoristApp(**(kwargs | overrides))
        qtbot.addWidget(window)
        windows.append(window)
        if wait_for_model:
            # The class filter holds only "All classes" until a model reports its classes
            qtbot.waitUntil(lambda: window.ui.class_filter_combo_box.count() > 1)
        return window

    yield _make
    # A simulated key click with a modifier leaves that modifier set on the
    # application. The next test's setCurrentIndex() would then extend the
    # selection as if Ctrl were still held. An unmodified key event clears it.
    for window in windows:
        QTest.keyRelease(window, Qt.Key.Key_Shift)


@pytest.fixture
def window(make_window):
    return make_window()


@pytest.fixture
def gated_server():
    """A local HTTP server that answers every request only once gate is set.

    Stands in for a slow network: a request stays in flight for as long as a
    test needs. body is what it then sends. With drop set it closes the
    connection instead, which the client sees as a failed request. requests
    counts the requests received so far, and url is the server's base URL.
    """
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server.requests += 1
            server.gate.wait(10)
            if server.drop:
                self.connection.close()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(server.body)))
            self.end_headers()
            self.wfile.write(server.body)

        def log_message(self, format, *args):
            pass

    class Server(socketserver.ThreadingTCPServer):
        # See stalled_server for why this is not http.server.HTTPServer
        daemon_threads = True
        gate: threading.Event
        body: bytes
        drop: bool
        requests: int
        url: str

    server = Server(("127.0.0.1", 0), Handler)
    server.gate = threading.Event()
    server.body = b"[]"
    server.drop = False
    server.requests = 0
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield server
    server.gate.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def stalled_server():
    """A local HTTP server that sends the start of a file and then stalls.

    Cancelling needs a download that is still in flight. A file:// reply
    completes at once and does not report an abort the way an HTTP reply does,
    so the cancel tests talk to a real socket on localhost. requested is set
    once the server has started answering, and url is the server's base URL.
    """
    requested = threading.Event()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            self.wfile.write(b"x" * 1000)
            self.wfile.flush()
            requested.set()
            release.wait(10)

        def log_message(self, format, *args):
            pass

    class Server(socketserver.ThreadingTCPServer):
        # Not http.server.HTTPServer: on bind it resolves its own host name,
        # a reverse DNS query that took 35 s on the GitHub macOS runner. The
        # handler does not need the name.
        daemon_threads = True
        requested: threading.Event
        url: str

    server = Server(("127.0.0.1", 0), Handler)
    # The default poll interval of 0.5 s is how long shutdown() would block
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    server.requested = requested
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield server
    release.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def local_http_server():
    """A local HTTP server for the update feed and download tests. See FakeServer."""
    from tests.update_helpers import FakeServer, QuietServer, fake_server_handler

    state = FakeServer()
    server = QuietServer(("127.0.0.1", 0), fake_server_handler(state))
    state.port = server.server_address[1]
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield state
    server.shutdown()
    server.server_close()
