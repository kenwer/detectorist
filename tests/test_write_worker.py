"""Tests for the WriteWorker, the write lane, on a real thread."""

import os

import pytest
from PySide6.QtCore import QObject, QThread, Signal

from detectorist.export_planner import CropMode, CropSettings, ExportOptions
from detectorist.export_run import ExportWriter
from detectorist.image_object import ImageObject
from detectorist.jobs import CancelToken
from detectorist.structures import Detection
from detectorist.write_worker import WriteWorker
from tests.fakes import make_images

EACH_OBJECT = CropSettings(mode=CropMode.EACH_OBJECT, padding=0.0, aspect=(1, 1))
FISHES = [Detection((1, 1, 10, 10), 0.9, "Fish"), Detection((12, 2, 10, 10), 0.8, "Fish")]


class Sender(QObject):
    """Sends jobs across threads the way the Pipeline does, through a queued signal."""
    submit = Signal(object)


@pytest.fixture
def worker(qtbot):
    thread = QThread()
    worker = WriteWorker()
    worker.moveToThread(thread)
    sender = Sender()
    sender.submit.connect(worker.run)
    thread.start()
    yield worker, sender.submit.emit
    thread.quit()
    thread.wait()


def write_job(tmp_path, token=None):
    (path,) = make_images(tmp_path, ["a.png"], (32, 24))
    writer = ExportWriter(str(tmp_path / "out"), ExportOptions(EACH_OBJECT), exposure_correction=False,
                          with_classification=False, patterns=[], taxon_confidence=0.0)
    writer.open()
    planned = writer.plan(path, ImageObject.create(path), FISHES, {})
    assert planned is not None
    return writer.write_job(planned, token or CancelToken())


def test_worker_writes_the_planned_files(qtbot, worker, tmp_path):
    lane, submit = worker
    job = write_job(tmp_path)

    with qtbot.waitSignal(lane.written) as blocker:
        submit(job)

    assert blocker.args[0] is job
    assert len(os.listdir(tmp_path / "out")) == 1 + len(FISHES)  # the crops and the detections CSV


def test_worker_reports_a_failed_write(qtbot, worker, tmp_path, monkeypatch):
    lane, submit = worker
    job = write_job(tmp_path)

    def fail(*_args):
        raise OSError("disk full")
    monkeypatch.setattr(job.image, "save_cropped", fail)

    with qtbot.waitSignal(lane.failed) as blocker:
        submit(job)

    assert blocker.args == [job, "disk full"]


def test_worker_stops_a_cancelled_job_between_files(qtbot, worker, tmp_path, monkeypatch):
    lane, submit = worker
    token = CancelToken()
    job = write_job(tmp_path, token)
    save_cropped = job.image.save_cropped
    monkeypatch.setattr(job.image, "save_cropped", lambda *args: (save_cropped(*args), token.cancel()))

    with qtbot.waitSignal(lane.cancelled) as blocker:
        submit(job)

    assert blocker.args[0] is job
    assert len(os.listdir(tmp_path / "out")) == 2  # one crop and the detections CSV
