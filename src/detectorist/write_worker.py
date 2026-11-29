"""
The write lane: encodes and writes the image files of an export on a thread
of its own, so encoding neither blocks the GUI thread nor holds up the
decoding and inference of the next images.
"""
import logging
import os

from PySide6.QtCore import QObject, Signal, Slot

from .jobs import WriteJob

logger = logging.getLogger(__name__)


class WriteWorker(QObject):
    """
    Runs one WriteJob at a time and answers each with exactly one of
    written, failed or cancelled. A job cancelled midway keeps the files it
    wrote. The ExportRun writes the rows, this class keeps no state between jobs.
    """
    written = Signal(object)  # job
    failed = Signal(object, str)  # job, message
    cancelled = Signal(object)  # job

    @Slot(object)
    def run(self, job: WriteJob):
        try:
            for file in job.files:
                if job.token.cancelled:
                    self.cancelled.emit(job)
                    return
                if file.rect is None:
                    job.image.copy_image(job.output_dir, file.name)
                else:
                    job.image.save_cropped(file.rect, os.path.join(job.output_dir, file.name),
                                           job.exposure_correction)
        except Exception as e:
            logger.exception("Could not write the files of %s", job.path)
            self.failed.emit(job, str(e))
            return
        self.written.emit(job)
