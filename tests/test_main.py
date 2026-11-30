"""The entry point: the log of a headless export and the command line paths for the window."""

import logging
import sys

import pytest

from detectorist.main import OneLineFormatter, open_paths


@pytest.mark.parametrize(("error", "text"), [
    (OSError("disk full"), "disk full"),
    (OSError("disk full\n  on C:\n"), "disk full on C:"),
    (MemoryError(), "MemoryError"),
])
def test_a_logged_exception_ends_its_message_in_place_of_a_traceback(error, text):
    try:
        raise error
    except Exception:
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "Could not write %s", ("a.jpg",), sys.exc_info())

    assert OneLineFormatter("%(message)s").format(record) == f"Could not write a.jpg: {text}"
    assert record.exc_info is not None  # other handlers still get it


def test_command_line_paths_spanning_folders_are_refused_with_a_warning(window, tmp_path, toasts):
    (tmp_path / "camA").mkdir()
    (tmp_path / "camB").mkdir()

    open_paths(window, [str(tmp_path / "camA"), str(tmp_path / "camB")])

    assert toasts[-1][:2] == ("warning", "Could not open images")
