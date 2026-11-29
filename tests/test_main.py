"""The entry point's handling of command line paths for the window."""

from detectorist.main import open_paths


def test_command_line_paths_spanning_folders_are_refused_with_a_warning(window, tmp_path, toasts):
    (tmp_path / "camA").mkdir()
    (tmp_path / "camB").mkdir()

    open_paths(window, [str(tmp_path / "camA"), str(tmp_path / "camB")])

    assert toasts[-1][:2] == ("warning", "Could not open images")
