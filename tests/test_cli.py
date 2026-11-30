"""The command line parsing: the window's arguments and those of a headless export."""

import os

import pytest

from detectorist.cli import ExitStatus, ExportArgs, GuiArgs, is_export, parse_export_args, parse_gui_args
from detectorist.settings import Settings


def test_export_is_chosen_by_the_first_argument_only():
    assert is_export(["export", "photos"])
    assert not is_export(["photos", "export"])
    assert not is_export(["./export"])
    assert not is_export([])


def test_gui_paths_are_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert parse_gui_args(["photos", "/data/a.jpg"]) == GuiArgs((str(tmp_path / "photos"), os.path.abspath("/data/a.jpg")))
    assert parse_gui_args([]) == GuiArgs()


def test_gui_ignores_unknown_options(tmp_path):
    # Such as the process serial number an older macOS Finder passes
    assert parse_gui_args(["-psn_0_12345", str(tmp_path)]).paths == (str(tmp_path),)


def test_gui_version_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse_gui_args(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("detectorist ")


def test_export_takes_paths_and_output():
    args = parse_export_args(["photos", "more.jpg", "-o", "out"])

    assert args == ExportArgs(paths=("photos", "more.jpg"), output="out")


@pytest.mark.parametrize("argv", [
    ["photos"],  # no output
    ["-o", "out"],  # no paths
    ["photos", "-o", "out", "--min-detection-conf", "0"],
    ["photos", "-o", "out", "--min-taxon-conf", "101"],
    ["photos", "-o", "out", "--crop-padding", "51"],
    ["photos", "-o", "out", "--crop-padding", "ten"],
    ["photos", "-o", "out", "--crop-aspect", "7:5"],
    ["photos", "-o", "out", "--crop-mode", "union"],
    ["photos", "-o", "out", "--crop", "--whole-images"],
    ["photos", "-o", "out", "--detection-class", "Fish", "--all-classes"],
    ["photos", "-o", "out", "--species-list", "list.txt", "--no-species-list"],
])
def test_bad_export_usage_exits_with_the_error_status(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse_export_args(argv)

    assert exit_info.value.code == ExitStatus.ERROR
    assert "usage: detectorist export" in capsys.readouterr().err


def test_export_options_become_setting_overrides():
    args = parse_export_args([
        "photos", "-o", "out", "--min-detection-conf", "40", "--min-taxon-conf", "55", "--crop-mode", "most-centered",
        "--crop-aspect", "3:2", "--crop-padding", "0", "--no-exposure-correction", "--whole-images", "--prefix-class",
        "--no-prefix-taxa", "--skip-no-detection", "--no-skip-unidentified", "--detection-class", "Fish"])

    assert args.overrides == {
        Settings.detection_min_confidence_percent: 40,
        Settings.classification_min_confidence_percent: 55,
        Settings.crop_mode: "most-centered",
        Settings.crop_aspect_ratio: "3:2",
        Settings.crop_padding_percent: 0,
        Settings.image_correct_exposure: False,
        Settings.export_crop_images: False,
        Settings.export_prefix_class: True,
        Settings.export_prefix_taxa: False,
        Settings.export_skip_no_detection: True,
        Settings.export_skip_unidentified: False,
        Settings.export_detection_class: "Fish",
    }


def test_options_left_out_set_nothing():
    assert parse_export_args(["photos", "-o", "out"]).overrides == {}


def test_all_classes_clears_the_class_filter():
    assert parse_export_args(["p", "-o", "o", "--all-classes"]).overrides == {Settings.export_detection_class: None}

