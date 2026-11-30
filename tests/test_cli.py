"""The command line parsing: the window's arguments and those of a headless export."""

import os

import pytest

from detectorist.cli import (
    ALL,
    NO_CLASSIFIER,
    ExitStatus,
    ExportArgs,
    GuiArgs,
    is_export,
    parse_export_args,
    parse_gui_args,
)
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


def test_export_output_is_optional():
    assert parse_export_args(["photos"]) == ExportArgs(paths=("photos",))


@pytest.mark.parametrize("argv", [
    ["-o", "out"],  # no paths
    ["photos", "-o", "out", "--min-detection-conf", "0"],
    ["photos", "-o", "out", "--min-taxon-conf", "101"],
    ["photos", "-o", "out", "--crop-padding", "51"],
    ["photos", "-o", "out", "--crop-padding", "ten"],
    ["photos", "-o", "out", "--crop-aspect", "7:5"],
    ["photos", "-o", "out", "--crop-mode", "union"],
    ["photos", "-o", "out", "--image-files", "whole-images"],
    ["photos", "-o", "out", "--image", "whole"],  # abbreviated
    ["photos", "-o", "out", "--name-prefix", "taxa+class"],
    ["photos", "-o", "out", "--require", "order"],
])
def test_bad_export_usage_exits_with_the_error_status(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse_export_args(argv)

    assert exit_info.value.code == ExitStatus.ERROR
    assert "usage: detectorist export" in capsys.readouterr().err


def test_export_options_become_setting_overrides():
    args = parse_export_args([
        "photos", "-o", "out", "--min-detection-conf", "40", "--min-taxon-conf", "55", "--crop-mode", "most-centered",
        "--crop-aspect", "3:2", "--crop-padding", "0", "--no-exposure-correction", "--image-files", "whole",
        "--name-prefix", "class+taxa", "--require", "family", "--detection-class", "Fish"])

    assert args.overrides == {
        Settings.detection_min_confidence_percent: 40,
        Settings.classification_min_confidence_percent: 55,
        Settings.crop_mode: "most-centered",
        Settings.crop_aspect_ratio: "3:2",
        Settings.crop_padding_percent: 0,
        Settings.image_correct_exposure: False,
        Settings.export_image_files: "whole",
        Settings.export_name_prefix: "class+taxa",
        Settings.export_require: "family",
        Settings.export_detection_class: "Fish",
    }


def test_no_csv_leaves_out_the_csv_files():
    assert parse_export_args(["p", "-o", "o", "--no-csv"]).overrides == {Settings.export_write_csv: False}


def test_options_left_out_set_nothing():
    assert parse_export_args(["photos", "-o", "out"]).overrides == {}


@pytest.mark.parametrize("all_classes", ["all", "All"])
def test_all_clears_the_detection_class(all_classes):
    args = parse_export_args(["p", "--detection-class", all_classes])
    assert args.overrides == {Settings.export_detection_class: None}


@pytest.mark.parametrize(("given", "species_list"), [
    (["--species-list", "list.txt"], "list.txt"),
    (["--species-list", "All"], ALL),
    (["--species-list", "./all"], "./all"),
    ([], None),
])
def test_a_species_list_is_a_file_or_all(given, species_list):
    assert parse_export_args(["p", *given]).species_list == species_list


@pytest.mark.parametrize(("given", "classifier"), [("None", NO_CLASSIFIER), ("Fish.onnx", "Fish.onnx")])
def test_a_classification_model_is_a_name_or_none(given, classifier):
    assert parse_export_args(["p", "--classification-model", given]).classification_model == classifier


@pytest.mark.parametrize(("given", "hint"), [
    ("0.75", ", for 75 percent give 75"), ("1.0", ", for 100 percent give 100"),
    ("75.5", ""), ("0.001", ""), ("nan", ""), ("inf", ""), ("high", ""),
])
def test_a_fraction_is_refused_naming_the_percentage(given, hint, capsys):
    with pytest.raises(SystemExit):
        parse_export_args(["p", "--min-detection-conf", given])

    assert f"{given!r} is not a whole number{hint}\n" in capsys.readouterr().err
