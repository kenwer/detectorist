"""The headless export, run on the real Pipeline with fake models."""

import io
import json
import os
import shutil
import signal

import pytest

from detectorist.cli import ExitStatus, parse_export_args
from detectorist.export_files import CLASSIFICATION_CSV_NAME, DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME
from detectorist.headless_export import resolve_settings, run_export
from detectorist.settings import Settings
from detectorist.structures import Detection
from tests.fakes import make_images

FISH = Detection((4, 4, 20, 16), 0.9, "Fish")
CRAB = Detection((30, 20, 12, 12), 0.8, "Crab")


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    make_images(folder, ["a.png", "b.png", "c.png"])
    (folder / "notes.txt").write_text("not an image")
    return folder


@pytest.fixture
def export(qapp, models_dir, detector_factory, classifier_factory):
    """Runs a headless export with the given arguments. Returns the exit status and what it printed."""
    detector_factory.detections_by_file.update({"a.png": [FISH], "c.png": [FISH, CRAB]})

    def _run(*argv: str) -> tuple[int, str]:
        stream = io.StringIO()
        status = run_export(parse_export_args([*argv, "--models-dir", str(models_dir)]),
                            detector_factory=detector_factory, classifier_factory=classifier_factory, stream=stream)
        return status, stream.getvalue()

    return _run


def csv_lines(folder, name=DETECTIONS_CSV_NAME) -> list[str]:
    return (folder / name).read_text(encoding="utf-8").splitlines()


def test_exports_a_folder_with_the_defaults(export, photos, tmp_path):
    out = tmp_path / "out"

    status, printed = export(str(photos), "-o", str(out))

    assert status == ExitStatus.OK
    assert len(csv_lines(out)) == 4  # header and one row per image
    # Each object is cropped by default, an image without detections is skipped but keeps its row
    assert sorted(os.listdir(out)) == sorted([
        "Fish_a_crop_1.png", "Fish_c_crop_1.png", "Crab_c_crop_2.png", DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME])
    assert "[3/3] c.png" in printed
    assert f"Exported 2 images, 1 skipped. Output folder: {out}" in printed
    used = json.loads((out / SETTINGS_JSON_NAME).read_text())["settings"]
    assert used["model"]["detection_model"] == "tiny-detect.onnx"
    assert used["model"]["detection_min_confidence_percent"] == 75


def test_no_images_writes_only_the_csv_and_settings(export, photos, tmp_path):
    out = tmp_path / "out"

    status, printed = export(str(photos), "-o", str(out), "--image-files", "none")

    assert status == ExitStatus.OK
    assert sorted(os.listdir(out)) == sorted([DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME])
    assert len(csv_lines(out)) == 4
    assert f"Exported 3 images. Output folder: {out}" in printed
    assert json.loads((out / SETTINGS_JSON_NAME).read_text())["settings"]["export"]["image_files"] == "none"


def test_no_csv_writes_the_images_and_settings(export, photos, tmp_path):
    out = tmp_path / "out"

    status, _ = export(str(photos), "-o", str(out), "--no-csv")

    assert status == ExitStatus.OK
    assert sorted(os.listdir(out)) == sorted([
        "Fish_a_crop_1.png", "Fish_c_crop_1.png", "Crab_c_crop_2.png", SETTINGS_JSON_NAME])


def test_no_csv_warns_about_the_csv_files_of_an_earlier_export(export, photos, tmp_path):
    out = tmp_path / "out"
    _, printed = export(str(photos), "-o", str(out), "--no-csv")
    assert "Warning" not in printed
    export(str(photos), "-o", str(out))

    status, printed = export(str(photos), "-o", str(out), "--no-csv")

    assert status == ExitStatus.OK
    assert "Warning: The CSV files already in the output folder are kept, but may not match" in printed


def test_failed_images_are_named_even_if_quiet(export, photos, tmp_path):
    (photos / "broken.png").write_bytes(b"not a png")

    status, printed = export(str(photos), "-o", str(tmp_path / "out"), "--quiet")

    assert status == ExitStatus.IMAGES_FAILED
    assert "Could not export broken.png." in printed


def test_exporting_nothing_is_an_error_even_if_half_of_it_is_from_the_settings_file(export, photos, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    export(str(photos), "-o", str(first), "--no-csv")

    status, printed = export(str(photos), "-o", str(second), "--settings", str(first / SETTINGS_JSON_NAME), "--image-files", "none")

    assert status == ExitStatus.ERROR
    assert "Nothing to export" in printed
    assert not second.exists()


def test_the_settings_file_repeats_a_run(export, photos, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    export(str(photos), "-o", str(first), "--min-detection-conf", "85", "--image-files", "whole", "--name-prefix", "class+taxa")

    status, _ = export(str(photos), "-o", str(second), "--settings", str(first / SETTINGS_JSON_NAME))

    assert status == ExitStatus.OK
    assert csv_lines(second) == csv_lines(first)
    assert sorted(os.listdir(second)) == sorted(os.listdir(first))
    # Only CRAB scores below 85, so it is no longer exported
    assert "Fish_c.png" in os.listdir(second)


def test_quiet_prints_nothing_on_success(export, photos, tmp_path):
    assert export(str(photos), "-o", str(tmp_path / "out"), "--quiet") == (ExitStatus.OK, "")


def test_unsupported_files_are_skipped_with_a_warning(export, photos, tmp_path):
    status, printed = export(str(photos / "a.png"), str(photos / "notes.txt"), "-o", str(tmp_path / "out"))

    assert status == ExitStatus.OK
    assert "Skipped 1 unsupported file." in printed


def test_a_broken_image_fails_alone(export, photos, tmp_path):
    (photos / "broken.png").write_bytes(b"not a png")
    out = tmp_path / "out"

    status, printed = export(str(photos), "-o", str(out))

    assert status == ExitStatus.IMAGES_FAILED
    assert "broken.png,0,load-error,0,n/a" in csv_lines(out)
    assert "1 failed" in printed


def test_a_model_is_found_by_its_manifest_name(export, photos, tmp_path):
    assert export(str(photos), "-o", str(tmp_path / "out"), "--detection-model", "tiny detect")[0] == ExitStatus.OK


def test_an_unknown_model_lists_the_installed_ones(export, photos, tmp_path):
    status, printed = export(str(photos), "-o", str(tmp_path / "out"), "--detection-model", "shark")

    assert status == ExitStatus.ERROR
    assert "No detection model named 'shark' is installed. Installed detection models: Tiny Detect (tiny-detect.onnx)." in printed
    assert not (tmp_path / "out").exists()


def test_several_installed_models_need_a_choice(export, photos, tmp_path, models_dir):
    shutil.copy(models_dir / "tiny-detect.onnx", models_dir / "other.onnx")

    status, printed = export(str(photos), "-o", str(tmp_path / "out"))

    assert status == ExitStatus.ERROR
    assert "Choose a detection model with --detection-model." in printed


def test_a_model_that_fails_to_load_is_an_error(export, photos, tmp_path, detector_factory):
    detector_factory.error = RuntimeError("corrupt model")

    status, printed = export(str(photos), "-o", str(tmp_path / "out"))

    assert status == ExitStatus.ERROR
    assert "corrupt model" in printed


def test_a_class_the_model_lacks_is_an_error(export, photos, tmp_path):
    status, printed = export(str(photos), "-o", str(tmp_path / "out"), "--detection-class", "Shark")

    assert status == ExitStatus.ERROR
    assert "The detection model has no class 'Shark'. Its classes: Crab, Fish." in printed


def test_the_class_filter_limits_the_export(export, photos, tmp_path):
    out = tmp_path / "out"

    export(str(photos), "-o", str(out), "--detection-class", "Crab")

    assert "Crab_c_crop_1.png" in os.listdir(out)
    assert not any(name.startswith("Fish") for name in os.listdir(out))


def test_an_output_that_is_a_file_is_an_error(export, photos, tmp_path):
    (tmp_path / "out").write_text("in the way")

    status, printed = export(str(photos), "-o", str(tmp_path / "out"))

    assert status == ExitStatus.ERROR
    assert "Cannot write to" in printed


def test_images_from_several_folders_are_an_error(export, photos, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    make_images(other, ["d.png"])

    status, printed = export(str(photos), str(other), "-o", str(tmp_path / "out"))

    assert status == ExitStatus.ERROR
    assert "The images must be in one folder." in printed


@pytest.mark.parametrize("make_path", [
    lambda tmp: tmp / "missing",
    lambda tmp: tmp,  # a folder without images
])
def test_no_images_is_an_error(export, tmp_path, make_path):
    status, printed = export(str(make_path(tmp_path)), "-o", str(tmp_path / "out"))

    assert status == ExitStatus.ERROR
    assert printed.startswith("Error: ")


def test_the_image_folder_itself_is_refused_as_output(export, photos):
    before = sorted(os.listdir(photos))

    for images, out in ((photos, photos), (photos / "a.png", photos), (photos, photos / ".." / photos.name)):
        status, printed = export(str(images), "-o", str(out))

        assert status == ExitStatus.ERROR
        assert "other than the image folder" in printed
        assert "Loading" not in printed
    assert sorted(os.listdir(photos)) == before


def test_a_species_list_without_a_classifier_is_an_error(export, photos, tmp_path):
    status, printed = export(str(photos), "-o", str(tmp_path / "out"), "--species-list", "missing.txt")

    assert status == ExitStatus.ERROR
    assert "--species-list takes a classification model" in printed


def test_a_crop_mode_that_takes_a_classifier_warns_without_one_if_given(export, photos, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"

    status, printed = export(str(photos), "-o", str(first), "--crop-mode", "best-classification")
    assert status == ExitStatus.OK
    assert "Warning: Without a classification model, --crop-mode best-classification crops the most confident detection" in printed

    _, printed = export(str(photos), "-o", str(second), "--settings", str(first / SETTINGS_JSON_NAME))
    assert "Warning" not in printed


def test_requiring_the_family_without_a_classifier_is_an_error(export, photos, tmp_path):
    status, printed = export(str(photos), "-o", str(tmp_path / "out"), "--require", "family")

    assert status == ExitStatus.ERROR
    assert "--require family takes a classification model" in printed
    assert not (tmp_path / "out").exists()


def test_a_settings_file_requiring_the_family_takes_a_detection_without_a_classifier(export, photos, tmp_path):
    path, out = tmp_path / "settings.json", tmp_path / "out"
    path.write_text(json.dumps({"settings": {"export": {"require": "family"}}}))

    status, printed = export(str(photos), "-o", str(out), "--settings", str(path))

    assert status == ExitStatus.OK
    assert "1 skipped" in printed


def test_requiring_nothing_copies_images_without_detections(export, photos, tmp_path):
    out = tmp_path / "out"

    export(str(photos), "-o", str(out), "--require", "none")

    assert "no-detection_b.png" in os.listdir(out)


@pytest.mark.parametrize("image", ["", "a.png"])
def test_the_output_defaults_to_a_folder_in_the_image_folder(export, photos, image):
    status, _ = export(str(photos / image))

    assert status == ExitStatus.OK
    assert "Fish_a_crop_1.png" in os.listdir(photos / "processed")


def test_all_species_override_the_list_of_the_settings_file(export, photos, tmp_path, species_model):
    species_list, first, second = tmp_path / "species.txt", tmp_path / "first", tmp_path / "second"
    species_list.write_text("Chromis viridis\n")
    export(str(photos), "-o", str(first), "--classification-model", species_model, "--species-list", str(species_list))

    status, printed = export(str(photos), "-o", str(second), "--settings", str(first / SETTINGS_JSON_NAME),
                             "--species-list", "all")

    assert status == ExitStatus.OK
    assert "Naming only" not in printed
    # The list fit column is filled only with a species list
    assert not any(line.rsplit(",", 1)[1] for line in csv_lines(second, CLASSIFICATION_CSV_NAME)[1:])


def test_the_classifier_names_the_exported_detections(export, photos, tmp_path, species_model):
    out = tmp_path / "out"

    status, _ = export(str(photos), "-o", str(out), "--classification-model", "Tiny Species", "--min-taxon-conf", "1")

    assert status == ExitStatus.OK
    assert len(csv_lines(out, CLASSIFICATION_CSV_NAME)) == 4  # header and one row per detection
    assert "Pomacentridae_Amphiprion_ocellaris_a_crop_1.png" in os.listdir(out)
    used = json.loads((out / SETTINGS_JSON_NAME).read_text())["settings"]["model"]
    assert used["classification_model"] == species_model


def test_no_classifier_overrides_the_settings_file(export, photos, tmp_path, species_model):
    first, second = tmp_path / "first", tmp_path / "second"
    export(str(photos), "-o", str(first), "--classification-model", species_model)

    export(str(photos), "-o", str(second), "--settings", str(first / SETTINGS_JSON_NAME), "--classification-model", "none")

    assert not (second / CLASSIFICATION_CSV_NAME).exists()


def test_the_species_list_restricts_the_classifier(export, photos, tmp_path, species_model, classifier_factory):
    species_list = tmp_path / "species.txt"
    species_list.write_text("Amphiprion ocellaris\nChromis viridis\nNemo notfound\n")
    out = tmp_path / "out"

    status, printed = export(str(photos), "-o", str(out), "--classification-model", species_model,
                             "--species-list", str(species_list))

    assert status == ExitStatus.OK
    assert "The classification model knows none of these species list entries: Nemo notfound." in printed
    lists = json.loads((out / SETTINGS_JSON_NAME).read_text())["settings"]["model"]["classification_species_lists"]
    assert lists == {species_model: {"species": ["Amphiprion_ocellaris", "Chromis_viridis"], "on": True}}
    # The list fit column is filled only with a species list
    assert all(line.rsplit(",", 1)[1] for line in csv_lines(out, CLASSIFICATION_CSV_NAME)[1:])


def test_ctrl_c_stops_the_export_keeping_what_was_written(export, photos, tmp_path, detector_factory):
    out = tmp_path / "out"
    # Not os.kill, which on Windows ends the process instead of sending it SIGINT
    detector_factory.on_detect = lambda name: signal.raise_signal(signal.SIGINT) if name == "b.png" else None

    status, printed = export(str(photos), "-o", str(out))

    assert status == ExitStatus.INTERRUPTED
    assert "Interrupted after" in printed
    assert len(csv_lines(out)) < 4
    assert (out / SETTINGS_JSON_NAME).exists()


def test_resolve_keeps_the_defaults(settings):
    resolve_settings(parse_export_args(["p", "-o", "o"]), settings)

    assert settings.detection_min_confidence_percent == 75
    assert settings.classification_min_confidence_percent == 70
    assert settings.crop_mode == "each-object"
    assert settings.crop_aspect_ratio == "detection-frame"
    assert settings.crop_padding_percent == 0
    assert settings.image_correct_exposure is True
    assert settings.export_image_files == "crops"


def test_options_override_the_settings_file(settings, tmp_path):
    path = tmp_path / "detectorist-settings.json"
    path.write_text(json.dumps({"settings": {
        "model": {"detection_min_confidence_percent": 30, "classification_min_confidence_percent": 60},
        "crop": {"padding_percent": 5},
    }}))

    resolve_settings(parse_export_args(["p", "-o", "o", "--settings", str(path), "--crop-padding", "20"]), settings)

    assert settings.detection_min_confidence_percent == 30
    assert settings.classification_min_confidence_percent == 60
    assert settings.crop_padding_percent == 20
    assert settings.crop_mode == Settings.crop_mode.default


def test_a_bad_settings_file_raises(settings, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[]")

    with pytest.raises(ValueError):
        resolve_settings(parse_export_args(["p", "-o", "o", "--settings", str(path)]), settings)


@pytest.mark.parametrize("crop", [{"mode": "union"}, {"aspect_ratio": "7:5"}])
def test_a_crop_choice_not_offered_is_an_error(export, photos, tmp_path, crop):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"settings": {"crop": crop}}))

    status, printed = export(str(photos), "-o", str(tmp_path / "out"), "--settings", str(path))

    assert status == ExitStatus.ERROR
    assert "Cannot read the settings file" in printed
