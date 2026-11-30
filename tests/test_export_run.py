"""Tests for the Export.

The run goes through a real Pipeline, as in the app, with faked models
(they only need detect(image) and classify(image, boxes)) and tiny PNGs
written per test, so no ONNX model is involved.
"""

import codecs
import csv
import os
from dataclasses import replace

import pytest
from PIL import Image

from detectorist.export_files import (
    CLASSIFICATION_CSV_HEADER,
    CLASSIFICATION_CSV_NAME,
    CSV_ENCODING,
    DETECTIONS_CSV_HEADER,
    DETECTIONS_CSV_NAME,
    SETTINGS_JSON_NAME,
    ClassificationRow,
    Cropped,
    DetectionsRow,
    Failure,
)
from detectorist.export_planner import (
    CropMode,
    CropSettings,
    DetectionFilter,
    ExportOptions,
    ImageFiles,
    NamePrefix,
    Require,
)
from detectorist.export_run import ExportWriter
from detectorist.image_object import ImageObject
from detectorist.jobs import CancelToken
from detectorist.pipeline import Pipeline
from detectorist.structures import Detection, RankedName, Taxonomy
from tests.fakes import FakeClassifier, FakeDetector, make_images

CROP_SETTINGS = CropSettings(mode=CropMode.MOST_CONFIDENT_DETECTION, padding=0.0, aspect=(1, 1))
# Writes a file for every image, so the tests see each one
OPTIONS = ExportOptions(CROP_SETTINGS, require=Require.NONE)


def always_continue(index, total, filename):
    return True


@pytest.fixture
def run_export(qtbot, tmp_path_factory):
    """
    Runs an Export through a Pipeline holding the given models and returns
    its ExportResult. progress is called as each image starts, and returning
    False cancels the run, the way the progress dialog's Cancel does.
    """
    models_dir = tmp_path_factory.mktemp("models")
    for name in ("detector.onnx", "classifier.onnx"):
        (models_dir / name).write_bytes(b"model")

    def run(image_paths, detector, detection_confidence, output_dir, options, progress,
            class_filter=None, classifier=None, taxon_confidence=0.0):
        options = replace(options, has_classifier=classifier is not None,
                          crop_settings=replace(options.crop_settings, taxon_confidence=taxon_confidence))
        writer = ExportWriter(output_dir, options, False, classifier.patterns if classifier is not None else (), "{}")

        def classifier_factory(_path, _patterns):
            assert classifier is not None  # only loaded below when there is one
            return classifier

        pipeline = Pipeline(lambda _path: detector, classifier_factory)
        try:
            pipeline.load_detector(str(models_dir / "detector.onnx"))
            if classifier is not None:
                pipeline.load_classifier(str(models_dir / "classifier.onnx"), list(classifier.patterns))
            outcome = []
            pipeline.export_finished.connect(outcome.append)
            pipeline.export_failed.connect(outcome.append)

            def on_progress(index, total, name):
                if not progress(index, total, name):
                    pipeline.cancel_export()

            pipeline.export_progress.connect(on_progress)
            pipeline.start_export(image_paths, DetectionFilter(detection_confidence, class_filter),
                                     writer)
            qtbot.waitUntil(lambda: bool(outcome))
        finally:
            pipeline.shutdown()
        return outcome[0]

    return run


def read_detections_csv_rows(output_dir):
    with open(os.path.join(output_dir, DETECTIONS_CSV_NAME), newline="", encoding=CSV_ENCODING) as f:
        return list(csv.reader(f))


def test_crop_export_run(tmp_path, run_export):
    paths = make_images(tmp_path, ["with_fish.png", "empty.png"])
    detector = FakeDetector({"with_fish.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]})
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5,
                       output_dir=output_dir, options=OPTIONS,
                       progress=always_continue)

    assert not result.cancelled
    assert os.path.isfile(os.path.join(output_dir, "Fish_with_fish_crop_1.png"))
    assert os.path.isfile(os.path.join(output_dir, "no-detection_empty.png"))
    assert read_detections_csv_rows(output_dir) == [
        DETECTIONS_CSV_HEADER,
        ["with_fish.png", "0.9", "Fish", "1", "yes"],
        ["empty.png", "0", "N/A", "0", "no"],
    ]


def test_source_image_aspect_is_resolved_per_image(tmp_path, run_export):
    landscape = make_images(tmp_path, ["landscape.png"], size=(60, 40))
    portrait = make_images(tmp_path, ["portrait.png"], size=(40, 60))
    box = [Detection((10, 10, 20, 20), 0.9, "Fish")]
    detector = FakeDetector({"landscape.png": box, "portrait.png": box})
    output_dir = str(tmp_path / "out")
    settings = CropSettings(mode=CropMode.MOST_CONFIDENT_DETECTION, padding=0.0, aspect="source-image")

    run_export(landscape + portrait, detector, detection_confidence=0.5,
              output_dir=output_dir, options=replace(OPTIONS, crop_settings=settings),
              progress=always_continue)

    with Image.open(os.path.join(output_dir, "Fish_landscape_crop_1.png")) as crop:
        assert crop.size == (30, 20)
    with Image.open(os.path.join(output_dir, "Fish_portrait_crop_1.png")) as crop:
        assert crop.size == (20, 30)


def test_detections_below_confidence_are_dropped(tmp_path, run_export):
    paths = make_images(tmp_path, ["faint.png"])
    detector = FakeDetector({"faint.png": [Detection((10, 10, 20, 20), 0.4, "Fish")]})
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5,
                       output_dir=output_dir, options=OPTIONS,
                       progress=always_continue)

    assert result.detections_rows == [("faint.png", 0, "N/A", 0, "no")]
    assert os.path.isfile(os.path.join(output_dir, "no-detection_faint.png"))


def test_class_filter_drops_detections_of_other_classes(tmp_path, run_export):
    paths = make_images(tmp_path, ["both.png", "fish_only.png"])
    fish = Detection((10, 10, 20, 20), 0.9, "Fish")
    crab = Detection((30, 20, 10, 10), 0.8, "Crab")
    detector = FakeDetector({"both.png": [fish, crab], "fish_only.png": [fish]})
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5,
                       output_dir=output_dir, options=OPTIONS,
                       progress=always_continue, class_filter="Crab")

    # The crab wins although the fish scores higher. An image without a crab counts as empty
    assert result.detections_rows == [
        ("both.png", 0.8, "Crab", 1, "yes"),
        ("fish_only.png", 0, "N/A", 0, "no"),
    ]
    with Image.open(os.path.join(output_dir, "Crab_both_crop_1.png")) as crop:
        assert crop.size == (10, 10)
    assert os.path.isfile(os.path.join(output_dir, "no-detection_fish_only.png"))


def test_a_skipped_image_writes_no_file_but_keeps_its_row(tmp_path, run_export):
    paths = make_images(tmp_path, ["with_fish.png", "empty.png"])
    detector = FakeDetector({"with_fish.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]})
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5, output_dir=output_dir,
                        options=ExportOptions(CROP_SETTINGS, require=Require.DETECTION), progress=always_continue)

    assert sorted(name for name in os.listdir(output_dir) if name.endswith(".png")) == ["Fish_with_fish_crop_1.png"]
    assert result.detections_rows == [
        ("with_fish.png", 0.9, "Fish", 1, "yes"),
        ("empty.png", 0, "N/A", 0, "skipped"),
    ]
    assert result.skipped == ["empty.png"]


def test_an_export_without_image_files_writes_the_rows_but_skips_nothing(tmp_path, run_export):
    paths = make_images(tmp_path, ["with_fish.png", "empty.png"])
    detector = FakeDetector({"with_fish.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]})
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5, output_dir=output_dir,
                        options=ExportOptions(CROP_SETTINGS, image_files=ImageFiles.NONE, require=Require.DETECTION),
                        progress=always_continue)

    assert sorted(os.listdir(output_dir)) == [DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME]
    assert result.detections_rows == [
        ("with_fish.png", 0.9, "Fish", 1, Cropped.CSV_ONLY),
        ("empty.png", 0, "N/A", 0, Cropped.CSV_ONLY),
    ]
    assert result.skipped == []


@pytest.mark.parametrize(("detections", "row"), [
    ([], ("a.png", 0, "N/A", 0, "no")),
    ([Detection((0, 0, 1, 1), 0.6, "Crab"), Detection((0, 0, 1, 1), 0.9, "Fish")], ("a.png", 0.9, "Fish", 2, "no")),
])
def test_detections_row_reports_the_top_detection(detections, row):
    assert DetectionsRow.from_detections("a.png", detections, Cropped.NO) == row


def test_load_failure_skips_image_and_continues(tmp_path, run_export):
    paths = make_images(tmp_path, ["good_a.png", "good_b.png"])
    # A nonexistent file makes ImageObject.create raise
    paths.insert(1, str(tmp_path / "missing.png"))
    detector = FakeDetector({"good_a.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]})
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5,
                       output_dir=output_dir, options=OPTIONS,
                       progress=always_continue)

    assert not result.cancelled
    assert result.detections_rows == [
        ("good_a.png", 0.9, "Fish", 1, "yes"),
        ("missing.png", 0, "load-error", 0, "n/a"),
        ("good_b.png", 0, "N/A", 0, "no"),
    ]
    assert result.failed == ["missing.png"]
    assert os.path.isfile(os.path.join(output_dir, "Fish_good_a_crop_1.png"))
    assert os.path.isfile(os.path.join(output_dir, "no-detection_good_b.png"))


def test_processing_failure_skips_image_and_continues(tmp_path, run_export):
    paths = make_images(tmp_path, ["good_a.png", "bad.png", "good_b.png"])

    def fail_on_bad(name):
        if name == "bad.png":
            raise ValueError("boom")

    detector = FakeDetector({"good_a.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]}, on_detect=fail_on_bad)
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5,
                       output_dir=output_dir, options=OPTIONS,
                       progress=always_continue)

    assert not result.cancelled
    assert result.detections_rows == [
        ("good_a.png", 0.9, "Fish", 1, "yes"),
        ("bad.png", 0, "process-error", 0, "n/a"),
        ("good_b.png", 0, "N/A", 0, "no"),
    ]
    assert result.failed == ["bad.png"]
    assert read_detections_csv_rows(output_dir)[2] == ["bad.png", "0", "process-error", "0", "n/a"]
    assert os.path.isfile(os.path.join(output_dir, "no-detection_good_b.png"))


def test_detection_without_area_is_exported_uncropped(tmp_path, run_export):
    paths = make_images(tmp_path, ["flat.png"])
    detector = FakeDetector({"flat.png": [Detection((10, 10, 20, 0), 0.9, "Fish")]})
    output_dir = str(tmp_path / "out")

    result = run_export(paths, detector, detection_confidence=0.5,
                       output_dir=output_dir, options=OPTIONS,
                       progress=always_continue)

    assert result.detections_rows == [("flat.png", 0.9, "Fish", 1, "no")]
    assert result.failed == []
    with Image.open(os.path.join(output_dir, "Fish_flat.png")) as copy:
        assert copy.size == (64, 48)


def test_progress_can_cancel_the_run(tmp_path, run_export):
    paths = make_images(tmp_path, ["a.png", "b.png", "c.png"])
    detector = FakeDetector({})
    output_dir = str(tmp_path / "out")
    seen = []

    def cancel_after_first(index, total, filename):
        seen.append((index, total, filename))
        return index < 1

    result = run_export(paths, detector, detection_confidence=0.5,
                       output_dir=output_dir, options=OPTIONS,
                       progress=cancel_after_first)

    assert result.cancelled
    assert seen == [(0, 3, "a.png"), (1, 3, "b.png")]
    assert len(result.detections_rows) == 1  # only a.png was processed
    # The CSV still holds what was processed before the cancel
    assert len(read_detections_csv_rows(output_dir)) == 2  # header + a.png


def test_second_run_replaces_the_csv_of_the_first(tmp_path, run_export):
    output_dir = str(tmp_path / "out")

    paths = make_images(tmp_path, ["a.png", "b.png"])
    detector = FakeDetector({"a.png": [Detection((10, 10, 20, 20), 0.6, "Fish")]})
    run_export(paths, detector, detection_confidence=0.5,
              output_dir=output_dir, options=OPTIONS,
              progress=always_continue)

    detector2 = FakeDetector({"a.png": [Detection((10, 10, 20, 20), 0.95, "Fish")]})
    run_export([paths[0]], detector2, detection_confidence=0.5,
              output_dir=output_dir, options=OPTIONS,
              progress=always_continue)

    # b.png is not in the second run, so its row is gone, while its copy stays
    assert read_detections_csv_rows(output_dir) == [DETECTIONS_CSV_HEADER, ["a.png", "0.95", "Fish", "1", "yes"]]
    assert os.path.isfile(os.path.join(output_dir, "no-detection_b.png"))


def test_csv_is_utf8_with_bom_and_keeps_non_latin_filenames(tmp_path, run_export):
    # Names outside the Windows cp1252 code page, which the CSV used to be written in there
    paths = make_images(tmp_path, ["рыба.png", "魚.png"])
    output_dir = str(tmp_path / "out")

    run_export(paths, FakeDetector(), detection_confidence=0.5,
              output_dir=output_dir, options=OPTIONS,
              progress=always_continue)

    with open(os.path.join(output_dir, DETECTIONS_CSV_NAME), "rb") as f:
        raw = f.read()
    # The byte order mark is what lets Excel detect UTF-8
    assert raw.startswith(codecs.BOM_UTF8)
    assert [row[0] for row in read_detections_csv_rows(output_dir)] == ["Filename", "рыба.png", "魚.png"]


def test_unwritable_csv_fails_before_any_image_is_processed(tmp_path, run_export):
    paths = make_images(tmp_path, ["a.png"])
    output_dir = tmp_path / "out"
    # A directory in the CSV's place cannot be opened for writing on any platform
    (output_dir / DETECTIONS_CSV_NAME).mkdir(parents=True)
    detector = FakeDetector()

    with pytest.raises(OSError, match=f"Cannot write {DETECTIONS_CSV_NAME}"):
        run_export(paths, detector, detection_confidence=0.5,
                  output_dir=str(output_dir), options=OPTIONS,
                  progress=always_continue)

    assert detector.detected == []
    assert not (output_dir / "no-detection_a.png").exists()


def read_classification_csv_rows(output_dir):
    with open(os.path.join(output_dir, CLASSIFICATION_CSV_NAME), newline="", encoding=CSV_ENCODING) as f:
        return list(csv.reader(f))


def run_classified_sort(run_export, tmp_path, detections_by_file, classifier, taxon_confidence=0.0):
    """Export the images named in detections_by_file uncropped with a classifier. Returns the ExportResult."""
    paths = make_images(tmp_path, list(detections_by_file))
    return run_export(paths, FakeDetector(detections_by_file), detection_confidence=0.5,
                     output_dir=str(tmp_path / "out"), options=replace(OPTIONS, image_files=ImageFiles.WHOLE),
                     progress=always_continue, classifier=classifier, taxon_confidence=taxon_confidence)


def test_detections_row_has_a_field_per_csv_column():
    assert len(DetectionsRow._fields) == len(DETECTIONS_CSV_HEADER)


def test_classification_row_has_a_field_per_csv_column():
    assert len(ClassificationRow._fields) == len(CLASSIFICATION_CSV_HEADER)


def test_every_named_detection_gets_a_classification_row(tmp_path, run_export):
    detections = [Detection((10, 10, 20, 20), 0.9, "Fish"), Detection((30, 20, 10, 10), 0.8, "Fish")]

    run_classified_sort(run_export, tmp_path, {"a.png": detections}, FakeClassifier())

    # The list fit is empty without a species list
    names = ["Pomacentridae", "0.99", "Amphiprion", "0.97", "Amphiprion_ocellaris", "0.44", ""]
    assert read_classification_csv_rows(str(tmp_path / "out")) == [
        CLASSIFICATION_CSV_HEADER,
        ["a.png", "1", "Fish", "0.9", "10", "10", "20", "20", *names],
        ["a.png", "2", "Fish", "0.8", "30", "20", "10", "10", *names],
    ]


def test_a_crowded_image_gets_a_classification_row_per_detection(tmp_path, run_export):
    detections = [Detection((i, 0, 1, 1), 0.9, "Fish") for i in range(35)]

    result = run_classified_sort(run_export, tmp_path, {"a.png": detections}, FakeClassifier())

    assert result.detections_rows[0].object_count == 35
    assert len(read_classification_csv_rows(str(tmp_path / "out"))[1:]) == 35


def test_detections_sharing_a_box_each_get_a_classification_row(tmp_path, run_export):
    detections = [Detection((10, 10, 20, 20), 0.9, "Fish"), Detection((10, 10, 20, 20), 0.7, "Fish")]

    run_classified_sort(run_export, tmp_path, {"a.png": detections}, FakeClassifier())

    rows = read_classification_csv_rows(str(tmp_path / "out"))[1:]
    assert [(row[1], row[3]) for row in rows] == [("1", "0.9"), ("2", "0.7")]


def test_detections_csv_keeps_its_columns_with_a_classifier(tmp_path, run_export):
    run_classified_sort(run_export, tmp_path, {"a.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]}, FakeClassifier())

    assert read_detections_csv_rows(str(tmp_path / "out")) == [DETECTIONS_CSV_HEADER, ["a.png", "0.9", "Fish", "1", "no"]]


@pytest.mark.parametrize(("taxon_confidence", "names"), [
    (0.5, ["Pomacentridae", "0.99", "Amphiprion", "0.97", "", ""]),
    (0.98, ["Pomacentridae", "0.99", "", "", "", ""]),
    # Not identified at all, but still counted
    (1.0, ["", "", "", "", "", ""]),
])
def test_ranks_below_the_taxon_confidence_are_left_empty(tmp_path, taxon_confidence, names, run_export):
    run_classified_sort(run_export, tmp_path, {"a.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]},
                        FakeClassifier(), taxon_confidence)

    (row,) = read_classification_csv_rows(str(tmp_path / "out"))[1:]
    assert row[8:14] == names


def test_classification_rows_cover_only_the_classes_the_classifier_names(tmp_path, run_export):
    crab, fish = Detection((10, 10, 20, 20), 0.9, "Crab"), Detection((30, 20, 10, 10), 0.8, "Fish")

    run_classified_sort(run_export, tmp_path, {"a.png": [crab, fish]}, FakeClassifier(patterns=("Fish",)))

    rows = read_classification_csv_rows(str(tmp_path / "out"))[1:]
    assert [row[:3] for row in rows] == [["a.png", "2", "Fish"]]


def test_classification_boxes_are_clamped_to_the_image(tmp_path, run_export):
    # The images are 64 x 48
    run_classified_sort(run_export, tmp_path, {"a.png": [Detection((-5, 40, 20, 20), 0.9, "Fish")]}, FakeClassifier())

    (row,) = read_classification_csv_rows(str(tmp_path / "out"))[1:]
    assert row[4:8] == ["0", "40", "15", "8"]


def test_without_a_classifier_no_classification_csv_is_written(tmp_path, run_export):
    run_classified_sort(run_export, tmp_path, {"a.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]}, None)

    assert not (tmp_path / "out" / CLASSIFICATION_CSV_NAME).exists()


def test_without_a_classifier_a_leftover_classification_csv_is_removed(tmp_path, run_export):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / CLASSIFICATION_CSV_NAME).write_text("from an earlier export")

    run_classified_sort(run_export, tmp_path, {"a.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]}, None)

    assert not (tmp_path / "out" / CLASSIFICATION_CSV_NAME).exists()


def test_a_failing_classifier_marks_the_classification_rows_of_the_image(tmp_path, run_export):
    classifier = FakeClassifier(error=RuntimeError("out of memory"))
    detections = [Detection((10, 10, 20, 20), 0.9, "Fish"), Detection((30, 20, 10, 10), 0.8, "Fish")]

    result = run_classified_sort(run_export, tmp_path, {"a.png": detections}, classifier)

    assert result.failed == []
    assert result.detections_rows == [("a.png", 0.9, "Fish", 2, "no")]
    names = ["classify-error", "", "", "", "", "", ""]
    assert read_classification_csv_rows(str(tmp_path / "out")) == [
        CLASSIFICATION_CSV_HEADER,
        ["a.png", "1", "Fish", "0.9", "10", "10", "20", "20", *names],
        ["a.png", "2", "Fish", "0.8", "30", "20", "10", "10", *names],
    ]
    assert (tmp_path / "out" / "unidentified_a.png").is_file()


def test_second_run_replaces_the_classification_csv_of_the_first(tmp_path, run_export):
    two_fish = [Detection((10, 10, 5, 5), 0.9, "Fish"), Detection((30, 10, 5, 5), 0.8, "Fish")]
    run_classified_sort(run_export, tmp_path, {"a.png": two_fish, "b.png": two_fish[:1]}, FakeClassifier())

    run_classified_sort(run_export, tmp_path, {"a.png": two_fish[1:]}, FakeClassifier())

    rows = read_classification_csv_rows(str(tmp_path / "out"))
    assert [row[:5] for row in rows[1:]] == [["a.png", "1", "Fish", "0.8", "30"]]


def test_best_classification_crop_follows_the_classifier(tmp_path, run_export):
    genus_only = Detection((5, 5, 10, 10), 0.9, "Fish")
    species = Detection((30, 10, 20, 16), 0.7, "Fish")
    classifier = FakeClassifier(taxonomy_by_box={
        genus_only.box: Taxonomy(RankedName("Pomacentridae", 0.99), RankedName("Amphiprion", 0.97), RankedName("Amphiprion_ocellaris", 0.48)),
        species.box: Taxonomy(RankedName("Pomacentridae", 0.90), RankedName("Amphiprion", 0.70), RankedName("Amphiprion_clarkii", 0.55)),
    })
    paths = make_images(tmp_path, ["a.png"])
    settings = CropSettings(mode=CropMode.BEST_CLASSIFICATION, padding=0.0, aspect="detection-frame", taxon_confidence=0.5)

    run_export(paths, FakeDetector({"a.png": [genus_only, species]}), detection_confidence=0.5,
              output_dir=str(tmp_path / "out"),
              options=replace(OPTIONS, crop_settings=settings, name_prefix=NamePrefix.CLASS), progress=always_continue, classifier=classifier, taxon_confidence=0.5)

    with Image.open(tmp_path / "out" / "Fish_a_crop_2.png") as crop:
        assert crop.size == (20, 16)


def test_best_classification_crop_falls_back_to_the_detection_when_the_classifier_fails(tmp_path, run_export):
    paths = make_images(tmp_path, ["a.png"])
    detections = [Detection((5, 5, 10, 10), 0.9, "Fish"), Detection((30, 10, 20, 16), 0.7, "Fish")]
    settings = CropSettings(mode=CropMode.BEST_CLASSIFICATION, padding=0.0, aspect="detection-frame", taxon_confidence=0.5)

    run_export(paths, FakeDetector({"a.png": detections}), detection_confidence=0.5,
              output_dir=str(tmp_path / "out"),
              options=replace(OPTIONS, crop_settings=settings, name_prefix=NamePrefix.CLASS), progress=always_continue,
              classifier=FakeClassifier(error=RuntimeError("out of memory")), taxon_confidence=0.5)

    with Image.open(tmp_path / "out" / "Fish_a_crop_1.png") as crop:
        assert crop.size == (10, 10)


def test_an_image_that_fails_to_load_has_no_classification_rows(tmp_path, run_export):
    run_export([str(tmp_path / "missing.png")], FakeDetector(), detection_confidence=0.5,
              output_dir=str(tmp_path / "out"), options=OPTIONS,
              progress=always_continue, classifier=FakeClassifier())

    assert read_classification_csv_rows(str(tmp_path / "out")) == [CLASSIFICATION_CSV_HEADER]


FISH = Detection((10, 10, 20, 20), 0.9, "Fish")
SPECIES = Taxonomy(RankedName("Pomacentridae", 0.99), RankedName("Amphiprion", 0.97),
                   RankedName("Amphiprion_ocellaris", 0.9))
GENUS_ONLY = SPECIES._replace(species=RankedName("Amphiprion_ocellaris", 0.3))
SORT_CROP_SETTINGS = replace(CROP_SETTINGS, taxon_confidence=0.5)
OTHER = Detection((40, 10, 10, 10), 0.8, "Fish")


def export(run_export, tmp_path, paths, detector, classifier, image_files=ImageFiles.CROPS,
           crop_settings=SORT_CROP_SETTINGS, prefix=NamePrefix.TAXA):
    """
    Export the images into tmp_path/out, named by taxon when there is a classifier, else by class.
    Returns the ExportResult.
    """
    options = replace(OPTIONS, crop_settings=crop_settings, image_files=image_files, name_prefix=prefix)
    return run_export(paths, detector, detection_confidence=0.5,
                     output_dir=str(tmp_path / "out"), options=options,
                     progress=always_continue, classifier=classifier, taxon_confidence=crop_settings.taxon_confidence)


def exported(tmp_path):
    return sorted(path.name for path in (tmp_path / "out").iterdir() if path.suffix not in (".csv", ".json"))


def test_identified_crop_is_named_by_its_taxa(tmp_path, run_export):
    export(run_export, tmp_path, make_images(tmp_path, ["fish.png"]), FakeDetector({"fish.png": [FISH]}), FakeClassifier(SPECIES))

    assert exported(tmp_path) == ["Pomacentridae_Amphiprion_ocellaris_fish_crop_1.png"]


def test_partly_identified_crop_names_the_ranks_it_reached(tmp_path, run_export):
    export(run_export, tmp_path, make_images(tmp_path, ["fish.png"]), FakeDetector({"fish.png": [FISH]}), FakeClassifier(GENUS_ONLY))

    assert exported(tmp_path) == ["Pomacentridae_Amphiprion_unidentified_fish_crop_1.png"]


def test_each_object_crops_are_named_by_their_own_detection(tmp_path, run_export):
    classifier = FakeClassifier(taxonomy_by_box={FISH.box: SPECIES, OTHER.box: GENUS_ONLY})
    crop_settings = replace(SORT_CROP_SETTINGS, mode=CropMode.EACH_OBJECT)

    export(run_export, tmp_path, make_images(tmp_path, ["fish.png"]), FakeDetector({"fish.png": [FISH, OTHER]}), classifier,
           crop_settings=crop_settings)

    assert exported(tmp_path) == ["Pomacentridae_Amphiprion_ocellaris_fish_crop_1.png",
                                  "Pomacentridae_Amphiprion_unidentified_fish_crop_2.png"]


def test_a_failed_classification_names_the_crop_unidentified(tmp_path, run_export):
    export(run_export, tmp_path, make_images(tmp_path, ["fish.png"]), FakeDetector({"fish.png": [FISH]}),
           FakeClassifier(error=RuntimeError("out of memory")))

    assert exported(tmp_path) == ["unidentified_fish_crop_1.png"]


def test_unsafe_class_names_are_made_safe(tmp_path, run_export):
    odd = Detection((10, 10, 20, 20), 0.9, "Sea star/urchin")

    export(run_export, tmp_path, make_images(tmp_path, ["a.png"]), FakeDetector({"a.png": [odd]}), None)

    assert exported(tmp_path) == ["Sea star_urchin_a_crop_1.png"]


@pytest.mark.parametrize("classifier", [None, FakeClassifier(SPECIES)])
def test_image_without_detections_is_copied_as_no_detection(tmp_path, classifier, run_export):
    export(run_export, tmp_path, make_images(tmp_path, ["empty.png"]), FakeDetector({}), classifier)

    assert exported(tmp_path) == ["no-detection_empty.png"]


def test_detection_only_crops_are_named_by_class(tmp_path, run_export):
    export(run_export, tmp_path, make_images(tmp_path, ["fish.png", "empty.png"]), FakeDetector({"fish.png": [FISH]}), None)

    assert exported(tmp_path) == ["Fish_fish_crop_1.png", "no-detection_empty.png"]


def test_uncropped_export_copies_each_image_once_named_by_its_detection(tmp_path, run_export):
    classifier = FakeClassifier(taxonomy_by_box={FISH.box: SPECIES, OTHER.box: GENUS_ONLY})
    crop_settings = replace(SORT_CROP_SETTINGS, mode=CropMode.EACH_OBJECT)

    result = export(run_export, tmp_path, make_images(tmp_path, ["fish.png"]), FakeDetector({"fish.png": [FISH, OTHER]}),
                    classifier, image_files=ImageFiles.WHOLE, crop_settings=crop_settings)

    assert exported(tmp_path) == ["Pomacentridae_Amphiprion_ocellaris_fish.png"]
    with Image.open(tmp_path / "out" / "Pomacentridae_Amphiprion_ocellaris_fish.png") as copy:
        assert copy.size == (64, 48)
    assert result.detections_rows[0].cropped == "no"


def test_reexport_overwrites_same_named_crops_and_keeps_the_rest(tmp_path, run_export):
    paths = make_images(tmp_path, ["fish.png"])
    detector, classifier = FakeDetector({"fish.png": [FISH]}), FakeClassifier(GENUS_ONLY)
    unidentified = tmp_path / "out" / "Pomacentridae_Amphiprion_unidentified_fish_crop_1.png"

    export(run_export, tmp_path, paths, detector, classifier)
    unidentified.write_bytes(b"stale")
    export(run_export, tmp_path, paths, detector, classifier)
    assert unidentified.read_bytes() != b"stale"

    # A lower taxon confidence names the species, so the crop gets another name and the earlier one stays
    export(run_export, tmp_path, paths, detector, classifier, crop_settings=replace(SORT_CROP_SETTINGS, taxon_confidence=0.2))
    assert exported(tmp_path) == ["Pomacentridae_Amphiprion_ocellaris_fish_crop_1.png",
                                  "Pomacentridae_Amphiprion_unidentified_fish_crop_1.png"]


@pytest.mark.parametrize(("prefix", "expected"), [
    (NamePrefix.CLASS, ["Fish_fish_crop_1.png", "no-detection_empty.png"]),
    (NamePrefix.CLASS_AND_TAXA, ["Fish_Pomacentridae_Amphiprion_ocellaris_fish_crop_1.png", "no-detection_empty.png"]),
    (NamePrefix.NONE, ["empty.png", "fish_crop_1.png"]),
])
def test_export_with_a_classifier_can_name_by_class_and_taxa_or_keep_the_names(tmp_path, prefix, expected, run_export):
    export(run_export, tmp_path, make_images(tmp_path, ["fish.png", "empty.png"]), FakeDetector({"fish.png": [FISH]}),
           FakeClassifier(SPECIES), prefix=prefix)

    assert exported(tmp_path) == expected


def test_writer_close_cancelled_keeps_rows_written(tmp_path):
    (path,) = make_images(tmp_path, ["a.png"])
    writer = ExportWriter(str(tmp_path / "out"), OPTIONS, exposure_correction=False, patterns=[], settings_json="{}")
    planned = writer.plan(path, ImageObject.create(path), [], {})
    assert planned is not None
    writer.finish(planned)
    writer.write_failure(str(tmp_path / "gone.png"), Failure.LOAD)

    result = writer.close(cancelled=True)

    assert result.cancelled
    assert result.failed == ["gone.png"]
    assert read_detections_csv_rows(str(tmp_path / "out"))[1:] == [
        ["a.png", "0", "N/A", "0", "no"],
        ["gone.png", "0", "load-error", "0", "n/a"],
    ]


@pytest.mark.parametrize("exposure_correction", [False, True])
def test_writer_plans_crops_with_its_exposure_choice(tmp_path, exposure_correction):
    (path,) = make_images(tmp_path, ["a.png"])
    writer = ExportWriter(str(tmp_path / "out"), OPTIONS, exposure_correction, patterns=[], settings_json="{}")

    planned = writer.plan(path, ImageObject.create(path), [Detection((10, 10, 20, 20), 0.9, "Fish")], {})
    assert planned is not None
    job = writer.write_job(planned, CancelToken())
    writer.finish(planned)

    assert job.exposure_correction is exposure_correction
    assert [file.rect is not None for file in job.files] == [True]
    assert writer.close(cancelled=False).detections_rows[0].cropped == "yes"


def test_a_classification_row_holds_the_list_fit_of_a_species_list(tmp_path, run_export):
    detection = Detection((10, 10, 20, 20), 0.9, "Fish")

    run_classified_sort(run_export, tmp_path, {"a.png": [detection]}, FakeClassifier().with_species(["Aa_bb"]))

    assert read_classification_csv_rows(str(tmp_path / "out"))[1][-1] == str(FakeClassifier.LIST_FIT)


def test_an_export_without_csv_files_keeps_the_rows_and_earlier_csv_files(tmp_path, run_export):
    paths = make_images(tmp_path, ["with_fish.png"])
    detector = FakeDetector({"with_fish.png": [Detection((10, 10, 20, 20), 0.9, "Fish")]})
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    for name in (DETECTIONS_CSV_NAME, CLASSIFICATION_CSV_NAME):
        (output_dir / name).write_text("earlier")

    result = run_export(paths, detector, detection_confidence=0.5, output_dir=str(output_dir),
                        options=replace(OPTIONS, write_csv=False), progress=always_continue)

    assert len(result.detections_rows) == 1
    for name in (DETECTIONS_CSV_NAME, CLASSIFICATION_CSV_NAME):
        assert (output_dir / name).read_text() == "earlier"
    (image_file,) = [path for path in output_dir.iterdir() if path.suffix not in (".csv", ".json")]
    assert image_file.suffix == ".png"


@pytest.mark.parametrize("write_csv", [False, True])
def test_an_unwritable_settings_file_fails_an_export_up_front(tmp_path, write_csv):
    # A directory in its place cannot be opened for writing on any platform
    (tmp_path / SETTINGS_JSON_NAME).mkdir()
    (tmp_path / DETECTIONS_CSV_NAME).write_text("earlier")

    with pytest.raises(OSError, match=SETTINGS_JSON_NAME):
        ExportWriter(str(tmp_path), replace(OPTIONS, write_csv=write_csv), False, (), "{}")

    assert (tmp_path / DETECTIONS_CSV_NAME).read_text() == "earlier"


@pytest.mark.parametrize("locked", [DETECTIONS_CSV_NAME, CLASSIFICATION_CSV_NAME])
def test_a_locked_csv_file_fails_an_export_and_keeps_the_other_files(tmp_path, locked):
    names = [DETECTIONS_CSV_NAME, CLASSIFICATION_CSV_NAME, SETTINGS_JSON_NAME]
    for name in names:
        # A directory in its place cannot be opened for writing on any platform
        if name == locked:
            (tmp_path / name).mkdir()
        else:
            (tmp_path / name).write_text("earlier")

    with pytest.raises(OSError, match=locked):
        ExportWriter(str(tmp_path), replace(OPTIONS, has_classifier=True), False, (), "{}")

    assert [(tmp_path / name).read_text() for name in names if name != locked] == ["earlier", "earlier"]


def test_a_locked_csv_file_leaves_no_empty_files(tmp_path):
    (tmp_path / CLASSIFICATION_CSV_NAME).mkdir()

    with pytest.raises(OSError, match=CLASSIFICATION_CSV_NAME):
        ExportWriter(str(tmp_path), replace(OPTIONS, has_classifier=True), False, (), "{}")

    assert [path.name for path in tmp_path.iterdir()] == [CLASSIFICATION_CSV_NAME]


def test_a_locked_classification_csv_to_remove_fails_an_export_and_keeps_the_other_files(tmp_path):
    (tmp_path / CLASSIFICATION_CSV_NAME).mkdir()
    for name in (DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME):
        (tmp_path / name).write_text("earlier")

    with pytest.raises(OSError, match=f"Cannot write {CLASSIFICATION_CSV_NAME}"):
        ExportWriter(str(tmp_path), OPTIONS, False, (), "{}")

    for name in (DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME):
        assert (tmp_path / name).read_text() == "earlier"


def test_an_export_replaces_longer_data_files_of_an_earlier_one(tmp_path):
    for name in (DETECTIONS_CSV_NAME, CLASSIFICATION_CSV_NAME, SETTINGS_JSON_NAME):
        (tmp_path / name).write_text("earlier" * 100)
    writer = ExportWriter(str(tmp_path), OPTIONS, False, (), "{}")
    writer.close(cancelled=False)

    assert (tmp_path / SETTINGS_JSON_NAME).read_bytes() == b"{}"
    # One byte order mark, by which Excel tells the encoding
    content = (tmp_path / DETECTIONS_CSV_NAME).read_bytes()
    assert content == b"\xef\xbb\xbf" + ",".join(DETECTIONS_CSV_HEADER).encode() + b"\r\n"
    assert not (tmp_path / CLASSIFICATION_CSV_NAME).exists()


def crop_numbers(tmp_path) -> list[str]:
    """The numbers at the end of the names of the crops written, in name order."""
    return [name.removesuffix(".png").rsplit("_crop_", 1)[1] for name in exported(tmp_path)]


def row_numbers(tmp_path) -> list[str]:
    return [row[1] for row in read_classification_csv_rows(str(tmp_path / "out"))[1:]]


THREE = [Detection((2, 2, 10, 10), 0.9, "Fish"), Detection((20, 2, 10, 10), 0.8, "Fish"),
         Detection((40, 2, 10, 10), 0.7, "Fish")]


def test_crops_skipped_by_require_family_leave_a_gap_matching_the_classification_rows(tmp_path, run_export):
    first, middle, last = THREE
    unidentified = Taxonomy(RankedName("Pomacentridae", 0.1), RankedName("Amphiprion", 0.1), RankedName("Amphiprion_ocellaris", 0.1))
    classifier = FakeClassifier(taxonomy_by_box={first.box: SPECIES, middle.box: unidentified, last.box: SPECIES})
    each_object = replace(SORT_CROP_SETTINGS, mode=CropMode.EACH_OBJECT)
    options = replace(OPTIONS, crop_settings=each_object, name_prefix=NamePrefix.NONE, require=Require.FAMILY)

    run_export(make_images(tmp_path, ["a.png"]), FakeDetector({"a.png": THREE}), detection_confidence=0.5,
               output_dir=str(tmp_path / "out"), options=options, progress=always_continue, classifier=classifier,
               taxon_confidence=0.5)

    assert crop_numbers(tmp_path) == ["1", "3"]
    assert row_numbers(tmp_path) == ["1", "2", "3"]


def test_equal_detections_get_crops_of_their_own(tmp_path, run_export):
    export(run_export, tmp_path, make_images(tmp_path, ["a.png"]),
           FakeDetector({"a.png": [THREE[0], Detection(*THREE[0])]}), FakeClassifier(),
           crop_settings=replace(SORT_CROP_SETTINGS, mode=CropMode.EACH_OBJECT), prefix=NamePrefix.NONE)

    assert crop_numbers(tmp_path) == ["1", "2"]


def test_a_single_crop_carries_the_number_of_its_detection_and_row(tmp_path, run_export):
    species = Taxonomy(RankedName("Pomacentridae", 0.9), RankedName("Amphiprion", 0.9), RankedName("Amphiprion_ocellaris", 0.9))
    genus_only = GENUS_ONLY
    classifier = FakeClassifier(taxonomy_by_box={THREE[0].box: genus_only, THREE[1].box: genus_only, THREE[2].box: species})
    settings = replace(SORT_CROP_SETTINGS, mode=CropMode.BEST_CLASSIFICATION)

    export(run_export, tmp_path, make_images(tmp_path, ["a.png"]), FakeDetector({"a.png": THREE}), classifier,
           crop_settings=settings, prefix=NamePrefix.NONE)

    assert crop_numbers(tmp_path) == ["3"]
    third_row = read_classification_csv_rows(str(tmp_path / "out"))[3]
    assert third_row[1] == "3" and third_row[4] == str(THREE[2].box[0])


def test_classification_rows_of_the_named_classes_leave_gaps_matching_the_crops(tmp_path, run_export):
    detections = [Detection((2, 2, 10, 10), 0.9, "Crab"), Detection((20, 2, 10, 10), 0.8, "Fish"),
                  Detection((40, 2, 10, 10), 0.7, "Crab"), Detection((2, 20, 10, 10), 0.6, "Fish")]

    export(run_export, tmp_path, make_images(tmp_path, ["a.png"]), FakeDetector({"a.png": detections}),
           FakeClassifier(patterns=("Fish",)), crop_settings=replace(SORT_CROP_SETTINGS, mode=CropMode.EACH_OBJECT),
           prefix=NamePrefix.CLASS)

    assert exported(tmp_path) == ["Crab_a_crop_1.png", "Crab_a_crop_3.png", "Fish_a_crop_2.png", "Fish_a_crop_4.png"]
    assert row_numbers(tmp_path) == ["2", "4"]
