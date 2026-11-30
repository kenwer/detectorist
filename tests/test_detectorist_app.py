"""Tests for the main window, DetectoristApp.

A real window is built with a file-backed Settings, a temp models folder and
a fake detector factory. The Pipeline and its QThreads are real, so
the signal wiring between window and Pipeline is what runs in production.

Tests act through actions and widgets and assert on what the user would see
(labels, bands, list contents, files on disk, recorded toasts). Modal
dialogs are replaced per test with monkeypatch.
"""

import csv
import json
import os
import re
import shutil
import threading
import time
from typing import Any

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QEventLoop, QItemSelectionModel, QMimeData, QPointF, QRect, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QWidget,
)

from detectorist import __version__, detectorist_app, species_list_controls
from detectorist.classifier import Classifier
from detectorist.detection_bands import DETECTION_BORDER_COLOR_RGB
from detectorist.detection_style import MASK_COLORS
from detectorist.detector import Detector
from detectorist.export_dialog import ExportDialog
from detectorist.export_files import CLASSIFICATION_CSV_NAME, DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME
from detectorist.export_planner import CropMode, ImageFiles, NamePrefix, Require
from detectorist.image_object import APPLEDOUBLE_MAGIC
from detectorist.manage_models import ManageModelsDialog
from detectorist.settings import Settings
from detectorist.species_list_dialog import SpeciesListDialog
from detectorist.structures import Detection, RankedName, Taxonomy
from detectorist.ui_detectorist_app_gui import Ui_DetectoristAppUI
from detectorist.utils import contract_user_path, file_manager_name
from tests.fakes import FakeClassifier, make_images
from tests.qml_scene import bands, crop_rects, highlighted_boxes
from tests.tiny_models import CLASSIFY_MODEL

IMAGE_SIZE = (200, 100)
FISH = Detection((20, 20, 40, 40), 0.9, "Fish")
FAINT_FISH = Detection((100, 10, 40, 40), 0.4, "Fish")
CRAB = Detection((120, 50, 60, 40), 0.8, "Crab")


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    return folder


def open_folder(window, folder, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(folder))
    window.ui.open_folder_action.trigger()


def listed(window) -> list[str]:
    return [os.path.basename(path) for path in window.model.imagePaths()]


def object_count(window) -> str:
    """The number of objects in the results summary, "-" while none is shown."""
    match = re.search(r"(\d+) objects? detected", window.ui.results_summary_label.text())
    return match.group(1) if match else "-"


def result_rows(window) -> list[list[str]]:
    """The filled cells of each row of the results table, top to bottom."""
    table = window.ui.results_table
    rows = (table.topLevelItem(i) for i in range(table.topLevelItemCount()))
    return [[item.text(c) for c in range(table.columnCount()) if item.text(c)] for item in rows]


def select_row(window, row):
    window.ui.image_list_view.setCurrentIndex(window.model.index(row))


def drop(window, paths):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    event = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.dropEvent(event)


EXPORT_CHOICES: dict[str, Any] = {}  # what the stand-in user picks in the next Export dialog, see export()
OPENED_DIALOGS: list[ExportDialog] = []


@pytest.fixture(autouse=True)
def answer_the_export_dialog(monkeypatch):
    """Stands in for the user: makes the EXPORT_CHOICES in the real dialog and clicks Export, or Cancel."""
    EXPORT_CHOICES.clear()
    OPENED_DIALOGS.clear()

    def fake_exec(dialog):
        OPENED_DIALOGS.append(dialog)
        choices = dict(EXPORT_CHOICES)
        if choices.get("scope") == "selected":
            dialog.ui.rb_selected.setChecked(True)
        if "image_files" in choices:
            buttons = {ImageFiles.CROPS: dialog.ui.rb_crop, ImageFiles.WHOLE: dialog.ui.rb_whole,
                       ImageFiles.NONE: dialog.ui.rb_no_images}
            buttons[choices["image_files"]].setChecked(True)
        if "prefix" in choices:
            prefix_class, prefix_taxa = choices["prefix"]
            dialog.ui.cb_prefix_class.setChecked(prefix_class)
            dialog.ui.cb_prefix_taxa.setChecked(prefix_taxa)
        if "require" in choices:
            dialog.ui.require_combo_box.setCurrentIndex(list(Require).index(choices["require"]))
        if "write_csv" in choices:
            dialog.ui.cb_csv.setChecked(choices["write_csv"])
        if "output_dir" in choices:
            monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(choices["output_dir"]))
            dialog.ui.choose_button.click()
        if choices.get("cancel"):
            dialog.reject()
        else:
            dialog.ui.button_box.button(QDialogButtonBox.StandardButton.Ok).click()
        return dialog.result()

    monkeypatch.setattr(ExportDialog, "exec", fake_exec)
    # A second export into the same folder asks before replacing the CSV files of the first
    monkeypatch.setattr(QMessageBox, "exec", lambda box: next(b for b in box.buttons() if b.text() == "Replace").click())


def export(window, **choices):
    """
    Triggers Export once the models have loaded, answers its dialog with the choices (scope,
    image_files, prefix, require, write_csv, output_dir, cancel) and waits for the export to
    end, as the window does not block on it.
    """
    EXPORT_CHOICES.clear()
    EXPORT_CHOICES.update(choices)
    process_events_until(window.ui.export_action.isEnabled)
    window.ui.export_action.trigger()
    process_events_until(lambda: not window._export_controller.active)


def process_events_until(condition):
    deadline = time.monotonic() + 10
    while not condition() and time.monotonic() < deadline:
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
    assert condition(), "waited too long"


def test_window_lists_the_model_and_its_classes(window):
    assert window.windowTitle() == f"Detectorist {__version__}"
    assert window.ui.model_select_combo_box.itemText(0) == "Tiny Detect"
    classes = window.ui.class_filter_combo_box
    assert [classes.itemText(i) for i in range(classes.count())] == ["All classes", "Crab", "Fish"]


def test_opening_a_folder_lists_its_images_and_shows_the_first(qtbot, window, folder, monkeypatch, settings):
    make_images(folder, ["b.png", "a.png"], IMAGE_SIZE)
    (folder / "notes.txt").write_text("not an image")

    open_folder(window, folder, monkeypatch)

    assert listed(window) == ["a.png", "b.png"]
    assert window.ui.image_list_view.currentIndex().row() == 0
    qtbot.waitUntil(lambda: window.ui.status_bar.currentMessage() == "a.png")
    assert "200x100" in window.ui.image_info_label.text()
    assert settings.recent_folders == [str(folder)]
    assert window.ui.export_action.isEnabled()


def test_opening_image_files_lists_them(window, folder, monkeypatch):
    paths = make_images(folder, ["a.png", "b.png"], IMAGE_SIZE)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args, **kwargs: ([paths[1]], ""))

    window.ui.open_images_action.trigger()

    assert listed(window) == ["b.png"]


def test_folder_without_images_says_so(window, folder, monkeypatch, settings, toasts):
    (folder / "notes.txt").write_text("not an image")

    open_folder(window, folder, monkeypatch)

    assert listed(window) == []
    assert window.ui.placeholder_label.text() == "No supported images found or selected."
    assert not window.ui.export_action.isEnabled()
    assert toasts == []
    assert settings.recent_folders == []


def test_opening_a_folder_without_images_keeps_the_image_list(window, folder, tmp_path, monkeypatch, settings, toasts):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    (empty,) = make_folders(tmp_path, "empty")

    open_folder(window, empty, monkeypatch)

    assert listed(window) == ["a.png"]
    assert toasts[-1][:2] == ("warning", "No images to open")
    assert settings.recent_folders == [str(folder)]
    assert window.ui.export_action.isEnabled()


def drag_enter(target, paths) -> bool:
    """Whether target accepts a drag of paths entering it."""
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    event = QDragEnterEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    # A new event starts out accepted
    event.ignore()
    target.dragEnterEvent(event)
    return event.isAccepted()


def test_dragging_only_unsupported_files_is_refused(window, folder):
    notes = folder / "notes.pdf"
    notes.write_text("x")
    assert not drag_enter(window, [notes])


def test_dragging_a_folder_or_an_image_is_accepted(window, folder):
    (image,) = make_images(folder, ["a.png"], IMAGE_SIZE)
    assert drag_enter(window, [folder])
    assert drag_enter(window, [folder, image])
    assert drag_enter(window, [image, folder / "notes.pdf"])


def test_drops_on_the_image_fall_through_to_the_window(window):
    # Qt hands a drag to the nearest widget under the pointer that accepts drops
    stack = window.ui.image_stack
    assert window.acceptDrops()
    assert not any(widget.acceptDrops() for widget in [stack, *stack.findChildren(QWidget)])


def test_dragging_an_image_by_its_windows_short_name_is_accepted(window, folder, monkeypatch):
    (image,) = make_images(folder, ["IMG_0001.heic"], IMAGE_SIZE)
    # Explorer cuts the extension to three letters in the 8.3 short name
    short = folder / "IMG_00~1.HEI"
    monkeypatch.setattr(detectorist_app, "resolve_short_path",
                        lambda path: str(image) if os.path.normpath(path) == str(short) else path)
    assert drag_enter(window, [short])


def test_dropping_a_folder_without_images_keeps_the_image_list(window, folder, tmp_path, monkeypatch, toasts):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    (empty,) = make_folders(tmp_path, "empty")

    drop(window, [empty])

    assert listed(window) == ["a.png"]
    assert toasts[-1][:2] == ("warning", "No images to open")


def test_dropping_a_folder_without_images_into_an_empty_list_says_so(window, tmp_path, toasts):
    (empty,) = make_folders(tmp_path, "empty")

    drop(window, [empty])

    assert window.ui.placeholder_label.text() == "No supported images found or selected."
    assert toasts == []


def test_dropping_only_unsupported_files_keeps_the_image_list(window, folder, monkeypatch, toasts):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    notes = folder / "notes.pdf"
    notes.write_text("x")

    drop(window, [notes])

    assert listed(window) == ["a.png"]
    assert toasts[-1][:2] == ("warning", "No images to open")
    assert window.ui.export_action.isEnabled()


def test_dropping_images_with_unsupported_files_says_what_was_skipped(window, folder, toasts):
    (image,) = make_images(folder, ["a.png"], IMAGE_SIZE)
    sidecar = folder / "._a.png"
    sidecar.write_bytes(APPLEDOUBLE_MAGIC + b"\x00" * 20)
    notes = folder / "notes.pdf"
    notes.write_text("x")

    drop(window, [image, sidecar, notes])

    assert listed(window) == ["a.png"]
    assert toasts[-1][:3] == ("warning", "Skipped files", "Skipped 1 unsupported file.")


def test_dropping_a_folder_with_other_files_skips_them_without_a_toast(window, folder, toasts):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    (folder / "notes.pdf").write_text("x")

    drop(window, [folder])

    assert listed(window) == ["a.png"]
    assert toasts == []


@pytest.fixture
def unreadable(monkeypatch, tmp_path):
    """A folder whose listing fails the way it does without read permission."""
    locked = tmp_path / "locked"
    locked.mkdir()
    real_listing = detectorist_app.list_supported_images

    def listing(folder_path):
        if folder_path == str(locked):
            raise PermissionError(13, "Permission denied", folder_path)
        return real_listing(folder_path)

    monkeypatch.setattr(detectorist_app, "list_supported_images", listing)
    return locked


def test_opening_an_unreadable_folder_warns_and_keeps_the_image_list(window, folder, unreadable, monkeypatch, settings, toasts):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)

    open_folder(window, unreadable, monkeypatch)

    kind, title, text, _ = toasts[-1]
    assert (kind, title) == ("warning", "Could not open folder")
    assert text.endswith("Permission denied")
    assert listed(window) == ["a.png"]
    assert settings.recent_folders == [str(folder)]


def test_dropping_an_unreadable_folder_warns_and_keeps_the_image_list(window, folder, unreadable, monkeypatch, toasts):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)

    drop(window, [unreadable])

    assert toasts[-1][:2] == ("warning", "Could not open folder")
    assert listed(window) == ["a.png"]


def make_folders(tmp_path, *names):
    folders = [tmp_path / name for name in names]
    for folder in folders:
        folder.mkdir()
    return folders


def test_dragging_images_from_more_than_one_folder_is_refused(window, tmp_path):
    cam_a, cam_b = make_folders(tmp_path, "camA", "camB")
    (a,) = make_images(cam_a, ["a.png"], IMAGE_SIZE)
    (b,) = make_images(cam_b, ["b.png"], IMAGE_SIZE)

    assert not drag_enter(window, [cam_a, cam_b])
    assert not drag_enter(window, [a, b])
    assert not drag_enter(window, [cam_a, b])


def test_dropping_images_from_more_than_one_folder_keeps_the_image_list(window, folder, tmp_path, monkeypatch):
    make_images(folder, ["keep.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    cam_a, cam_b = make_folders(tmp_path, "camA", "camB")
    make_images(cam_a, ["a.png"], IMAGE_SIZE)
    make_images(cam_b, ["b.png"], IMAGE_SIZE)

    drop(window, [cam_a, cam_b])

    assert listed(window) == ["keep.png"]


def test_open_paths_loads_a_folder_as_a_drop_does(window, folder):
    make_images(folder, ["a.png", "b.png"], IMAGE_SIZE)

    assert window.open_paths([str(folder)])

    assert listed(window) == ["a.png", "b.png"]


def test_open_paths_refuses_several_folders(window, tmp_path):
    cam_a, cam_b = make_folders(tmp_path, "camA", "camB")
    make_images(cam_a, ["a.png"], IMAGE_SIZE)
    make_images(cam_b, ["b.png"], IMAGE_SIZE)

    assert not window.open_paths([str(cam_a), str(cam_b)])

    assert listed(window) == []


def test_selected_image_shows_detections_above_the_confidence(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH, FAINT_FISH]
    window.ui.detection_confidence_slider.setValue(50)

    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")

    assert len(bands(window.ui.image_view)) == 1
    assert result_rows(window) == [["Fish", "0.90"]]


def test_lowering_the_confidence_reveals_detections_without_a_new_inference(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH, FAINT_FISH]
    window.ui.detection_confidence_slider.setValue(50)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")

    window.ui.detection_confidence_slider.setValue(30)

    assert object_count(window) == "2"
    assert detector_factory.created[0].detected == ["a.png"]


def test_class_filter_restricts_the_shown_detections(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH, CRAB]
    window.ui.detection_confidence_slider.setValue(50)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "2")

    window.ui.class_filter_combo_box.setCurrentText("Crab")

    assert object_count(window) == "1"
    assert [band.box for band in bands(window.ui.image_view)] == [CRAB.box]


def test_selecting_another_image_shows_its_detections(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png", "b.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH]
    window.ui.detection_confidence_slider.setValue(50)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")

    select_row(window, 1)

    qtbot.waitUntil(lambda: object_count(window) == "0")
    assert window.ui.status_bar.currentMessage() == "b.png"
    assert bands(window.ui.image_view) == []


def test_arrow_keys_move_through_the_list(qtbot, window, folder, monkeypatch):
    make_images(folder, ["a.png", "b.png", "c.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)

    qtbot.keyClick(window, Qt.Key.Key_Right)
    assert window.ui.image_list_view.currentIndex().row() == 1

    qtbot.keyClick(window, Qt.Key.Key_Down, Qt.KeyboardModifier.ControlModifier)
    assert window.ui.image_list_view.currentIndex().row() == 2

    qtbot.keyClick(window, Qt.Key.Key_Right)
    assert window.ui.image_list_view.currentIndex().row() == 2  # stops at the end

    qtbot.keyClick(window, Qt.Key.Key_Up, Qt.KeyboardModifier.ControlModifier)
    assert window.ui.image_list_view.currentIndex().row() == 0

    qtbot.keyClick(window, Qt.Key.Key_End)
    assert window.ui.image_list_view.currentIndex().row() == 2

    qtbot.keyClick(window, Qt.Key.Key_Home)
    assert window.ui.image_list_view.currentIndex().row() == 0

    qtbot.keyClick(window, Qt.Key.Key_Down)
    assert window.ui.image_list_view.currentIndex().row() == 1

    qtbot.keyClick(window, Qt.Key.Key_Up)
    assert window.ui.image_list_view.currentIndex().row() == 0


def test_controls_a_click_focuses_leave_the_arrow_keys_to_the_list(qtbot, window, folder, monkeypatch):
    # Windows styles let a click focus sliders and buttons, which then take the arrow keys for themselves.
    # The .ui file limits them to Tab focus, as the macOS style does, and lets a click on the image take focus.
    make_images(folder, ["a.png", "b.png", "c.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    ui = window.ui
    for widget in (ui.detection_confidence_slider, ui.taxon_confidence_slider, ui.padding_slider,
                   ui.rb_crop_all_detected_objects, ui.cb_comp_cam_exposure):
        assert not widget.focusPolicy() & Qt.FocusPolicy.ClickFocus, widget.objectName()
    assert ui.image_view.focusPolicy() & Qt.FocusPolicy.ClickFocus

    # Offscreen windows get no keyboard focus, so the key goes to the image label as if it had focus
    qtbot.keyClick(ui.image_view, Qt.Key.Key_Right)
    assert ui.image_list_view.currentIndex().row() == 1


def test_result_for_another_image_is_ignored(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH]
    window.ui.detection_confidence_slider.setValue(50)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")

    # What a late answer from the worker looks like after the user moved on
    window.handle_detection_complete(str(folder / "earlier.png"), [FISH, CRAB], 1.0)

    assert object_count(window) == "1"


@pytest.mark.parametrize(("radio_name", "expected"), [
    ("rb_crop_all_detected_objects", [QRect(20, 20, 40, 40), QRect(120, 50, 60, 40)]),
    ("rb_crop_most_confident_detection", [QRect(20, 20, 40, 40)]),
    ("rb_crop_centered_obj", [QRect(120, 50, 60, 40)]),
])
def test_crop_bands_follow_the_crop_mode(qtbot, window, folder, monkeypatch, detector_factory, radio_name, expected):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH, CRAB]
    window.ui.detection_confidence_slider.setValue(50)
    # No padding and the detection's own aspect ratio make the crop equal the box
    window.ui.padding_slider.setValue(0)
    window.ui.crop_ratio_combo_box.setCurrentText("Same as detection frame")
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "2")

    getattr(window.ui, radio_name).setChecked(True)

    assert crop_rects(window.ui.image_view) == expected


def test_the_crop_frames_can_be_hidden(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH]
    window.ui.detection_confidence_slider.setValue(50)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")
    assert crop_rects(window.ui.image_view)

    window.ui.toggle_crop_frames_action.setChecked(False)
    assert crop_rects(window.ui.image_view) == []

    window.ui.toggle_crop_frames_action.setChecked(True)
    assert crop_rects(window.ui.image_view)


@pytest.mark.parametrize("is_segmentation", [True, False])
def test_mask_action_is_enabled_only_for_segmentation_models(make_window, detector_factory, is_segmentation):
    detector_factory.is_segmentation = is_segmentation

    window = make_window()

    assert window.ui.toggle_masks_action.isEnabled() == is_segmentation


def test_show_hide_all_hides_every_enabled_overlay_then_shows_them_again(make_window, detector_factory):
    detector_factory.is_segmentation = True
    window = make_window()
    ui = window.ui
    # Only the masks and boxes are enabled, as no classifier is selected
    ui.toggle_masks_action.setChecked(True)
    ui.toggle_boxes_action.setChecked(False)
    ui.toggle_crop_frames_action.setChecked(True)

    ui.toggle_all_overlays_action.trigger()

    assert not ui.toggle_masks_action.isChecked()
    assert not ui.toggle_boxes_action.isChecked()
    assert not ui.toggle_crop_frames_action.isChecked()
    assert ui.toggle_labels_action.isChecked()
    assert not ui.image_view._detections._masks_visible

    ui.toggle_all_overlays_action.trigger()

    assert ui.toggle_masks_action.isChecked()
    assert ui.toggle_boxes_action.isChecked()
    assert ui.toggle_crop_frames_action.isChecked()
    assert ui.image_view._detections._boxes_visible


def test_unreadable_image_reports_an_error(qtbot, window, folder, monkeypatch, toasts):
    (folder / "broken.png").write_bytes(b"this is not a png")

    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: len(toasts) == 1)

    kind, title, text, _kwargs = toasts[0]
    assert (kind, title) == ("error", "Could not process image")
    assert text.startswith("broken.png: ")
    assert window.ui.placeholder_label.text().startswith("Error: ")
    assert window.ui.results_table.isHidden()


def test_model_that_fails_to_load_is_reported(qtbot, make_window, detector_factory):
    detector_factory.error = OSError("boom")

    window = make_window(wait_for_model=False)

    qtbot.waitUntil(lambda: window.ui.placeholder_label.text() == "Error loading model: boom")


def test_without_models_the_dialog_is_offered_and_model_actions_stay_disabled(qtbot, make_window, tmp_path, folder, monkeypatch):
    from detectorist.detectorist_app import DetectoristApp

    offered = []
    # The real method opens a modal dialog, which would block the test
    monkeypatch.setattr(DetectoristApp, "show_manage_models_dialog", lambda self: offered.append(True))
    empty = tmp_path / "no-models"
    empty.mkdir()
    make_images(folder, ["a.png"], IMAGE_SIZE)

    window = make_window(models_dir=str(empty), wait_for_model=False)
    qtbot.waitUntil(lambda: offered == [True])
    open_folder(window, folder, monkeypatch)

    assert listed(window) == ["a.png"]
    assert window.ui.placeholder_label.text().startswith("No models available")
    assert not window.ui.export_action.isEnabled()


def test_real_detector_runs_end_to_end(qtbot, make_window, folder, monkeypatch):
    # The models folder holds the tiny ONNX model, which reports three
    # detections with scores of about 0.88, 0.50 and 0.12.
    window = make_window(detector_factory=Detector)
    make_images(folder, ["a.png"], IMAGE_SIZE)
    window.ui.detection_confidence_slider.setValue(10)

    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "3")

    window.ui.detection_confidence_slider.setValue(40)
    assert object_count(window) == "2"


MODEL_FILENAME = "tiny-detect.onnx"


def open_two_images(qtbot, window, folder, monkeypatch, detector_factory):
    """a.png holds a fish, b.png holds nothing. Returns the output folder."""
    make_images(folder, ["a.png", "b.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH]
    window.ui.detection_confidence_slider.setValue(50)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")
    return folder / "processed"


def test_export_writes_crops_csv_and_settings(qtbot, window, folder, monkeypatch, detector_factory, toasts, spawned):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window)

    # b.png holds nothing, so it is skipped by default
    assert sorted(path.name for path in output.glob("*.png")) == ["Fish_a_crop_1.png"]
    assert (output / DETECTIONS_CSV_NAME).is_file()
    exported = json.loads((output / SETTINGS_JSON_NAME).read_text())["settings"]
    assert exported["model"]["detection_min_confidence_percent"] == 50
    assert exported["export"] == {"image_files": "crops", "name_prefix": "taxa", "require": "detection",
                                  "write_csv": True, "detection_class": None}

    kind, title, text, kwargs = toasts[-1]
    assert (kind, title, text) == ("success", "Detectorist", "Exported 1 image, 1 skipped.")
    assert kwargs["link_text"] == f"Reveal in {file_manager_name()}"
    assert window.ui.open_output_folder_action.isEnabled()

    kwargs["on_link"]()
    assert spawned[-1][-1] == os.path.normpath(str(output))


def test_skipping_images_without_detections_counts_them_in_the_toast(qtbot, window, folder, monkeypatch,
                                                                     detector_factory, toasts):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, require=Require.DETECTION)

    assert sorted(path.name for path in output.glob("*.png")) == ["Fish_a_crop_1.png"]
    assert toasts[-1][:3] == ("success", "Detectorist", "Exported 1 image, 1 skipped.")
    assert window.settings.export_require is Require.DETECTION


def test_export_of_the_selection_processes_only_the_selection(qtbot, window, folder, monkeypatch, detector_factory):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    make_images(folder, ["c.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    window.ui.image_list_view.selectAll()
    window.ui.image_list_view.selectionModel().select(window.model.index(0), QItemSelectionModel.SelectionFlag.Deselect)

    export(window, scope="selected", require=Require.NONE)

    assert sorted(path.name for path in output.glob("*.png")) == ["no-detection_b.png", "no-detection_c.png"]


def open_two_images_with_classifier(qtbot, window, folder, monkeypatch, detector_factory):
    """open_two_images with the classifier selected and a taxon confidence that names a.png's fish to the species."""
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    window.ui.classifier_combo_box.setCurrentIndex(1)
    # TAXONOMY's species scores 0.44
    window.ui.taxon_confidence_spin_box.setValue(40)
    return output


def test_quick_export_with_a_classifier_names_the_crops_by_taxon(qtbot, species_model, window, folder, monkeypatch,
                                                                 detector_factory, toasts):
    output = open_two_images_with_classifier(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, require=Require.NONE)

    assert sorted(path.name for path in output.glob("*.png")) == [
        "Pomacentridae_Amphiprion_ocellaris_a_crop_1.png", "no-detection_b.png"]
    assert toasts[-1][:3] == ("success", "Detectorist", "Exported 2 images.")


def test_imported_export_choices_start_the_next_export(qtbot, window, folder, monkeypatch, detector_factory, tmp_path):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    source = tmp_path / "import.json"
    source.write_text(json.dumps({"settings": {"export": {"image_files": "whole", "name_prefix": "none"}}}))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(source), ""))
    window.ui.import_settings_action.trigger()

    export(window)

    options = OPENED_DIALOGS[-1].options()
    assert (options.image_files, options.name_prefix) == (ImageFiles.WHOLE, NamePrefix.NONE)


def test_exports_respect_the_class_filter(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png", "b.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH, CRAB]
    detector_factory.detections_by_file["b.png"] = [FISH]
    window.ui.detection_confidence_slider.setValue(50)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "2")
    window.ui.class_filter_combo_box.setCurrentText("Crab")

    export(window, require=Require.NONE)

    # Without the filter the higher scoring fish would name both images
    output = folder / "processed"
    assert sorted(path.name for path in output.glob("*.png")) == ["Crab_a_crop_1.png", "no-detection_b.png"]
    assert json.loads((output / SETTINGS_JSON_NAME).read_text())["settings"]["export"]["detection_class"] == "Crab"


def test_the_class_filter_is_restored_in_a_new_window(make_window, settings):
    first = make_window()
    first.ui.class_filter_combo_box.setCurrentText("Crab")
    first.close()

    second = make_window()

    assert settings.export_detection_class == "Crab"
    assert second.ui.class_filter_combo_box.currentText() == "Crab"


def test_a_saved_class_filter_the_model_does_not_detect_shows_all_classes(make_window, settings):
    settings.export_detection_class = "Bee"

    window = make_window()

    assert window.ui.class_filter_combo_box.currentIndex() == 0


def test_reset_settings_forgets_a_class_filter_the_model_does_not_detect(make_window, settings, monkeypatch):
    settings.export_detection_class = "Bee"
    window = make_window()
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)

    window.ui.reset_settings_action.trigger()

    assert settings.export_detection_class is None


def test_the_class_filter_returns_with_a_model_that_detects_it(qtbot, bee_model, make_window):
    window = make_window()
    select_model(qtbot, window, MODEL_FILENAME, "Fish")
    window.ui.class_filter_combo_box.setCurrentText("Fish")

    select_model(qtbot, window, bee_model, "Apoidea")
    assert window.ui.class_filter_combo_box.currentIndex() == 0
    select_model(qtbot, window, MODEL_FILENAME, "Fish")

    assert window.ui.class_filter_combo_box.currentText() == "Fish"


def test_import_settings_selects_the_class_filter(window, qtbot, tmp_path, monkeypatch):
    source = tmp_path / "import.json"
    source.write_text(json.dumps({"settings": {"export": {"detection_class": "Crab"}}}))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(source), ""))

    window.ui.import_settings_action.trigger()

    qtbot.waitUntil(lambda: window.ui.class_filter_combo_box.currentText() == "Crab")


def test_cancelling_an_export_stops_it_without_a_success_toast(qtbot, window, folder, monkeypatch, detector_factory, toasts):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    # Pressing Cancel as the second image starts, once the first one is written
    during_export(window, lambda index: index == 1 and window.findChild(QProgressDialog).findChild(QPushButton).click())

    export(window)

    assert window.ui.status_bar.currentMessage() == "Export cancelled."
    assert (output / "Fish_a_crop_1.png").is_file()
    assert not (output / "no-detection_b.png").exists()
    assert toasts == []
    # The folder holds what was written before
    assert window.ui.open_output_folder_action.isEnabled()


def test_actions_that_load_images_or_change_settings_are_disabled_during_an_export(qtbot, window, folder, monkeypatch, detector_factory):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    # The macOS menu bar stays usable during the run, as the progress dialog only blocks the window
    guarded = [
        window.ui.open_folder_action,
        window.ui.open_images_action,
        window.ui.export_action,
        window.ui.clear_image_list_action,
        window.ui.recent_folders_menu.menuAction(),
        window.ui.import_settings_action,
        window.ui.reset_settings_action,
        window.ui.manage_models_action,
    ]
    seen_during_run = []
    during_export(window, lambda _index: seen_during_run.append([action.isEnabled() for action in guarded]))

    export(window)

    assert seen_during_run == [[False] * len(guarded)] * 2
    assert all(action.isEnabled() for action in guarded)


def test_download_finishing_during_an_export_keeps_the_locked_actions_disabled(qtbot, window, folder, monkeypatch, detector_factory, toasts):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    select_row(window, 0)
    locked_actions = [
        window.ui.export_action,
        window.ui.remove_selected_images_from_list_action,
        window.ui.clear_image_list_action,
    ]
    seen_during_run = []

    def on_progress(_index):
        window._model_downloader.download_finished.emit(MODEL_FILENAME)
        seen_during_run.append([action.isEnabled() for action in locked_actions])
    during_export(window, on_progress)

    export(window)

    assert seen_during_run == [[False] * len(locked_actions)] * 2
    assert all(action.isEnabled() for action in locked_actions)


def during_export(window, on_progress):
    """Calls on_progress(index) on the GUI thread as each image of the next export starts."""
    window.pipeline.export_progress.connect(lambda index, _total, _name: on_progress(index))


def test_export_with_a_failing_image_finishes_and_warns(qtbot, window, folder, monkeypatch, detector_factory, toasts):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    # Broken after it was browsed, so the export fails to load it
    (folder / "a.png").write_bytes(b"not an image any more")

    export(window, require=Require.NONE)

    # The image after the failing one is still exported
    assert (output / "no-detection_b.png").is_file()
    kind, title, text, kwargs = toasts[-1]
    assert (kind, text) == ("warning", "Exported 1 image, 1 failed: a.png. "
                                       f"See {DETECTIONS_CSV_NAME} for details.")
    assert kwargs["duration"] == 0
    assert kwargs["link_text"] == f"Reveal in {file_manager_name()}"


def test_failures_do_not_point_to_the_csv_of_an_earlier_export(qtbot, window, folder, monkeypatch, detector_factory,
                                                               toasts):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    export(window)
    (folder / "a.png").write_bytes(b"not an image any more")

    export(window, require=Require.NONE, write_csv=False)

    assert (output / DETECTIONS_CSV_NAME).is_file()
    assert toasts[-1][2] == "Exported 1 image, 1 failed: a.png."


def test_export_that_cannot_write_its_output_reports_it_and_restores_the_actions(qtbot, window, folder, monkeypatch, detector_factory, toasts):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    # A file where the output folder should go
    output.write_text("in the way")

    export(window)

    assert window.ui.status_bar.currentMessage().startswith("Export failed: ")
    assert [toast[:2] for toast in toasts] == [("error", "Export failed")]
    assert window.ui.export_action.isEnabled()
    assert window.ui.open_folder_action.isEnabled()


def test_closing_persists_the_controls_and_a_new_window_restores_them(make_window, settings):
    first = make_window()
    first.ui.detection_confidence_slider.setValue(42)
    first.ui.padding_slider.setValue(7)
    first.ui.crop_ratio_combo_box.setCurrentText("4:3 (landscape)")
    first.ui.rb_crop_centered_obj.setChecked(True)
    first.ui.cb_comp_cam_exposure.setChecked(False)

    first.close()

    assert settings.detection_min_confidence_percent == 42
    assert settings.crop_padding_percent == 7
    assert settings.crop_aspect_ratio == "4:3"
    assert settings.crop_mode == "most-centered"
    assert settings.image_correct_exposure is False
    assert settings.detection_model == MODEL_FILENAME
    assert settings.newest_version == __version__

    second = make_window()

    assert second.ui.detection_confidence_slider.value() == 42
    assert second.ui.padding_slider.value() == 7
    assert second.ui.crop_ratio_combo_box.currentText() == "4:3 (landscape)"
    assert second.ui.rb_crop_centered_obj.isChecked()
    assert not second.ui.cb_comp_cam_exposure.isChecked()


def test_the_shown_overlays_start_as_masks_hidden_and_are_restored_in_a_new_window(make_window, settings):
    first = make_window()
    assert not first.ui.toggle_masks_action.isChecked()
    assert not first.ui.image_view._detections._masks_visible
    assert first.ui.toggle_boxes_action.isChecked()
    assert first.ui.toggle_labels_action.isChecked()
    first.ui.toggle_masks_action.setChecked(True)
    first.ui.toggle_boxes_action.setChecked(False)
    first.ui.toggle_labels_action.setChecked(False)
    first.ui.toggle_crop_frames_action.setChecked(False)

    first.close()
    second = make_window()

    assert second.ui.toggle_masks_action.isChecked()
    assert second.ui.image_view._detections._masks_visible
    assert not second.ui.toggle_boxes_action.isChecked()
    assert not second.ui.image_view._detections._boxes_visible
    assert not second.ui.toggle_labels_action.isChecked()
    assert not second.ui.image_view._detections._labels_visible
    assert not second.ui.toggle_crop_frames_action.isChecked()


def test_a_saved_union_crop_mode_opens_with_the_default_mode(make_window, settings):
    settings.crop_mode = "union"

    window = make_window()

    assert window.ui.rb_crop_all_detected_objects.isChecked()


def test_a_saved_aspect_ratio_that_is_not_offered_keeps_the_default(make_window, settings):
    settings.crop_aspect_ratio = "7:5"

    window = make_window()

    assert window.ui.crop_ratio_combo_box.currentData() == Settings.crop_aspect_ratio.default


def test_saved_model_is_selected_again(make_window, settings, models_dir):
    # Sorts before the saved model, so being first in the list is not enough
    (models_dir / "another.onnx").write_bytes(b"model")
    settings.detection_model = MODEL_FILENAME

    window = make_window()

    assert window.ui.model_select_combo_box.currentData() == MODEL_FILENAME
    assert window.ui.model_select_combo_box.count() == 2


def write_manifest_superseding(models_dir, new_filename, old_filename):
    (models_dir / "models.json").write_text(json.dumps([
        {"name": "Tiny Detect", "url": f"https://example.invalid/{new_filename}", "supersedes": [old_filename]},
    ]))


def test_selection_follows_a_model_across_its_update(make_window, qtbot, models_dir, detector_factory):
    # Sorts before both versions, so it is what a lost selection would fall back to
    (models_dir / "another.onnx").write_bytes(b"model")
    write_manifest_superseding(models_dir, "tiny-detect-v2.onnx", MODEL_FILENAME)
    window = make_window()
    window.ui.model_select_combo_box.setCurrentIndex(window.ui.model_select_combo_box.findData(MODEL_FILENAME))
    # Loads run on a thread pool, so a load still under way could create its
    # detector after the update's and be last in created
    qtbot.waitUntil(lambda: os.path.basename(detector_factory.created[-1].model_path) == MODEL_FILENAME)

    # What a finished update download leaves behind
    (models_dir / "tiny-detect-v2.onnx").write_bytes(b"model")
    (models_dir / MODEL_FILENAME).unlink()
    window._refresh_model_list()

    assert window.ui.model_select_combo_box.currentData() == "tiny-detect-v2.onnx"
    qtbot.waitUntil(lambda: os.path.basename(detector_factory.created[-1].model_path) == "tiny-detect-v2.onnx")


def test_saved_model_that_was_superseded_selects_its_successor(make_window, settings, models_dir):
    (models_dir / "another.onnx").write_bytes(b"model")
    write_manifest_superseding(models_dir, MODEL_FILENAME, "tiny-detect-v0.onnx")
    settings.detection_model = "tiny-detect-v0.onnx"

    window = make_window()

    assert window.ui.model_select_combo_box.currentData() == MODEL_FILENAME


def test_saved_model_that_is_gone_falls_back_to_an_available_one(make_window, settings, models_dir, detector_factory):
    (models_dir / "another.onnx").write_bytes(b"model")
    settings.detection_model = "deleted-model.onnx"

    window = make_window()

    assert window.ui.model_select_combo_box.currentData() == "another.onnx"
    assert os.path.basename(detector_factory.created[0].model_path) == "another.onnx"


def test_export_settings_writes_the_portable_groups(window, tmp_path, monkeypatch):
    target = tmp_path / "exported.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(target), ""))
    window.ui.detection_confidence_slider.setValue(42)

    window.ui.export_settings_action.trigger()

    exported = json.loads(target.read_text())["settings"]
    assert list(exported) == ["model", "image", "crop", "export"]
    assert exported["model"]["detection_min_confidence_percent"] == 42
    assert window.ui.status_bar.currentMessage() == "Settings exported."


def test_import_settings_applies_them_to_the_controls(window, tmp_path, monkeypatch):
    source = tmp_path / "import.json"
    source.write_text(json.dumps({"settings": {"model": {"detection_min_confidence_percent": 33},
                                               "crop": {"padding_percent": 12, "mode": "most-centered", "aspect_ratio": "1:1"}}}))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(source), ""))

    window.ui.import_settings_action.trigger()

    assert window.ui.detection_confidence_slider.value() == 33
    assert window.ui.padding_slider.value() == 12
    assert window.ui.rb_crop_centered_obj.isChecked()
    assert window.ui.crop_ratio_combo_box.currentText() == "1:1"
    assert window.ui.status_bar.currentMessage() == "Settings imported."


def test_import_settings_loads_the_imported_model(window, qtbot, tmp_path, monkeypatch, models_dir, detector_factory):
    (models_dir / "another.onnx").write_bytes(b"model")
    window._refresh_model_list()
    assert window.ui.model_select_combo_box.currentData() == MODEL_FILENAME
    source = tmp_path / "import.json"
    source.write_text(json.dumps({"settings": {"model": {"detection_model": "another.onnx"}}}))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(source), ""))

    window.ui.import_settings_action.trigger()

    assert window.ui.model_select_combo_box.currentData() == "another.onnx"
    # The combo box alone is not enough, the worker has to switch models too
    qtbot.waitUntil(lambda: os.path.basename(detector_factory.created[-1].model_path) == "another.onnx")


def test_import_settings_keeps_the_window_layout(window, tmp_path, monkeypatch):
    window.resize(900, 700)
    window._save_settings()
    window.resize(1000, 800)
    source = tmp_path / "import.json"
    source.write_text(json.dumps({"settings": {"model": {"detection_min_confidence_percent": 33}}}))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(source), ""))

    window.ui.import_settings_action.trigger()

    assert (window.width(), window.height()) == (1000, 800)


@pytest.mark.parametrize("content", ["this is not json", "[]"])
def test_importing_a_file_that_is_not_a_settings_file_reports_an_error(window, tmp_path, monkeypatch, toasts, content):
    source = tmp_path / "import.json"
    source.write_text(content)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(source), ""))
    window.ui.detection_confidence_slider.setValue(42)

    window.ui.import_settings_action.trigger()

    assert toasts[-1][:2] == ("error", "Could not import settings")
    assert window.ui.detection_confidence_slider.value() == 42


def test_cancelled_import_dialog_changes_nothing(window, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: ("", ""))
    window.ui.detection_confidence_slider.setValue(42)

    window.ui.import_settings_action.trigger()

    assert window.ui.detection_confidence_slider.value() == 42


@pytest.mark.parametrize(("answer", "restored"), [
    (QMessageBox.StandardButton.Yes, True),
    (QMessageBox.StandardButton.No, False),
])
def test_reset_settings_restores_the_defaults_only_when_confirmed(window, monkeypatch, settings, answer, restored):
    default_confidence = window.ui.detection_confidence_slider.value()
    default_padding = window.ui.padding_slider.value()
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: answer)
    window.ui.detection_confidence_slider.setValue(11)
    window.ui.padding_slider.setValue(44)
    window.ui.rb_crop_centered_obj.setChecked(True)

    window.ui.reset_settings_action.trigger()

    if restored:
        assert window.ui.detection_confidence_slider.value() == default_confidence
        assert window.ui.padding_slider.value() == default_padding
        assert window.ui.rb_crop_all_detected_objects.isChecked()
        assert settings.detection_min_confidence_percent == default_confidence
    else:
        assert window.ui.detection_confidence_slider.value() == 11
        assert window.ui.padding_slider.value() == 44
        assert window.ui.rb_crop_centered_obj.isChecked()


def test_the_ui_file_agrees_with_the_settings_defaults(qapp):
    # The settings give the defaults, also to a headless export, but the .ui file shows them until the window loads them
    window = QMainWindow()
    ui = Ui_DetectoristAppUI()
    ui.setupUi(window)

    assert ui.detection_confidence_spin_box.value() == Settings.detection_min_confidence_percent.default
    assert ui.taxon_confidence_spin_box.value() == Settings.classification_min_confidence_percent.default
    assert ui.padding_spin_box.value() == Settings.crop_padding_percent.default
    assert ui.cb_comp_cam_exposure.isChecked() is Settings.image_correct_exposure.default
    assert ui.rb_crop_all_detected_objects.isChecked() and Settings.crop_mode.default == CropMode.EACH_OBJECT.value


def test_reset_settings_restores_the_default_aspect_ratio(window, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    window.ui.crop_ratio_combo_box.setCurrentText("4:3 (landscape)")

    window.ui.reset_settings_action.trigger()

    assert window.ui.crop_ratio_combo_box.currentData() == "detection-frame"


def recent_menu_texts(window) -> list[str]:
    return [action.text() for action in window.ui.recent_folders_menu.actions() if not action.isSeparator()]


def test_recent_folders_menu_lists_opened_folders_and_can_be_cleared(window, folder, monkeypatch, settings):
    assert recent_menu_texts(window)[0] == "No Recent Folders"
    make_images(folder, ["a.png"], IMAGE_SIZE)

    open_folder(window, folder, monkeypatch)
    assert recent_menu_texts(window)[0] == contract_user_path(str(folder))

    window.ui.clear_recent_folders_action.trigger()
    assert recent_menu_texts(window)[0] == "No Recent Folders"
    assert settings.recent_folders == []


def test_recent_folder_entry_opens_the_folder(make_window, folder, settings):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    settings.add_recent_folder(str(folder))
    window = make_window()

    window.ui.recent_folders_menu.actions()[0].trigger()

    assert listed(window) == ["a.png"]


def test_welcome_link_opens_the_recent_folder(make_window, folder, settings):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    settings.add_recent_folder(str(folder))
    window = make_window()
    assert str(folder) in window.ui.placeholder_label.text()

    window.ui.placeholder_label.linkActivated.emit(str(folder))

    assert listed(window) == ["a.png"]


def test_recent_folder_that_is_gone_warns_and_keeps_the_loaded_images(make_window, tmp_path, folder, monkeypatch, settings, toasts):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    settings.add_recent_folder(str(tmp_path / "unplugged"))
    window = make_window()
    open_folder(window, folder, monkeypatch)

    # The folder just opened is now first, the missing one second
    window.ui.recent_folders_menu.actions()[1].trigger()

    assert toasts[-1][:2] == ("warning", "Folder not found")
    assert listed(window) == ["a.png"]


def test_removing_the_selected_image_selects_its_neighbour(window, folder, monkeypatch):
    make_images(folder, ["a.png", "b.png", "c.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    select_row(window, 1)

    window.ui.remove_selected_images_from_list_action.trigger()

    assert listed(window) == ["a.png", "c.png"]
    assert window.ui.image_list_view.currentIndex().row() == 1


def test_removing_the_last_image_returns_to_the_welcome_state(window, folder, monkeypatch):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)

    window.ui.remove_selected_images_from_list_action.trigger()

    assert listed(window) == []
    assert "Drop images or a folder with images" in window.ui.placeholder_label.text()
    assert not window.ui.clear_image_list_action.isEnabled()
    assert not window.ui.export_action.isEnabled()


def test_clear_list_returns_to_the_welcome_state(window, folder, monkeypatch):
    make_images(folder, ["a.png", "b.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    assert window.ui.clear_image_list_action.isEnabled()

    window.ui.clear_image_list_action.trigger()

    assert listed(window) == []
    assert "Drop images or a folder with images" in window.ui.placeholder_label.text()
    assert not window.ui.export_action.isEnabled()
    assert not window.ui.remove_selected_images_from_list_action.isEnabled()
    assert object_count(window) == "-"


def test_results_are_only_shown_alongside_an_image(qtbot, window, folder, monkeypatch):
    assert window.ui.results_table.isHidden()

    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: not window.ui.results_table.isHidden())

    window.ui.clear_image_list_action.trigger()

    assert window.ui.results_table.isHidden()


def test_toggling_exposure_correction_after_clear_list_keeps_the_welcome_state(qtbot, window, folder, monkeypatch):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: window.ui.image_view.image is not None)
    window.ui.clear_image_list_action.trigger()

    window.ui.cb_comp_cam_exposure.toggle()

    assert window.ui.image_view.image is None
    assert "Drop images" in window.ui.placeholder_label.text()


def test_zoom_actions_and_indicator_follow_the_shown_image(qtbot, window, folder, monkeypatch):
    zoom_actions = [window.ui.zoom_in_action, window.ui.zoom_out_action, window.ui.zoom_actual_action,
                    window.ui.zoom_fit_action]
    assert not any(action.isEnabled() for action in zoom_actions)
    assert window.ui.zoom_label.isHidden()

    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: window.ui.image_view.image is not None)

    assert all(action.isEnabled() for action in zoom_actions)
    assert not window.ui.zoom_label.isHidden()
    window.ui.zoom_actual_action.trigger()
    assert window.ui.zoom_label.text() == "100%"
    window.ui.zoom_in_action.trigger()
    assert window.ui.zoom_label.text() == "150%"
    window.ui.zoom_fit_action.trigger()
    assert window.ui.image_view.view_transform._fitted

    window.ui.clear_image_list_action.trigger()

    assert not any(action.isEnabled() for action in zoom_actions)
    assert window.ui.zoom_label.isHidden()


def test_copy_filenames_puts_them_on_the_clipboard_in_list_order(window, folder, monkeypatch, toasts):
    make_images(folder, ["a.png", "b.png", "c.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    # Ctrl-clicked from the bottom up
    selection = window.ui.image_list_view.selectionModel()
    selection.select(window.model.index(2), QItemSelectionModel.SelectionFlag.ClearAndSelect)
    selection.select(window.model.index(0), QItemSelectionModel.SelectionFlag.Select)

    window.ui.copy_filenames_to_clipboard_action.trigger()

    assert QApplication.clipboard().text() == "a.png\nc.png"
    assert toasts[-1][:3] == ("success", "Copied to clipboard", "Copied 2 filenames.")


def test_reveal_shows_the_image_in_the_file_manager(window, folder, monkeypatch, spawned):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)

    window.ui.reveal_image_action.trigger()

    # The command differs per platform (open -R, explorer /select, xdg-open
    # on the parent folder), but each one is handed a path inside the folder.
    assert any(os.path.normpath(str(folder)) in argument for argument in spawned[-1])


def labels(window) -> list[str | None]:
    """The label of each detection on the image, None for one the classifier has not named."""
    return [band.detection_style.label for band in bands(window.ui.image_view)]


def open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, detections):
    """Open a folder with one image, select the classifier and wait until the top detection is named."""
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = detections
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) != "-")
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(lambda: labels(window)[0] is not None)


def test_classifier_file_is_offered_apart_from_the_detection_models(species_model, window):
    models, classifiers = window.ui.model_select_combo_box, window.ui.classifier_combo_box

    assert [models.itemData(i) for i in range(models.count())] == [MODEL_FILENAME]
    assert [classifiers.itemData(i) for i in range(classifiers.count())] == [None, species_model]
    assert classifiers.itemText(1) == "Tiny Species"
    # Having one on disk does not switch it on
    assert classifiers.currentIndex() == 0


def test_classifier_the_manifest_does_not_know_is_offered_by_its_folder(models_dir, window):
    # E.g. one copied in by hand. Without a manifest entry it is taken to name every class.
    (models_dir / "classifiers").mkdir()
    (models_dir / "classifiers" / "mine.onnx").write_bytes(b"model")

    window._refresh_model_list()

    models, classifiers = window.ui.model_select_combo_box, window.ui.classifier_combo_box
    assert [models.itemData(i) for i in range(models.count())] == [MODEL_FILENAME]
    assert [classifiers.itemData(i) for i in range(classifiers.count())] == [None, "mine.onnx"]
    assert classifiers.itemText(1) == "mine"


def test_selecting_a_classifier_labels_the_displayed_detections(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FAINT_FISH, CRAB, FISH])

    # Above the confidence only, the highest scoring first
    assert classifier_factory.classified == [[FISH.box, CRAB.box]]
    assert classifier_factory.created[0].model_path == os.path.join(window.models_dir, "classifiers", species_model)
    # The species scores 0.44, below the default taxon confidence of 0.70
    assert labels(window) == ["Amphiprion"] * 2


def test_taxon_confidence_restyles_the_names_without_a_new_inference(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH])

    window.ui.taxon_confidence_spin_box.setValue(40)

    assert labels(window) == ["A. ocellaris"]
    assert len(classifier_factory.classified) == 1


def test_lowering_the_confidence_names_the_detections_it_reveals(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH, FAINT_FISH])
    assert labels(window)[1:] == []

    window.ui.detection_confidence_spin_box.setValue(10)

    qtbot.waitUntil(lambda: len(labels(window)) == 2 and labels(window)[1] is not None)
    assert classifier_factory.classified == [[FISH.box], [FAINT_FISH.box]]


def test_dragging_the_confidence_asks_for_names_once(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH, FAINT_FISH])
    for value in (40, 30, 20, 10):
        window.ui.detection_confidence_slider.setValue(value)

    qtbot.waitUntil(lambda: len(labels(window)) == 2 and labels(window)[1] is not None)
    # The faint fish is named once, not once per step of the drag
    assert classifier_factory.classified == [[FISH.box], [FAINT_FISH.box]]


def test_deselecting_the_classifier_shows_the_detector_class_again(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH])

    window.ui.classifier_combo_box.setCurrentIndex(0)

    qtbot.waitUntil(lambda: labels(window) == [None])


# Named down to the species at the default taxon confidence of 0.70, unlike TAXONOMY
CRAB_SPECIES = Taxonomy(RankedName("Pomacentridae", 0.9), RankedName("Amphiprion", 0.8), RankedName("Amphiprion_clarkii", 0.72))


def open_for_best_classification(qtbot, window, folder, monkeypatch, detector_factory, classifier_factory, crab=CRAB):
    """
    Open an image of FISH, named to the genus only, and of crab, named to the
    species, with the best classification crop mode. The crop equals the box.
    """
    classifier_factory.taxonomy_by_box = {crab.box: CRAB_SPECIES}
    window.ui.padding_slider.setValue(0)
    window.ui.crop_ratio_combo_box.setCurrentText("Same as detection frame")
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH, crab])
    window.ui.rb_crop_best_classification.setChecked(True)


def test_best_classification_crop_band_frames_the_deepest_named_detection(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_for_best_classification(qtbot, window, folder, monkeypatch, detector_factory, classifier_factory)

    # FISH is the more confident detection and scores higher at the genus
    assert crop_rects(window.ui.image_view) == [QRect(*CRAB.box)]


def test_best_classification_crop_band_frames_a_detection_reaching_past_the_image_edge(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    # The detector does not clamp its boxes, and the names are keyed by the box it returned
    edge_crab = CRAB._replace(box=(150, 50, 60, 40))
    open_for_best_classification(qtbot, window, folder, monkeypatch, detector_factory, classifier_factory, edge_crab)

    # Moved back inside the image, as the export would crop it
    assert crop_rects(window.ui.image_view) == [QRect(140, 50, 60, 40)]


def test_best_classification_crop_band_follows_the_taxon_confidence(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_for_best_classification(qtbot, window, folder, monkeypatch, detector_factory, classifier_factory)

    # Neither species counts any more, and FISH's genus scores higher
    window.ui.taxon_confidence_spin_box.setValue(75)

    assert crop_rects(window.ui.image_view) == [QRect(*FISH.box)]


def test_best_classification_crop_band_waits_for_the_names(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_for_best_classification(qtbot, window, folder, monkeypatch, detector_factory, classifier_factory)
    taxonomy_by_box = window._taxonomy_by_box

    window.handle_detection_complete(window.current_image_path, [FISH, CRAB], 1.0)

    assert not crop_rects(window.ui.image_view)
    # The detection boxes stay
    assert len(bands(window.ui.image_view)) == 2

    window.handle_classification_complete(window.current_image_path, taxonomy_by_box, 1.0)

    assert crop_rects(window.ui.image_view) == [QRect(*CRAB.box)]


def pending_bands(window) -> list[bool]:
    return [band.pending for band in bands(window.ui.image_view)]


def family_cells(window) -> list[str]:
    table = window.ui.results_table
    return [table.topLevelItem(i).text(2) for i in range(table.topLevelItemCount())]


def test_detections_awaiting_their_names_are_dashed_and_listed_as_pending(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH, CRAB])
    taxonomy_by_box = window._taxonomy_by_box
    # The crab is out of the classifier's reach, so no name is coming for it
    monkeypatch.setattr(window._model_downloader, "classifies", lambda filename: ["Fish"])

    window.handle_detection_complete(window.current_image_path, [FISH, CRAB], 1.0)

    assert pending_bands(window) == [True, False]
    assert family_cells(window) == ["...", ""]
    qtbot.waitUntil(lambda: window.ui.status_bar.currentMessage() == "Classifying 1 object...")
    assert not window.ui.busy_bar.isHidden()

    window.handle_classification_complete(window.current_image_path, taxonomy_by_box, 1.0)

    assert pending_bands(window) == [False, False]
    assert window.ui.status_bar.currentMessage() == "a.png"
    assert window.ui.busy_bar.isHidden()


def test_lowering_the_confidence_dashes_only_the_detections_it_reveals(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH, FAINT_FISH])
    # Held back, so the revealed detection stays unnamed
    monkeypatch.setattr(window.pipeline, "show", lambda request: None)

    window.ui.detection_confidence_spin_box.setValue(10)

    assert pending_bands(window) == [False, True]


def test_a_cached_image_shows_no_activity(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png", "b.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: window.ui.status_bar.currentMessage() == "a.png")
    select_row(window, 1)
    qtbot.waitUntil(lambda: window.ui.status_bar.currentMessage() == "b.png")

    # a.png is served from the Pipeline's cache within the same call
    select_row(window, 0)

    assert window.ui.status_bar.currentMessage() == "a.png"
    assert window.ui.busy_bar.isHidden()
    qtbot.wait(300)
    assert window.ui.busy_bar.isHidden()


def test_best_classification_crop_band_falls_back_when_the_classifier_fails_to_load(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [CRAB, FISH]
    window.ui.padding_slider.setValue(0)
    window.ui.crop_ratio_combo_box.setCurrentText("Same as detection frame")
    classifier_factory.error = OSError("not a classifier")
    window.ui.classifier_combo_box.setCurrentIndex(1)
    window.ui.rb_crop_best_classification.setChecked(True)

    open_folder(window, folder, monkeypatch)

    qtbot.waitUntil(lambda: crop_rects(window.ui.image_view) == [QRect(*FISH.box)])


def test_best_classification_crop_band_without_a_classifier_frames_the_most_confident_detection(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_for_best_classification(qtbot, window, folder, monkeypatch, detector_factory, classifier_factory)

    window.ui.classifier_combo_box.setCurrentIndex(0)

    # The choice survives for when a classifier is picked again
    assert window.ui.rb_crop_best_classification.isChecked()
    assert crop_rects(window.ui.image_view) == [QRect(*FISH.box)]


def border_rgb(window) -> list[tuple[int, ...]]:
    return [(band.color.red(), band.color.green(), band.color.blue()) for band in bands(window.ui.image_view)]


def test_a_classifier_colors_the_detections_by_family_and_labels_them(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    toggle_labels = window.ui.toggle_labels_action
    assert not toggle_labels.isEnabled()

    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH])

    # The only family in the image takes the first palette color
    assert border_rgb(window) == [MASK_COLORS[0]]
    assert toggle_labels.isEnabled()
    toggle_labels.trigger()
    assert not window.ui.image_view._detections._labels_visible

    window.ui.classifier_combo_box.setCurrentIndex(0)

    qtbot.waitUntil(lambda: labels(window) == [None])
    assert border_rgb(window) == [DETECTION_BORDER_COLOR_RGB]
    assert not toggle_labels.isEnabled()


def test_results_list_each_detection_with_its_deepest_identified_rank(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [CRAB, FISH])

    # The highest score first, down to the deepest rank at or above the taxon confidence
    assert result_rows(window) == [["Fish", "0.90", "Pomacentridae", "0.99", "Amphiprion", "0.97"],
                                   ["Crab", "0.80", "Pomacentridae", "0.99", "Amphiprion", "0.97"]]

    window.ui.taxon_confidence_spin_box.setValue(40)

    assert result_rows(window)[0] == ["Fish", "0.90", "Pomacentridae", "0.99", "Amphiprion", "0.97",
                                      "Amphiprion ocellaris", "0.44"]

    window.ui.taxon_confidence_spin_box.setValue(100)

    assert result_rows(window)[0] == ["Fish", "0.90", "Unidentified"]


def test_results_summary_gives_the_detections_and_classifications_with_their_times(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [CRAB, FISH])
    window._last_load_time_ms = 150.0
    window._last_detection_time_ms = 220.0

    window.handle_classification_complete(window.current_image_path, window._taxonomy_by_box, 430.0)

    assert (window.ui.results_summary_label.text()
            == "Image loaded (150 ms), 2 objects detected (220 ms), 2 of them classified (430 ms).")

    # Only the shown detections are counted, the time stays that of every name of the image
    window.ui.class_filter_combo_box.setCurrentText("Fish")

    assert (window.ui.results_summary_label.text()
            == "Image loaded (150 ms), 1 object detected (220 ms), 1 of them classified (430 ms).")


def test_results_summary_gives_the_load_time_before_the_detections(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH]
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")
    image = window.ui.image_view.image
    window._detected = False

    window.handle_image_loaded(window.current_image_path, image, image.display_rgb_8bit(False), 1234.0)

    assert window.ui.results_summary_label.text() == "Image loaded (1234 ms)."


def test_rebuilding_the_display_updates_the_load_time_and_keeps_the_detections(qtbot, window, folder, monkeypatch, detector_factory):
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH]
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")
    window._last_detection_time_ms = 220.0
    image = window.ui.image_view.image

    window.handle_image_loaded(window.current_image_path, image, image.display_rgb_8bit(True), 90.0)

    assert window.ui.results_summary_label.text() == "Image loaded (90 ms), 1 object detected (220 ms)."


def test_hovering_a_detection_tints_its_result_row(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [CRAB, FISH])
    table = window.ui.results_table

    def tinted():
        return [table.topLevelItem(i).data(0, Qt.ItemDataRole.BackgroundRole) is not None
                for i in range(table.topLevelItemCount())]

    window.ui.image_view.detection_hovered.emit(CRAB.box)
    assert tinted() == [False, True]

    window.ui.image_view.detection_hovered.emit(None)
    assert tinted() == [False, False]

    # Rebuilds the rows
    window.ui.image_view.detection_hovered.emit(CRAB.box)
    window.ui.taxon_confidence_spin_box.setValue(40)
    assert tinted() == [False, True]


def test_hovering_a_detection_or_refreshing_the_results_keeps_the_table_scrolled(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    fish = [Detection((10 * i, 10, 5, 5), 0.9 - i / 100, "Fish") for i in range(15)]
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, fish)
    table = window.ui.results_table
    # Shown and short, so the rows need a scroll bar
    table.setFixedHeight(80)
    window.show()
    qtbot.waitUntil(lambda: table.verticalScrollBar().maximum() > 0)
    scroll_bar = table.verticalScrollBar()
    scroll_bar.setValue(scroll_bar.maximum())

    # The first row is scrolled out of view
    window.ui.image_view.detection_hovered.emit(fish[0].box)
    assert scroll_bar.value() == scroll_bar.maximum()

    window.ui.taxon_confidence_spin_box.setValue(40)
    assert scroll_bar.value() == scroll_bar.maximum()


def test_hovering_a_detection_keeps_the_order_of_a_sorted_table(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [CRAB, FISH])
    table = window.ui.results_table
    # Both share the family, so the tie keeps the highest score first
    table.sortByColumn(2, Qt.SortOrder.AscendingOrder)
    assert [row[0] for row in result_rows(window)] == ["Fish", "Crab"]

    for box in (CRAB.box, FISH.box, None, CRAB.box):
        window.ui.image_view.detection_hovered.emit(box)
        assert [row[0] for row in result_rows(window)] == ["Fish", "Crab"]

    table.sortByColumn(2, Qt.SortOrder.DescendingOrder)
    assert [row[0] for row in result_rows(window)] == ["Fish", "Crab"]


def test_hovering_a_result_row_highlights_its_detection_across_a_refresh(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [CRAB, FISH])
    table = window.ui.results_table
    viewport = table.viewport()

    # Sent directly, as a window that is not shown on screen gets no mouse events
    point = QPointF(table.visualItemRect(table.topLevelItem(1)).center())
    QApplication.sendEvent(viewport, QMouseEvent(QEvent.Type.MouseMove, point, point, Qt.MouseButton.NoButton,
                                                 Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    assert highlighted_boxes(window.ui.image_view) == [CRAB.box]

    # Rebuilds the rows and the boxes
    window.ui.taxon_confidence_spin_box.setValue(40)
    assert highlighted_boxes(window.ui.image_view) == [CRAB.box]

    QApplication.sendEvent(viewport, QEvent(QEvent.Type.Leave))
    assert highlighted_boxes(window.ui.image_view) == []


def test_a_row_moving_under_a_resting_mouse_highlights_its_detection(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [CRAB, FISH])
    table = window.ui.results_table

    point = QPointF(table.visualItemRect(table.topLevelItem(0)).center())
    QApplication.sendEvent(table.viewport(), QMouseEvent(QEvent.Type.MouseMove, point, point, Qt.MouseButton.NoButton,
                                                         Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    assert highlighted_boxes(window.ui.image_view) == [FISH.box]

    # The Fish row goes, so the Crab row moves up under the mouse
    window.ui.class_filter_combo_box.setCurrentText("Crab")

    assert highlighted_boxes(window.ui.image_view) == [CRAB.box]


def test_classifier_settings_and_columns_are_set_aside_without_a_classifier(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    assert not window.ui.taxon_confidence_slider.isEnabled()

    open_with_classifier(qtbot, window, folder, monkeypatch, detector_factory, [FISH])
    assert window.ui.taxon_confidence_slider.isEnabled()

    window.ui.classifier_combo_box.setCurrentIndex(0)

    assert not window.ui.taxon_confidence_slider.isEnabled()
    qtbot.waitUntil(lambda: result_rows(window) == [["Fish", "0.90"]])
    table = window.ui.results_table
    # Only the detector's class and confidence
    assert [table.isColumnHidden(c) for c in range(table.columnCount())] == [False, False] + [True] * 7


def test_classifier_that_fails_to_load_is_reported(qtbot, species_model, window, classifier_factory, toasts):
    classifier_factory.error = OSError("not a classifier")

    window.ui.classifier_combo_box.setCurrentIndex(1)

    qtbot.waitUntil(lambda: len(toasts) == 1)
    assert toasts[0][:3] == ("error", "Classifier error", "Error loading classifier: not a classifier")


def test_export_goes_without_a_classifier_that_failed_to_load(qtbot, species_model, window, folder, monkeypatch,
                                                              detector_factory, classifier_factory, toasts):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    classifier_factory.error = OSError("not a classifier")
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(lambda: len(toasts) == 1)

    export(window)

    assert sorted(path.name for path in output.iterdir()) == sorted(
        ["Fish_a_crop_1.png", DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME])
    exported = json.loads((output / SETTINGS_JSON_NAME).read_text())["settings"]
    assert exported["model"]["classification_model"] is None
    # Still the choice for the next start
    assert window.settings.classification_model == species_model


def test_export_with_a_classifier_writes_the_classification_csv(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    window.ui.classifier_combo_box.setCurrentIndex(1)
    window.ui.taxon_confidence_spin_box.setValue(50)

    export(window)

    with open(output / CLASSIFICATION_CSV_NAME, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    # Only a.png has a detection. The species scores below the taxon confidence
    assert [row[0] for row in rows[1:]] == ["a.png"]
    assert rows[1][8:] == ["Pomacentridae", "0.99", "Amphiprion", "0.97", "", "", ""]
    with open(output / DETECTIONS_CSV_NAME, newline="", encoding="utf-8-sig") as f:
        assert len(next(csv.reader(f))) == 5


def test_export_shares_the_classifier_of_the_worker(qtbot, species_model, window, folder, monkeypatch, detector_factory, classifier_factory):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    window.ui.classifier_combo_box.setCurrentIndex(1)

    export(window)

    assert len(classifier_factory.created) == 1


def test_classifier_and_taxon_confidence_are_restored_by_a_new_window(qtbot, species_model, make_window, settings):
    window = make_window()
    window.ui.classifier_combo_box.setCurrentIndex(1)
    window.ui.taxon_confidence_spin_box.setValue(30)
    window.close()

    restored = make_window()

    assert restored.ui.classifier_combo_box.currentData() == species_model
    assert restored.ui.taxon_confidence_slider.value() == 30


def test_saved_classifier_that_is_gone_leaves_none_selected(make_window, settings):
    settings.classification_model = "deleted-classifier.onnx"

    window = make_window()

    assert window.ui.classifier_combo_box.currentData() is None


def test_reset_settings_deselects_the_classifier(species_model, window, monkeypatch):
    window.ui.classifier_combo_box.setCurrentIndex(1)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)

    window.ui.reset_settings_action.trigger()

    assert window.ui.classifier_combo_box.currentData() is None


def set_classifies(models_dir, patterns):
    """Rewrite the classifier manifest so its classifier names only detections of the given class patterns."""
    manifest_path = models_dir / "classifiers" / "models.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest:
        entry["classifies"] = patterns
    manifest_path.write_text(json.dumps(manifest))


def classifier_items(window) -> list[Any]:
    combo = window.ui.classifier_combo_box
    return [combo.itemData(i) for i in range(combo.count())]


@pytest.fixture
def bee_model(models_dir, detector_factory) -> str:
    """Adds a second detection model, one that reports bees. Returns the filename."""
    filename = "bee.onnx"
    (models_dir / filename).write_bytes(b"model")
    detector_factory.class_names_by_model[filename] = {1: "Apoidea"}
    return filename


def select_model(qtbot, window, filename, class_name):
    """Select a detection model and wait until it reported its classes."""
    combo = window.ui.model_select_combo_box
    combo.setCurrentIndex(combo.findData(filename))
    qtbot.waitUntil(lambda: window.ui.class_filter_combo_box.findText(class_name) >= 0)


def test_classifier_for_other_classes_is_not_offered(species_model, models_dir, make_window):
    set_classifies(models_dir, ["Apoidea"])

    window = make_window()

    assert classifier_items(window) == [None]
    assert not window.ui.classifier_combo_box.isEnabled()


def test_classifier_is_offered_when_a_pattern_matches_one_of_the_classes(species_model, models_dir, make_window):
    set_classifies(models_dir, ["Apoidea", "Fi*"])

    window = make_window()

    assert classifier_items(window) == [None, species_model]
    assert window.ui.classifier_combo_box.isEnabled()


def test_classifier_is_set_aside_for_a_model_it_does_not_apply_to_and_comes_back(qtbot, species_model, bee_model, models_dir, make_window, settings, classifier_factory):
    set_classifies(models_dir, ["Fish*"])
    window = make_window()
    select_model(qtbot, window, MODEL_FILENAME, "Fish")
    window.ui.classifier_combo_box.setCurrentIndex(1)

    select_model(qtbot, window, bee_model, "Apoidea")
    assert classifier_items(window) == [None]

    select_model(qtbot, window, MODEL_FILENAME, "Fish")
    assert window.ui.classifier_combo_box.currentData() == species_model
    qtbot.waitUntil(lambda: len(classifier_factory.created) == 2)

    # Closing while it is set aside still saves it as the choice
    select_model(qtbot, window, bee_model, "Apoidea")
    window.close()
    assert settings.classification_model == species_model


def test_choosing_no_classifier_is_remembered_across_models(qtbot, species_model, bee_model, models_dir, make_window):
    set_classifies(models_dir, ["Fish*"])
    window = make_window()
    select_model(qtbot, window, MODEL_FILENAME, "Fish")
    window.ui.classifier_combo_box.setCurrentIndex(1)
    window.ui.classifier_combo_box.setCurrentIndex(0)

    select_model(qtbot, window, bee_model, "Apoidea")
    select_model(qtbot, window, MODEL_FILENAME, "Fish")

    assert window.ui.classifier_combo_box.currentIndex() == 0


def test_export_without_crop_copies_the_whole_images(qtbot, window, folder, monkeypatch, detector_factory):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, image_files=ImageFiles.WHOLE, require=Require.NONE)

    assert sorted(path.name for path in output.glob("*.png")) == ["Fish_a.png", "no-detection_b.png"]


def test_export_without_image_files_writes_only_the_csv_and_settings(qtbot, window, folder, monkeypatch,
                                                                     detector_factory, toasts):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, image_files=ImageFiles.NONE, require=Require.DETECTION)

    assert sorted(path.name for path in output.iterdir()) == [DETECTIONS_CSV_NAME, SETTINGS_JSON_NAME]
    assert toasts[-1][:3] == ("success", "Detectorist", "Exported 2 images.")


def test_export_without_csv_files_remembers_the_choice(qtbot, window, folder, monkeypatch, detector_factory, settings):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, write_csv=False)

    assert sorted(path.name for path in output.iterdir()) == ["Fish_a_crop_1.png", SETTINGS_JSON_NAME]
    assert settings.export_write_csv is False
    recorded = json.loads((output / SETTINGS_JSON_NAME).read_text())["settings"]["export"]
    assert recorded["write_csv"] is False


def test_export_without_a_prefix_keeps_the_names(qtbot, window, folder, monkeypatch, detector_factory):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, prefix=(False, False), require=Require.NONE)

    assert sorted(path.name for path in output.glob("*.png")) == ["a_crop_1.png", "b.png"]


def test_export_into_another_folder_writes_everything_there(qtbot, window, folder, tmp_path, monkeypatch, detector_factory):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    target = tmp_path / "elsewhere"
    target.mkdir()

    export(window, output_dir=target)

    assert (target / "Fish_a_crop_1.png").is_file()
    assert (target / DETECTIONS_CSV_NAME).is_file()
    assert (target / SETTINGS_JSON_NAME).is_file()
    assert not output.exists()


def test_cancelling_the_export_dialog_writes_nothing(qtbot, window, folder, monkeypatch, detector_factory):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, cancel=True)

    assert not output.exists()


def test_a_closed_export_dialog_is_deleted(qtbot, window, folder, monkeypatch, detector_factory):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, cancel=True)

    qtbot.waitUntil(lambda: not window.findChildren(ExportDialog))


def test_a_download_finishing_behind_the_export_dialog_changes_the_models_after_the_export(
        qtbot, models_dir, make_window, folder, monkeypatch, detector_factory, settings):
    settings.classification_model = "tiny-classify.onnx"  # chosen, but not installed
    window = make_window()
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    answer = ExportDialog.exec

    def exec_while_a_download_finishes(dialog):
        (models_dir / "classifiers").mkdir()
        shutil.copy(CLASSIFY_MODEL, models_dir / "classifiers" / "tiny-classify.onnx")
        window._model_downloader.download_finished.emit("tiny-classify.onnx")
        return answer(dialog)

    monkeypatch.setattr(ExportDialog, "exec", exec_while_a_download_finishes)
    export(window)

    exported = json.loads((output / SETTINGS_JSON_NAME).read_text())["settings"]
    assert exported["model"]["classification_model"] is None
    assert not (output / CLASSIFICATION_CSV_NAME).exists()
    assert window.ui.classifier_combo_box.currentData() == "tiny-classify.onnx"


def test_export_waits_for_the_detection_model_to_load(qtbot, make_window, folder, monkeypatch, detector_factory):
    release = threading.Event()

    def load_when_released(path):
        release.wait(10)
        return detector_factory(path)

    window = make_window(detector_factory=load_when_released, wait_for_model=False)
    make_images(folder, ["a.png"], IMAGE_SIZE)
    try:
        open_folder(window, folder, monkeypatch)
        assert not window.ui.export_action.isEnabled()
    finally:
        release.set()

    qtbot.waitUntil(window.ui.export_action.isEnabled)


def test_an_export_dialog_that_fails_to_open_leaves_the_actions_enabled(
        qtbot, window, folder, monkeypatch, detector_factory):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    def fail(_dialog):
        raise RuntimeError("no dialog")

    monkeypatch.setattr(ExportDialog, "exec", fail)
    with pytest.raises(RuntimeError, match="no dialog"):
        window.export_with_dialog()

    assert window.ui.export_action.isEnabled()
    assert window.ui.open_folder_action.isEnabled()


def test_export_choices_are_remembered_for_the_next_export(qtbot, window, folder, monkeypatch, detector_factory, settings):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    export(window, image_files=ImageFiles.NONE, prefix=(False, False))

    export(window)

    options = OPENED_DIALOGS[-1].options()
    assert (options.image_files, options.name_prefix) == (ImageFiles.NONE, NamePrefix.NONE)
    assert (settings.export_image_files, settings.export_name_prefix) == (ImageFiles.NONE, NamePrefix.NONE)


def test_export_starts_with_taxa_only(qtbot, species_model, window, folder, monkeypatch, detector_factory):
    open_two_images_with_classifier(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, cancel=True)

    options = OPENED_DIALOGS[-1].options()
    assert options.name_prefix is NamePrefix.TAXA


def test_export_dialog_previews_the_shown_image(qtbot, window, folder, monkeypatch, detector_factory):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, cancel=True)

    tree = OPENED_DIALOGS[-1].ui.preview_tree
    for text in ("Fish_a_crop_1.png", DETECTIONS_CSV_NAME):
        assert tree.findItems(text, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive)


def preview_has(text) -> bool:
    tree = OPENED_DIALOGS[-1].ui.preview_tree
    return bool(tree.findItems(text, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive))


def test_export_dialog_counts_the_images_until_the_shown_one_is_detected(
        qtbot, make_window, folder, monkeypatch, detector_factory):
    release = threading.Event()
    detector_factory.on_detect = lambda _name: release.wait(10)
    window = make_window()
    make_images(folder, ["a.png"], IMAGE_SIZE)
    detector_factory.detections_by_file["a.png"] = [FISH]
    try:
        open_folder(window, folder, monkeypatch)
        qtbot.waitUntil(lambda: window.ui.image_view.image is not None)
        export(window, cancel=True)
        assert preview_has("1 image")
    finally:
        release.set()


def test_export_dialog_counts_the_images_until_the_shown_one_is_named(
        qtbot, species_model, make_window, folder, monkeypatch, detector_factory):
    release = threading.Event()
    classifier = FakeClassifier()
    monkeypatch.setattr(classifier, "on_classify", lambda: release.wait(10))
    window = make_window(classifier_factory=lambda *_args: classifier)
    try:
        open_two_images_with_classifier(qtbot, window, folder, monkeypatch, detector_factory)
        export(window, cancel=True)
        assert preview_has("2 images")
    finally:
        release.set()

    qtbot.waitUntil(lambda: not window._pending_boxes())
    export(window, cancel=True)
    assert preview_has("Pomacentridae_Amphiprion_ocellaris_a_crop_1.png")


def test_export_crops_with_the_crop_frames_hidden(qtbot, window, folder, monkeypatch, detector_factory):
    output = open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    window.ui.toggle_crop_frames_action.setChecked(False)

    export(window, image_files=ImageFiles.CROPS)

    assert (output / "Fish_a_crop_1.png").is_file()
    summary = OPENED_DIALOGS[-1].ui.crop_summary_label.text()
    assert summary == f"Each object individually, {window.ui.crop_ratio_combo_box.currentText()}, 0% padding"


def test_export_dialog_names_the_model_and_confidence(qtbot, window, folder, monkeypatch, detector_factory):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)

    export(window, cancel=True)

    summary = OPENED_DIALOGS[-1].ui.detection_summary_label.text()
    assert summary == f"{window.ui.model_select_combo_box.currentText()}, \u2265\N{NO-BREAK SPACE}50%"


def test_export_waits_for_the_classifier_and_records_the_species_it_knows(
        qtbot, species_model, make_window, folder, monkeypatch, detector_factory, settings):
    settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris", "Scarus_iseri")}
    release = threading.Event()

    def load_when_released(*_args):
        release.wait(10)
        return FakeClassifier()

    window = make_window(classifier_factory=load_when_released)
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    window.ui.classifier_combo_box.setCurrentIndex(1)
    try:
        assert not window.ui.export_action.isEnabled()
    finally:
        release.set()

    export(window)

    detector_line, classifier_line = OPENED_DIALOGS[-1].ui.detection_summary_label.text().split("\n")
    assert detector_line.startswith(window.ui.model_select_combo_box.currentText())
    assert classifier_line.startswith(window.ui.classifier_combo_box.currentText())
    assert classifier_line.endswith(", 1 species listed")
    exported = json.loads((folder / "processed" / SETTINGS_JSON_NAME).read_text())["settings"]
    assert exported["model"]["classification_species_lists"][species_model]["species"] == ["Amphiprion_ocellaris"]


@pytest.mark.parametrize(("widget", "setting"), [
    ("detection_confidence_slider", Settings.detection_min_confidence_percent),
    ("detection_confidence_spin_box", Settings.detection_min_confidence_percent),
    ("taxon_confidence_slider", Settings.classification_min_confidence_percent),
    ("taxon_confidence_spin_box", Settings.classification_min_confidence_percent),
    ("padding_slider", Settings.crop_padding_percent),
    ("padding_spin_box", Settings.crop_padding_percent),
])
def test_percentages_can_be_set_as_far_as_the_settings_allow(window, widget, setting):
    control = getattr(window.ui, widget)
    assert (control.minimum(), control.maximum()) == (setting.low, setting.high)


def test_actions_use_the_platform_shortcuts(window):
    assert window.ui.open_images_action.shortcuts() == QKeySequence.keyBindings(QKeySequence.StandardKey.Open)
    assert window.ui.copy_filenames_to_clipboard_action.shortcuts() == QKeySequence.keyBindings(QKeySequence.StandardKey.Copy)
    assert window.ui.quit_action.shortcuts() == QKeySequence.keyBindings(QKeySequence.StandardKey.Quit)
    assert [key.toString() for key in window.ui.remove_selected_images_from_list_action.shortcuts()] == ["Del", "Backspace"]
    assert window.ui.reveal_image_action.shortcut().toString() == "Ctrl+R"
    assert window.ui.manage_models_action.shortcut().toString() == "Ctrl+Shift+M"
    assert window.ui.shortcuts_action.shortcuts() == [
        QKeySequence("Ctrl+/"), *QKeySequence.keyBindings(QKeySequence.StandardKey.HelpContents)]
    assert window.ui.zoom_out_action.shortcuts() == QKeySequence.keyBindings(QKeySequence.StandardKey.ZoomOut)
    assert QKeySequence("Ctrl+=") in window.ui.zoom_in_action.shortcuts()
    assert window.ui.zoom_fit_action.shortcut().toString() == "Ctrl+0"


def test_export_dialog_names_the_class_filter(qtbot, window, folder, monkeypatch, detector_factory):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    export(window, cancel=True)
    assert OPENED_DIALOGS[-1].ui.class_filter_label.isHidden()

    window.ui.class_filter_combo_box.setCurrentText("Fish")
    export(window, cancel=True)

    assert not OPENED_DIALOGS[-1].ui.class_filter_label.isHidden()
    assert OPENED_DIALOGS[-1].ui.class_filter_label.text() == "Only Fish detections (Show filter)"


def test_best_classification_needs_a_classifier(species_model, window):
    assert not window.ui.rb_crop_best_classification.isEnabled()

    window.ui.classifier_combo_box.setCurrentIndex(1)
    assert window.ui.rb_crop_best_classification.isEnabled()

    window.ui.classifier_combo_box.setCurrentIndex(0)
    assert not window.ui.rb_crop_best_classification.isEnabled()


def test_the_settings_file_of_an_export_names_only_what_it_used(qtbot, species_model, bee_model, models_dir, make_window,
                                                                 folder, monkeypatch, settings):
    set_classifies(models_dir, ["Fish*"])
    window = make_window()
    select_model(qtbot, window, MODEL_FILENAME, "Fish")
    window.ui.classifier_combo_box.setCurrentIndex(1)
    window.ui.class_filter_combo_box.setCurrentText("Fish")
    # The bee model sets both aside: it detects no fish
    select_model(qtbot, window, bee_model, "Apoidea")
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)

    export(window)

    exported = json.loads((folder / "processed" / SETTINGS_JSON_NAME).read_text())["settings"]
    assert exported["model"]["classification_model"] is None
    assert exported["export"]["detection_class"] is None
    # Both are still the choice for a model they apply to
    assert (settings.classification_model, settings.export_detection_class) == (species_model, "Fish")


def test_closing_the_window_during_an_export_cancels_it_quietly(qtbot, window, folder, monkeypatch, detector_factory, toasts):
    open_two_images(qtbot, window, folder, monkeypatch, detector_factory)
    during_export(window, lambda index: index == 0 and window.close())

    export(window)

    assert window.ui.status_bar.currentMessage() == "Export cancelled."
    assert [toast for toast in toasts if toast[0] == "error"] == []


def species_list(*species: str, on: bool = True) -> dict[str, Any]:
    """One entry of the classification_species_lists setting."""
    return {"species": list(species), "on": on}


def list_fit_column(window) -> int:
    return window.ui.results_table.columnCount() - 1


def test_the_species_list_button_needs_a_loaded_classifier(qtbot, species_model, window):
    assert not window.ui.species_list_button.isEnabled()

    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    window.ui.classifier_combo_box.setCurrentIndex(0)

    assert not window.ui.species_list_button.isEnabled()


def test_a_closed_species_list_dialog_is_deleted(qtbot, species_model, window, monkeypatch):
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    opened = []
    monkeypatch.setattr(SpeciesListDialog, "exec", lambda dialog: opened.append(dialog) or QDialog.DialogCode.Rejected)

    window.ui.species_list_button.click()

    assert opened
    qtbot.waitUntil(lambda: not window.findChildren(SpeciesListDialog))


def test_a_closed_manage_models_dialog_is_deleted(qtbot, window, monkeypatch):
    opened = []
    monkeypatch.setattr(window._model_downloader, "fetch_manifest", lambda: None)
    monkeypatch.setattr(ManageModelsDialog, "exec", lambda dialog: opened.append(dialog) or dialog.done(0))

    window.show_manage_models_dialog()

    assert opened
    qtbot.waitUntil(lambda: not window.findChildren(ManageModelsDialog))


def test_a_species_list_from_the_dialog_is_saved_and_names_from_the_list(qtbot, species_model, window, folder,
                                                                         monkeypatch, detector_factory, settings):
    open_two_images_with_classifier(qtbot, window, folder, monkeypatch, detector_factory)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    table = window.ui.results_table
    assert table.isColumnHidden(list_fit_column(window))

    def check_ocellaris(dialog):
        dialog.ui.species_tree.topLevelItem(0).child(0).child(1).setCheckState(0, Qt.CheckState.Checked)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(species_list_controls.SpeciesListDialog, "exec", check_ocellaris)
    window.ui.species_list_button.click()
    qtbot.waitUntil(lambda: table.topLevelItemCount() == 1 and table.topLevelItem(0).text(list_fit_column(window)) != "")

    assert settings.classification_species_lists == {species_model: species_list("Amphiprion_ocellaris")}
    assert not table.isColumnHidden(list_fit_column(window))
    assert table.topLevelItem(0).text(list_fit_column(window)) == "0.50"


def test_species_the_classifier_does_not_know_are_removed_and_reported(qtbot, species_model, make_window, settings,
                                                                       toasts):
    settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris", "Scarus_iseri")}
    window = make_window()

    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)

    assert settings.classification_species_lists == {species_model: species_list("Amphiprion_ocellaris")}
    [(kind, _title, text, _kwargs)] = toasts
    assert kind == "warning"
    assert "Scarus iseri" in text
    assert "now empty" not in text


def test_a_species_list_left_empty_by_unknown_species_says_so(qtbot, species_model, make_window, settings, toasts):
    settings.classification_species_lists = {species_model: species_list("Scarus_iseri")}
    window = make_window()

    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)

    assert settings.classification_species_lists is None
    assert "now empty, so the classifier names any species" in toasts[0][2]
    assert window.ui.results_table.isColumnHidden(list_fit_column(window))


def test_the_species_list_of_a_superseded_classifier_moves_to_its_successor(qtbot, species_model, make_window,
                                                                            settings, models_dir):
    (models_dir / "classifiers" / "models.json").write_text(json.dumps([{
        "name": "Tiny Species", "url": f"https://example.invalid/{species_model}", "size_mb": 1,
        "release_date": "2026-01-01", "supersedes": ["tiny-classify-v0.onnx"],
    }]))
    settings.classification_species_lists = {"tiny-classify-v0.onnx": species_list("Amphiprion_ocellaris", on=False)}
    window = make_window()

    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)

    assert settings.classification_species_lists == {species_model: species_list("Amphiprion_ocellaris", on=False)}
    assert not window.ui.species_list_check_box.isChecked()


def test_importing_settings_applies_the_species_list_of_the_loaded_classifier(qtbot, species_model, window,
                                                                              monkeypatch, tmp_path, classifier_factory):
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    window.settings.classification_model = species_model
    window.settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris")}
    import_path = tmp_path / "import.json"
    window.settings.export_to_file(import_path)
    window.settings.classification_species_lists = None
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(import_path), ""))

    window.ui.import_settings_action.trigger()

    assert window.pipeline.species == {"Amphiprion_ocellaris"}
    assert not window.ui.results_table.isColumnHidden(list_fit_column(window))
    assert len(classifier_factory.created) == 1


def test_a_species_list_for_an_image_with_nothing_to_name_leaves_nothing_pending(qtbot, species_model, window, folder,
                                                                                 monkeypatch, detector_factory):
    # Without detections, the image is reported named as soon as the list is set
    make_images(folder, ["a.png"], IMAGE_SIZE)
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "0")
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    qtbot.waitUntil(lambda: not window._classification_pending)
    window.settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris")}

    window._species_list_controls.apply()
    qtbot.wait(100)

    assert window.pipeline.species == {"Amphiprion_ocellaris"}
    assert not window._classification_pending


def test_a_species_list_of_every_species_is_kept_but_restricts_nothing(qtbot, species_model, make_window, settings):
    lists = {species_model: species_list(*FakeClassifier.species)}
    settings.classification_species_lists = lists
    window = make_window()

    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)

    assert settings.classification_species_lists == lists
    assert window.pipeline.species == frozenset()
    assert window.ui.results_table.isColumnHidden(list_fit_column(window))


def test_an_export_records_the_species_lists_in_its_settings_file(qtbot, species_model, window, folder, monkeypatch,
                                                                   detector_factory):
    output = open_two_images_with_classifier(qtbot, window, folder, monkeypatch, detector_factory)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    window.settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris")}
    window._species_list_controls.apply()

    export(window)

    exported = json.loads((output / SETTINGS_JSON_NAME).read_text())["settings"]["model"]
    assert exported["classification_species_lists"] == {species_model: species_list("Amphiprion_ocellaris")}
    with open(output / CLASSIFICATION_CSV_NAME, newline="", encoding="utf-8-sig") as f:
        assert list(csv.reader(f))[1][-1] == str(FakeClassifier.LIST_FIT)


def test_reset_settings_clears_the_species_lists(qtbot, species_model, window, monkeypatch, settings):
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris")}
    window._species_list_controls.apply()
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)

    window.ui.reset_settings_action.trigger()

    assert settings.classification_species_lists is None
    assert window.pipeline.species == frozenset()


def test_changing_the_species_list_renames_the_shown_detections(qtbot, species_model, make_window, folder,
                                                                monkeypatch, detector_factory):
    # The real classifier on the tiny model, which names a red square Amphiprion ocellaris
    window = make_window(classifier_factory=Classifier)
    image = Image.new("RGB", IMAGE_SIZE, (0, 0, 0))
    image.paste((255, 0, 0), (10, 30, 50, 70))
    image.save(folder / "a.png")
    detector_factory.detections_by_file["a.png"] = [Detection((10, 30, 40, 40), 0.9, "Fish")]
    open_folder(window, folder, monkeypatch)
    qtbot.waitUntil(lambda: object_count(window) == "1")
    window.ui.taxon_confidence_spin_box.setValue(1)
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(lambda: "Amphiprion ocellaris" in result_rows(window)[0])

    def check_halichoeres(dialog):
        dialog.ui.species_tree.topLevelItem(0).setCheckState(0, Qt.CheckState.Checked)  # Labridae, which sorts first
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(species_list_controls.SpeciesListDialog, "exec", check_halichoeres)
    window.ui.species_list_button.click()
    qtbot.waitUntil(lambda: result_rows(window)[0][2] == "Labridae")

    assert result_rows(window)[0][4] == "Halichoeres"
    assert "Amphiprion ocellaris" not in result_rows(window)[0]

    # Clearing the list names the fish as before
    monkeypatch.setattr(species_list_controls.SpeciesListDialog, "exec",
                        lambda dialog: (dialog.ui.clear_button.click(), QDialog.DialogCode.Accepted)[1])
    window.ui.species_list_button.click()
    qtbot.waitUntil(lambda: "Amphiprion ocellaris" in result_rows(window)[0])
    assert window.ui.results_table.isColumnHidden(list_fit_column(window))


def test_the_species_list_button_summarises_the_list(qtbot, species_model, make_window, settings):
    settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris", "Chromis_viridis")}
    window = make_window()
    button = window.ui.species_list_button
    assert button.text() == "All"

    window.ui.classifier_combo_box.setCurrentIndex(1)
    # The saved list is counted while the classifier loads
    assert button.text() == "2 species"
    qtbot.waitUntil(button.isEnabled)
    assert button.text() == "2 species"

    window.ui.classifier_combo_box.setCurrentIndex(0)
    assert button.text() == "All"


def test_switching_the_species_list_off_keeps_it_and_names_any_species(qtbot, species_model, make_window, settings):
    settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris")}
    window = make_window()
    check_box = window.ui.species_list_check_box
    assert not check_box.isEnabled()
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    assert check_box.isEnabled() and check_box.isChecked()

    check_box.setChecked(False)

    assert settings.classification_species_lists == {species_model: species_list("Amphiprion_ocellaris", on=False)}
    assert window.pipeline.species == frozenset()
    assert window.ui.results_table.isColumnHidden(list_fit_column(window))
    assert window.ui.species_list_button.text() == "All (list off)"

    check_box.setChecked(True)

    assert settings.classification_species_lists == {species_model: species_list("Amphiprion_ocellaris")}
    assert window.pipeline.species == {"Amphiprion_ocellaris"}
    assert not window.ui.results_table.isColumnHidden(list_fit_column(window))


def test_a_species_list_switched_off_stays_off_in_a_new_window(qtbot, species_model, make_window, settings):
    settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris", on=False)}
    window = make_window()

    window.ui.classifier_combo_box.setCurrentIndex(1)
    assert not window.ui.species_list_check_box.isChecked()
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)

    assert not window.ui.species_list_check_box.isChecked()
    assert window.pipeline.species == frozenset()


def test_editing_a_switched_off_species_list_switches_it_on(qtbot, species_model, make_window, settings, monkeypatch):
    settings.classification_species_lists = {species_model: species_list("Amphiprion_ocellaris", on=False)}
    window = make_window()
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)
    monkeypatch.setattr(species_list_controls.SpeciesListDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)

    window.ui.species_list_button.click()

    assert window.ui.species_list_check_box.isChecked()
    assert window.pipeline.species == {"Amphiprion_ocellaris"}
    assert settings.classification_species_lists == {species_model: species_list("Amphiprion_ocellaris")}


def test_without_a_species_list_there_is_nothing_to_switch(qtbot, species_model, window):
    window.ui.classifier_combo_box.setCurrentIndex(1)
    qtbot.waitUntil(window.ui.species_list_button.isEnabled)

    assert not window.ui.species_list_check_box.isEnabled()
    assert not window.ui.species_list_check_box.isChecked()
