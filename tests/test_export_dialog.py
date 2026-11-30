import os
from dataclasses import replace
from pathlib import PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QMessageBox

from detectorist.export_dialog import ExportDialog, ExportRequest, PreviewImage, short_folder
from detectorist.export_files import DETECTIONS_CSV_HEADER, DETECTIONS_CSV_NAME
from detectorist.export_planner import CropMode, CropSettings, ExportOptions, ImageFiles, NamePrefix, Require
from detectorist.structures import Detection, RankedName, Taxonomy

FOLDER = os.path.abspath(os.path.join(os.sep, "photos", "reef A"))
IMAGES = [os.path.join(FOLDER, f"IMG_00{i}.jpg") for i in range(40, 44)]

FISH = Detection((10, 10, 40, 40), 0.9, "Fish")
# The shown image, IMG_0040, with one fish named to its species
PREVIEW_IMAGE = PreviewImage(IMAGES[0], [FISH], 100, 100, {FISH.box: Taxonomy(
    RankedName("Pomacentridae", 0.9), RankedName("Amphiprion", 0.9), RankedName("Amphiprion_ocellaris", 0.9))})


@pytest.fixture
def make_dialog(qtbot):
    def make(selected=(), has_classifier=True, image_files=ImageFiles.CROPS, name_prefix=NamePrefix.TAXA,
             class_filter=None, require=Require.NONE, write_csv=True,
             preview_image=PREVIEW_IMAGE, images=IMAGES, detection_summary="Fish, 50%"):
        options = ExportOptions(CropSettings(CropMode.EACH_OBJECT, 0.0, (1, 1)), image_files=image_files,
                                name_prefix=name_prefix, has_classifier=has_classifier, require=require,
                                write_csv=write_csv)
        request = ExportRequest(images, list(selected), preview_image, class_filter=class_filter,
                                classifier="classifier.onnx" if has_classifier else None, patterns=[],
                                crop_summary="Each object, 1:1, 0% padding", detection_summary=detection_summary)
        dialog = ExportDialog(request, options)
        qtbot.addWidget(dialog)
        return dialog
    return make


def preview_lines(dialog) -> list[str]:
    """The preview as text: each heading, the line under it, and the files in a folder indented."""
    lines = []
    for heading in children(dialog.ui.preview_tree.invisibleRootItem()):
        lines.append(heading.text(0))
        for top in children(heading):
            lines += [top.text(0), *(f"    {file.text(0)}" for file in children(top))]
    return lines


def children(item):
    return [item.child(i) for i in range(item.childCount())]


def export_button(dialog):
    return dialog.ui.button_box.button(QDialogButtonBox.StandardButton.Ok)


def test_export_button_counts_the_images_in_scope(make_dialog):
    dialog = make_dialog(IMAGES[1:2])
    assert export_button(dialog).text() == "Export 4 Images"

    dialog.ui.rb_selected.setChecked(True)

    assert export_button(dialog).text() == "Export 1 Image"


def test_dialog_is_only_as_tall_as_its_contents(make_dialog, qtbot):
    dialog = make_dialog()
    dialog.show()
    qtbot.waitExposed(dialog)
    assert dialog.height() == dialog.minimumSizeHint().height()


def test_long_model_names_wrap_instead_of_squeezing_the_preview(make_dialog, qtbot):
    summary = "\n".join(f"{name}-classification-bc2-224-ft-full-fp16-2026-11-25, 80%, 1234 species listed"
                        for name in ("fish", "sulawesi-fish"))
    short_dialog = make_dialog()
    dialog = make_dialog(detection_summary=summary)
    for shown in (short_dialog, dialog):
        shown.show()
        qtbot.waitExposed(shown)

    label = dialog.ui.detection_summary_label
    assert dialog.ui.preview_group_box.width() == short_dialog.ui.preview_group_box.width()
    assert label.height() >= label.heightForWidth(label.width())


@pytest.mark.parametrize("selected", [(), IMAGES[:1]])
def test_scope_defaults_to_all_images_without_several_selected(make_dialog, selected):
    assert make_dialog(selected).images() == IMAGES


def test_scope_defaults_to_several_selected_images(make_dialog):
    dialog = make_dialog(IMAGES[1:3])
    assert dialog.images() == IMAGES[1:3]
    assert export_button(dialog).text() == "Export 2 Images"


def test_all_images_can_be_chosen_instead_of_several_selected(make_dialog):
    dialog = make_dialog(IMAGES[1:3])

    dialog.ui.rb_all.setChecked(True)

    assert dialog.images() == IMAGES
    assert export_button(dialog).text() == "Export 4 Images"


@pytest.mark.parametrize("selected", [IMAGES[:1], IMAGES[1:3]])
def test_the_selection_can_be_chosen_instead(make_dialog, selected):
    dialog = make_dialog(selected)

    dialog.ui.rb_selected.setChecked(True)

    assert dialog.images() == list(selected)


def test_the_selection_choice_is_disabled_without_selected_images(make_dialog):
    assert not make_dialog().ui.rb_selected.isEnabled()


def test_scope_labels_count_the_images(make_dialog):
    dialog = make_dialog(IMAGES[1:3])
    assert dialog.ui.rb_selected.text() == "Selected images (2)"
    assert dialog.ui.rb_all.text() == "All images (4)"


def test_choices_start_from_the_given_options(make_dialog):
    options = make_dialog(image_files=ImageFiles.NONE, name_prefix=NamePrefix.CLASS, require=Require.FAMILY).options()
    assert (options.image_files, options.name_prefix, options.require) == (ImageFiles.NONE, NamePrefix.CLASS, Require.FAMILY)


@pytest.mark.parametrize("name_prefix", list(NamePrefix))
def test_the_class_stands_in_for_the_taxa_without_a_classifier_but_they_stay_chosen(make_dialog, name_prefix):
    dialog = make_dialog(has_classifier=False, name_prefix=name_prefix)
    assert dialog.ui.cb_prefix_taxa.isHidden()
    assert dialog.ui.cb_prefix_class.isChecked() == (name_prefix is not NamePrefix.NONE)
    assert dialog.options().name_prefix is name_prefix


def test_the_prefix_can_be_changed_without_a_classifier(make_dialog):
    dialog = make_dialog(has_classifier=False)
    dialog.ui.cb_prefix_class.setChecked(False)
    assert dialog.options().name_prefix is NamePrefix.NONE

    dialog = make_dialog(has_classifier=False, name_prefix=NamePrefix.NONE)
    dialog.ui.cb_prefix_class.setChecked(True)
    assert dialog.options().name_prefix is NamePrefix.CLASS


def required_choices(dialog) -> list[str]:
    combo = dialog.ui.require_combo_box
    return [combo.itemText(i) for i in range(combo.count())]


@pytest.mark.parametrize("require", list(Require))
def test_require_starts_from_the_given_options(make_dialog, require):
    assert make_dialog(require=require).options().require is require


def test_require_follows_the_choice(make_dialog):
    dialog = make_dialog()
    for choice, require in enumerate([Require.NONE, Require.DETECTION, Require.FAMILY]):
        dialog.ui.require_combo_box.setCurrentIndex(choice)
        assert dialog.options().require is require


def test_the_family_is_offered_only_with_a_classifier_but_stays_chosen(make_dialog):
    assert required_choices(make_dialog()) == ["All images", "Images with detections", "Detections identified to family"]
    dialog = make_dialog(has_classifier=False, require=Require.FAMILY)
    assert required_choices(dialog) == ["All images", "Images with detections"]
    assert dialog.ui.require_combo_box.currentText() == "Images with detections"
    assert dialog.options().require is Require.FAMILY

    dialog.ui.require_combo_box.setCurrentText("All images")

    assert dialog.options().require is Require.NONE


@pytest.mark.parametrize(("detections", "expected"), [
    ([], ["no-detection_IMG_0040.jpg", "No files for IMG_0040.jpg", "No files for IMG_0040.jpg"]),
    ([FISH], ["unidentified_IMG_0040_crop_1.jpg", "unidentified_IMG_0040_crop_1.jpg", "No files for IMG_0040.jpg"]),
])
def test_example_follows_what_is_required(make_dialog, detections, expected):
    dialog = make_dialog(preview_image=PreviewImage(IMAGES[0], detections, 100, 100, {}))
    for choice, line in enumerate(expected):
        dialog.ui.require_combo_box.setCurrentIndex(choice)
        assert f"    {line}" in preview_lines(dialog)


def test_output_defaults_to_processed_in_the_image_folder(make_dialog):
    assert make_dialog().output_dir() == os.path.join(FOLDER, "processed")


def test_choosing_a_folder_exports_there(make_dialog, monkeypatch, tmp_path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
    dialog = make_dialog()

    dialog.ui.choose_button.click()

    assert dialog.output_dir() == str(tmp_path)
    assert not dialog.ui.default_link_label.isHidden()
    assert export_button(dialog).isEnabled()


def test_use_default_is_hidden_on_the_default_folder(make_dialog):
    assert make_dialog().ui.default_link_label.isHidden()


def test_use_default_returns_to_the_default_folder(make_dialog, monkeypatch, tmp_path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
    dialog = make_dialog()
    dialog.ui.choose_button.click()

    dialog.ui.default_link_label.linkActivated.emit("default")

    assert dialog.output_dir() == os.path.join(FOLDER, "processed")
    assert dialog.ui.default_link_label.isHidden()


def test_a_folder_not_made_yet_is_shown_as_text(make_dialog):
    label = make_dialog().ui.output_path_label
    assert "<a " not in label.text()
    assert label.toolTip() == f"{os.path.join(FOLDER, 'processed')}\nCreated when exporting"


def test_an_existing_folder_is_a_link_that_opens_it(make_dialog, monkeypatch, tmp_path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    dialog = make_dialog()
    dialog.ui.choose_button.click()
    label = dialog.ui.output_path_label

    label.linkActivated.emit(label.text())

    assert "<a " in label.text()
    assert opened == [QUrl.fromLocalFile(str(tmp_path))]


def test_cancelling_the_folder_choice_keeps_the_default(make_dialog, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: "")
    dialog = make_dialog()

    dialog.ui.choose_button.click()

    assert dialog.output_dir() == os.path.join(FOLDER, "processed")


def test_the_image_folder_itself_is_refused_as_output(make_dialog, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: FOLDER)
    dialog = make_dialog()

    dialog.ui.choose_button.click()

    assert not export_button(dialog).isEnabled()
    assert "image folder" in dialog.ui.note_label.text()


def test_the_class_filter_is_named_only_when_set(make_dialog):
    assert make_dialog().ui.class_filter_label.isHidden()
    dialog = make_dialog(class_filter="Fish")
    assert not dialog.ui.class_filter_label.isHidden()
    assert dialog.ui.class_filter_label.text() == "Only Fish detections (Show filter)"


def test_preview_shows_an_example_and_the_naming_scheme(make_dialog):
    assert preview_lines(make_dialog()) == [
        "Naming scheme:",
        "<Family>_<Genus>_<Species>_<Filename>_crop_<n>.jpg",
        "Example:",
        "reef A/processed/",
        "    Pomacentridae_Amphiprion_ocellaris_IMG_0040_crop_1.jpg",
        "    ...and 3 more images",
        "    detectorist-detections.csv",
        "    detectorist-classification.csv",
        "    detectorist-settings.json",
    ]


def test_preview_counts_one_more_image(make_dialog):
    assert "    ...and 1 more image" in preview_lines(make_dialog(images=IMAGES[:2]))


def test_preview_follows_the_choices(make_dialog):
    dialog = make_dialog()

    dialog.ui.rb_whole.setChecked(True)
    dialog.ui.cb_prefix_class.setChecked(True)
    dialog.ui.cb_prefix_taxa.setChecked(False)

    preview = preview_lines(dialog)
    assert "    Fish_IMG_0040.jpg" in preview
    assert "<Class>_<Filename>.jpg" in preview


def test_preview_without_known_names_lists_the_image_count(make_dialog):
    dialog = make_dialog(IMAGES[1:3])

    dialog.ui.rb_selected.setChecked(True)

    preview = preview_lines(dialog)
    assert "    2 images" in preview


def test_preview_of_another_folder_starts_with_its_last_two_names(make_dialog, monkeypatch, tmp_path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
    dialog = make_dialog()

    dialog.ui.choose_button.click()

    preview = preview_lines(dialog)
    assert preview[preview.index("Example:") + 1] == f"{tmp_path.parent.name}/{tmp_path.name}/"


@pytest.mark.parametrize(("folder", "shown"), [
    (PureWindowsPath("D:/"), "D:/"),
    (PureWindowsPath("D:/dives"), "D:/dives/"),
    (PureWindowsPath("D:/dives/processed"), "dives/processed/"),
    (PurePosixPath("/"), "/"),
    (PurePosixPath("/dives"), "/dives/"),
])
def test_short_folder_keeps_the_drive_of_a_short_path(folder, shown):
    assert short_folder(folder) == shown


@pytest.mark.parametrize("image_files", list(ImageFiles))
def test_image_files_start_from_the_given_options(make_dialog, image_files):
    assert make_dialog(image_files=image_files).options().image_files is image_files


def test_no_images_disables_the_image_file_choices_but_keeps_them(make_dialog):
    dialog = make_dialog(name_prefix=NamePrefix.CLASS, require=Require.DETECTION)

    dialog.ui.rb_no_images.setChecked(True)

    assert not dialog.ui.image_options.isEnabled()
    for widget in (dialog.ui.require_combo_box, dialog.ui.cb_prefix_class, dialog.ui.cb_prefix_taxa):
        assert not widget.isEnabled()
    options = dialog.options()
    assert (options.name_prefix, options.require) == (NamePrefix.CLASS, Require.DETECTION)


def test_crop_summary_is_enabled_only_for_crops(make_dialog):
    dialog = make_dialog()
    assert dialog.ui.crop_summary_label.isEnabled()

    for button in (dialog.ui.rb_whole, dialog.ui.rb_no_images):
        button.setChecked(True)
        assert not dialog.ui.crop_summary_label.isEnabled()


def test_preview_without_image_files_lists_only_the_csv_and_settings(make_dialog):
    dialog = make_dialog(image_files=ImageFiles.NONE)

    assert preview_lines(dialog) == [
        "Files:",
        "reef A/processed/",
        "    detectorist-detections.csv",
        "    detectorist-classification.csv",
        "    detectorist-settings.json",
    ]
    assert dialog.ui.note_label.text().startswith("The CSV and settings files")


def test_preview_names_long_files_in_full_in_their_tooltip(make_dialog):
    long_image = os.path.join(FOLDER, "IMG_" + "x" * 200 + ".jpg")
    dialog = make_dialog(images=[long_image], preview_image=replace(PREVIEW_IMAGE, path=long_image))

    _, example = children(dialog.ui.preview_tree.invisibleRootItem())
    (folder,) = children(example)
    assert "x" * 200 in children(folder)[0].toolTip(0)


def test_a_long_preview_scrolls_rather_than_grows_the_dialog(make_dialog, qtbot):
    fish = [Detection((10 * i, 10 * i, 20, 20), 0.9, "Fish") for i in range(50)]
    dialogs = [make_dialog(), make_dialog(preview_image=replace(PREVIEW_IMAGE, detections=fish, height=1000, width=1000))]
    for dialog in dialogs:
        dialog.show()
        qtbot.waitExposed(dialog)

    assert dialogs[0].height() == dialogs[1].height()


def test_csv_starts_from_the_given_options(make_dialog):
    assert make_dialog().options().write_csv
    assert not make_dialog(write_csv=False).options().write_csv


def test_preview_lists_the_csv_files_only_when_checked(make_dialog):
    dialog = make_dialog()

    dialog.ui.cb_csv.setChecked(False)

    assert "    detectorist-detections.csv" not in preview_lines(dialog)
    assert "    detectorist-settings.json" in preview_lines(dialog)


def test_preview_lists_the_classification_csv_only_with_a_classifier(make_dialog):
    assert "    detectorist-classification.csv" not in preview_lines(make_dialog(has_classifier=False))


def test_exporting_nothing_is_refused(make_dialog):
    dialog = make_dialog(image_files=ImageFiles.NONE)
    assert export_button(dialog).isEnabled()
    assert export_button(dialog).text() == "Export Detections of 4 Images"

    dialog.ui.cb_csv.setChecked(False)
    assert not export_button(dialog).isEnabled()
    assert dialog.ui.note_label.text().startswith("Nothing to export")

    dialog.ui.rb_crop.setChecked(True)
    assert export_button(dialog).isEnabled()


def test_the_image_folder_stays_refused_while_the_choices_change(make_dialog, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: FOLDER)
    dialog = make_dialog()
    dialog.ui.choose_button.click()

    dialog.ui.cb_csv.setChecked(False)

    assert not export_button(dialog).isEnabled()


@pytest.fixture
def earlier_export(tmp_path):
    """Writes the detections CSV of an earlier export of 3 images into processed, returns the image paths."""
    names = ["IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg"]
    output = tmp_path / "processed"
    output.mkdir()
    rows = "".join(f"{name},0.9,Fish,1,yes\n" for name in names)
    (output / DETECTIONS_CSV_NAME).write_text(",".join(DETECTIONS_CSV_HEADER) + "\n" + rows, encoding="utf-8-sig")
    return [str(tmp_path / name) for name in names]


@pytest.fixture
def asked(monkeypatch):
    """The texts of the questions asked, answered with what the test appends to answers."""
    asked = SimpleNamespace(texts=[], answers=[])

    def exec_(box):
        assert box.defaultButton().text() == box.escapeButton().text() == "Cancel"
        asked.texts.append(box.text())
        answer = asked.answers.pop()
        next(b for b in box.buttons() if b.text() == answer).click()

    monkeypatch.setattr(QMessageBox, "exec", exec_)
    return asked


def test_exporting_over_an_earlier_csv_asks(make_dialog, earlier_export, asked):
    dialog = make_dialog(images=earlier_export)
    asked.answers.append("Replace")

    dialog.accept()

    assert len(asked.texts) == 1
    assert "are replaced" in asked.texts[0]
    assert dialog.result() == dialog.DialogCode.Accepted


def test_declining_keeps_the_dialog_open(make_dialog, earlier_export, asked):
    dialog = make_dialog(images=earlier_export)
    asked.answers.append("Cancel")
    dialog.show()

    dialog.accept()

    assert dialog.isVisible()
    assert dialog.result() != dialog.DialogCode.Accepted


def test_exporting_without_an_earlier_csv_does_not_ask(make_dialog, earlier_export, asked, tmp_path):
    (tmp_path / "processed" / DETECTIONS_CSV_NAME).unlink()
    dialog = make_dialog(images=earlier_export)

    dialog.accept()

    assert not asked.texts
    assert dialog.result() == dialog.DialogCode.Accepted


def test_exporting_without_csv_does_not_ask(make_dialog, earlier_export, asked):
    dialog = make_dialog(images=earlier_export, write_csv=False)

    dialog.accept()

    assert not asked.texts
    assert dialog.result() == dialog.DialogCode.Accepted


def test_unchecking_csv_in_the_dialog_does_not_ask(make_dialog, earlier_export, asked):
    dialog = make_dialog(images=earlier_export)
    dialog.ui.cb_csv.setChecked(False)

    dialog.accept()

    assert not asked.texts


def test_the_overwrite_note_is_shown_only_for_an_existing_folder(make_dialog, earlier_export):
    assert make_dialog(images=[os.path.join(FOLDER, "a.jpg")]).ui.note_label.isHidden()
    assert not make_dialog(images=earlier_export).ui.note_label.isHidden()


def test_the_note_says_that_kept_csv_files_may_not_match(make_dialog, earlier_export):
    dialog = make_dialog(images=earlier_export)
    assert "may not match" not in dialog.ui.note_label.text()

    dialog.ui.cb_csv.setChecked(False)

    assert "may not match" in dialog.ui.note_label.text()


def test_a_problem_is_shown_without_an_existing_folder(make_dialog):
    dialog = make_dialog(images=[os.path.join(FOLDER, "a.jpg")], image_files=ImageFiles.NONE, write_csv=False)

    assert not dialog.ui.note_label.isHidden()
    assert dialog.ui.note_label.text().startswith("Nothing to export")


def test_hiding_the_note_does_not_change_the_dialog_height(make_dialog, earlier_export):
    dialog = make_dialog(images=earlier_export)
    dialog.show()
    shown = dialog.minimumSizeHint().height()
    assert not dialog.ui.note_label.isHidden()

    dialog.ui.note_label.hide()

    assert dialog.minimumSizeHint().height() == shown
