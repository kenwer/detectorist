"""The Export dialog: which images to export, which files to write, how to name them, and where they go."""

import html
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import PurePath
from typing import cast

from PySide6.QtCore import QEvent, QObject, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QMessageBox,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from .enum_button_group import EnumButtonGroup
from .export_files import data_file_names, default_output_dir, export_problem, export_warning, has_csv_files
from .export_planner import ExportOptions, ImageFiles, NamePrefix, Require
from .structures import Box, Detection, Taxonomy
from .ui_export_dialog import Ui_ExportDialog
from .utils import contract_user_path, count_noun

_REQUIRE_LABELS = {  # how the choices of what to write files for read
    Require.NONE: "All images",
    Require.DETECTION: "Images with detections",
    Require.FAMILY: "Detections identified to family",
}


@dataclass(frozen=True)
class PreviewImage:
    """The one image whose detections are at hand, so the preview can name its files."""

    path: str
    detections: list[Detection]
    height: int
    width: int
    taxonomy_by_box: Mapping[Box, Taxonomy]

    def file_names(self, options: ExportOptions) -> list[str]:
        return [file.name for file in options.plan(os.path.basename(self.path), self.detections,
                                                   self.height, self.width, self.taxonomy_by_box)]


@dataclass(frozen=True)
class ExportRequest:
    """What the window offers to export and what it exports with, besides the settings, which must be saved."""
    all_images: list[str]  # full paths, all in one folder
    selected_images: list[str]
    preview_image: PreviewImage | None  # the example while it is in scope, else the preview counts the images
    class_filter: str | None  # the class whose detections alone are exported, None for all
    classifier: str | None  # model file name, None for no classifier
    patterns: list[str]  # the detection classes the classifier names, empty without one
    crop_summary: str  # the crop panel's settings
    detection_summary: str  # the models and confidences, one model per line


def _add_preview_item(parent: QTreeWidget | QTreeWidgetItem, text: str) -> QTreeWidgetItem:
    """Adds a line to the preview, with its full text in the tooltip, as a long one is elided."""
    item = QTreeWidgetItem(parent, [text])
    item.setToolTip(0, text)
    return item


def short_folder(folder: PurePath) -> str:
    """The last two folders of a path, or its drive where that is all there is."""
    return "/".join(part.rstrip("\\/") for part in folder.parts[-2:]) + "/"


def _example_lines(options: ExportOptions, example: PreviewImage | None, image_count: int) -> list[str]:
    """The lines naming the files of the example image, or counting the images without one."""
    if example is None:
        return [count_noun(image_count, "image")]
    # What is required can leave the example without files
    names = example.file_names(options) or [f"No files for {os.path.basename(example.path)}"]
    more = [f"...and {count_noun(image_count - 1, 'more image')}"] if image_count > 1 else []
    return names + more


class ExportDialog(QDialog):
    """
    Asks which images to export, whether as crops, whole images or no image
    files, whether to write CSV files, what the file names start with and
    where they go, and previews the files the export writes.
    """

    def __init__(self, request: ExportRequest, options: ExportOptions, parent: QWidget | None = None):
        """
        Args:
            request: What is offered. The selected images are chosen at
                first when there are several.
            options: The image file, require, prefix and CSV choices to
                start from. Without a classifier, taxa and the family are
                not offered, but stay chosen for the next export with one.
        """
        super().__init__(parent)
        self.ui = Ui_ExportDialog()
        self.ui.setupUi(self)

        self._request = request
        self._image_folder = os.path.dirname(request.all_images[0])
        self._options = options
        self._other_folder = ""

        note_policy = self.ui.note_label.sizePolicy()
        note_policy.setRetainSizeWhenHidden(True)
        self.ui.note_label.setSizePolicy(note_policy)
        self.ui.preview_tree.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        small_font = QApplication.font(cast(bytes, "QSmallFont"))  # the stub asks for bytes, PySide only takes str
        for label in (self.ui.detection_summary_label, self.ui.class_filter_label, self.ui.crop_summary_label,
                      self.ui.settings_file_label, self.ui.note_label):
            label.setFont(small_font)

        self.ui.rb_all.setText(f"All images ({len(request.all_images)})")
        self.ui.rb_selected.setText(f"Selected images ({len(request.selected_images)})")
        self.ui.rb_selected.setEnabled(bool(request.selected_images))
        # One selected image is usually just the one being looked at, while several are picked on purpose
        self.ui.rb_selected.setChecked(len(request.selected_images) > 1)
        self.ui.detection_summary_label.setText(request.detection_summary)
        self.ui.class_filter_label.setText(f"Only {request.class_filter} detections (Show filter)")
        self.ui.class_filter_label.setVisible(bool(request.class_filter))

        self._image_files = EnumButtonGroup(self.ui.btngroup_image_files, {
            ImageFiles.CROPS: self.ui.rb_crop,
            ImageFiles.WHOLE: self.ui.rb_whole,
            ImageFiles.NONE: self.ui.rb_no_images,
        })
        self._image_files.set_value(options.image_files)
        self.ui.crop_summary_label.setText(request.crop_summary)
        self.ui.cb_prefix_class.setChecked(options.effective_name_prefix.has_class)
        self.ui.cb_prefix_taxa.setChecked(options.effective_name_prefix.has_taxa)
        # Without a classifier nothing is identified
        self.ui.cb_prefix_taxa.setVisible(options.has_classifier)
        combo = self.ui.require_combo_box
        for require, label in _REQUIRE_LABELS.items():
            if options.has_classifier or require is not Require.FAMILY:
                combo.addItem(label, require)
        combo.setCurrentIndex(combo.findData(options.effective_require))
        self.ui.cb_csv.setChecked(options.write_csv)
        self.ui.cb_csv.setText("Detection and classification tables (CSV)" if options.has_classifier
                               else "Detection table (CSV)")

        # rb_selected toggles on every change between the two, rb_all would signal each change again
        self.ui.rb_selected.toggled.connect(self._update)
        self._image_files.value_changed.connect(self._update)
        self.ui.require_combo_box.currentIndexChanged.connect(self._update)
        for check_box in (self.ui.cb_prefix_class, self.ui.cb_prefix_taxa, self.ui.cb_csv):
            check_box.toggled.connect(self._update)
        self.ui.choose_button.clicked.connect(self._choose_folder)
        self.ui.default_link_label.linkActivated.connect(self._reset_folder)
        self.ui.output_path_label.linkActivated.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.output_dir())))
        self.ui.output_path_label.installEventFilter(self)
        self._update_output_folder()
        # As tall as the choices need, a preview taller than that scrolls. The minimum size hint leaves out
        # the lines that wrapped labels need at this width.
        self.resize(self.width(), self.ui.vlyt_dialog.totalMinimumHeightForWidth(self.width()))

    def images(self) -> list[str]:
        return self._request.selected_images if self.ui.rb_selected.isChecked() else self._request.all_images

    def options(self) -> ExportOptions:
        """
        The options given, with the image file, require, prefix and CSV
        choices. Without image files, the require and prefix choices are kept
        for the next export with images.
        """
        require = Require(self.ui.require_combo_box.currentData())  # which Qt returns as a str
        name_prefix = NamePrefix.from_flags(self.ui.cb_prefix_class.isChecked(), self.ui.cb_prefix_taxa.isChecked())
        # The family and taxa are not offered without a classifier, so they stay chosen while their stand-ins are
        if require is self._options.effective_require:
            require = self._options.require
        if name_prefix is self._options.effective_name_prefix:
            name_prefix = self._options.name_prefix
        image_files = self._image_files.value()
        assert image_files is not None, "one image file choice is always checked"
        return replace(self._options, image_files=image_files, require=require, name_prefix=name_prefix,
                       write_csv=self.ui.cb_csv.isChecked())

    def accept(self) -> None:
        """Asks before the CSV files of an earlier export in the output folder are replaced."""
        if self.options().write_csv and has_csv_files(self.output_dir()):
            box = QMessageBox(
                QMessageBox.Icon.Question, "Replace CSV Files?",
                f"The CSV files in {contract_user_path(self.output_dir())} are replaced, and the rows of images "
                "this export does not include are lost. To keep them, choose another output folder.",
                QMessageBox.StandardButton.Cancel, self)
            replace_button = box.addButton("Replace", QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            box.setEscapeButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not replace_button:
                return
        super().accept()

    def output_dir(self) -> str:
        return self._other_folder or default_output_dir(self._image_folder)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export to Folder", self._other_folder or self._image_folder)
        if not folder:
            return
        self._other_folder = folder
        self._update_output_folder()

    def _reset_folder(self, _link: str = "") -> None:
        self._other_folder = ""
        self._update_output_folder()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        # The path is elided to a width known only once the layout sizes the label
        if watched is self.ui.output_path_label and event.type() == QEvent.Type.Resize:
            self._show_output_path()
        return super().eventFilter(watched, event)

    def _show_output_path(self) -> None:
        """
        Shows the output folder elided to fit, as a link that opens it once
        it exists. A folder that does not exist yet has nothing to open.
        """
        label = self.ui.output_path_label
        path = contract_user_path(self.output_dir())
        elided = html.escape(label.fontMetrics().elidedText(path, Qt.TextElideMode.ElideMiddle, max(label.width(), 80)))
        if os.path.isdir(self.output_dir()):
            label.setText(f'<a href="open">{elided}</a>')
            label.setToolTip(path)
        else:
            label.setText(elided)
            label.setToolTip(f"{path}\nCreated when exporting")

    def _update_output_folder(self) -> None:
        # Offered only once there is a default to go back to
        self.ui.default_link_label.setVisible(bool(self._other_folder))
        self._show_output_path()
        # The example names the output folder, and the note depends on it
        self._update()

    def _update(self) -> None:
        """
        Enables what the image file choice uses, shows the files the export
        writes, counts the images on Export and says what an export into the
        output folder overwrites, or that the CSV files kept there may not
        match. Refuses an export of nothing, or into the image folder itself,
        which would overwrite the originals.
        """
        options = self.options()
        no_images = options.image_files is ImageFiles.NONE
        self.ui.crop_summary_label.setEnabled(options.image_files is ImageFiles.CROPS)
        self.ui.image_options.setEnabled(not no_images)
        problem = export_problem(options, self.output_dir(), self._image_folder)
        note = "Files already in the output folder with the same names are overwritten."
        if no_images:
            note = "The CSV and settings files already in the output folder are overwritten. Other files are kept."
        button = self.ui.button_box.button(QDialogButtonBox.StandardButton.Ok)
        button.setText(f"Export {'Detections of ' if no_images else ''}{count_noun(len(self.images()), 'Image')}")
        button.setEnabled(not problem)
        self.ui.note_label.setText(problem or export_warning(options, self.output_dir()) or note)
        # Hidden, the note keeps its room, so the dialog does not jump with the folder
        self.ui.note_label.setVisible(bool(problem) or os.path.isdir(self.output_dir()))
        self._show_preview(options)

    def _show_preview(self, options: ExportOptions) -> None:
        """Shows the naming scheme and an example of the files written, or only the data files without image files."""
        tree = self.ui.preview_tree
        tree.clear()
        files: list[str] = []
        if options.image_files is not ImageFiles.NONE:
            images = self.images()
            example = self._request.preview_image
            if example is not None and example.path not in images:
                example = None
            example_path = images[0] if example is None else example.path
            scheme = options.name_scheme(os.path.splitext(example_path)[1])
            _add_preview_item(_add_preview_item(tree, "Naming scheme:"), scheme)
            files = _example_lines(options, example, len(images))
        # The Output folder row shows the full path, so the example names only its last two folders
        folder = _add_preview_item(_add_preview_item(tree, "Example:" if files else "Files:"),
                                   short_folder(PurePath(self.output_dir())))
        for file in files + data_file_names(options):
            _add_preview_item(folder, file)
        tree.expandAll()
