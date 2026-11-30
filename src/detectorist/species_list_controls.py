"""The species list controls next to the classifier choice."""

from collections.abc import Callable

from PySide6.QtCore import QObject, QSignalBlocker
from PySide6.QtWidgets import QCheckBox, QDialog, QPushButton, QWidget

from .classifier import display_name
from .pipeline import Pipeline
from .species_list_dialog import SpeciesListDialog
from .species_lists import SpeciesLists
from .toasts import show_warning_toast
from .utils import some_of

# Unknown species named in the toast before the rest are only counted
UNKNOWN_SHOWN = 5


class SpeciesListControls(QObject):
    """
    The check box that switches the chosen classifier's species list on and
    off, and the button that summarises the list and edits it in the Species
    List dialog. Keeps the Pipeline restricted to the list of the chosen
    classifier.
    """

    def __init__(self, button: QPushButton, check_box: QCheckBox, pipeline: Pipeline, lists: SpeciesLists,
                 classifier_name: Callable[[str], str], window: QWidget):
        """
        Args:
            classifier_name: The name a classifier's model file is shown by.
            window: Parent of the dialog and the toasts.
        """
        super().__init__(window)
        self._button = button
        self._check_box = check_box
        self._pipeline = pipeline
        self._lists = lists
        self._classifier_name = classifier_name
        self._window = window
        # The model file of the classifier chosen last, which pipeline.classifier is once loaded, or None
        self._filename: str | None = None
        pipeline.classifier_loaded.connect(self.apply)
        button.clicked.connect(self._edit)
        check_box.toggled.connect(self._on_toggled)

    def classifier_chosen(self, filename: str | None) -> None:
        """
        Restricts a classifier the Pipeline has started to load to its list,
        taking over that of a model it supersedes, or to none for None.
        """
        if filename:
            self._lists.adopt_superseded(filename)
        self._filename = filename
        self.apply()

    def apply(self) -> None:
        """
        Restricts the chosen classifier to its species list, or to none while
        the list is switched off. Once it has loaded, species it does not know
        are removed from the list, and the user is told which.
        """
        classifier = self._pipeline.classifier
        filename = self._filename
        if filename and classifier is not None and (unknown := self._lists.fit_to(filename, classifier.species)):
            self._report_unknown(filename, unknown)
        self._pipeline.set_species(self._applied())
        self._show()

    def _applied(self) -> list[str]:
        """The species the chosen classifier is restricted to, empty without a list in effect."""
        return self._lists.applied(self._filename) if self._filename else []

    def summary(self) -> str:
        """The list in effect, empty without one."""
        species = self._applied()
        return f"{len(species)} species listed" if species else ""

    def _show(self) -> None:
        """Summarises the list on the button and shows whether it is on. Both can be changed once loaded."""
        loaded = self._pipeline.classifier is not None
        filename = self._filename
        species = self._lists.get(filename) if filename else []
        on = bool(self._applied())
        self._button.setText(f"{len(species)} species" if on else "All (list off)" if species else "All")
        self._button.setEnabled(loaded)
        with QSignalBlocker(self._check_box):
            self._check_box.setChecked(on)
        self._check_box.setEnabled(loaded and bool(species))

    def _on_toggled(self, on: bool) -> None:
        if self._filename:
            self._lists.set_on(self._filename, on)
        self.apply()

    def _edit(self) -> None:
        """Lets the user pick the species the loaded classifier names, in the Species List dialog."""
        classifier = self._pipeline.classifier
        filename = self._filename
        if not filename or classifier is None:
            return
        dialog = SpeciesListDialog(self._classifier_name(filename), classifier,
                                   self._lists.get(filename), self._window)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        # Its parent would keep it. The species stay readable until the event loop runs.
        dialog.deleteLater()
        # A finished download may have loaded another classifier meanwhile, which the list was not picked for
        if not accepted or self._pipeline.classifier is not classifier:
            return
        # Switched on, as editing a list that was switched off means using it
        self._lists.set(filename, dialog.species(), on=True)
        self.apply()

    def _report_unknown(self, filename: str, unknown: list[str]) -> None:
        names = some_of([display_name(name) for name in unknown], UNKNOWN_SHOWN)
        text = (f"{self._classifier_name(filename)} does not know {names}. "
                f"{'It was' if len(unknown) == 1 else 'They were'} removed from its species list.")
        if not self._lists.get(filename):
            text += " The list is now empty, so the classifier names any species."
        show_warning_toast(self._window, "Species list changed", text)
