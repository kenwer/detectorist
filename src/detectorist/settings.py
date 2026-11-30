# Not strict: the Setting descriptor reads through Settings.get, and the stored species lists are checked as untyped JSON
# pyright: standard
import json
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, Self, overload

from packaging.version import InvalidVersion, Version
from PySide6.QtCore import QByteArray, QDir, QSettings

from detectorist import __version__

from . import utils
from .export_planner import (
    ASPECT_BY_SETTING,
    DEFAULT_ASPECT,
    DEFAULT_CROP_MODE,
    CropMode,
    CropSettings,
    DetectionFilter,
    ExportOptions,
    aspect_ratio_setting,
)


class Setting[T]:
    """
    One stored setting, read back as its type, or as its default while it is
    unset. Setting it to None unsets it, since an INI file has no way to store
    None. The key is the attribute name without its group prefix, unless given.
    A value that validate rejects reads as the default and is not imported.
    """

    default: T | None = None

    def __init__(self, group: str, value_type: type[T], doc: str, key: str = "",
                 validate: Callable[[T], bool] | None = None):
        self.group = group
        self.type: type[Any] = value_type  # the type it is stored as
        self.__doc__ = doc
        self.key = key
        self.validate = validate

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name
        self.key = self.key or name.removeprefix(f"{self.group}_")

    @property
    def path(self) -> str:
        return f"{self.group}/{self.key}"

    def load(self, value: Any) -> T:
        """The value for a stored one that validate accepts."""
        return value

    @overload
    def __get__(self, settings: None, owner: type | None = None) -> Self: ...

    @overload
    def __get__(self, settings: Settings, owner: type | None = None) -> T | None: ...

    def __get__(self, settings: Settings | None, owner: type | None = None) -> Self | T | None:
        if settings is None:
            return self
        return settings.get(self)

    def __set__(self, settings: Settings, value: T | None) -> None:
        settings.set(self, value)


class DefaultedSetting[T](Setting[T]):
    """A setting that reads as its default while it is unset, so it is never None."""

    def __init__(self, group: str, value_type: type[T], doc: str, default: T, key: str = "",
                 validate: Callable[[T], bool] | None = None):
        super().__init__(group, value_type, doc, key, validate)
        self.default = default

    @overload
    def __get__(self, settings: None, owner: type | None = None) -> Self: ...

    @overload
    def __get__(self, settings: Settings, owner: type | None = None) -> T: ...

    def __get__(self, settings: Settings | None, owner: type | None = None) -> Self | T:
        if settings is None:
            return self
        return settings.get(self)


class EnumSetting[E: StrEnum](DefaultedSetting[E]):
    """A choice stored by its value and read as its enum member. An unknown value reads as the default."""

    def __init__(self, group: str, enum_type: type[E], doc: str, default: E, key: str = ""):
        super().__init__(group, enum_type, doc, default, key, validate=lambda value: value in enum_type)
        self.type = str
        self.enum_type = enum_type

    def load(self, value: Any) -> E:
        return self.enum_type(value)


class PercentSetting(DefaultedSetting[int]):
    """A whole percentage from low to high."""

    def __init__(self, group: str, doc: str, default: int, low: int = 1, high: int = 100):
        super().__init__(group, int, doc, default, validate=lambda value: low <= value <= high)
        self.low = low
        self.high = high


def _are_species_lists(value: dict[str, Any]) -> bool:
    """Whether value is shaped as Settings.classification_species_lists describes."""
    return all(isinstance(entry, dict) and type(entry.get("on")) is bool and isinstance(entry.get("species"), list)
               and all(isinstance(name, str) for name in entry["species"]) for entry in value.values())


class Settings:
    """
    The app's settings, stored with QSettings. Each one is a Setting class
    attribute named after its key, prefixed by its group where the key alone
    would be unclear, like crop_mode. The portable groups describe
    how images are detected, classified and exported, and are what settings
    files hold. The other groups describe this computer.
    """

    ORGANIZATION = "kenwer"
    APPLICATION = "detectorist"

    # Settings groups
    GROUP_APP = "app"        # app metadata (not exported)
    GROUP_UI = "ui"          # window geometry and layout (not exported)
    GROUP_RECENT = "recent"  # recently opened folders (not exported)
    GROUP_MODEL = "model"    # detection and classification models and their confidences
    GROUP_IMAGE = "image"    # how images are shown and exported, such as exposure correction
    GROUP_CROP = "crop"      # crop mode, aspect ratio and padding
    GROUP_EXPORT = "export"  # choices last made in the Export dialog, and the Show filter
    # The groups settings files hold, in the order they list them
    PORTABLE_GROUPS = [GROUP_MODEL, GROUP_IMAGE, GROUP_CROP, GROUP_EXPORT]

    MAX_RECENT_FOLDERS = 10

    # App settings (not exported)
    newest_version = Setting(GROUP_APP, str,
                             "The newest app version that saved the settings, like 0.12.1.dev3. An older one leaves it.")

    # UI settings (not exported)
    window_geometry = Setting(GROUP_UI, QByteArray, "Main window size and position, as saved by QWidget.saveGeometry().")
    main_splitter_state = Setting(GROUP_UI, QByteArray,
                                  "Sizes of the main splitter's panes, as saved by QSplitter.saveState().")
    image_splitter_state = Setting(GROUP_UI, QByteArray,
                                   "Heights of the image and the results below it, as saved by QSplitter.saveState().")
    show_masks = Setting(GROUP_UI, bool, "Whether the segmentation masks are drawn over the image.")
    show_boxes = Setting(GROUP_UI, bool, "Whether the bounding boxes are drawn over the image.")
    show_labels = Setting(GROUP_UI, bool, "Whether the labels naming the classified taxa are drawn over the image.")
    show_crop_frames = Setting(GROUP_UI, bool, "Whether the crop frames are drawn over the image.")

    # Recent folders (not exported), read through recent_folders. The key keeps
    # its name from earlier versions, so their lists carry over.
    _recent_folders = Setting(GROUP_RECENT, list, "Recently opened folders, most recent first.", key="directories")

    # Model settings
    detection_model = Setting(GROUP_MODEL, str, "File name of the selected detection model.")
    detection_min_confidence_percent = PercentSetting(
        GROUP_MODEL, "Minimum score in percent a detection must reach to be kept.", default=75)
    classification_model = Setting(GROUP_MODEL, str,
                                   "File name of the selected classifier, or None when none is selected.")
    classification_min_confidence_percent = PercentSetting(
        GROUP_MODEL,
        "Minimum score in percent a family, genus or species must reach for its name "
        "to be shown and written to the classification CSV.", default=70)
    classification_species_lists = Setting[dict[str, Any]](
        GROUP_MODEL, dict,
        "Species list per classifier, keyed by its file name, each {\"species\": [...], \"on\": bool} with the "
        "species in the model's Genus_species form. A classifier with a list switched on names only those species, "
        "one without names any.", validate=_are_species_lists)

    # Image settings
    image_correct_exposure = DefaultedSetting(GROUP_IMAGE, bool,
                                              "Whether images are shown and exported with the camera's exposure bias corrected.",
                                              default=True)

    # Crop settings
    crop_mode = EnumSetting(GROUP_CROP, CropMode, "The selected crop mode.", default=DEFAULT_CROP_MODE)
    crop_aspect_ratio = DefaultedSetting(GROUP_CROP, str,
                                         "The crop aspect ratio, such as \"3:2\", \"source-image\" or \"detection-frame\".",
                                         default=aspect_ratio_setting(DEFAULT_ASPECT),
                                         validate=lambda value: value in ASPECT_BY_SETTING)
    crop_padding_percent = PercentSetting(GROUP_CROP,
                                          "Padding added around a crop, in percent of the detection's width and height.",
                                          default=15, low=0, high=50)

    # Export settings
    export_crop_images = DefaultedSetting(GROUP_EXPORT, bool,
                                          "Whether Export crops the images or copies them whole, as last chosen in the Export dialog.",
                                          default=ExportOptions.crop)
    export_prefix_class = DefaultedSetting(GROUP_EXPORT, bool,
                                           "Whether exported file names start with the detected class, as last chosen in the Export dialog.",
                                           default=ExportOptions.prefix_class)
    export_prefix_taxa = DefaultedSetting(GROUP_EXPORT, bool,
                                          "Whether exported file names hold the identified family, genus and species, "
                                          "as last chosen in the Export dialog. Kept while no classifier is selected.",
                                          default=ExportOptions.prefix_taxa)
    export_skip_no_detection = DefaultedSetting(GROUP_EXPORT, bool,
                                                "Whether Export writes no file for images without detections, "
                                                "as last chosen in the Export dialog.",
                                                default=ExportOptions.skip_no_detection)
    export_skip_unidentified = DefaultedSetting(GROUP_EXPORT, bool,
                                                "Whether Export also leaves out detections not identified to family, "
                                                "as last chosen in the Export dialog. Kept while no classifier is selected.",
                                                default=ExportOptions.skip_unidentified)
    export_detection_class = Setting(GROUP_EXPORT, str,
                                  "The class chosen in Show, whose detections alone are exported, or None for all classes.")

    def __init__(self, qsettings: QSettings | None = None):
        """
        Args:
            qsettings: The store to read and write. Defaults to the per-user
                native store for this application.
        """
        self._settings = qsettings if qsettings is not None else QSettings(self.ORGANIZATION, self.APPLICATION)
        # Keys a newer build saved are left alone, so going back to an older build keeps them
        if not self._saved_by_newer_build():
            self._remove_unknown_keys()

    @classmethod
    def _all(cls) -> list[Setting[Any]]:
        return [value for value in vars(cls).values() if isinstance(value, Setting)]

    @classmethod
    def _portable(cls) -> list[Setting[Any]]:
        return [setting for setting in cls._all() if setting.group in cls.PORTABLE_GROUPS]

    def _remove_unknown_keys(self) -> None:
        """
        Removes the keys earlier versions wrote under other names, which would
        otherwise stay in the store for good. Keys outside the app's groups,
        like the system-wide ones macOS lists along, are left alone.
        """
        known = {setting.path for setting in self._all()}
        groups = {setting.group for setting in self._all()}
        for key in self._settings.allKeys():
            if key.split("/")[0] in groups and key not in known:
                self._settings.remove(key)

    @overload
    def get[T](self, setting: DefaultedSetting[T]) -> T: ...

    @overload
    def get[T](self, setting: Setting[T]) -> T | None: ...

    def get(self, setting: Setting[Any]) -> Any:
        """The value of a setting, or its default while it is unset. The attribute reads the same."""
        if not self._settings.contains(setting.path):
            return setting.default
        # PySide6 has no type conversion to dict, and QSettings keeps a map's type as it stores it
        if setting.type is dict:
            value = self._settings.value(setting.path)
            if not isinstance(value, dict):
                return setting.default
        else:
            value = self._settings.value(setting.path, type=setting.type)
        return setting.default if setting.validate and not setting.validate(value) else setting.load(value)

    def set[T](self, setting: Setting[T], value: T | None) -> None:
        """Stores the value of a setting, None unsets it."""
        if value is None:
            self._settings.remove(setting.path)
        else:
            self._settings.setValue(setting.path, value)

    def _saved_by_newer_build(self) -> bool:
        """
        Whether a newer build than this one saved the settings, like 0.12.1.dev3
        after 0.12.0. A build whose own version does not parse, like "unknown"
        without package metadata, cannot tell and assumes so. A saved version
        that does not parse counts as older.
        """
        try:
            current = Version(__version__)
        except InvalidVersion:
            return True
        try:
            return self.newest_version is not None and Version(self.newest_version) > current
        except InvalidVersion:
            return False

    def save_current_version(self) -> None:
        """
        Records the app version, unless a newer build saved the settings. The
        version is kept then, so a later start of this build still leaves the
        newer build's keys alone.
        """
        if not self._saved_by_newer_build():
            self.newest_version = __version__

    @property
    def last_folder(self) -> str:
        """Last opened folder for file dialogs (defaults to home folder)."""
        recent = self.recent_folders
        return recent[0] if recent else QDir.homePath()

    @property
    def recent_folders(self) -> list[str]:
        return self._recent_folders or []

    def add_recent_folder(self, path: str) -> None:
        """Puts a folder first in the recent list, moving it there if it is already listed."""
        recent = [folder for folder in self.recent_folders if folder != path]
        self._recent_folders = [path, *recent][: self.MAX_RECENT_FOLDERS]

    def clear_recent_folders(self) -> None:
        self._recent_folders = None

    def crop_settings(self) -> CropSettings:
        return CropSettings(mode=self.crop_mode, padding=self.crop_padding_percent / 100.0,
                            aspect=ASPECT_BY_SETTING[self.crop_aspect_ratio],
                            taxon_confidence=self.classification_min_confidence_percent / 100.0)

    def detection_filter(self, class_filter: str | None) -> DetectionFilter:
        """The filter of an export, with the class in effect, as the one stored may not be the loaded model's."""
        return DetectionFilter(self.detection_min_confidence_percent / 100.0, class_filter)

    def export_options(self, crop_settings: CropSettings, has_classifier: bool) -> ExportOptions:
        """The export options stored, with crop_settings, which the window takes from its widgets."""
        return ExportOptions(crop_settings, crop=self.export_crop_images, prefix_class=self.export_prefix_class,
                             prefix_taxa=self.export_prefix_taxa, has_classifier=has_classifier,
                             skip_no_detection=self.export_skip_no_detection,
                             skip_unidentified=self.export_skip_unidentified)

    def reset_to_defaults(self) -> None:
        """Clears the portable settings, leaving recent folders and the window layout untouched."""
        for setting in self._portable():
            self.set(setting, None)

    def sync(self) -> None:
        """Writes pending changes to the store now. os._exit skips the QSettings destructor that would."""
        self._settings.sync()

    def to_json(self, used: dict[Setting[Any], Any] | None = None) -> str:
        """
        The portable settings as a settings file holds them, an unset one as its default or null.

        Args:
            used: Values to give in place of the stored ones, keyed by
                setting, such as Settings.classification_model. An export
                passes what it uses where that differs from the choice kept
                for later.
        """
        used = used or {}
        groups: dict[str, dict[str, Any]] = {group: {} for group in self.PORTABLE_GROUPS}
        for setting in self._portable():
            groups[setting.group][setting.key] = used[setting] if setting in used else self.get(setting)
        return json.dumps({"app_version": __version__, "settings": groups}, indent=2)

    def export_to_file(self, path: Path, used: dict[Setting[Any], Any] | None = None) -> None:
        """Writes the portable settings to a settings file, with used as in to_json()."""
        with open(utils.long_path(str(path)), "w", encoding="utf-8") as f:
            f.write(self.to_json(used))

    def import_from_file(self, path: Path) -> None:
        """
        Reads the portable settings from a JSON file as to_json() gives it.
        Settings the file leaves out keep their value, null unsets one, and
        other groups are ignored. An unknown key is rejected, as leaving out
        a setting renamed since would quietly change what an export gives.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If the file is not JSON, not shaped like an export, or
                holds an unknown key or a value not allowed. Nothing is imported
                in that case.
        """
        with open(utils.long_path(str(path)), encoding="utf-8") as f:
            data = json.loads(f.read())
        # Checked in full before the first write, so a bad file changes nothing
        groups = data.get("settings") if isinstance(data, dict) else None
        if not isinstance(groups, dict) or not all(isinstance(v, dict) for v in groups.values()):
            raise ValueError(f"{path.name} is not a settings file")
        known = {(setting.group, setting.key) for setting in self._portable()}
        unknown = [f"{group}.{key}" for group in self.PORTABLE_GROUPS for key in groups.get(group, {})
                   if (group, key) not in known]
        if unknown:
            raise ValueError(f"{path.name} is not a settings file of this version of Detectorist, "
                             f"which has no setting {', '.join(unknown)}")
        values = {setting: groups[setting.group][setting.key] for setting in self._portable()
                  if setting.key in groups.get(setting.group, {})}
        for setting, value in values.items():
            # type() and not isinstance(), since a JSON true is an int to Python
            if value is not None and type(value) is not setting.type:
                raise ValueError(f"{path.name} is not a settings file: {setting.group}.{setting.key} "
                                 f"must be a {setting.type.__name__}")
            if value is not None and setting.validate and not setting.validate(value):
                raise ValueError(f"{path.name} is not a settings file of this version of Detectorist, "
                                 f"which does not accept the value of {setting.group}.{setting.key}")
        for setting, value in values.items():
            self.set(setting, value)
