"""The command line: opening the window with images, or a headless export.

    detectorist [PATH ...]
    detectorist export PATH ... [options]

Parsing only, the headless export itself is headless_export's. A headless
export starts from the app defaults, then a settings file, then the options
given, so its output does not depend on what the window last used.
"""

import argparse
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

from detectorist import __version__

from .export_files import OUTPUT_DIR_NAME, SETTINGS_JSON_NAME
from .export_planner import ASPECT_RATIOS, CropMode, ImageFiles, NamePrefix, Require, aspect_ratio_setting
from .settings import PercentSetting, Setting, Settings

EXPORT_COMMAND = "export"
NO_CLASSIFIER = "none"  # stands for no classifier where --classification-model takes a model name
ALL = "all"  # stands for no restriction where --detection-class takes a class and --species-list a file


class ExitStatus(IntEnum):
    """The exit status of a headless export."""
    OK = 0
    IMAGES_FAILED = 1  # some images could not be loaded or processed, the rest were exported
    # Bad usage, a model or output folder that cannot be used, or a run that could not finish. Also argparse's.
    ERROR = 2
    INTERRUPTED = 130  # stopped with Ctrl+C, as shells report SIGINT


PROG = "detectorist"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GuiArgs:
    """Opens the window, with the images or folder given loaded."""
    paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExportArgs:
    """Exports images without a window. See build_export_parser for the options."""
    paths: tuple[str, ...]
    output: str | None = None  # None for the default folder in the image folder
    settings_file: str | None = None
    detection_model: str | None = None  # its file or manifest name, None for the settings' choice
    classification_model: str | None = None  # likewise, NO_CLASSIFIER for none
    species_list: str | None = None  # a species list file, ALL for no restriction, None for the settings' list
    # The portable settings the options set, applied over the settings file
    overrides: Mapping[Setting[Any], Any] = field(default_factory=dict[Setting[Any], Any])
    models_dir: str | None = None
    quiet: bool = False
    verbose: bool = False


def _percent(setting: PercentSetting):
    """An argparse type for a percentage the setting allows."""
    low, high = setting.low, setting.high

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            hint = _percent_hint(text, low, high)
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number{hint}") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{value} is not between {low} and {high}")
        return value
    return parse


def _percent_hint(text: str, low: int, high: int) -> str:
    """The percentage to give in place of a fraction, as which the CSV files list scores, or "" if it is none."""
    try:
        percent = float(text) * 100
    except ValueError:
        return ""
    # Compared before rounding, which an infinite or undefined percentage fails
    return f", for {round(percent)} percent give {round(percent)}" if low <= percent <= high else ""


def _name_or(word: str):
    """An argparse type for a name or path, or word in any case."""
    def parse(text: str) -> str:
        return word if text.casefold() == word else text
    return parse


def _class_filter(text: str) -> str | None:
    """An argparse type for a detection class, or None for ALL."""
    return None if text.casefold() == ALL else text


def _with_version(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def build_gui_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Find, crop and identify animals in photos. Without a command, opens the window.",
        epilog=f"Run '{PROG} {EXPORT_COMMAND} --help' to export images without opening the window.")
    parser.add_argument("paths", nargs="*", metavar="PATH",
                        help="a folder, or images in one folder, to load into the window")
    return _with_version(parser)


def build_export_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{PROG} {EXPORT_COMMAND}",
        usage="%(prog)s PATH... [options]",
        # An abbreviation in a script would break once another option starts the same
        allow_abbrev=False,
        # An option left out takes the default of its ExportArgs field or setting
        argument_default=argparse.SUPPRESS,
        description="Detect, classify and crop images without opening the window. To repeat an export made in the "
                    f"window on other images, pass the {SETTINGS_JSON_NAME} it wrote to --settings. "
                    "Options left out take the values of that file, or else the app defaults.",
        epilog=f"Exit status: {ExitStatus.OK} all images exported, {ExitStatus.IMAGES_FAILED} some images failed "
               f"(named on stderr), {ExitStatus.ERROR} nothing or not everything could be exported, {ExitStatus.INTERRUPTED} interrupted.")
    parser.add_argument("paths", nargs="+", metavar="PATH",
                        help="a folder, or images in one folder. Folders are not searched recursively.")
    parser.add_argument("-o", "--output", metavar="DIR",
                        help=f"output folder, created if missing (default {OUTPUT_DIR_NAME} in the image folder). "
                             f"Always gets {SETTINGS_JSON_NAME}.")
    parser.add_argument("--settings", dest="settings_file", metavar="FILE",
                        help=f"a {SETTINGS_JSON_NAME} to take the settings from")
    parser.add_argument("--models-dir", metavar="DIR", help="folder with the models, instead of the app's")
    parser.add_argument("-q", "--quiet", action="store_true", help="print errors only")
    parser.add_argument("-v", "--verbose", action="store_true", help="also print the log")

    models = parser.add_argument_group("models")
    models.add_argument("--detection-model", metavar="NAME",
                        help="detection model, by its name or file name. Defaults to the settings file's, "
                             "or the only one installed.")
    models.add_argument("--detection-class", type=_class_filter, metavar="NAME",
                        help="export only the detections of this class of the detection model, like the window's "
                             f"Show filter, or '{ALL}' (default {ALL})")
    models.add_argument("--classification-model", type=_name_or(NO_CLASSIFIER), metavar="NAME",
                        help="classification model naming family, genus and species, by its name or file name, "
                             f"or '{NO_CLASSIFIER}' (default {NO_CLASSIFIER})")
    models.add_argument("--species-list", type=_name_or(ALL), metavar="FILE",
                        help="name only the species, genera or families listed in FILE, one per line, as the "
                             f"species list dialog imports, or '{ALL}' species the model knows (default {ALL})")
    models.add_argument("--min-detection-conf", type=_percent(Settings.detection_min_confidence_percent), metavar="PCT",
                        help=f"minimum detection score in percent (default {Settings.detection_min_confidence_percent.default})")
    models.add_argument("--min-taxon-conf", type=_percent(Settings.classification_min_confidence_percent), metavar="PCT",
                        help=f"minimum score in percent for a family, genus or species to be named "
                             f"(default {Settings.classification_min_confidence_percent.default})")

    crop = parser.add_argument_group("cropping")
    crop.add_argument("--crop-mode", choices=[mode.value for mode in CropMode],
                      help=f"which detections are cropped (default {Settings.crop_mode.default})")
    crop.add_argument("--crop-aspect", choices=[aspect_ratio_setting(aspect) for _, aspect in ASPECT_RATIOS],
                      metavar="RATIO",
                      help="aspect ratio of the crops: source-image, detection-frame, or W:H such as 3:2 "
                           f"(default {Settings.crop_aspect_ratio.default})")
    crop.add_argument("--crop-padding", type=_percent(Settings.crop_padding_percent), metavar="PCT",
                      help=f"padding around a crop in percent of the detection's size "
                           f"(default {Settings.crop_padding_percent.default})")
    crop.add_argument("--exposure-correction", action=argparse.BooleanOptionalAction,
                      help="correct the camera's exposure bias in the exported images (default on)")

    export = parser.add_argument_group("exported files")
    export.add_argument("--image-files", choices=[files.value for files in ImageFiles],
                        help="write the crops, copy the images whole, or write no image files "
                             f"(default {Settings.export_image_files.default})")
    export.add_argument("--require", choices=[require.value for require in Require],
                        help="what an image file is written for: any image (none), images with a detection, or "
                             "detections identified to family, which takes a classification model. The detections "
                             f"CSV lists all images either way (default {Settings.export_require.default}).")
    export.add_argument("--name-prefix", choices=[prefix.value for prefix in NamePrefix],
                        help="start file names with the detection class, such as Fish_in-focus, the taxa (family, "
                             "genus and species), both, or neither. Without a classification model, the class "
                             f"stands in for the taxa (default {Settings.export_name_prefix.default}).")
    export.add_argument("--csv", dest="write_csv", action=argparse.BooleanOptionalAction,
                        help="write the detections and, with a classification model, classification CSV (default on)")
    return _with_version(parser)


# Options that set a portable setting as given, by argparse dest
_SETTING_OPTIONS: dict[str, Setting[Any]] = {
    "min_detection_conf": Settings.detection_min_confidence_percent,
    "min_taxon_conf": Settings.classification_min_confidence_percent,
    "crop_mode": Settings.crop_mode,
    "crop_aspect": Settings.crop_aspect_ratio,
    "crop_padding": Settings.crop_padding_percent,
    "exposure_correction": Settings.image_correct_exposure,
    "image_files": Settings.export_image_files,
    "require": Settings.export_require,
    "name_prefix": Settings.export_name_prefix,
    "write_csv": Settings.export_write_csv,
    "detection_class": Settings.export_detection_class,
}


def is_export(argv: Sequence[str]) -> bool:
    """Whether the arguments, without the program name, ask for a headless export."""
    return bool(argv) and argv[0] == EXPORT_COMMAND


def parse_gui_args(argv: Sequence[str]) -> GuiArgs:
    """
    Parses the arguments of the window, without the program name. Qt's own
    options must be gone already, as QApplication removes them, since
    their values would read as paths. Exits on --help and --version.
    Unknown options, like those a launcher may add, are logged and
    ignored, so they cannot keep the window from opening.
    """
    namespace, unknown = build_gui_parser().parse_known_args(list(argv))
    if unknown:
        logger.warning("Ignoring unknown arguments: %s", " ".join(unknown))
    return GuiArgs(tuple(str(Path(path).absolute()) for path in namespace.paths))


def parse_export_args(argv: Sequence[str]) -> ExportArgs:
    """
    Parses the arguments of a headless export, without the program name and
    the export command. Exits with ExitStatus.ERROR on bad usage, and on --help.
    """
    given = vars(build_export_parser().parse_args(list(argv)))
    paths = tuple(given.pop("paths"))
    overrides: dict[Setting[Any], Any] = {setting: given.pop(dest) for dest, setting in _SETTING_OPTIONS.items()
                                          if dest in given}
    # The dests left are named as the fields
    return ExportArgs(paths, overrides=overrides, **given)
