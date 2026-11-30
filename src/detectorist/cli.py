"""The command line: opening the window with images, or a headless export.

    detectorist [PATH ...]
    detectorist export PATH ... -o DIR [options]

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

from .export_files import SETTINGS_JSON_NAME
from .export_planner import ASPECT_RATIOS, CropMode, ImageFiles, NamePrefix, Require, aspect_ratio_setting
from .settings import Setting, Settings

EXPORT_COMMAND = "export"
# Stands for no classifier where --classification-model takes a model name
NO_CLASSIFIER = "none"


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
    output: str
    settings_file: str | None = None
    detection_model: str | None = None  # its file or manifest name, None for the settings' choice
    classification_model: str | None = None  # likewise, NO_CLASSIFIER for none
    species_list: str | None = None  # a species list file to restrict the classifier to
    use_species_list: bool = True  # False ignores the species lists the settings hold
    # The portable settings the options set, applied over the settings file
    overrides: Mapping[Setting[Any], Any] = field(default_factory=dict[Setting[Any], Any])
    models_dir: str | None = None
    quiet: bool = False
    verbose: bool = False


def _int_in(low: int, high: int):
    """An argparse type for an int from low to high."""
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{value} is not between {low} and {high}")
        return value
    return parse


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
        description="Detect, classify and crop images without opening the window. Writes the same files as "
                    f"the Export dialog, including {SETTINGS_JSON_NAME}, which --settings reads to repeat the run. "
                    "Options left out take the app defaults, or the values of the settings file.",
        epilog=f"Exit status: {ExitStatus.OK} all images exported, {ExitStatus.IMAGES_FAILED} some images failed "
               f"(see the detections CSV), {ExitStatus.ERROR} nothing or not everything could be exported, "
               f"{ExitStatus.INTERRUPTED} interrupted.")
    parser.add_argument("paths", nargs="+", metavar="PATH",
                        help="a folder, or images in one folder. Folders are not searched recursively.")
    parser.add_argument("-o", "--output", required=True, metavar="DIR",
                        help="folder the images and CSV files are written to, created if missing")
    parser.add_argument("--settings", dest="settings_file", metavar="FILE",
                        help=f"a {SETTINGS_JSON_NAME} to take the settings from")
    parser.add_argument("--models-dir", metavar="DIR", help="folder with the models, instead of the app's")
    parser.add_argument("-q", "--quiet", action="store_true", help="print errors only")
    parser.add_argument("-v", "--verbose", action="store_true", help="also print the log")

    models = parser.add_argument_group("models")
    models.add_argument("--detection-model", metavar="NAME",
                        help="detection model, by its name or file name. Defaults to the settings file's, "
                             "or the only one installed.")
    models.add_argument("--classification-model", metavar="NAME",
                        help=f"classifier, by its name or file name, or '{NO_CLASSIFIER}'")
    species = models.add_mutually_exclusive_group()
    species.add_argument("--species-list", metavar="FILE",
                         help="restrict the classifier to the species, genera or families listed in FILE, "
                              "one per line, as the species list dialog imports")
    species.add_argument("--no-species-list", dest="use_species_list", action="store_false",
                         help="ignore the species list of the settings file")
    models.add_argument("--min-detection-conf", type=_int_in(1, 100), metavar="PCT",
                        help=f"minimum detection score in percent (default {Settings.detection_min_confidence_percent.default})")
    models.add_argument("--min-taxon-conf", type=_int_in(1, 100), metavar="PCT",
                        help=f"minimum score in percent for a family, genus or species to be named "
                             f"(default {Settings.classification_min_confidence_percent.default})")
    classes = models.add_mutually_exclusive_group()
    classes.add_argument("--detection-class", metavar="NAME",
                         help="export only the detections of this class, like the window's Show filter")
    classes.add_argument("--all-classes", action="store_true", help="export the detections of every class")

    crop = parser.add_argument_group("cropping")
    crop.add_argument("--crop-mode", choices=[mode.value for mode in CropMode],
                      help=f"which detections are cropped (default {Settings.crop_mode.default})")
    crop.add_argument("--crop-aspect", choices=[aspect_ratio_setting(aspect) for _, aspect in ASPECT_RATIOS],
                      metavar="RATIO",
                      help="aspect ratio of the crops: source-image, detection-frame, or W:H such as 3:2 "
                           f"(default {Settings.crop_aspect_ratio.default})")
    crop.add_argument("--crop-padding", type=_int_in(0, 50), metavar="PCT",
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
    namespace = build_export_parser().parse_args(list(argv))
    overrides: dict[Setting[Any], Any] = {setting: getattr(namespace, dest) for dest, setting in _SETTING_OPTIONS.items()
                                          if getattr(namespace, dest) is not None}
    if namespace.all_classes:
        overrides[Settings.export_detection_class] = None
    return ExportArgs(
        paths=tuple(namespace.paths), output=namespace.output, settings_file=namespace.settings_file,
        detection_model=namespace.detection_model, classification_model=namespace.classification_model,
        species_list=namespace.species_list, use_species_list=namespace.use_species_list, overrides=overrides,
        models_dir=namespace.models_dir, quiet=namespace.quiet, verbose=namespace.verbose)

