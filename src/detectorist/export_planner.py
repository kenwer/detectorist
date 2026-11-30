"""Plans the files an export writes: the crop rectangles and the file names.

Qt-free, so the crop bands, the export and the export dialog preview
share one rule, and the preview cannot drift from what the export writes.
Ranks are counted 1 family, 2 genus, 3 species.
"""

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from .classifier import identified_ranks
from .image_object import crop_extension
from .structures import RANK_COUNT, Box, Detection, PlannedFile, RankedName, Rect, Taxonomy

type Aspect = tuple[int, int] | Literal["detection-frame", "source-image"]

# The crop aspect ratios offered, in the order the crop panel lists them. Settings save the ratio, see aspect_ratio_setting().
ASPECT_RATIOS: list[tuple[str, Aspect]] = [
    ("Same as source image", "source-image"),
    ("Same as detection frame", "detection-frame"),
    ("3:2 (landscape)", (3, 2)),
    ("4:3 (landscape)", (4, 3)),
    ("5:4 (landscape)", (5, 4)),
    ("16:9 (landscape)", (16, 9)),
    ("21:9 (landscape)", (21, 9)),
    ("1:1", (1, 1)),
    ("2:3 (portrait)", (2, 3)),
    ("3:4 (portrait)", (3, 4)),
    ("4:5 (portrait)", (4, 5)),
    ("9:16 (portrait)", (9, 16)),
    ("9:21 (portrait)", (9, 21)),
]


def aspect_ratio_setting(aspect: Aspect) -> str:
    """How settings store an aspect ratio: "3:2" for a ratio, and the name of a ratio taken from elsewhere."""
    return f"{aspect[0]}:{aspect[1]}" if isinstance(aspect, tuple) else aspect


# The offered aspect ratios by how settings store them
ASPECT_BY_SETTING: dict[str, Aspect] = {aspect_ratio_setting(aspect): aspect for _, aspect in ASPECT_RATIOS}


UNIDENTIFIED = "unidentified"  # stands in for the ranks below the taxon confidence
NO_DETECTION = "no-detection"  # prefix of an image without detections

_UNSAFE_CHARS = str.maketrans(dict.fromkeys('<>:"/\\|?*', "_"))


class CropMode(StrEnum):
    MOST_CONFIDENT_DETECTION = "most-confident"  # box of the detection with the highest detection score
    MOST_CENTERED = "most-centered"    # box of the detection closest to the image center
    EACH_OBJECT = "each-object"  # one crop per detection
    BEST_CLASSIFICATION = "best-classification"  # box of the detection named to the deepest rank (see _classification_quality)


DEFAULT_CROP_MODE = CropMode.EACH_OBJECT
DEFAULT_ASPECT: Aspect = "detection-frame"


@dataclass(frozen=True)
class CropSettings:
    """What the user chose in the crop panel, independent of any widget."""

    mode: CropMode
    padding: float  # fraction of the detection box, e.g. 0.1 for 10%
    aspect: Aspect
    taxon_confidence: float = 0.0  # score a rank needs to count as identified


@dataclass(frozen=True)
class DetectionFilter:
    """Which of an image's detections an Export keeps: those at or above the threshold, of class_filter if given."""
    detection_threshold: float
    class_filter: str | None  # keep only this class, None keeps all

    def keep(self, detections: list[Detection]) -> list[Detection]:
        return [d for d in detections
                if d.score >= self.detection_threshold and self.class_filter in (None, d.class_name)]


class ImageFiles(StrEnum):
    """Which image files an export writes."""

    CROPS = "crops"
    WHOLE = "whole"  # each image copied unchanged
    NONE = "none"


class NamePrefix(StrEnum):
    """What the names of exported image files start with, see ExportOptions.plan."""

    NONE = "none"
    CLASS = "class"  # the detection class
    TAXA = "taxa"  # the identified ranks, see taxon_prefix. Without a classifier, the detection class.
    CLASS_AND_TAXA = "class+taxa"

    @classmethod
    def from_flags(cls, has_class: bool, has_taxa: bool) -> NamePrefix:
        if has_class:
            return cls.CLASS_AND_TAXA if has_taxa else cls.CLASS
        return cls.TAXA if has_taxa else cls.NONE

    @property
    def has_class(self) -> bool:
        return self in (NamePrefix.CLASS, NamePrefix.CLASS_AND_TAXA)

    @property
    def has_taxa(self) -> bool:
        return self in (NamePrefix.TAXA, NamePrefix.CLASS_AND_TAXA)


class Require(StrEnum):
    """What an export requires to write an image file. Images without one are still listed in the detections CSV."""

    NONE = "none"  # images without detections are copied whole
    DETECTION = "detection"
    FAMILY = "family"  # a detection identified to family. Without a classifier, a detection.


@dataclass(frozen=True)
class ExportOptions:
    """What an export writes, and how it names and skips the images."""

    crop_settings: CropSettings
    # The defaults are also the Export dialog's first choices, see Settings
    image_files: ImageFiles = ImageFiles.CROPS
    name_prefix: NamePrefix = NamePrefix.TAXA
    has_classifier: bool = False  # whether a classifier names the detections, which taxa and Require.FAMILY take
    require: Require = Require.DETECTION
    write_csv: bool = True  # write the CSV files, the settings file is always written

    @property
    def effective_require(self) -> Require:
        """What is required in effect, as the family takes a classifier."""
        return Require.DETECTION if self.require is Require.FAMILY and not self.has_classifier else self.require

    @property
    def effective_name_prefix(self) -> NamePrefix:
        """What names start with in effect. Without a classifier the class stands in for the taxa."""
        return self.name_prefix if self.has_classifier or self.name_prefix is NamePrefix.NONE else NamePrefix.CLASS

    def plan(self, file_name: str, detections: list[Detection], image_height: int, image_width: int,
             taxonomy_by_box: Mapping[Box, Taxonomy]) -> list[PlannedFile]:
        """
        The files exporting one image writes.

        A crop is named <prefix>_<stem>_crop_<n><ext>, n being the number of
        its detection in detections, counted from 1 (the Detection column of
        the classification CSV). The crop of a RAW image is a PNG that names
        the RAW extension too (see _crop_ending). Detections come sorted by
        score, as the detector returns them, so n is the rank by score. It is
        counted before any filtering here, so skipped detections leave gaps and
        a single crop keeps the number of its detection. For whole images, or
        without a usable crop rectangle, the whole image is copied once as
        <prefix>_<stem><ext>, named by the detection the crop mode would crop,
        or the top score where the mode crops each object or no box has an area.

        The prefix is the class, then the taxa, as far as name_prefix asks for
        them. Without a classifier the class stands in for the taxa, so the
        files still sort by what they show. A
        detection missing from taxonomy_by_box, because the classifier failed,
        is "unidentified". An image without detections is "no-detection".

        Unless require is NONE, an image without detections plans no file.
        With FAMILY, and a classifier, only the detections identified to
        family at the taxon confidence count, so the crop mode picks among
        them, and an image without one plans no file either.

        Without image files, no image plans a file.
        """
        if self.image_files is ImageFiles.NONE:
            return []
        numbered = list(enumerate(detections, start=1))
        if self.effective_require is Require.FAMILY:
            numbered = [(n, d) for n, d in numbered if self._identified(taxonomy_by_box.get(d.box))]
        if self.require is not Require.NONE and not numbered:
            return []
        stem, ext = os.path.splitext(file_name)

        def taxa(detection: Detection) -> str:
            taxonomy = taxonomy_by_box.get(detection.box)
            if taxonomy is None:
                return UNIDENTIFIED
            return taxon_prefix(identified_ranks(taxonomy, self.crop_settings.taxon_confidence))

        def name(detection: Detection | None, ending: str) -> str:
            if detection is None:
                prefix = [] if self.name_prefix is NamePrefix.NONE else [NO_DETECTION]
            else:
                prefix = self._prefix(safe_name(detection.class_name), taxa(detection))
            return f"{'_'.join([*prefix, stem])}{ending}"

        targets = _plan_crop_targets(numbered, image_height, image_width, self.crop_settings, taxonomy_by_box)
        if self.image_files is ImageFiles.CROPS and targets:
            return [PlannedFile(rect, name(detection, _crop_ending(ext, number)))
                    for rect, number, detection in targets]
        if not numbered:
            named = None
        elif self.crop_settings.mode is CropMode.EACH_OBJECT or not targets:
            named = max((d for _, d in numbered), key=lambda d: d.score)
        else:
            _, _, named = targets[0]
        return [PlannedFile(None, name(named, ext))]

    def name_scheme(self, ext: str) -> str:
        """The names plan() gives, with placeholders for the parts that vary, for the Export preview."""
        prefix = self._prefix("<Class>", "<Family>_<Genus>_<Species>")
        ending = _crop_ending(ext, "<n>") if self.image_files is ImageFiles.CROPS else ext
        return f"{'_'.join([*prefix, '<Filename>'])}{ending}"

    def _identified(self, taxonomy: Taxonomy | None) -> bool:
        """Whether the classifier named a detection to at least its family, see identified_ranks."""
        return taxonomy is not None and bool(identified_ranks(taxonomy, self.crop_settings.taxon_confidence))

    def _prefix(self, class_name: str, taxa: str) -> list[str]:
        """What the name of a detection starts with (see plan), shared with name_scheme() so the two agree."""
        prefix = self.effective_name_prefix
        return [*([class_name] if prefix.has_class else []), *([taxa] if prefix.has_taxa else [])]


def plan_crops(detections: list[Detection], image_height: int, image_width: int, settings: CropSettings,
               taxonomy_by_box: Mapping[Box, Taxonomy] = MappingProxyType({})) -> list[Rect]:
    """
    Plans the crop rectangles the crop mode frames.

    Args:
        detections: The detections to frame. Only the box and score are read.
        image_height: The height of the image.
        image_width: The width of the image.
        settings: Crop mode, padding, aspect ratio and taxon confidence to apply.
        taxonomy_by_box: What the classifier named the detections, read by
            BEST_CLASSIFICATION only. Detections missing here count as unidentified.
    """
    return [rect for rect, _, _ in _plan_crop_targets(list(enumerate(detections, start=1)), image_height, image_width,
                                                      settings, taxonomy_by_box)]


def _crop_ending(ext: str, number: int | str) -> str:
    """
    What the name of a crop ends with, for an image with the extension ext.
    One that crops do not keep goes before it, so the crops of IMG.ARW
    (IMG_ARW_crop_1.png) do not overwrite those of IMG.PNG.
    """
    crop_ext = crop_extension(ext)
    source = "" if crop_ext == ext else f"_{ext.removeprefix('.')}"
    return f"{source}_crop_{number}{crop_ext}"


def safe_name(name: str) -> str:
    """Make a class or taxon name usable in a file name on Windows."""
    return name.translate(_UNSAFE_CHARS).rstrip(". ") or "_"


def taxon_prefix(ranks: Sequence[RankedName]) -> str:
    """
    The file name prefix of a classified detection: its identified ranks
    (see identified_ranks), then "unidentified" for the ranks it missed,
    like "Pomacentridae_Amphiprion_unidentified".
    """
    names = [r.name for r in ranks]
    # The model names species Genus_species, so the genus is already in the species name
    if len(names) == RANK_COUNT:
        return f"{safe_name(names[0])}_{safe_name(names[2])}"
    return "_".join([*(safe_name(n) for n in names), UNIDENTIFIED])


def _plan_crop_targets(numbered: list[tuple[int, Detection]], image_height: int, image_width: int,
                       settings: CropSettings,
                       taxonomy_by_box: Mapping[Box, Taxonomy]) -> list[tuple[Rect, int, Detection]]:
    """The crop rectangles the crop mode frames, each with the number and detection it frames. See plan_crops."""
    # A box without area cannot be framed and would divide by zero in the aspect fit
    chosen = [(n, d) for n, d in numbered if d.box[2] > 0 and d.box[3] > 0]
    if chosen and settings.mode is not CropMode.EACH_OBJECT:
        chosen = [max(chosen, key=lambda item: _crop_priority(item[1], image_height, image_width, settings,
                                                              taxonomy_by_box))]
    return [(_frame(d.box, image_height, image_width, settings.padding, settings.aspect), n, d) for n, d in chosen]


def _crop_priority(detection: Detection, image_height: int, image_width: int, settings: CropSettings,
                   taxonomy_by_box: Mapping[Box, Taxonomy]) -> tuple[float, ...]:
    """Orders detections by how well they fit a crop mode that frames one of them."""
    match settings.mode:
        case CropMode.MOST_CENTERED:
            x, y, w, h = detection.box
            return (-math.hypot(x + w / 2 - image_width / 2, y + h / 2 - image_height / 2),)
        case CropMode.BEST_CLASSIFICATION:
            return _classification_quality(detection, taxonomy_by_box.get(detection.box), settings.taxon_confidence)
        case _:
            return (detection.score,)


def _classification_quality(detection: Detection, taxonomy: Taxonomy | None, taxon_confidence: float) -> tuple[int, float, float]:
    """
    Orders detections by how well they were classified: the deepest
    identified rank first, then the score at that rank, then the detection
    score. Comparing scores across ranks would favor shallow ones, as a
    genus scores the sum of its species. A detection identified at no rank
    is ordered by its detection score alone.
    """
    ranks = identified_ranks(taxonomy, taxon_confidence) if taxonomy else []
    return len(ranks), ranks[-1].score if ranks else 0.0, detection.score


def _frame(box: Box, image_height: int, image_width: int, padding: float, aspect_ratio: tuple[int, int] | str) -> Rect:
    """
    Pads the box by the padding fraction of its size on each side, widens or
    heightens it to the aspect ratio, and shrinks and moves the result to fit
    the image, keeping its center while it fits. The box must have an area.
    """
    x, y, w, h = box
    padding_x, padding_y = int(w * padding), int(h * padding)

    if aspect_ratio == "source-image":
        ratio_w, ratio_h = image_width, image_height
    elif isinstance(aspect_ratio, str):
        ratio_w, ratio_h = w, h
    else:
        ratio_w, ratio_h = aspect_ratio
    target_ratio = ratio_w / ratio_h

    x, y, w, h = x - padding_x, y - padding_y, w + 2 * padding_x, h + 2 * padding_y
    if w / h > target_ratio:
        new_h = int(w / target_ratio)
        y -= (new_h - h) // 2
        h = new_h
    else:
        new_w = int(h * target_ratio)
        x -= (new_w - w) // 2
        w = new_w

    scale = min(1.0, image_width / w, image_height / h)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        x += (w - new_w) // 2
        y += (h - new_h) // 2
        w, h = new_w, new_h

    return min(max(x, 0), image_width - w), min(max(y, 0), image_height - h), w, h
