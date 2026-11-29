from collections.abc import Mapping, Set
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import Any

import numpy as np
from PySide6.QtCore import (
    QAbstractListModel,
    QByteArray,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPointF,
    QRect,
    QRectF,
    Qt,
)
from PySide6.QtGui import QColor, QPolygonF

from .detection_style import MASK_COLORS, Color, DetectionStyle
from .image_object import ImageObject
from .image_utils import mask_contours
from .structures import Box, Detection, clamp_box

DETECTION_BORDER_COLOR_RGB = (0, 255, 0)

_DEFAULT_PARENT = QModelIndex()


@dataclass(frozen=True, eq=False)
class DetectionBand:
    """One detection as drawn, with its box and style as given to ImageView.set_detections."""
    box: Box
    # The box clamped to the image, in image pixels
    rect: QRect
    detection_style: DetectionStyle
    # The unpacked uint8 mask, at model resolution over the whole image
    mask: np.ndarray | None
    # Mask pixels per image pixel along x and y
    mask_scale: tuple[float, float]
    # In mask pixels
    mask_area: int | None
    # The mask's outlines in image pixels
    contours: list[QPolygonF]
    # Still to be named by the classifier, drawn with a dashed border
    pending: bool
    # Whether the box is tinted. A segmentation model's masks show the objects, so its boxes are not.
    filled: bool

    @property
    def color(self) -> QColor:
        return QColor(*self.detection_style.color)

    def border_color(self, highlighted: bool) -> QColor:
        # A highlighted border is opaque, as that of a low scoring detection is nearly transparent
        alpha = 255 if highlighted else int(10 + self.detection_style.score * (255 - 10))
        return QColor(*self.detection_style.color, alpha)

    @property
    def fill_color(self) -> QColor:
        return QColor(*self.detection_style.color, int(self.detection_style.score * 20) if self.filled else 0)

    def mask_color(self, highlighted: bool) -> QColor:
        return QColor(*self.detection_style.color, 160 if highlighted else int(self.detection_style.score * 140))

    @property
    def text_color(self) -> QColor:
        # Text in the box's color would be unreadable on some images, so the color is the background
        r, g, b = self.detection_style.color
        return QColor(Qt.GlobalColor.black if 0.299 * r + 0.587 * g + 0.114 * b > 140 else Qt.GlobalColor.white)

    def contains(self, image_point: QPointF) -> bool:
        """Whether an image point lies on the band's mask, or on its box when it has none."""
        if self.mask is None:
            return QRectF(self.rect).contains(image_point)
        mx = int(image_point.x() * self.mask_scale[0])
        my = int(image_point.y() * self.mask_scale[1])
        return 0 <= my < self.mask.shape[0] and 0 <= mx < self.mask.shape[1] and self.mask[my, mx] > 128

    @property
    def hit_priority(self) -> tuple[int, int]:
        # Smaller objects come first, as they take priority when overlapping a larger one.
        # Masks are tested before boxes, as a mask's area and a box's area are not comparable.
        if self.mask_area is not None:
            return 0, self.mask_area
        return 1, self.rect.width() * self.rect.height()


def build_bands(detections: list[Detection], image: ImageObject, styles: Mapping[Box, DetectionStyle],
                pending: Set[Box], class_color_map: Mapping[str, Color]) -> list[DetectionBand]:
    """
    The bands of the detections that overlap the image. styles maps a
    detection's box to its DetectionStyle (see taxon_styles), in place of the
    color of its class and its detection score. Class colors only apply to a
    segmentation model's detections.
    """
    has_masks = any(mask is not None for *_, mask in detections)
    color_map: Mapping[str, Color] = class_color_map if has_masks else {}
    fallback_color = MASK_COLORS[0] if has_masks else DETECTION_BORDER_COLOR_RGB
    bands: list[DetectionBand] = []
    for box, score, class_name, packed_mask in detections:
        x1, y1, x2, y2 = clamp_box(box, image.width, image.height)
        if not (x2 > x1 and y2 > y1):
            continue
        # Only the masks of the detections shown are unpacked, not all the model returned
        mask = None if packed_mask is None else packed_mask.to_mask()
        # The mask spans the whole image at the model's resolution
        mask_scale = (1.0, 1.0) if mask is None else (mask.shape[1] / image.width, mask.shape[0] / image.height)
        bands.append(DetectionBand(
            box=box, rect=QRect(x1, y1, x2 - x1, y2 - y1),
            detection_style=styles.get(box) or DetectionStyle(color_map.get(class_name, fallback_color), score),
            mask=mask, mask_scale=mask_scale, mask_area=None if packed_mask is None else packed_mask.area,
            contours=[] if mask is None else _image_contours(mask, mask_scale), pending=box in pending,
            filled=not has_masks))
    return bands


def _image_contours(mask: np.ndarray, mask_scale: tuple[float, float]) -> list[QPolygonF]:
    sx, sy = mask_scale
    return [QPolygonF([QPointF(x / sx, y / sy) for x, y in contour.tolist()]) for contour in mask_contours(mask)]


class Role(IntEnum):
    """The roles of DetectionListModel. QML sees each by its name in camel case, e.g. BORDER_COLOR as borderColor."""
    RECT = int(Qt.ItemDataRole.UserRole) + 1
    CONTOURS = auto()
    BORDER_COLOR = auto()
    BORDER_WIDTH = auto()
    FILL_COLOR = auto()
    PENDING = auto()
    BOX_VISIBLE = auto()
    MASK_VISIBLE = auto()
    MASK_COLOR = auto()
    COLOR = auto()
    LABEL = auto()
    TEXT_COLOR = auto()
    HIGHLIGHTED = auto()

    @property
    def qml_name(self) -> str:
        first, *rest = self.name.lower().split("_")
        return first + "".join(word.title() for word in rest)


# The roles that follow the visibility and the highlight. The others only change in set_bands.
STYLE_ROLES = [Role.BORDER_COLOR, Role.BORDER_WIDTH, Role.BOX_VISIBLE, Role.MASK_VISIBLE, Role.MASK_COLOR, Role.LABEL,
               Role.HIGHLIGHTED]


class DetectionListModel(QAbstractListModel):
    """
    The detection bands as the QML scene draws them, with what decides how each
    is drawn: the visibility of masks, boxes and labels, and the highlighted
    detection. Hidden masks and boxes still count for band_at. The state
    changes only through its setters, which tell the scene what changed.
    """

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._bands: list[DetectionBand] = []
        # The bands in the order band_at tests them
        self._hit_order: list[DetectionBand] = []
        self._masks_visible = True
        self._boxes_visible = True
        self._labels_visible = True
        # Kept across set_bands, as a results row can stay hovered while the detections refresh
        self._highlighted_box: Box | None = None

    def roleNames(self) -> dict[int, QByteArray]:
        return {role: QByteArray(role.qml_name.encode()) for role in Role}

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = _DEFAULT_PARENT) -> int:
        return 0 if parent.isValid() else len(self._bands)

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._bands) or role not in Role:
            return None
        band = self._bands[index.row()]
        match Role(role):
            case Role.RECT:
                return QRectF(band.rect)
            case Role.CONTOURS:
                return band.contours
            case Role.BORDER_COLOR:
                return band.border_color(self._is_highlighted(band))
            case Role.BORDER_WIDTH:
                # Wide only without a label, as the label then has nothing to show the highlight
                return 3 if self._is_highlighted(band) and not self._label(band) else 1
            case Role.FILL_COLOR:
                return band.fill_color
            case Role.PENDING:
                return band.pending
            case Role.BOX_VISIBLE:
                return self._box_visible(band)
            case Role.MASK_VISIBLE:
                return self._mask_visible(band)
            case Role.MASK_COLOR:
                return band.mask_color(self._is_highlighted(band))
            case Role.COLOR:
                return band.color
            case Role.LABEL:
                return self._label(band)
            case Role.TEXT_COLOR:
                return band.text_color
            case Role.HIGHLIGHTED:
                return self._is_highlighted(band)

    def _label(self, band: DetectionBand) -> str:
        """The label drawn on the band, empty while labels are hidden or the band has none."""
        label = band.detection_style.label
        return label if self._labels_visible and label is not None else ""

    def _is_highlighted(self, band: DetectionBand) -> bool:
        return band.box == self._highlighted_box

    def _box_visible(self, band: DetectionBand) -> bool:
        """Whether the band's box is drawn. Without a mask, the box is the only shape that can show the highlighted detection."""
        return self._boxes_visible or (band.mask is None and self._is_highlighted(band))

    def _mask_visible(self, band: DetectionBand) -> bool:
        """Whether the band's mask is drawn. A highlighted one always is, even while masks are hidden."""
        return band.mask is not None and (self._masks_visible or self._is_highlighted(band))

    def set_bands(self, bands: list[DetectionBand]):
        self.beginResetModel()
        # A copy, as the caller's list could change without a model reset
        self._bands = list(bands)
        # Sorted once here rather than on every mouse move
        self._hit_order = sorted(bands, key=lambda band: band.hit_priority)
        self.endResetModel()

    def band_at(self, image_point: QPointF) -> DetectionBand | None:
        """The band under an image point, or None. Over a segmentation model's band, only its mask counts."""
        return next((band for band in self._hit_order if band.contains(image_point)), None)

    def set_highlighted_box(self, box: Box | None):
        """
        Draws the detection with the given box highlighted, and the others as
        usual. None highlights none. It is shown in the shape that hovering it
        uses, its mask or else its box, even while masks or boxes are hidden.
        """
        self._highlighted_box = box
        self._refresh()

    def set_masks_visible(self, visible: bool):
        self._masks_visible = visible
        self._refresh()

    def set_boxes_visible(self, visible: bool):
        self._boxes_visible = visible
        self._refresh()

    def set_labels_visible(self, visible: bool):
        self._labels_visible = visible
        self._refresh()

    def _refresh(self):
        # Not the geometry: new contours would make every mask shape triangulate again
        if self._bands:
            self.dataChanged.emit(self.index(0), self.index(len(self._bands) - 1), STYLE_ROLES)
