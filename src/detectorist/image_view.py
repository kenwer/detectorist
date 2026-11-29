import logging
from collections.abc import Set
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import Property, QEvent, QObject, QPointF, QRect, QSize, QSizeF, Qt, QUrl, Signal, Slot
from PySide6.QtGui import (
    QImage,
    QKeyEvent,
    QMouseEvent,
    QNativeGestureEvent,
    QPalette,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtQml import qmlRegisterUncreatableType
from PySide6.QtQuick import QQuickImageProvider
from PySide6.QtQuickWidgets import QQuickWidget
from PySide6.QtWidgets import QWidget

import detectorist.resources_rc  # noqa: F401  # pyright: ignore[reportUnusedImport]  registers the scene at QML_URL

from .detection_bands import DetectionListModel, build_bands
from .detection_style import Color, DetectionStyle, build_class_color_map
from .image_object import ImageObject
from .structures import Box, Detection
from .view_transform import ViewTransform

logger = logging.getLogger(__name__)

# How much one wheel notch (120 eighths of a degree) zooms in
WHEEL_ZOOM_STEP = 1.25
# How far one wheel notch pans, in logical pixels, for a mouse wheel that reports no pixel delta
WHEEL_PAN_STEP = 40.0
# The longest image side the GPU takes as one texture. A longer image is shown downscaled to it.
MAX_TEXTURE_SIDE = 16384

# Compiled into the resources, as a data file named detectorist/ would clash with the Detectorist
# executable on the case insensitive file systems of macOS and Windows
QML_URL = QUrl("qrc:/qml/image_view.qml")
IMAGE_PROVIDER_ID = "detectorist"


class SceneState(QObject):
    """What the QML scene shows besides the detections: the image and the crop rectangles."""

    imageSourceChanged = Signal()
    cropsChanged = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        # What the image provider hands out
        self.image = QImage()
        # Numbers the provider URL, so the scene asks for each new image
        self._image_generation = 0
        self._image_source = ""
        # The crop rectangles in image pixels
        self._crops: list[QRect] = []

    def _get_image_source(self) -> str:
        return self._image_source

    def _get_crops(self) -> list[QRect]:
        return self._crops

    imageSource = Property(str, _get_image_source, notify=imageSourceChanged)
    crops = Property(list, _get_crops, notify=cropsChanged)

    def set_image(self, image: QImage):
        """Shows an image, or none for a null one."""
        self.image = image
        if image.isNull():
            self._image_source = ""
        else:
            # A new URL makes the Image item ask the provider again
            self._image_generation += 1
            self._image_source = f"image://{IMAGE_PROVIDER_ID}/{self._image_generation}"
        self.imageSourceChanged.emit()

    def set_crops(self, crops: list[QRect]):
        # A copy, as the caller's list could change without cropsChanged
        self._crops = list(crops)
        self.cropsChanged.emit()


# QML only receives these as ImageView's initial properties, it never creates them
# The stub types the names as bytes, which PySide rejects at runtime
_register_uncreatable: Any = qmlRegisterUncreatableType
for _qml_type in (ViewTransform, SceneState, DetectionListModel):
    _register_uncreatable(_qml_type, "Detectorist", 1, 0, _qml_type.__name__, "Passed in by ImageView")


class _ImageProvider(QQuickImageProvider):
    """Hands the scene the image shown, whatever generation its URL names."""

    def __init__(self, scene_state: SceneState):
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._scene_state = scene_state

    def requestImage(self, id: str, size: QSize, requestedSize: QSize) -> QImage:
        return self._scene_state.image


def _display_qimage(display: np.ndarray) -> QImage:
    """A QImage of a contiguous 8-bit RGB array, downscaled to fit one GPU texture. It owns its pixels."""
    height, width = display.shape[:2]
    if max(height, width) > MAX_TEXTURE_SIDE:
        factor = MAX_TEXTURE_SIDE / max(height, width)
        display = np.ascontiguousarray(cv2.resize(display, (max(1, round(width * factor)), max(1, round(height * factor))),
                                                  interpolation=cv2.INTER_AREA))
        height, width = display.shape[:2]
    return QImage(display.data, width, height, display.strides[0], QImage.Format.Format_RGB888).copy()


class ImageView(QQuickWidget):
    """
    Shows the image with its detections, masks, labels and planned crops, drawn
    by a Qt Quick scene. The input is handled here rather than in QML, so the
    view's transform has a single owner and the gestures can be tested with
    sent events. It takes no drops and no keys, so they reach the main window.

    Callers see a widget: the Qt Quick plumbing stays private, i.e. the QML
    scene, its image provider, the SceneState and the DetectionListModel,
    whose roles only exist for QML to draw. The view_transform is public, like
    QGraphicsView.transform(), as it depends on no Qt Quick type and holds the
    view state that the zoom actions and the zoom label act on.
    """

    # The box of the detection under the mouse, as given to set_detections, or None
    detection_hovered = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        # Children of this widget, which destroys its scene before Qt deletes its children, so they
        # outlive every binding to them. Owned by Python, they could go first at shutdown, and the
        # bindings would then read null.
        self.view_transform = ViewTransform(self)
        self._detections = DetectionListModel(self)
        self._scene = SceneState(self)
        self._image: ImageObject | None = None
        # The mask color of each class of the loaded model
        self._class_color_map: dict[str, Color] = {}
        # The box under the mouse, so detection_hovered is only sent when it changes
        self._hovered_box: Box | None = None
        # The mouse position over the widget, or None outside it
        self._mouse_pos: QPointF | None = None
        self._drag_from: QPointF | None = None
        self.view_transform.changed.connect(self._update_hover)

        # The engine takes ownership of the provider
        self.engine().addImageProvider(IMAGE_PROVIDER_ID, _ImageProvider(self._scene))
        self.setInitialProperties({
            "viewTransform": self.view_transform,
            "detections": self._detections,
            "scene": self._scene,
        })
        self.setResizeMode(QQuickWidget.ResizeMode.SizeRootObjectToView)
        self.setSource(QML_URL)
        for error in self.errors():
            logger.error("image_view.qml: %s", error.toString())
        self._update_clear_color()
        self.setMouseTracking(True)
        # QQuickWidget accepts drops by default, which would keep them from the main window
        self.setAcceptDrops(False)

    @property
    def image(self) -> ImageObject | None:
        return self._image

    def clear(self):
        """Drops the image with its bands, e.g. while a message is shown in its place."""
        self.hide_bands()
        self._image = None
        self._scene.set_image(QImage())

    def replace_image(self, image_object: ImageObject, display: np.ndarray | None = None):
        """
        Replaces the image to be shown, fitted to the view. display is its
        8-bit RGB display array, built off the GUI thread by the Pipeline.
        Without one it is built here, uncorrected.
        """
        self.hide_bands()
        self._image = image_object
        self._scene.set_image(
            _display_qimage(image_object.display_rgb_8bit(False) if display is None else display))
        self.view_transform.set_image_size(image_object.width, image_object.height)

    def set_display(self, display: np.ndarray):
        """
        Shows another display array of the current image while keeping the
        detection and crop bands and the zoom, e.g. after the exposure
        correction setting changed. The image geometry is unchanged, so the
        bands remain valid.
        """
        if self._image is not None:
            self._scene.set_image(_display_qimage(display))

    def set_class_color_map(self, class_names: list[str]):
        """Fixes each class's mask color for the lifetime of the loaded model."""
        self._class_color_map = build_class_color_map(class_names)

    def set_detections(self, detections: list[Detection], styles: dict[Box, DetectionStyle] | None = None,
                       pending: Set[Box] = frozenset()):
        """Shows the given detections, see build_bands. The boxes in pending, still to be named, get a dashed border."""
        image = self._image
        bands = [] if image is None else build_bands(detections, image, styles or {}, pending, self._class_color_map)
        self._detections.set_bands(bands)
        self._update_hover()

    def set_crop_rects(self, rects: list[QRect]):
        """Shows the crop rectangles, given in image pixels."""
        self._scene.set_crops(rects)

    def hide_bands(self):
        self.set_detections([])
        self.set_crop_rects([])

    @Slot(object)
    def highlight_box(self, box: Box | None):
        """Highlights the detection with the given box, or none for None, see DetectionListModel.set_highlighted_box."""
        self._detections.set_highlighted_box(box)

    @Slot(bool)
    def set_masks_visible(self, visible: bool):
        """Shows or hides the segmentation masks. Hit-testing still uses a hidden mask."""
        self._detections.set_masks_visible(visible)

    @Slot(bool)
    def set_boxes_visible(self, visible: bool):
        """Shows or hides the bounding boxes. Hit-testing still uses a hidden box."""
        self._detections.set_boxes_visible(visible)

    @Slot(bool)
    def set_labels_visible(self, visible: bool):
        """Shows or hides the labels of the detections, see DetectionStyle."""
        self._detections.set_labels_visible(visible)

    def _update_hover(self):
        # Also run when the image zooms, pans or gets new detections, which can put another one under a still mouse.
        # QML has no hit-testing of its own, the masks and boxes are tested here.
        image_point = None if self._mouse_pos is None else self.view_transform.map_point_to_image(self._mouse_pos)
        band = None if image_point is None else self._detections.band_at(image_point)
        box = None if band is None else band.box
        if box != self._hovered_box:
            self._hovered_box = box
            self.highlight_box(box)
            self.detection_hovered.emit(box)

    def _update_viewport(self):
        self.view_transform.set_viewport(QSizeF(self.size()), self.devicePixelRatioF())

    def _update_clear_color(self):
        # The margins around the image follow the palette, which changes with the system's light or dark mode
        self.setClearColor(self.palette().color(QPalette.ColorRole.Window))

    def resizeEvent(self, event: QResizeEvent):
        super().resizeEvent(event)
        self._update_viewport()

    def event(self, event: QEvent) -> bool:
        if isinstance(event, QNativeGestureEvent):
            self._mouse_pos = event.position()
            # The trackpad's pinch, and its two finger double tap macOS calls smart zoom
            if event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                self.view_transform.zoom_at(1 + event.value(), event.position())
                return True
            if event.gestureType() == Qt.NativeGestureType.SmartZoomNativeGesture:
                self.view_transform.toggle_fit_actual(event.position())
                return True
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self._update_viewport()
        return super().event(event)

    def changeEvent(self, event: QEvent):
        if event.type() == QEvent.Type.PaletteChange:
            self._update_clear_color()
        super().changeEvent(event)

    def wheelEvent(self, event: QWheelEvent):
        self._mouse_pos = event.position()
        # Ctrl is Cmd on macOS
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            notches = event.angleDelta().y() / 120
            if notches:
                self.view_transform.zoom_at(WHEEL_ZOOM_STEP ** notches, event.position())
        else:
            pixels = event.pixelDelta()
            delta = QPointF(pixels) if not pixels.isNull() else QPointF(event.angleDelta()) / 120 * WHEEL_PAN_STEP
            self.view_transform.pan_by(delta)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton and self.view_transform.pannable:
            self._drag_from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        self._mouse_pos = event.position()
        if self._drag_from is not None:
            self.view_transform.pan_by(event.position() - self._drag_from)
            self._drag_from = event.position()
        self._update_hover()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton and self._drag_from is not None:
            self._drag_from = None
            self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            self.view_transform.toggle_fit_actual(event.position())
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event: QEvent):
        self._mouse_pos = None
        self._update_hover()
        super().leaveEvent(event)

    def keyPressEvent(self, event: QKeyEvent):
        # The scene takes no keys, the main window navigates the image list with them
        event.ignore()
