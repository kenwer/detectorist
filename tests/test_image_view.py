"""Tests for ImageView, the widget that draws the image with its detections and lets the user zoom it.

A 200x100 image in a 400x400 view is fitted at scale 2 and centered vertically,
so it occupies the widget rectangle (0, 100, 400, 200). The expected widget
rectangles below follow from that. The view is shown, as a hidden Qt Quick
scene neither renders nor learns its size.
"""

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QNativeGestureEvent, QPalette, QPointingDevice, QWheelEvent
from PySide6.QtWidgets import QApplication

from detectorist.detection_bands import Role
from detectorist.detection_style import DetectionStyle
from detectorist.image_object import ImageObject
from detectorist.image_view import ImageView
from detectorist.structures import Detection, PackedMask
from tests.fakes import make_images
from tests.qml_scene import bands, crop_rects, role_values

FISH = Detection((20, 20, 40, 40), 0.9, "Fish")
# The color of the images make_images writes
IMAGE_RGB = (120, 130, 140)


@pytest.fixture
def view(qtbot, tmp_path):
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(400, 400)
    (path,) = make_images(tmp_path, ["image.png"], size=(200, 100))
    view.replace_image(ImageObject.create(path))
    view.show()
    qtbot.waitExposed(view)
    qtbot.waitUntil(lambda: view.view_transform.zoom_percent == 200)
    # The scene loads the image on its next frame
    qtbot.waitUntil(lambda: pixel(view, 200, 200) == IMAGE_RGB)
    return view


def pixel(view, x: int, y: int) -> tuple[int, int, int]:
    return view.grab().toImage().pixelColor(x, y).getRgb()[:3]


def widget_rect(view, image_rect: QRect) -> QRectF:
    """Where the scene draws an image rectangle, before image_view.qml rounds it to whole pixels."""
    transform = view.view_transform
    rect = QRectF(image_rect)
    return QRectF(rect.topLeft() * transform.scale + transform.offset, rect.size() * transform.scale)


def test_clearing_forgets_the_image_and_its_bands(view):
    view.set_detections([FISH])
    view.set_crop_rects([QRect(0, 0, 100, 100)])

    view.clear()

    assert view.image is None
    # Bands only make sense over an image
    assert bands(view) == []
    assert crop_rects(view) == []
    # A display array arriving late, e.g. after an exposure toggle, brings nothing back
    view.set_display(np.zeros((100, 200, 3), dtype=np.uint8))
    assert view.image is None
    assert view._scene.imageSource == ""


def test_an_image_replaces_a_cleared_one(view, tmp_path):
    view.clear()

    (path,) = make_images(tmp_path, ["other.png"], size=(200, 100))
    view.replace_image(ImageObject.create(path))

    assert view.image is not None
    assert view._scene.imageSource.startswith("image://")


def test_detection_band_is_mapped_into_the_scaled_image(view):
    view.set_detections([FISH])

    (band,) = bands(view)
    assert widget_rect(view, band.rect) == QRectF(40, 140, 80, 80)


def test_boxes_are_clamped_to_the_image(view):
    view.set_detections([
        Detection((180, 80, 50, 50), 0.9, "Fish"),
        Detection((-10, -10, 30, 30), 0.8, "Fish"),
    ])

    assert [band.rect for band in bands(view)] == [QRect(180, 80, 20, 20), QRect(0, 0, 20, 20)]


def test_box_outside_the_image_gets_no_band(view):
    view.set_detections([Detection((300, 300, 10, 10), 0.9, "Fish")])

    assert bands(view) == []


def test_setting_boxes_replaces_the_previous_ones(view):
    view.set_detections([FISH, FISH])
    view.set_detections([FISH])

    assert len(bands(view)) == 1


def test_boxes_are_ignored_without_an_image(qtbot):
    view = ImageView()
    qtbot.addWidget(view)

    view.set_detections([FISH])

    assert bands(view) == []


def test_crop_band_is_mapped_and_replaced(view):
    view.set_crop_rects([QRect(0, 0, 100, 100), QRect(100, 0, 100, 100)])
    view.set_crop_rects([QRect(0, 0, 100, 100)])

    (rect,) = crop_rects(view)
    assert widget_rect(view, rect) == QRectF(0, 100, 200, 200)


def test_mask_toggle_hides_only_the_masks(view, qtbot):
    # Inside the image, which the mask covers, but clear of both bands
    bare = pixel(view, 300, 250)
    mask = np.full((32, 32), 255, dtype=np.uint8)
    view.set_detections([Detection((20, 20, 40, 40), 0.9, "Fish", PackedMask.from_mask(mask))])
    view.set_crop_rects([QRect(0, 0, 100, 100)])
    qtbot.waitUntil(lambda: pixel(view, 300, 250) != bare)

    view.set_masks_visible(False)

    qtbot.waitUntil(lambda: pixel(view, 300, 250) == bare)
    assert role_values(view, Role.BOX_VISIBLE)[0]

    view.set_masks_visible(True)
    qtbot.waitUntil(lambda: pixel(view, 300, 250) != bare)


def test_box_toggle_hides_only_the_boxes_and_keeps_them_hoverable(view):
    view.set_detections([FISH])
    hovered = []
    view.detection_hovered.connect(hovered.append)

    view.set_boxes_visible(False)

    assert not role_values(view, Role.BOX_VISIBLE)[0]
    move_mouse(view, center_of(view, bands(view)[0]))
    assert hovered == [FISH.box]
    # Away again, as the hovered box would be shown while hidden
    move_mouse(view, QPoint(0, 0))

    # A new image's boxes start hidden as well
    view.set_detections([FISH])
    assert not role_values(view, Role.BOX_VISIBLE)[0]

    view.set_boxes_visible(True)
    assert role_values(view, Role.BOX_VISIBLE)[0]


def test_hidden_boxes_are_not_drawn(view, qtbot):
    view.set_detections([FISH])
    # On the band's left border
    qtbot.waitUntil(lambda: pixel(view, 40, 180) != IMAGE_RGB)

    view.set_boxes_visible(False)

    qtbot.waitUntil(lambda: pixel(view, 40, 180) == IMAGE_RGB)


def test_hide_bands_removes_everything(view):
    view.set_detections([FISH])
    view.set_crop_rects([QRect(0, 0, 100, 100)])

    view.hide_bands()

    assert bands(view) == []
    assert crop_rects(view) == []


def test_detections_with_masks_get_bands_with_outlines(view):
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:, :16] = 255
    view.set_class_color_map(["Fish"])

    view.set_detections([Detection((20, 20, 40, 40), 0.9, "Fish", PackedMask.from_mask(mask))])

    (band,) = bands(view)
    assert band.mask is not None and np.array_equal(band.mask, mask)
    # The left half of the mask spans the left half of the 200x100 image
    (outline,) = band.contours
    bounds = outline.boundingRect()
    assert bounds.left() < 5 and 95 < bounds.right() < 100
    assert bounds.top() < 5 and 95 < bounds.bottom() < 100


def test_resizing_the_view_remaps_the_bands(qtbot, view):
    view.set_detections([FISH])
    view.set_crop_rects([QRect(0, 0, 100, 100)])

    view.resize(200, 200)

    qtbot.waitUntil(lambda: widget_rect(view, bands(view)[0].rect) == QRectF(20, 70, 40, 40))
    assert widget_rect(view, crop_rects(view)[0]) == QRectF(0, 50, 100, 100)


def test_widget_points_map_back_to_image_pixels(view):
    assert view.view_transform.map_point_to_image(QPointF(200, 200)) == QPointF(100, 50)
    assert view.view_transform.map_point_to_image(QPointF(10, 10)) is None  # in the margin above the image


def test_highlighting_marks_the_band_of_the_given_box(view):
    view.set_detections([FISH, Detection((60, 60, 80, 80), 0.5, "Fish")])

    view.highlight_box((20, 20, 40, 40))
    assert role_values(view, Role.HIGHLIGHTED) == [True, False]

    view.highlight_box(None)
    assert role_values(view, Role.HIGHLIGHTED) == [False, False]


def send_mouse(view, kind: QEvent.Type, pos: QPoint, button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.NoButton):
    # Sent directly to the scene widget, so no real pointer is needed
    point = QPointF(pos)
    QApplication.sendEvent(view, QMouseEvent(kind, point, point, button, buttons,
                                                             Qt.KeyboardModifier.NoModifier))


def move_mouse(view, pos: QPoint):
    send_mouse(view, QEvent.Type.MouseMove, pos)


def center_of(view, band) -> QPoint:
    return widget_rect(view, band.rect).center().toPoint()


def test_moving_the_mouse_over_a_band_reports_its_box(view):
    view.set_detections([FISH])
    hovered = []
    view.detection_hovered.connect(hovered.append)
    center = center_of(view, bands(view)[0])

    move_mouse(view, center)
    move_mouse(view, center + QPoint(1, 0))
    move_mouse(view, QPoint(0, 0))

    # Once per change
    assert hovered == [FISH.box, None]


def test_a_hovered_band_is_highlighted_until_the_mouse_leaves_it(view):
    view.set_detections([FISH])

    move_mouse(view, center_of(view, bands(view)[0]))
    assert role_values(view, Role.HIGHLIGHTED)[0]

    move_mouse(view, QPoint(0, 0))
    assert not role_values(view, Role.HIGHLIGHTED)[0]


def test_a_hovered_detection_stays_hovered_until_it_is_gone(view):
    view.set_detections([FISH])
    hovered = []
    view.detection_hovered.connect(hovered.append)
    move_mouse(view, center_of(view, bands(view)[0]))

    view.set_detections([FISH])
    assert hovered == [FISH.box]

    view.set_detections([])
    assert hovered == [FISH.box, None]


def test_a_smaller_box_takes_priority_where_boxes_overlap(view):
    big = Detection((10, 10, 90, 90), 0.9, "Fish")
    small = Detection((30, 30, 50, 50), 0.9, "Fish")
    view.set_detections([big, small])
    hovered = []
    view.detection_hovered.connect(hovered.append)

    move_mouse(view, center_of(view, bands(view)[1]))

    assert hovered == [small.box]


def test_a_highlighted_box_is_shown_while_boxes_are_hidden(view):
    view.set_detections([FISH, Detection((60, 60, 80, 80), 0.5, "Fish")])
    view.set_boxes_visible(False)

    view.highlight_box(FISH.box)
    assert role_values(view, Role.BOX_VISIBLE) == [True, False]

    view.highlight_box(None)
    assert role_values(view, Role.BOX_VISIBLE) == [False, False]


def test_a_highlighted_mask_is_drawn_while_masks_and_boxes_are_hidden(view, qtbot):
    # Inside the image, which the mask covers, but clear of the band
    hidden = pixel(view, 300, 250)
    mask = np.full((32, 32), 255, dtype=np.uint8)
    view.set_detections([Detection((20, 20, 40, 40), 0.9, "Fish", PackedMask.from_mask(mask))])
    view.set_masks_visible(False)
    view.set_boxes_visible(False)

    view.highlight_box((20, 20, 40, 40))

    qtbot.waitUntil(lambda: pixel(view, 300, 250) != hidden)
    # The mask shows the detection, so its box stays hidden
    assert not role_values(view, Role.BOX_VISIBLE)[0]

    view.highlight_box(None)
    qtbot.waitUntil(lambda: pixel(view, 300, 250) == hidden)


def test_highlighting_lasts_across_new_bands(view):
    view.highlight_box(FISH.box)

    view.set_detections([FISH])

    assert role_values(view, Role.HIGHLIGHTED)[0]


def test_a_given_style_sets_the_band_color_and_opacity(view):
    view.set_detections([FISH], styles={FISH.box: DetectionStyle((0, 0, 230), 0.5, "Labridae")})

    color = bands(view)[0].border_color(False)
    assert (color.red(), color.green(), color.blue(), color.alpha()) == (0, 0, 230, int(10 + 0.5 * 245))


def test_labels_are_drawn_above_their_box_until_hidden(view, qtbot):
    view.set_detections([FISH], styles={FISH.box: DetectionStyle((0, 0, 230), 0.5, "Labridae")})
    # In the label's left padding, just above the band at (40, 140)
    qtbot.waitUntil(lambda: pixel(view, 41, 137) == (0, 0, 230))

    view.set_labels_visible(False)

    qtbot.waitUntil(lambda: pixel(view, 41, 137) != (0, 0, 230))


def wheel(view, pos: QPoint, angle: QPoint | None = None, pixels: QPoint | None = None,
          modifiers=Qt.KeyboardModifier.NoModifier):
    point = QPointF(pos)
    QApplication.sendEvent(view, QWheelEvent(point, point, pixels or QPoint(), angle or QPoint(),
                                                             Qt.MouseButton.NoButton,
                                                             modifiers, Qt.ScrollPhase.NoScrollPhase, False))


def test_ctrl_wheel_zooms_around_the_mouse(view):
    view.set_detections([FISH])
    under_mouse = view.view_transform.map_point_to_image(QPointF(200, 200))

    # Four notches, enough for the image to outgrow the viewport on both axes
    wheel(view, QPoint(200, 200), angle=QPoint(0, 480), modifiers=Qt.KeyboardModifier.ControlModifier)

    scale = 2 * 1.25 ** 4
    assert view.view_transform.scale == pytest.approx(scale)
    assert view.view_transform.map_point_to_image(QPointF(200, 200)) == under_mouse
    assert widget_rect(view, bands(view)[0].rect).width() == pytest.approx(40 * scale)


def test_a_plain_wheel_pans_a_zoomed_image(view):
    view.view_transform.zoom_at(4, QPointF(200, 200))
    before = view.view_transform.offset

    wheel(view, QPoint(200, 200), pixels=QPoint(-30, 10))

    assert view.view_transform.offset == before + QPointF(-30, 10)


def test_a_pinch_zooms_around_the_gesture(view):
    point = QPointF(100, 150)
    under_fingers = view.view_transform.map_point_to_image(point)

    QApplication.sendEvent(view, QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture, QPointingDevice.primaryPointingDevice(), 2, point, point, point,
        2.0, QPointF(), 0))

    assert view.view_transform.scale == pytest.approx(6)
    assert view.view_transform.map_point_to_image(point) == under_fingers


def test_double_click_toggles_between_fit_and_actual_size(view):
    send_mouse(view, QEvent.Type.MouseButtonDblClick, QPoint(100, 150), Qt.MouseButton.LeftButton,
               Qt.MouseButton.LeftButton)
    assert view.view_transform.zoom_percent == pytest.approx(100)
    assert not view.view_transform._fitted

    send_mouse(view, QEvent.Type.MouseButtonDblClick, QPoint(100, 150), Qt.MouseButton.LeftButton,
               Qt.MouseButton.LeftButton)
    assert view.view_transform._fitted
    assert view.view_transform.scale == 2


def test_dragging_pans_a_zoomed_image(view):
    view.view_transform.zoom_at(4, QPointF(200, 200))
    before = view.view_transform.offset

    send_mouse(view, QEvent.Type.MouseButtonPress, QPoint(200, 200), Qt.MouseButton.LeftButton,
               Qt.MouseButton.LeftButton)
    send_mouse(view, QEvent.Type.MouseMove, QPoint(230, 190), buttons=Qt.MouseButton.LeftButton)
    send_mouse(view, QEvent.Type.MouseButtonRelease, QPoint(230, 190), Qt.MouseButton.LeftButton)

    assert view.view_transform.offset == before + QPointF(30, -10)


def test_hovering_finds_the_band_after_zooming(view):
    view.set_detections([FISH])
    view.view_transform.zoom_at(4, QPointF(0, 100))

    move_mouse(view, center_of(view, bands(view)[0]))

    assert role_values(view, Role.HIGHLIGHTED)[0]


def test_zooming_under_a_still_mouse_updates_the_hovered_band(view):
    view.set_detections([FISH])
    hovered = []
    view.detection_hovered.connect(hovered.append)
    # The image's center at the fit, inside the band once zoomed in at the image's top left corner
    move_mouse(view, QPoint(200, 200))
    assert hovered == []

    view.view_transform.zoom_at(4, QPointF(0, 100))

    assert hovered == [FISH.box]


def test_a_new_image_starts_fitted(view, tmp_path):
    view.view_transform.zoom_in()
    assert not view.view_transform._fitted

    (path,) = make_images(tmp_path, ["other.png"], size=(100, 200))
    view.replace_image(ImageObject.create(path))

    assert view.view_transform._fitted
    assert view.view_transform.scale == 2


def test_an_exposure_change_keeps_the_zoom(view):
    view.view_transform.zoom_in()
    scale = view.view_transform.scale

    view.set_display(np.zeros((100, 200, 3), dtype=np.uint8))

    assert view.view_transform.scale == scale


def test_the_view_owns_the_objects_its_bindings_read(view):
    # QQuickWidget destroys its scene before Qt deletes its children, so as its children these
    # outlive every binding. Owned by Python, they could go first at shutdown,
    # depending on the order Python and Qt tear down in, and each binding would then read null.
    assert all(obj.parent() is view for obj in (view.view_transform, view._detections, view._scene))


def test_the_margins_follow_a_palette_change(view, qtbot):
    palette = view.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(10, 20, 30))

    view.setPalette(palette)

    # Above the image, which spans the rows 100 to 300
    qtbot.waitUntil(lambda: pixel(view, 200, 20) == (10, 20, 30))
