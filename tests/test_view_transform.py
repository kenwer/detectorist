"""Tests for ViewTransform, the zoom and pan state of the image view."""

import pytest
from PySide6.QtCore import QPointF, QSizeF

from detectorist.view_transform import MAX_ZOOM, ViewTransform


@pytest.fixture
def transform():
    # A 200x100 image in a 400x400 viewport fits at scale 2, centered vertically
    transform = ViewTransform()
    transform.set_viewport(QSizeF(400, 400), 1.0)
    transform.set_image_size(200, 100)
    return transform


def test_a_new_image_is_fitted_and_centered(transform):
    assert transform._fitted
    assert transform.scale == 2
    assert transform.offset == QPointF(0, 100)


def test_zooming_keeps_the_image_point_under_the_cursor(transform):
    cursor = QPointF(100, 150)
    before = transform.map_point_to_image(cursor)

    transform.zoom_at(3, cursor)

    assert transform.scale == 6
    assert not transform._fitted
    assert transform.map_point_to_image(cursor) == before


def test_zoom_is_limited_to_the_fit_or_actual_size_and_to_the_largest_zoom(transform):
    # This image fits above actual size, so it can be zoomed out to actual size
    transform.zoom_at(0.01, QPointF(200, 200))
    assert transform.scale == 1

    transform.set_viewport(QSizeF(100, 100), 1.0)  # fits at 0.5
    transform.zoom_at(0.01, QPointF(50, 50))
    assert transform.scale == 0.5
    assert transform._fitted

    transform.zoom_at(1000, QPointF(200, 200))
    assert transform.scale == MAX_ZOOM


def test_actual_size_is_one_image_pixel_per_device_pixel(transform):
    transform.set_viewport(QSizeF(400, 400), 2.0)

    transform.zoom_to_actual()

    assert transform.scale == 0.5
    assert transform.zoom_percent == pytest.approx(100)


def test_panning_stops_at_the_image_edges(transform):
    transform.zoom_at(4, QPointF(200, 200))  # the image is now 1600x800

    transform.pan_by(QPointF(10_000, 10_000))
    assert transform.offset == QPointF(0, 0)

    transform.pan_by(QPointF(-10_000, -10_000))
    assert transform.offset == QPointF(400 - 1600, 400 - 800)


def test_an_axis_smaller_than_the_viewport_stays_centered(transform):
    transform.zoom_at(1.5, QPointF(200, 200))  # 600x300, taller viewport than image

    transform.pan_by(QPointF(0, 50))

    assert transform.offset.y() == (400 - 300) / 2


def test_a_resize_refits_a_fitted_view(transform):
    transform.set_viewport(QSizeF(200, 200), 1.0)

    assert transform.scale == 1
    assert transform.offset == QPointF(0, 50)


def test_a_resize_keeps_the_center_of_a_zoomed_view(transform):
    transform.zoom_at(4, QPointF(100, 150))
    center = transform.map_point_to_image(QPointF(200, 200))

    transform.set_viewport(QSizeF(300, 300), 1.0)

    assert transform.scale == 8
    assert transform.map_point_to_image(QPointF(150, 150)) == center


def test_a_zoom_clamped_to_the_fit_by_a_resize_refits_from_then_on():
    transform = ViewTransform()
    transform.set_viewport(QSizeF(400, 300), 1.0)
    transform.set_image_size(4000, 3000)  # fits at 0.1, below actual size
    transform.zoom_at(1.5)

    transform.set_viewport(QSizeF(1200, 900), 1.0)  # fits at 0.3, above the zoom
    assert transform.scale == pytest.approx(0.3)
    assert transform._fitted

    transform.set_viewport(QSizeF(400, 300), 1.0)
    assert transform.scale == pytest.approx(0.1)


def test_toggling_switches_between_fit_and_actual_size(transform):
    transform.toggle_fit_actual(QPointF(200, 200))
    assert transform.scale == 1

    transform.toggle_fit_actual(QPointF(200, 200))
    assert transform._fitted
    assert transform.scale == 2


def test_points_outside_the_image_map_to_none(transform):
    assert transform.map_point_to_image(QPointF(200, 50)) is None
    assert transform.map_point_to_image(QPointF(200, 200)) == QPointF(100, 50)


def test_only_an_image_larger_than_the_viewport_is_pannable(transform):
    assert not transform.pannable

    # At actual size, the 200x100 image sits inside the 400x400 viewport, so it is not fitted but cannot move
    transform.zoom_to_actual()
    assert not transform._fitted
    assert not transform.pannable

    transform.zoom_at(4)
    assert transform.pannable
