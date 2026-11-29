"""Reads what ImageView hands its QML scene.

ImageView keeps the scene's models private, as only QML reads them. These
helpers are the one place the tests reach into them. Where QML binds to a
role, they read it as QML does, through the model's data().
"""

from typing import Any

from PySide6.QtCore import QRect

from detectorist.detection_bands import DetectionBand, Role
from detectorist.image_view import ImageView
from detectorist.structures import Box


def bands(view: ImageView) -> list[DetectionBand]:
    """The detections shown."""
    return list(view._detections._bands)


def role_values(view: ImageView, role: Role) -> list[Any]:
    """What QML reads for the role, for each detection."""
    model = view._detections
    return [model.data(model.index(row), role) for row in range(model.rowCount())]


def highlighted_boxes(view: ImageView) -> list[Box]:
    return [band.box for band, on in zip(bands(view), role_values(view, Role.HIGHLIGHTED), strict=True) if on]


def crop_rects(view: ImageView) -> list[QRect]:
    """The crop rectangles shown, in image pixels."""
    return list(view._scene._crops)
