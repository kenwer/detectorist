import math

from PySide6.QtCore import Property, QObject, QPointF, QSizeF, Signal

# The largest zoom, as a multiple of one image pixel per screen pixel
MAX_ZOOM = 8.0
# The zoom steps of zoom_in and zoom_out
ZOOM_STEP = 1.5


class ViewTransform(QObject):
    """
    Where the image sits in the viewport: its scale in logical pixels per image
    pixel and the widget position of its top left corner. The view is fitted
    until the user zooms. While fitted, a resize refits it, otherwise the image
    point at the viewport's center stays there. Positions are in logical
    widget pixels, 100% zoom is one image pixel per device pixel. A zoom
    without a widget point zooms at the viewport's center.
    """

    changed = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._image_size = QSizeF()
        self._viewport = QSizeF()
        self._dpr = 1.0
        self._scale = 1.0
        self._offset = QPointF()
        self._fitted = True

    def _get_scale(self) -> float:
        return self._scale

    def _get_offset(self) -> QPointF:
        return QPointF(self._offset)

    def _get_image_size(self) -> QSizeF:
        return QSizeF(self._image_size)

    scale = Property(float, _get_scale, notify=changed)
    offset = Property(QPointF, _get_offset, notify=changed)
    imageSize = Property(QSizeF, _get_image_size, notify=changed)

    @property
    def pannable(self) -> bool:
        """Whether the scaled image is larger than the viewport, so panning can move it."""
        return (self._image_size.width() * self._scale > self._viewport.width()
                or self._image_size.height() * self._scale > self._viewport.height())

    @property
    def zoom_percent(self) -> float:
        """The zoom, where 100 is one image pixel per screen pixel."""
        return self._scale * self._dpr * 100

    def _fit_scale(self) -> float:
        if self._image_size.isEmpty() or self._viewport.isEmpty():
            return 1.0
        return min(self._viewport.width() / self._image_size.width(), self._viewport.height() / self._image_size.height())

    def _actual_scale(self) -> float:
        return 1 / self._dpr

    def _viewport_center(self) -> QPointF:
        return QPointF(self._viewport.width() / 2, self._viewport.height() / 2)

    def _clamp_scale(self, scale: float) -> float:
        # The actual size is always within, so zoom_to_actual and toggle_fit_actual need no clamping
        return min(max(scale, min(self._fit_scale(), self._actual_scale())), MAX_ZOOM * self._actual_scale())

    def set_image_size(self, width: float, height: float):
        """Takes a new image, which starts fitted."""
        self._image_size = QSizeF(width, height)
        self.fit()

    def set_viewport(self, size: QSizeF, dpr: float):
        image_center = self._image_point(self._viewport_center())
        self._viewport = QSizeF(size)
        self._dpr = dpr
        if self._fitted:
            self.fit()
        else:
            # A grown viewport can clamp the zoom up to the fit, which then refits on later resizes
            self._place(self._clamp_scale(self._scale), image_center, self._viewport_center())

    def fit(self):
        self._fitted = True
        self._scale = self._fit_scale()
        self._clamp_offset()
        self.changed.emit()

    def zoom_at(self, factor: float, widget_point: QPointF | None = None):
        """Zooms by a factor, keeping the image point under widget_point in place."""
        self._set_scale_at(self._clamp_scale(self._scale * factor), widget_point)

    def zoom_in(self):
        self.zoom_at(ZOOM_STEP)

    def zoom_out(self):
        self.zoom_at(1 / ZOOM_STEP)

    def zoom_to_actual(self):
        self._set_scale_at(self._actual_scale(), None)

    def toggle_fit_actual(self, widget_point: QPointF):
        """Switches a fitted view to 100% at widget_point and any other view back to fitted."""
        if self._fitted:
            self._set_scale_at(self._actual_scale(), widget_point)
        else:
            self.fit()

    def pan_by(self, delta: QPointF):
        self._offset += delta
        self._clamp_offset()
        self.changed.emit()

    def _set_scale_at(self, scale: float, widget_point: QPointF | None):
        point = self._viewport_center() if widget_point is None else widget_point
        self._place(scale, self._image_point(point), point)

    def _place(self, scale: float, image_point: QPointF, widget_point: QPointF):
        """Sets the scale and puts image_point at widget_point."""
        self._scale = scale
        self._fitted = math.isclose(scale, self._fit_scale())
        self._offset = widget_point - image_point * scale
        self._clamp_offset()
        self.changed.emit()

    def _image_point(self, widget_point: QPointF) -> QPointF:
        return (widget_point - self._offset) / self._scale

    def _clamp_offset(self):
        # An image narrower than the viewport is centered, a wider one cannot leave a gap at either edge
        def clamp(offset: float, content: float, viewport: float) -> float:
            if content <= viewport:
                return (viewport - content) / 2
            return min(0.0, max(viewport - content, offset))
        self._offset = QPointF(
            clamp(self._offset.x(), self._image_size.width() * self._scale, self._viewport.width()),
            clamp(self._offset.y(), self._image_size.height() * self._scale, self._viewport.height()))

    def map_point_to_image(self, widget_point: QPointF) -> QPointF | None:
        """The image point under a widget point, or None outside the image."""
        if self._image_size.isEmpty():
            return None
        point = self._image_point(widget_point)
        if 0 <= point.x() < self._image_size.width() and 0 <= point.y() < self._image_size.height():
            return point
        return None
