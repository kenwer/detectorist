pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Shapes
import Detectorist

// Draws what ImageView holds. It takes no input and keeps no state of its own:
// the view's transform, the detections and the crops all come from Python.
Item {
    id: root

    required property ViewTransform viewTransform
    required property DetectionListModel detections
    required property SceneState scene
    readonly property color cropBorderColor: "#ffa500"
    // #AARRGGBB, the border color nearly transparent
    readonly property color cropFillColor: "#05ffa500"

    // The image and the masks, scaled with the view
    Item {
        id: content
        x: root.viewTransform.offset.x
        y: root.viewTransform.offset.y
        width: root.viewTransform.imageSize.width
        height: root.viewTransform.imageSize.height
        scale: root.viewTransform.scale
        transformOrigin: Item.TopLeft

        Image {
            anchors.fill: parent
            source: root.scene.imageSource
            cache: false
            smooth: true
            mipmap: true
        }

        Repeater {
            model: root.detections

            Shape {
                id: mask

                required property bool maskVisible
                required property color maskColor
                required property bool highlighted
                required property color color
                required property var contours

                anchors.fill: parent
                visible: maskVisible
                asynchronous: true
                preferredRendererType: Shape.CurveRenderer
                // The highlighted mask is drawn over the others
                z: highlighted ? 1 : 0

                ShapePath {
                    fillColor: mask.maskColor
                    fillRule: ShapePath.OddEvenFill
                    strokeColor: mask.highlighted ? mask.color : "transparent"
                    // Two screen pixels wide at any zoom
                    strokeWidth: mask.highlighted ? 2 / root.viewTransform.scale : -1
                    PathMultiline { paths: mask.contours }
                }
            }
        }
    }

    // The borders and labels, kept at their screen size while the image zooms
    Repeater {
        model: root.scene.crops

        Band {
            required property rect modelData
            imageRect: modelData
            borderColor: root.cropBorderColor
            fillColor: root.cropFillColor
        }
    }

    Repeater {
        model: root.detections

        Item {
            id: detection

            required property rect rect
            required property color borderColor
            required property int borderWidth
            required property color fillColor
            required property bool pending
            required property bool boxVisible
            required property string label
            required property color color
            required property color textColor
            required property bool highlighted

            anchors.fill: parent
            // The highlighted label is drawn last, so labels it overlaps do not cover it
            z: highlighted ? 1 : 0

            Band {
                id: band
                visible: detection.boxVisible
                imageRect: detection.rect
                borderColor: detection.borderColor
                borderWidth: detection.borderWidth
                fillColor: detection.fillColor
                dashed: detection.pending
            }

            TextMetrics {
                id: boldMetrics
                font.bold: true
                text: detection.label
            }

            Rectangle {
                visible: detection.label !== ""
                // Sized for bold whether or not the label is highlighted, so hovering does not widen it
                width: boldMetrics.advanceWidth + 6
                height: boldMetrics.height + 2
                x: band.x
                // Above the box, or inside it where the box touches the top of the view
                y: band.y - height >= 0 ? band.y - height : band.y
                color: detection.color

                Text {
                    anchors.centerIn: parent
                    text: detection.label
                    color: detection.textColor
                    font.bold: detection.highlighted
                }
            }
        }
    }

    // A rectangle given in image pixels, drawn at whole screen pixels with its border inside it
    component Band: Shape {
        id: bandShape

        property rect imageRect
        property color borderColor
        property int borderWidth: 1
        property color fillColor
        property bool dashed: false

        x: Math.floor(imageRect.x * root.viewTransform.scale + root.viewTransform.offset.x)
        y: Math.floor(imageRect.y * root.viewTransform.scale + root.viewTransform.offset.y)
        width: Math.floor(imageRect.width * root.viewTransform.scale)
        height: Math.floor(imageRect.height * root.viewTransform.scale)

        ShapePath {
            strokeColor: bandShape.borderColor
            strokeWidth: bandShape.borderWidth
            strokeStyle: bandShape.dashed ? ShapePath.DashLine : ShapePath.SolidLine
            fillColor: bandShape.fillColor
            joinStyle: ShapePath.MiterJoin
            capStyle: ShapePath.FlatCap
            PathRectangle {
                x: bandShape.borderWidth / 2
                y: bandShape.borderWidth / 2
                width: Math.max(0, bandShape.width - bandShape.borderWidth)
                height: Math.max(0, bandShape.height - bandShape.borderWidth)
            }
        }
    }
}
