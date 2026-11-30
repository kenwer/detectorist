# Not strict: piexif has no type stubs
# pyright: standard
import functools
import logging
import os
import shutil
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Self

import cv2
import numpy as np
import piexif
from PIL import Image as PILImage

from . import image_utils, utils
from .structures import ImageMode

logger = logging.getLogger(__name__)

# piexif's form of an image's EXIF: the tags of each IFD, keyed by its name like "0th" or "Exif"
type ExifDict = dict[str, Any]

# Magic number of macOS ._ sidecar files that store extended attributes
APPLEDOUBLE_MAGIC = b"\x00\x05\x16\x07"

# cv2 conversion code from a source ImageMode to a target channel order, or
# None when the memory layout already matches. Converting straight from the
# source mode avoids intermediate full-frame passes: an RGB source asked for
# RGB pays only the bit-depth step instead of an RGB->BGR->RGB round trip.
_COLOR_CONVERSIONS = {
    (ImageMode.BGR, ImageMode.BGR): None,
    (ImageMode.BGRA, ImageMode.BGR): cv2.COLOR_BGRA2BGR,
    (ImageMode.RGB, ImageMode.BGR): cv2.COLOR_RGB2BGR,
    (ImageMode.RGBA, ImageMode.BGR): cv2.COLOR_RGBA2BGR,
    (ImageMode.GRAY, ImageMode.BGR): cv2.COLOR_GRAY2BGR,
    (ImageMode.BGR, ImageMode.RGB): cv2.COLOR_BGR2RGB,
    (ImageMode.BGRA, ImageMode.RGB): cv2.COLOR_BGRA2RGB,
    (ImageMode.RGB, ImageMode.RGB): None,
    (ImageMode.RGBA, ImageMode.RGB): cv2.COLOR_RGBA2RGB,
    (ImageMode.GRAY, ImageMode.RGB): cv2.COLOR_GRAY2RGB,
}


def _is_appledouble_file(path: str) -> bool:
    """Reads the leading magic number to confirm an AppleDouble sidecar."""
    try:
        with open(utils.long_path(path), "rb") as fh:
            return fh.read(4) == APPLEDOUBLE_MAGIC
    except OSError:
        return False


@functools.cache
def supported_extensions() -> tuple[str, ...]:
    """
    Returns the image file extensions all format adapters support combined.
    Imports are local to prevent circular dependencies.
    """
    from .heif_image_object import HEIF_EXTENSIONS
    from .pillow_image_object import STANDARD_IMG_EXTENSIONS
    from .raw_image_object import RAW_EXTENSIONS
    return HEIF_EXTENSIONS + RAW_EXTENSIONS + STANDARD_IMG_EXTENSIONS


def crop_extension(extension: str) -> str:
    """The extension of the crops of an image file with the given one. RAW formats cannot be written, so PNG stands in."""
    from .raw_image_object import RAW_EXTENSIONS
    return ".png" if extension.lower() in RAW_EXTENSIONS else extension


def is_supported_image(path: str) -> bool:
    """Whether path has the extension of a supported image, in any case."""
    return path.lower().endswith(supported_extensions())


def list_supported_images(folder_path: str) -> list[str]:
    """
    Returns sorted basenames of supported image files in folder_path.

    It excludes macOS AppleDouble sidecar files (e.g. "._IMG_1234.HIF").
    """
    entries = os.listdir(utils.long_path(folder_path))
    supported = [f for f in entries if is_supported_image(f)]
    full_paths = [os.path.join(folder_path, f) for f in supported]
    kept = filter_out_appledouble_files(full_paths)
    return sorted(os.path.basename(p) for p in kept)


def filter_out_appledouble_files(file_paths: list[str]) -> list[str]:
    """
    Returns file_paths with macOS AppleDouble sidecar files removed.

    A sidecar and its original always live in the same directory, so
    paths are grouped by directory before checking. A "._NAME" entry is
    removed if a "NAME" sibling exists in the same directory (the
    common case). Otherwise its leading bytes are checked against the
    AppleDouble magic number.
    """
    names_by_dir: dict[str, set[str]] = {}
    for p in file_paths:
        names_by_dir.setdefault(os.path.dirname(p), set()).add(os.path.basename(p))

    result = []
    for p in file_paths:
        name = os.path.basename(p)
        if name.startswith("._"):
            if name[2:] in names_by_dir[os.path.dirname(p)]:
                continue
            if _is_appledouble_file(p):
                continue
        result.append(p)
    return result


@dataclass(frozen=True)
class OpenedPaths:
    """
    Paths given to open, by drag and drop or on the command line, sorted
    into a folder and files. The image list holds a single folder, so the
    export has one source folder.
    """

    folder: str | None  # the first folder among the paths
    files: list[str]  # the existing files, without AppleDouble sidecars
    missing: list[str]  # the paths that do not exist
    # Whether the paths are one folder, files in one folder, or both. Only
    # parent folders are compared, as listing one mid-drag could stall on a slow share.
    in_one_folder: bool

    @classmethod
    def from_paths(cls, paths: Iterable[str]) -> Self:
        paths = list(paths)
        folders = [p for p in paths if os.path.isdir(utils.long_path(p))]
        others = [p for p in paths if p not in folders]
        files = [p for p in others if os.path.isfile(utils.long_path(p))]
        parents = {*folders, *(os.path.dirname(p) for p in others)}
        return cls(folder=folders[0] if folders else None, files=filter_out_appledouble_files(files),
                   missing=[p for p in others if p not in files], in_one_folder=len(parents) == 1)

    @property
    def images(self) -> list[str]:
        """The supported images among files."""
        return [f for f in self.files if is_supported_image(f)]

    @property
    def unsupported(self) -> int:
        """How many files are not supported images."""
        return len(self.files) - len(self.images)


class ImageObject (ABC):
    """
    An abstract base class for image processing.

    This class and its subclasses are used to handle image loading and
    processing. It should be instantiated using the `create(image_path)`
    factory method, which returns an appropriate subclass based on the
    image file type.

    It provides methods for various image utility operations and is designed
    to act as the "Model" in an MVC pattern for image data.
    """

    def __init__(self, image_path: str):
        """
        Initializes the ImageObject with an image path.
        Image data loading is handled by subclasses.
        """
        try:
            # Read before the subclass decodes, so a file changing meanwhile looks changed the next time
            self._stamp = utils.FileStamp.from_path(image_path)
        except FileNotFoundError:
            raise FileNotFoundError(f"Error: Image file not found at '{image_path}'") from None

        self._image_path = image_path
        self._image_data = None
        self._original_bpc: int  # set by the subclass that decodes the file
        self._mode: ImageMode
        self._file_extension = os.path.splitext(self.image_path)[1].lower()
        self._exif_dict: ExifDict = {}

    @staticmethod
    def _parse_fraction(value, round_to=2):
        """
        Convert fractional or float-like string to float, handling various edge cases.
        It covers three main scenarios:
            1. Fractional strings ("-3/10")
            2. Float-like strings ("-0.3")
            3. Actual numbers (-0.3)

        Args:
            value (str or numeric): Value to convert
            round_to (int, optional): Number of decimal places to round to. Defaults to 2.

        Returns:
            float or original value if conversion fails
        """
        if isinstance(value, int | float):
            return round(value, round_to)

        if not isinstance(value, str):
            return value

        if '/' in value:
            try:
                num, denom = map(float, value.split('/'))
                return round(num / denom, round_to) if denom != 0 else value
            except (ValueError, TypeError):
                return value  # Failed to parse fraction

        # If not a fraction, try to convert to float directly
        try:
            return round(float(value), round_to)
        except (ValueError, TypeError):
            return value  # Failed to convert, return original

    @staticmethod
    def _format_exposure_time(exposure_time):
        """
        Converts exposure time to a fraction string representation.

        This function takes an exposure time input and converts it to a fraction
        format (numerator/denominator) with a maximum denominator of 8000.

        Args:
            exposure_time (str or numeric): The exposure time to be formatted.
                Can be a string (including existing fraction strings),
                integer, or float.

        Returns:
            str: A fraction representation of the exposure time.
                 - If input is already a fraction string, returns it as-is
                 - If input cannot be converted to float, returns original input
                 - Otherwise, returns a simplified fraction string

        Examples:
            >>> _format_exposure_time(0.005)
            '1/200'
            >>> _format_exposure_time('1/250')
            '1/250'
            >>> _format_exposure_time(1/30)
            '1/30'
        """
        # If it's already a string with '/', return as-is
        if isinstance(exposure_time, str) and '/' in exposure_time:
            return exposure_time

        # Try to convert to float, if it fails, return the original value *shrug*
        try:
            exposure_float = float(exposure_time)
        except (ValueError, TypeError):
            return exposure_time

        # Use Fraction to get a precise rational representation
        frac = Fraction(exposure_float).limit_denominator(8000)

        # Convert to string representation
        return f"{frac.numerator}/{frac.denominator}"

    def _load_exif_data(self):
        """
        Loads EXIF data from the image file using piexif.
        """
        try:
            return piexif.load(self.long_image_path)
        except piexif.InvalidImageDataError:
            # piexif only reads JPEG, TIFF and WebP, so every PNG, BMP or GIF lands here
            logger.debug("No EXIF data read from %s, piexif does not support its format.", self._image_path)
            return {}
        except Exception as e:
            logger.error("Error loading EXIF data for %s: %s", self._image_path, e)
            return {}

    def _get_human_readable_exif_orientation(self, orientation: int) -> str:
        """
        Returns a human-readable string for a classic EXIF orientation value.

        Args:
            orientation (int): The EXIF orientation value (1-8).
        Returns:
            str: A human-readable description of the orientation.
        """
        orientation_map = {
            1: "Normal",
            2: "Mirrored horizontal",
            3: "Rotated 180",
            4: "Mirrored vertical",
            5: "Mirrored horizontal then rotated 90 CCW",
            6: "Rotated 90 CW",
            7: "Mirrored horizontal then rotated 90 CW",
            8: "Rotated 90 CCW"
        }
        return orientation_map.get(orientation, "Unknown")

    def _print_exif_data(self, exif_dict: ExifDict):
        """
        Utility function to print out EXIF data of the given exif_dict.
        """
        if exif_dict:
            #print(f"exif_dict.keys: {exif_dict.keys()}")
            # Print all tags in exif_dict['Exif']
            print("EXIF tags found:")
            for ifd_name in exif_dict:
                print(f"    {ifd_name}:")
                if isinstance(exif_dict[ifd_name], dict):
                    for tag in exif_dict[ifd_name]:
                        tag_name = piexif.TAGS[ifd_name][tag]["name"]
                        if tag_name == "MakerNote": # filter out MakerNote to avoid binary data dump
                            print(f"      {tag_name} ({tag}): <binary data>")
                        else:
                            print(f"      {tag_name} ({tag}): {exif_dict[ifd_name][tag]}")
                else:
                    print(f"      Note: {ifd_name} contains non-dictionary data: {exif_dict[ifd_name]}")

    @staticmethod
    def _gps_to_decimal_degrees(coordinate) -> float | None:
        """
        Converts an EXIF GPS coordinate, a (degrees, minutes, seconds) tuple of
        (numerator, denominator) rationals, to decimal degrees. Returns None
        for a malformed value, e.g. the 0/0 rationals some cameras write when
        they have no GPS fix.
        """
        try:
            degrees, minutes, seconds = (numerator / denominator for numerator, denominator in coordinate)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        return degrees + minutes / 60 + seconds / 3600

    def get_gps_coordinates_from_exif(self) -> str:
        """
        Utility function to extract GPS coordinates from the EXIF data of the image.
        Returns:
            A string representation of the GPS coordinates in decimal degrees
            or an empty string if no usable GPS data is found.
        """
        if not self._exif_dict:
            return ""
        gps_info = self._exif_dict.get('GPS', {})
        # Extract coordinate tuples and references
        latitude = gps_info.get(piexif.GPSIFD.GPSLatitude)
        latitude_ref = gps_info.get(piexif.GPSIFD.GPSLatitudeRef)
        longitude = gps_info.get(piexif.GPSIFD.GPSLongitude)
        longitude_ref = gps_info.get(piexif.GPSIFD.GPSLongitudeRef)

        if not (latitude and longitude):
            return ""

        lat_decimal_degrees = self._gps_to_decimal_degrees(latitude)
        lon_decimal_degrees = self._gps_to_decimal_degrees(longitude)
        if lat_decimal_degrees is None or lon_decimal_degrees is None:
            return ""

        # Determine cardinal directions for display, defaulting to 'N' and 'E' if refs are missing
        lat_direction_char = latitude_ref.decode('utf-8') if latitude_ref else 'N'
        lon_direction_char = longitude_ref.decode('utf-8') if longitude_ref else 'E'

        # Apply sign based on determined direction
        if lat_direction_char == 'S':
            lat_decimal_degrees = -lat_decimal_degrees
        if lon_direction_char == 'W':
            lon_decimal_degrees = -lon_decimal_degrees

        return f"{abs(lat_decimal_degrees):.6f}° {lat_direction_char}, {abs(lon_decimal_degrees):.6f}° {lon_direction_char}"

    def get_exif_summary(self) -> str:
        """
        Parses the loaded EXIF data and returns a formatted summary string.
        """
        if not self.exif_data:
            return ""

        exif_0th_ifd = self.exif_data.get('0th', {})
        exif_ifd = self.exif_data.get('Exif', {})

        # Helper to decode bytes to string
        def decode(value):
            return value.decode('utf-8', errors='ignore').strip() if isinstance(value, bytes) else value

        # Helper to convert rational (num, den) to float
        def rational_to_float(rational):
            if not rational or not isinstance(rational, tuple) or len(rational) != 2 or rational[1] == 0:
                return None
            return rational[0] / rational[1]

        # Camera Make and Model
        camera_make = decode(exif_0th_ifd.get(piexif.ImageIFD.Make, b''))
        camera_model = decode(exif_0th_ifd.get(piexif.ImageIFD.Model, b''))
        camera_info = f"{camera_make} {camera_model}".strip()

        # Software
        software = decode(exif_0th_ifd.get(piexif.ImageIFD.Software, b''))
        # Lens Model
        lens_model = decode(exif_ifd.get(piexif.ExifIFD.LensModel, b''))
        # Date and Time
        date_time = decode(exif_0th_ifd.get(piexif.ImageIFD.DateTime, b''))
        # GPS coordinates
        gps_coordinates = self.get_gps_coordinates_from_exif()
        # ISO
        iso = exif_ifd.get(piexif.ExifIFD.ISOSpeedRatings, None)

        # F-Number
        fnumber = rational_to_float(exif_ifd.get(piexif.ExifIFD.FNumber))

        # Exposure Time
        exposure_time_rational = exif_ifd.get(piexif.ExifIFD.ExposureTime)
        exposure_time = None
        if exposure_time_rational:
            exposure_float = rational_to_float(exposure_time_rational)
            if exposure_float:
                exposure_time = self._format_exposure_time(exposure_float)

        # Exposure Compensation
        exposure_comp = rational_to_float(exif_ifd.get(piexif.ExifIFD.ExposureBiasValue))

        # Orientation
        orientation_raw = exif_0th_ifd.get(piexif.ImageIFD.Orientation)
        orientation = self._get_human_readable_exif_orientation(orientation_raw) if orientation_raw else None

        # Focal Length
        focal_length = rational_to_float(exif_ifd.get(piexif.ExifIFD.FocalLength))

        # Focal Length FF (Full Frame Equivalent)
        focal_length_ff_raw = exif_ifd.get(piexif.ExifIFD.FocalLengthIn35mmFilm)
        focal_length_ff = focal_length_ff_raw
        if isinstance(focal_length_ff_raw, tuple):
             focal_length_ff = rational_to_float(focal_length_ff_raw)

        items = [
            ("Camera\t", camera_info),
            ("Software\t", software),
            ("Lens model\t", lens_model),
            ("Date\t", date_time),
            ("GPS coords\t", gps_coordinates),
            ("ISO\t", iso),
            ("FNumber\t", fnumber),
            ("Exposure\t", exposure_time),
            ("Exp. comp.\t", exposure_comp),
            ("Focal length\t", focal_length),
            ("Focal len. FF\t", focal_length_ff),
            ("Orientation\t", orientation)
        ]
        return "\n".join(f"{k}: {v}" for k, v in items if v)

    @classmethod
    def create(cls, image_path: str) -> ImageObject:
        """
        Factory method to create the appropriate ImageObject based on file extension.

        Args:
            image_path (str or Path): Path to the image file

        Returns:
            ImageObject: Appropriate subclass instance

        Raises:
            ValueError: If no matching image type is found
        """
        from .heif_image_object import HEIF_EXTENSIONS, HeifImageObject
        from .opencv_image_object import OpencvImageObject
        from .pillow_image_object import STANDARD_IMG_EXTENSIONS, PillowImageObject
        from .raw_image_object import RAW_EXTENSIONS, RawImageObject

        file_extension = os.path.splitext(image_path)[1].lower()

        if file_extension in HEIF_EXTENSIONS:
            return HeifImageObject(image_path)
        elif file_extension in RAW_EXTENSIONS:
            return RawImageObject(image_path)
        elif file_extension in STANDARD_IMG_EXTENSIONS:
            # For standard extensions, we check the mode to see if it's paletted
            with PILImage.open(utils.long_path(image_path)) as pil_image:
                if pil_image.mode in ('P', 'LA', 'CMYK'):
                    return PillowImageObject(image_path)
                else:
                    return OpencvImageObject(image_path)
        else:
            raise ValueError(f"Unsupported image file extension: \"{file_extension}\" with path: {image_path}")

    @property
    def exif_data(self) -> ExifDict:
        """Returns Exif dict object for this image."""
        return self._exif_dict

    @property
    def image_path(self) -> str:
        """Returns the path to the loaded image."""
        return self._image_path

    @property
    def stamp(self) -> utils.FileStamp:
        """The version of the file the image was decoded from."""
        return self._stamp

    @property
    def long_image_path(self) -> str:
        """
        Returns image_path in extended-length form on Windows (see
        utils.long_path), safe to hand to file APIs that enforce
        MAX_PATH. Use image_path instead for display or name derivation.
        """
        return utils.long_path(self._image_path)

    @property
    def image_data(self) -> np.ndarray:
        """Returns the loaded image data as a NumPy array."""
        assert self._image_data is not None, "the subclass constructor decodes the file"
        return self._image_data

    @property
    def original_bpc(self) -> int:
        """Returns the original bits per channel of the loaded image based on
        the original bit depth (and not on the bit depth the numpy array that stores the actual image data)."""
        return self._original_bpc

    @property
    def file_extension(self) -> str:
        """Returns the file extension of this image."""
        return self._file_extension

    @property
    def mode(self) -> ImageMode:
        """Returns the color mode of the loaded image (e.g., 'RGB', 'RGBA', 'BGR', 'GRAY')."""
        return self._mode

    @property
    def height(self) -> int:
        """Returns the height of the image."""
        if self._image_data is not None:
            return self._image_data.shape[0]
        return 0

    @property
    def width(self) -> int:
        """Returns the width of the image."""
        if self._image_data is not None:
            return self._image_data.shape[1]
        return 0

    def _convert_8bit(self, target: ImageMode) -> np.ndarray:
        """
        Returns the image as a new 8-bit array in the target channel order.

        The result never aliases self._image_data, so callers may mutate it:
        convert_16bit_to_8bit, astype, and cv2.cvtColor all allocate.
        """
        assert self._image_data is not None
        if self._original_bpc > 8:
            data = image_utils.convert_16bit_to_8bit(self._image_data)
        elif self._image_data.dtype != np.uint8:
            data = self._image_data.astype(np.uint8)
        else:
            data = self._image_data

        try:
            code = _COLOR_CONVERSIONS[(self._mode, target)]
        except KeyError:
            raise ValueError(f"Unsupported image mode for {target.value} conversion: {self._mode}") from None

        if code is not None:
            return cv2.cvtColor(data, code)
        if data is self._image_data:
            # Pass-through case: copy to keep the no-aliasing contract
            return data.copy()
        return data

    @property
    def image_data_bgr_8bit(self) -> np.ndarray:
        """Returns image_data in 8-bit BGR format."""
        return self._convert_8bit(ImageMode.BGR)

    @property
    def image_data_rgb_8bit(self) -> np.ndarray:
        """Returns image_data in 8-bit RGB format, suitable for display in UI."""
        return self._convert_8bit(ImageMode.RGB)

    @property
    def image_data_rgb_8bit_exposure_corrected(self) -> np.ndarray:
        """
        Returns image_data in 8-bit RGB format with the EXIF exposure
        correction always applied. This is what the models get, as they are
        trained on exposure corrected images, so detections never depend on
        the user's checkbox.
        """
        return self._apply_exposure_correction(self.image_data_rgb_8bit, 8, enabled=True)

    def display_rgb_8bit(self, exposure_correction: bool) -> np.ndarray:
        """
        Returns image_data in 8-bit RGB format for display, exposure corrected
        when asked, so the display matches what save_cropped exports.
        """
        return self._apply_exposure_correction(self.image_data_rgb_8bit, 8, enabled=exposure_correction)

    def get_exposure_compensation(self) -> float:
        """
        Returns the exposure compensation value based on 'Exif ExposureBiasValue' if available.
        If not available or invalid, returns 0.0.
        """
        exif_ifd = self.exif_data.get('Exif', None)
        if exif_ifd is None:
            return 0.0
        ev_comp = exif_ifd.get(piexif.ExifIFD.ExposureBiasValue, None)
        # Handle rational numbers (tuples) first
        if isinstance(ev_comp, tuple):
            return ev_comp[0] / ev_comp[1] if len(ev_comp) == 2 and ev_comp[1] != 0 else 0.0

        # Now try to convert to float, handling string fractions in the except block
        try:
            return float(ev_comp)
        except (ValueError, TypeError):
            if isinstance(ev_comp, str) and '/' in ev_comp:
                try:
                    num, den = map(float, ev_comp.split('/'))
                    if den != 0:
                        return num / den
                except (ValueError, ZeroDivisionError):
                    pass # Fall through to return 0.0
            return 0.0 # Default return if conversion fails

    def _apply_exposure_correction(self, data: np.ndarray, bits_per_channel: int | None = None, *,
                                   enabled: bool) -> np.ndarray:
        """
        Apply the EXIF-based exposure correction to pixel data if enabled,
        otherwise return the data unchanged. Owns the correction policy shared
        by all subclasses: the negated ExposureBiasValue is applied as EV
        stops with gamma 2.2 at the given bit depth (defaults to the image's
        original bit depth).
        """
        if not enabled:
            return data
        ev_comp = -self.get_exposure_compensation()
        logger.debug("Applying exposure correction of %s EV based on EXIF data", ev_comp)
        if bits_per_channel is None:
            bits_per_channel = self._original_bpc
        return image_utils.adjust_exposure(data, ev_comp, 2.2, bits_per_channel)

    @staticmethod
    def _update_exif_dimensions(exif_dict: ExifDict, width: int, height: int) -> None:
        """Update the EXIF image dimension tags to the cropped size."""
        if 'Exif' in exif_dict:
            exif_dict['Exif'][piexif.ExifIFD.PixelXDimension] = width
            exif_dict['Exif'][piexif.ExifIFD.PixelYDimension] = height
        if '0th' in exif_dict:
            exif_dict['0th'][piexif.ImageIFD.ImageWidth] = width
            exif_dict['0th'][piexif.ImageIFD.ImageLength] = height

    def _neutralize_exposure_bias(self, exif_dict: ExifDict) -> None:
        """
        Zero out ExposureBiasValue in the EXIF dict after exposure correction
        was baked into the pixels. Without this a corrected crop would still
        claim the original bias and correcting it again would double the
        adjustment.
        """
        if 'Exif' not in exif_dict:
            exif_dict['Exif'] = {}
        # ExposureBiasValue is SRATIONAL, a (numerator, denominator) tuple
        exif_dict['Exif'][piexif.ExifIFD.ExposureBiasValue] = (0, 1)

    def preprocess_for_onnx_yolo(self, input_width: int, input_height: int) -> np.ndarray:
        """
        Preprocesses an image for YOLO CNN model inference.
        - Converts to 8-bit BGR format, exposure corrected (see image_data_rgb_8bit_exposure_corrected).
        - Resizes to the target dimensions.
        - Converts to float32 and normalizes to [0, 1].
        - Transposes from HWC to CHW format.
        - Adds a batch dimension.
        """
        bgr_data = np.ascontiguousarray(self.image_data_rgb_8bit_exposure_corrected[..., ::-1])

        resized_image = cv2.resize(bgr_data, (input_width, input_height))
        model_input_image = resized_image.astype(np.float32)
        model_input_image /= 255.0
        model_input_image = model_input_image.transpose(2, 0, 1)
        model_input_image = np.expand_dims(model_input_image, axis=0)
        return model_input_image

    def preprocess_for_onnx_detr(self, input_width: int, input_height: int) -> np.ndarray:
        """
        Preprocesses an image for RF-DETR transformer model inference.
        - Converts to 8-bit RGB format, exposure corrected (see image_data_rgb_8bit_exposure_corrected).
        - Resizes to the target dimensions.
        - Converts to float32 and normalizes to [0, 1].
        - Applies ImageNet normalization (required for DINOv2-based backbone).
        - Transposes from HWC to CHW format.
        - Adds a batch dimension.
        """
        # Corrected at full resolution, then resized, like the exported training images
        rgb_data = self.image_data_rgb_8bit_exposure_corrected

        resized_image = cv2.resize(rgb_data, (input_width, input_height))
        model_input_image = resized_image.astype(np.float32)

        # Normalize to [0, 1]
        model_input_image /= 255.0

        # Apply ImageNet normalization (required for RF-DETR's DINOv2-based backbone)
        # https://stackoverflow.com/questions/58151507/why-pytorch-officially-use-mean-0-485-0-456-0-406-and-std-0-229-0-224-0-2
        imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        imagenet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        model_input_image = (model_input_image - imagenet_mean) / imagenet_std

        model_input_image = model_input_image.transpose(2, 0, 1)
        model_input_image = np.expand_dims(model_input_image, axis=0)
        return model_input_image

    def print_image_data_debug_info(self):
        """Prints debug information about the loaded image data."""
        # Debug info about the loaded image
        print(f"image loaded: {self.image_path}")
        print(f"  image_data dtype: {self.image_data.dtype}")
        print(f"  image_data shape: {self.image_data.shape}")
        print(f"  image_data mode: {self.mode}")
        # The actual bit depth of the data in the numpy array
        numpy_bits_per_channel = self.image_data.dtype.itemsize * 8
        # If self._image_data.ndim is 3, the number of channels is the 3rd dimension (self._image_data.shape[2]).
        # If the dimensions are 2, it's a single-channel (grayscale) image.
        num_channels = 1
        if self.image_data.ndim == 3:
            num_channels = self.image_data.shape[2]
        print(f"  number of channels: {num_channels}")
        print(f"  original bit depth per channel: {self.original_bpc}")
        print(f"  numpy array bit depth per channel: {numpy_bits_per_channel}")
        print(f"  color depth (based on numpy array): {numpy_bits_per_channel * num_channels} bpp")
        print(f"  color depth (based on original bit depth): {self.original_bpc * num_channels} bpp")

    def copy_image(self, target_dir_path: str, dest_file_name: str | None = None) -> None:
        """Copies the original image file to the specified output directory, preserving its file name unless dest_file_name is given."""
        output_name = dest_file_name or os.path.basename(self._image_path)
        output_path = os.path.join(target_dir_path, output_name)
        shutil.copy2(self.long_image_path, utils.long_path(output_path))

    @abstractmethod
    def save_cropped(self, rect: tuple[int, int, int, int], output_path: str, exposure_correction: bool = False):
        """
        Saves a cropped version of the image to the specified output directory.
        The cropped image retains the original file format, except for RAW files,
        which are encoded as 16-bit PNG (see crop_extension).

        Args:
            rect (tuple): A tuple of (x, y, width, height) for the crop.
            output_path (str): The full path to save the cropped image file.
            exposure_correction (bool): Whether to bake the EXIF exposure
                correction into the pixels (see _apply_exposure_correction).
        """
        pass





