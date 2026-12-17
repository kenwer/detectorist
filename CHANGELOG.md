# Changelog

## [0.17.0] - 2026-12-17
### Changed
- The `Fish Segmentation (Focus-Aware)` and `Apoidea Segmentation (Focus-Aware)` models are now named `Fish Segmentation` and `Apoidea Segmentation`.
- Updated `Fish Segmentation` and `Apoidea Segmentation` models (now single class).
- [Dev] Upgrade dependencies.
### Removed
- The `Show` class filter and the `--detection-class` option. Detections of all classes are shown and exported. Settings files that name a class still import.

## [0.16.0] - 2026-11-30
### Added
- The image can be zoomed and panned with the trackpad, the mouse wheel, double-click or the `View` menu.
- Command line: `detectorist export` exports images without opening the window, e.g. from scripts. See [Command line](README.md#command-line).
- Images or a folder given on the command line are opened in the window.
### Changed
- Smoother segmentation mask rendering.
- Performance improvements:
  - Exporting crops as HEIF takes about 40% less time, with files less than 1% larger. The encoder uses the faster `medium` preset instead of `slow`, at the same quality setting.
  - Segmentation takes about 30% less time. Masks are now computed with an optimized test that gives the same results.
- Improved Export:
  - `Export Images...` in the File menu is now `Export...`.
  - Export can write image files, CSV files or both.
  - The Export dialog names the models and confidences the export uses.
  - The Export dialog asks before replacing the CSV files of an earlier export.
  - The `Crop (Export)` panel is now `Crop`. `Show Crop Frames` in the View menu (`C`) hides the crop frames.
  - Crops have the aspect ratio of the detection frame and no padding by default, also on the command line.
  - Long file names in the Export preview are shortened in the middle, the tooltip shows them in full.
  - Crops are always numbered, by the Detection number in the classification CSV (`_crop_1`). Earlier exports numbered them from 0, and left a single crop unnumbered.
  - Crops of RAW images name the RAW extension (`IMG_ARW_crop_1.png`), so they no longer overwrite those of a PNG of the same name.
  - Export skips images without detections by default, also on the command line. They are still listed in the detections CSV.
  - Settings files with settings or values this version does not know, such as those of earlier versions, are not imported.
- Renamed the `Generic Fish Species Classification` model to `Fish Species Classification`, and `Sulawesi Fish Species Classification` to `Fish Species Classification (Sulawesi)`.
- [Dev] Export writes its files in a `WriteWorker` thread instead of the GUI thread, and the `ImageWorker` is renamed `DecodeWorker`.
### Fixed
- The welcome screen now is readable when using dark mode.

## [0.15.0] - 2026-11-27
### Added
- Add support for species lists, which restrict the classifier to the picked species:
  - Each classifier keeps its own list, which can be switched off without losing it.
  - A List fit column in the results and the classification CSV gives the summed probability of the listed species before they are rescaled to sum to 1.
  - Species lists can be added from and saved to text files:
    - Each line names a species, genus or family.
    - Wildcards `*` and `?` can also be used.
- The status bar notifies about model updates.
- New `Generic Fish Species Classification` model with 15100 species, 3733 genera, 579 families worldwide.
- [Dev] Add additional functionality to load class name metadata from onnx models.
### Changed
- Updated `Apoidea Segmentation (Focus-Aware)` and `Fish Segmentation (Focus-Aware)` models.
- Updated `Apoidea Species Classification` model with 5429 species, 468 genera, 11 families.
- The update dialog lists the changes of every release since the installed version.
- [Dev] `poe lint` also runs the pyright and ty type checkers.
- [Dev] Upgrade dependencies.

## [0.14.2] - 2026-11-12
### Added
- The Export dialog can skip images without detections and, with a classifier, crops not identified to family.
### Changed
- The Export dialog preselects Selected images when several images are selected.
- The macOS download is smaller due to stripped symbols.
- [Dev] Nuitka moved to a `build` dependency group that the build tasks install, so `uv sync` no longer installs it.
- [Dev] Run the app from source with `python -m detectorist`.
- [Dev] The tests that load the shipped models only run with poe test-shipped-models. `poe test-fast` is gone.
### Fixed
- [Dev] The macOS Dock shows the app icon when running from source.

## [0.14.1] - 2026-11-09
### Added
- [Dev] `upgrade-python` and `upgrade-deps` poe tasks.
### Changed
- [Dev] Pin Python in `.python-version` and ignore system Pythons, which makes the build reproducible.
- [Dev] Simplify `pyproject.toml` and add a `compile-qt` poe task that runs `compile-ui` and `compile-qrc`.
### Fixed
- Certificate error. Updates now verify certificates with the OS trust store.

## [0.14.0] - 2026-11-08
### Added
- The app checks for new versions and allows to install them from inside the app.
### Changed
- Releases ship as installers: a DMG on macOS, a setup.exe on Windows, an AppImage on Linux.
- [Dev] Upgrade dependencies.
- [Dev] Move the pytest configuration to the native `[tool.pytest]` table.

## [0.13.2] - 2026-10-29
### Added
- The status bar shows the time an image took to load, next to the detection and classification times.
### Changed
- [Dev] Rework of the architecture, continued:
  - Export runs in an `ExportRun` driven by `Pipeline` signals instead of a nested event loop, writing with the `ExportWriter`.
  - The `ImageWorker` replaces the image loader and decodes images and builds their display arrays as separate jobs.
### Fixed
- On Windows, keep the arrow keys navigating the images after clicking a slider or crop option.
- Up and Down navigate the images as documented, not only while the image list has focus.

## [0.13.1] - 2026-10-27
### Added
- Progress feedback while an image is loaded, detected and classified.
### Changed
- `Min. taxon conf.` defaults to 70% instead of 50%.
- The number of cached images depends on the computer's memory (30% of the RAM, at least 4 GB).
- Performance improvements:
  - UI stays responsive while images load and are detected (less computations in the UI thread).
  - Results of the detections and classifications are also cached.
  - Lowering `Min. detection conf.` shows classifications immediately.
  - Export reuses the loaded models, so it starts without delay.
- [Dev] Rework of the architecture:
  - Decoding and inference run in a `Pipeline` with an image loader and an inference worker thread, replacing the `DetectionWorker`.
  - Decoded images and results are kept in two caches limited by size, checked against the file's modification time and size.
  - Segmentation masks are stored packed, about 1000 times smaller.
  - Export runs through the `Pipeline`, writing with the new `BatchWriter`.
  - The `PrefetchPlanner` is replaced by a window of neighbours cut to the cache size.
- [Dev] Upgrade dependencies.
### Fixed
- Sorting the results table by a score column uses the exact score, not the rounded one shown.

## [0.13.0] - 2026-10-23
### Added
- Species classification:
  - A classifier, chosen in the new `Classification model` group, names the family, genus and species of each detection. Two classifiers are available from the Model Manager:
    - `Sulawesi Fish Species Classification`: 1196 species, 359 genera, 82 families.
    - `Apoidea Species Classification`: 3147 species, 377 genera, 11 families.
- New results table below the image that lists all classified detections.
- With a classifier on:
  - `Min. taxon conf.` sets how confident it must be at a rank.
  - New crop mode `Best classification` which crops the object identified to the deepest rank, with the highest score at that rank.
  - Each detection is labeled with its deepest identified name, e.g. "A. ocellaris" or just the genus or family.
  - Classified detections are colored by family, with a lighter or darker shade per genus.
- New `Export Images...` dialog in the File menu replaces the Actions menu and its crop actions. It allows to:
  - export all or the selected images
  - crops or whole images
  - configure the filename pattern and the output folder
- Keyboard Shortcuts:
  - New `View` menu actions:
    - `B` toggles the bounding boxes
    - `L` toggles the labels
    - `M` toggles the masks
    - `H` hides/shows boxes, labels and masks at once
  - `F1`/`⌘?` open the list of keyboard shortcuts
  - `Home` jump to the first image
  - `End` jump to the last image
  - `Delete` removes the selected image(s) from the list, just like `Backspace`
  - `Ctrl+R`/`⌘R` reveals the selected image in the file manager
  - `Alt+F4`/`Ctrl+Q`/`⌘Q` quits the application
  - `Shift+Ctrl+M`/`⇧⌘M` opens the Manage Models dialog
### Changed
- Export:
  - Writes into a flat `processed` folder, each file name starting with its taxa or, without a classifier, its class, e.g. `Pomacentridae_Amphiprion_unidentified_IMG_0042_crop.jpg`.
  - Writes new `detectorist-detections.csv` and `detectorist-classification.csv` files instead of merging its rows into those of an earlier run.
  - The models and confidence levels are in `detectorist-settings.json` instead of the file names. Files with the same name are overwritten.
  - Only exports the class selected in the UI.
- The Crop group is renamed `Crop (Export)`.
- `Auto correct camera exposure bias` moved to the Image group, as it applies to every image shown and exported.
- Dragging in several folders, or images from different folders, is refused.
- The detection summary moved from the side panel to the status bar.
- `H` now hides/shows boxes, labels and masks at once. Masks are toggled with `M`.
- The Shortcuts dialog now shows the keys for the running platform.
- Disable onnxruntime telemetry.
- App requires macOS 26 or later.
- [Dev] Settings and settings files use new, clearer names.
- [Dev] Build with `uv_build` and set the version with `uv version`.
- [Dev] A failed build fails the build task instead of packaging an empty app.
- [Dev] Upgrade dependencies.
### Removed
- The `Union of all objects` crop mode.
- `Group Images into Folders (by Object Class)`, now covered by `Export Images...` without cropping.
- `Crop & Export & Remove selected Images from List`.
### Fixed
- Fix models queued in the Model Manager staying stuck on downloading after an earlier download failed.
- Fix dropping a file that is not an image clearing the image list. Such a drop is now refused, and opening or dropping a folder without images keeps the current list.

## [0.12.0] - 2026-10-08
### Added
- New `Fish Segmentation (Focus-Aware)` and `Apoidea Segmentation (Focus-Aware)` models that detect in-focus and/or out-of-focus species.
- New help menu entry `Keyboard Shortcuts` that shows the list of shortcuts.
- New `H` shortcut to toggle visiblity of bounding boxes and/or segmentation masks.
- The EXIF panel now includes Orientation info.
  - Note: If a HEIF file lacks a standard EXIF Orientation tag (e.g., Sony’s in-camera encoder), orientation is derived from the HEIF container’s rotation metadata.
### Changed
- The class filter now also applies to `Crop & Export` and `Group Images into Folders (by Object Class)` instead of only to the displayed detections.
- Segmentation mask colors are now assigned per class name in a fixed order instead of by per-image detection frequency, so a class keeps the same color across every image.
- Drop Intel Mac (macOS x86_64) support as `onnxruntime` and `rawpy` stopped shipping macOS x86_64 wheels.
- [Dev] Upgrade dependencies and upgrade Python to 3.14.
- [Dev] Add a `pytest-qt` test suite covering the main window, dialogs, model downloader and detector.
- [Dev] Add a separate Test workflow, a pre-push hook (`poe install-hooks`) and the `poe test-fast`/`poe test-slow` tasks.
- [Dev] Upgrade GitHub Actions, test on Ubuntu 26.04 and pin the Linux builds to Ubuntu 24.04.
### Fixed
- Fix the Manage Models dialog not showing the error when a download or the model list fetch fails.
- Fix a cancelled model download being shown as failed.
- Fix importing a file that is not a settings file doing nothing without an error message.
- Fix `Crop & Export selected Images` and the other selection actions staying enabled after clearing the image list.
- Fix `aspect ratio: same as source image` cropping every image of a batch to the aspect ratio of the displayed image instead of its own.
- Fix `Import Settings` showing the imported model as selected while detection kept using the previous one. It also no longer resets the window size and layout.
- Fix the camera exposure correction being applied to only the first crop of a JPEG when an image yields several crops.
- Fix JPEG images with an EXIF orientation (e.g. portrait shots) being displayed and analyzed sideways. Their crops are now saved upright.
- Fix updating the selected model switching the selection to the first model in the list instead of the updated one.
- Fix HEIF images without EXIF data failing to display and crop when the camera exposure correction is enabled.
- Fix HEIF images with an alpha channel being displayed garbled and failing detection.
- Fix a batch run aborting when one image fails during detection, cropping or copying. The image is skipped and recorded as "process-error" in the detections CSV. A notification that stays open reports how many images failed.
- Fix a batch run on Windows failing at the very end when a filename has non-Latin characters. A detections CSV that is locked by another program is now reported before the run starts.
- Fix the Manage Models dialog listing every model twice when it is closed and reopened while the list is still loading.
- The Manage Models dialog now lists the last known and the installed models when the model list cannot be fetched, e.g. when offline, so models can still be removed.
- Fix loading images on Windows from deeply nested folders or with long file names. Cropped JPEGs of such images now also keep their camera info (EXIF).
- Fix the EXIF panel staying empty for images whose GPS data is invalid, as written by some cameras without a GPS fix.
- Fix the previous image reappearing when the camera exposure correction is toggled after clearing the image list.
- Fix Canon `.crw` raw files not being recognized as images.
- Fix recent folders next to the home folder being shown with a wrong `~` abbreviation.
- Fix recent folders with an `&` in their name being listed without it in the `Recent Folders` menu.
- Fix 1-bit black and white PNG/BMP images and 16-bit grayscale PNG images failing to load.
- Opening or dropping a folder that cannot be read (e.g. missing permission) now shows an error message.
- Fix `Open Image(s)` on Linux not listing files with an upper case extension such as `.JPG` or `.HIF`.

## [0.11.0] - 2026-07-16
### Added
- File menu: `Reset Settings to Defaults` resets Model and Crop settings. Recent folders and window layout remain untouched.
### Changed
- The cropped and sorted images all land in a `processed` subdirectory of the directory that is currently being viewed instead of one named after the confidence and model. Images are no longer split into cropped/non-cropped subfolders. Filenames get `_crop`/`_ncrop` suffixes instead.
- The detections CSV and settings.json filenames now encode the confidence and model, so multiple runs' summaries can coexist.
- The detections CSV's last column is renamed "Subdirectory" -> "cropped" (yes/no).
- Cropping/sorting multiple images no longer auto-opens the file manager. This prevents focus stealing and the output folder can still be accessed using the link of the toast message or the `Open output folder` menu entry.

## [0.10.2] - 2026-07-09
### Added
- Images already analyzed (and instantly available from the cache) are now shown in dark green in the image list.
### Changed
- Faster image display and detection preprocessing as the 8-bit conversion now goes directly from the source color layout and skips redundant full-frame copies.
- Improved chaching: stepping back one image during forward browsing (or vice versa) no longer discards the cached images ahead, so quickly bouncing back and forth stays instant.
- Recent folder paths on the welcome screen now show `~` instead of the full home directory path.
- [Dev] Add logging module.
- [Dev] Add a `Detection` NamedTuple replacing raw result tuples, and simplify the `Detector` constructor.
- [Dev] Add a simple benchmark (`poe bench`) for the 8-bit conversion pipeline.
### Fixed
- Fix reading, writing, and drag-and-drop on Windows for deeply nested folders or long file names, matching the write-side fix in 0.9.1.
- Fix the detection model being loaded twice at startup.

## [0.10.1] - 2026-07-08
### Fixed
- Fix a hang that stalled cropping/export, caused by missing toast notification assets.

## [0.10.0] - 2026-07-08
### Added
- The welcome screen now lists recently opened folders to provide a quick way to reopen them.
- New "Actions > Open output folder" menu item reveals the most recent export directory.
- Show toast notifications when:
  - crop and sort actions finish (plus a "Show in file manager" link)
  - background model downloads finish or fail
  - filenames are copied to the clipboard
  - image processing fails
- "Clear Image List" is now available in the image list context menu.
### Fixed
- Removing a large selection of images from the list is now instant instead of freezing the UI.
- Fix a Qt SSL warning that appeared ~30s after a model download completed.
- Detect macOS AppleDouble sidecar files (e.g. "._IMG_1234.HIF") and exclude them from import.
### Changed
- The progress dialog for batch runs now shows immediately and guards against starting a second run.
- Single-image actions don't open the file manager automatically anymore.
- The "recent folder no longer exists" warning is now a toast instead of a modal dialog.

## [0.9.2] - 2026-07-06
### Changed
- Detectorist prefetches and processes the next 3 images in the current direction. Cached images & detections are displayed almost instantly so the app feels snappier.
- The "Loading image..." placeholder only appears when loading actually takes noticeable time.
- Batch runs load the next image in the background while the current one is processed, cutting batch time (up to 2x for HIF files).
- A batch run no longer aborts when one image fails to load. The image is skipped and recorded as "load-error" in detections.csv.
- Rename the "Crop to largest area" option to "Crop to union of detected objects". Previously saved crop settings still load.
- The displayed image now reflects the "Auto correct camera exposure bias" setting, matching what gets exported.
- [Dev] Extract crop planning from the main window into a `crop_planner` module.
- [Dev] Extract batch processing (crop & export, sort by class) into a `batch_run` module.
- [Dev] Concentrate the exposure correction and EXIF update logic in the ImageObject base class.
- [Dev] Upgrade dependencies.
- [Dev] Cleanup CI and collapse build jobs into a single matrix job. Update release version handling.
### Fixed
- Exposure-corrected JPEG crops now reset the EXIF exposure bias to 0, as HEIF and other formats already did. Correcting an already corrected crop no longer doubles the adjustment.

## [0.9.1] - 2026-06-25
### Changed
- [Dev] Make release script handle HTTPS git remotes.
- [Dev] Upgrade dependencies.
### Fixed
- Fix export/cropping on Windows for deeply nested folders or long file names. Output paths over the 260 char `MAX_PATH` limit now use Windows extended-length paths.

## [0.9.0] - 2026-03-10
### Added
- Add support for instance segmentation. Three new models are included:
  - Fish Segmentation
  - Apoidea Segmentation
  - Generic Instance Segmentation
- The model manager now detects when an older version of a model is installed and marks it as outdated, with an option to download the newer version.
### Changed
- Model names in the combo box no longer include the release date. It is still shown in the model manager.
- [Dev] Refactor model management code.
- [Dev] Rename generated Qt UI files to the `ui_*` convention.
- [Dev] QRC omit per-file timestamps for reproducible builds.
- [Dev] Upgrade dependencies.

## [0.8.2] - 2026-02-21
### Changed
- Inference speed-up due to upgraded dependencies.
### Fixed
- Fix macOS x86_64 build.

## [0.8.1] - 2026-02-19
### Added
- Support to browse and download detection models from the project page.
- A "Generic Object Detection" model that detects 80 everyday object classes (Person, Bicycle, Car, etc.) based on RF-DETR.
- Added a filter combo box to filter displayed detections by object class.
- Local-only models (on disk but not available on the remote) also appear in the model dialog.
transformer.
- The remote model manifest is cached to disk after the first successful fetch so that human-readable model names are available immediately on the next launch, even before the manifest is re-fetched.
### Changed
- The application prompts to download models at first start and doesn't ship them with the release binary anymore.
- The model selector shows the human-readable model name (e.g. "Fish Detection Model") instead of the raw filename.
- The confidence slider now filters bounding boxes instantly without running inference again.
- Models are distributed as gzip-compressed `.onnx.gz` files, reducing download size.

## [0.8.0] - 2026-02-16
### Added
- Support for DETR (DEtection TRansformer) models for better object detection and faster inference.
### Changed
- Upgrade detection models:
  - `apoidea-detect-transformer-2026-02-16` replaces `bee-detect-2025-09-10`.
  - `fish-detect-transformer-2026-02-15` replaces `fish-detect-2025-09-11`.
  - Thanks to the High Performance and Cloud Computing Group at the Zentrum für Datenverarbeitung of the University of Tübingen for providing the computing resources to train train our models on the bwForCluster BinAC 2.

## [0.7.5] - 2026-01-30
### Added
- Application settings (window size, model, confidence, crop/padding settings, etc.) are persistently saved and restored between sessions.
- Add Recent Folders submenu in the File menu to quickly reopen folders, with option to clear the list.
- Batch processing now exports a `settings.json` file alongside the `detections.csv`, documenting the model and crop settings used.
- Add Import/Export Settings menu entries to save and load model and crop settings as JSON files.

## [0.7.4] - 2026-01-29
### Added
- Display the changelog in the About dialog.

### Changed
- [Dev] Consolidate image file extension constants to single definitions in their respective ImageObject subclasses (HEIF_EXTENSIONS in HeifImageObject, STANDARD_IMG_EXTENSIONS in PillowImageObject, RAW_EXTENSIONS in RawImageObject), removing duplicates.
- [Dev] Improve build output structure: architecture-specific directories (e.g., `dist/macos-arm64`), version and architecture in executable names (e.g., `Detectorist-0.7.4-macos-arm64.app`), and clean directory before building.
- [Dev] Add release.sh to assist with creating releases.

### Fixed
- "Crop & Export all Images" action is now enabled as soon as images are loaded, rather than requiring the current image to have detections.
- Fixed RAW_EXTENSIONS missing leading dots for some extensions (.cr2, .cr3, .orf, .pef), which caused folders or files with names ending in those strings to be incorrectly identified as image files.

## [0.7.3] - 2026-01-27
### Added
- Added binary builds for macOS Intel (x64) and Linux on ARM (arm64).
- [Dev] Added `poe build` task that automatically calls the appropriate platform-specific build task.

### Changed
- Release archive filenames now include OS and architecture (e.g., `Detectorist-macos-arm64.zip`).
- The binaries inside the archives include the version number (e.g., `Detectorist-0.7.3.app`).
- [Dev] Upgraded dependencies.

## [0.7.2] - 2025-11-25
### Added
- Add `Crop & Export & Remove selected Images` action that allows to start a batch process that crops and exports the selected image(s) into a subfolder and also removes the image(s) from the list once it completed.
- Selected images can now be removed from the list view via the context menu or using the backspace keyboard shortcut.
  - Note: The images are just removed from the list view in the UI, the images on the filesystem are untouched. 

### Changed
- The `Copy Filename to Clipboard` is now called `Copy Filenames to Clipboard` because it allows to copy all of the selected filenames into the clipboard.
- Rename the `Reveal Image in File Manager` action to `Locate Image in Filemanager`.
- [Dev] Move action definitions into the .ui file.

## [0.7.1] - 2025-11-20
### Added
- Add option to crop to the most centrally located of all detected objects.
- Add option to set the aspect ratio of the crop to the aspect ratio of the detect frame ("aspect ratio: same as detection frame").
- New context menu for the image list view with the following image specific actions:
  - "Reveal Image in File Manager" to easily locate an image in your native file manager (Finder, Explorer, etc), and
  - "Copy Filename to Clipboard" that copies the file name string of the selected image to your clipboard.
- File menu item to clear the image list.
- Navigating through the list of images using the keyboard:
  - Windows/Linux:
    - Ctrl+Up or Ctrl+Left: jump to first image
    - Ctrl+Down or Ctrl+Right: jump to last image
  - macOS:
    - ⌘⬆︎ or ⌘⬅︎: jump to first image
    - ⌘⬇︎ or ⌘➡︎: jump to last image

### Changed
- Remove `Crop & copy current image` because we now have the `Crop & export selected images`action.
- Rename `Sort images into folders` action to `Group images into folders` because it groups images by the detected object class.
- Rename `save` actions to `export` actions to clarify that the original images are not overwritten.
- Adjust keyboard shortcuts:
  - Windows/Linux:
    - Shift+Ctrl+G: Group images into folder
    - Ctrl+E: Crop & Export selected Images
    - Shift+Ctrl+E: Crop & Export all Images
  - macOS:
    - ⇧⌘G: Group images into folder
    - ⌘E: Crop & Export selected Images
    - ⇧⌘E: Crop & Export all Images

## [0.7.0] - 2025-11-14
### Added
- New "Open Image(s)..." action at the File menu to open and load selected files only (also works for dropping slected files).
- Allow selecting a subset of the loaded images to be cropped & saved.
- Display the GPS coordinates if available in EXIF.
- Allow text selection in the EXIF info widget to be able to copy text.

### Changed
- Shortcut to open/load folders now is Ctrl+Shift+O, since Ctrl+O is for opening images within folders.
- Enhanced UI responsiveness by offloading image loading and object detection to a dedicated `DetectionWorker` thread for asynchronous processing.
- Remember the last opened directory for the current session (not persistent).
- [Dev] Refactor ImageObject subclasses into dedicated files and let them handle EXIF individually.
- [Dev] Adopt piexif to handle EXIF and remove the now unused exifread dependency.

### Fixed
- When auto correcting the exposure for a cropped image, also reset the ExposureBiasValue in the EXIF.
- Fix UI layout for the crop settings.

## [0.6.2] - 2025-11-06
### Changed
- The `Tools` menu is now called `Actions` to make it clearer that its entries trigger immediate actions.
- Enable the auto correct camera exposure bios functionality by default.
- Add '_crop' to the name of the resulting file when cropping images.
- [Dev] Clarify bit depth handling for HEIF images.
- [Dev] Use context manager when loading EXIF data from PIL images.
- [Dev] Update dependencies.

### Fixed
- Memory leak when cropping HEIF images (fixed with upgrading pillow-heif).
- Progress bar visibility when cropping multiple images (fixed with pyside6 upgrade).
- Ignore exposure compensation requests for images that don't have the ExposureBiasValue data present in their EXIF.

## [0.6.1] - 2025-11-03
### Added
- Support to automatically adjust the exposure when cropping images to correct for any exposure bias present in the EXIF data.
- Add support for palette-based images such as GIFs.

### Changed
- [Dev] Move the detectorist sources into a `src` directory and:
  - Use relative imports within the package (e.g., from .module import ...).
  - Use absolute imports for entry points or scripts (e.g., from detectorist.module import ...).

### Fixed
- Support for handling 8 bit CMYK images.

## [0.6.0] - 2025-10-31
### Added
- Display Exposure Compensation for a loaded image from its EXIF data.
- Display the Bits Per Channel (color depth) of the loaded image.
- Add support for 16 bit standard image files (e.g. 16 bit PNG).
- [Dev] Switch from Pillow to OpenCV to support 16 bit standard image files.

### Changed
- UI space for EXIF data expands to display more contents (if the app window size is increased vertically).
- [Dev] Refactor image data loading/holding/saving logic to make it more robust and universal.

### Fixed
- Drag & drop for images.

## [0.5.1] - 2025-10-02
### Added
- Support loading 4 channel CMYK JPG images.
- [Dev] Add ruff for linting.

### Changed
- [Dev] GitHub Actions, pull models using git-lfs for releases only.
- [Dev] Remove unused code.

## [0.5.0] - 2025-09-22
### Added
- Add option to crop all detected objects into new (cropped) images.
- Support for additional crop aspect ratios.

### Changed
- When the crop rectangle is larger than the image, the center point of is now preserved to prevent the cropping frame from shifting away (in case the padding is increased).

### Fixed
- Allow the about dialog to change its size so the content always fits (e.g. when different fonts are used).
- In case a new folder is opened that doesn't contain any supported images, any previous detection infos are cleared.

## [0.4.2] - 2025-09-18
### Changed
- Minimum allowed confidence threshold is 1 instead of 0.
- Remove the NMS slider & spin-box, and use a default of 0.4.

### Fixed
- When processing multiple images, ensure that the progress dialog is closed when the action has been completed or canceled.

## [0.4.1] - 2025-09-15
### Added
- Build ELF binary for Linux x64.

### Changed
- [Dev] Poe tasks now depend on building the `.ui` and `.qrc` files.

### Fixed
- Handle images with alpha channels - this fixes loading PNGs.

## [0.4.0] - 2025-09-11
### Added
- Additional model for detecting bees in images.
- Re-run object detection when the model is changed.
- [Dev] Add poe ruff task.

### Changed
- [Dev] Track model files with git lfs.
- Update model for fish detection that works better for images with multiple fish.

## [0.3.4] - 2025-09-10
### Changed
- [Dev] Simplify build process of the binary distributables.

### Fixed
- Fixed instructions to build distributables.
- [Windows] Ensure the splash screen disappears when the main application window starts.

## [0.3.3] - 2025-09-07
### Added
- When processing multiple images, write a log file to the output directory providing information about the detections.
- [Dev] Added ruff for linting.

### Changed
- Name of the output directory changed (example: `detectorist_conf-75_fish-detect-2025-08-01`).
- [Dev] Migrate from PEP 621-style dependencies to PEP 695 dependency-groups.

### Fixed
- [Dev] Consistent code formatting.

## [0.3.2] - 2025-09-06
### Added
- Display the class of the detected object in the tooltip.
- Support for sorting images into sub folders that are named after the detected object class using the corresponding action in the Tools menu.

### Fixed
- Information corrected in the About dialog.

## [0.3.1] - 2025-09-05
### Fixed
- Ensure the cropping rectangle always fits the image and maintains aspect ratio.
- Ensure the object bounding box always stays within the image boundaries.

## [0.3.0] - 2025-09-02
### Changed
- Renamed the project to Detectorist.

## [0.2.1] - 2025-08-30
### Added
- Initial [FAQ](FAQ.md) added.

### Changed
- Improved the GitHub actions build & release workflow.

### Fixed
- Fixed the macOS app bundle build and binary release.

## [0.2.0] - 2025-08-29
### Added
- Cropping feature to save detected objects as separate images.
- Configurable aspect ratios (3:2, 4:4, 16:9) and padding for cropped images.
- Confidence scores are now shown as tooltips when hovering over bounding boxes.
- Object detection information is displayed in the UI.
- The native file explorer is opened to show the cropped images after the crop action is finished.
- Simple About dialog added with link to the project page.

### Changed
- The "Crop" actions have been moved into a dedicated "Tools" menu.
- Reworked path handling for cropping to be more robust.
- Refactored `Image` to `ImageObject` and `Exif` to `ExifWrapper` for better code organization.
- Updated dependencies to their latest versions.

### Fixed
- Support for RAW image files has been fixed.
- Cropping of non-HEIF images is now correctly handled using PIL.
- The "Crop & Save All" action now works correctly even if the currently displayed image has no detections.

## [0.1.3] - 2025-08-15
### Changed
- Migrated GitHub Actions to use `astral-sh/setup-uv@v6` and `actions/upload-artifact@v4`.

### Fixed
- Resolved problem with the Windows build process.
- Fixed the release packaging.

## [0.1.2] - 2025-08-15
### Added
- Drag & drop support for folders and images.
- Added a GitHub Actions workflow for automated builds.

## [0.1.1] - 2025-08-12
### Added
- Display selected EXIF data.

## [0.1.0] - 2025-08-01
### Added
- Initial release with MVP functionality.
- Image browser with navigation added.
- Basic object detection using an ONNX model.
- Support for PNG, JPG, BMP, HEIC/HEIF, and Sony RAW (.ARW) images.