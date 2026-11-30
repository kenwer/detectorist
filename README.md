# Detectorist
<!--TOC-->

- [About](#about)
- [Download](#download)
- [Key features](#key-features)
- [Using Detectorist](#using-detectorist)
  - [Typical usage scenario](#typical-usage-scenario)
  - [Species lists](#species-lists)
  - [Columns and scores](#columns-and-scores)
    - [How the scores work](#how-the-scores-work)
    - [Results table](#results-table)
    - [detectorist-classification.csv](#detectorist-classificationcsv)
    - [detectorist-detections.csv](#detectorist-detectionscsv)
  - [Command line](#command-line)
  - [Keyboard shortcuts](#keyboard-shortcuts)
    - [Global shortcuts](#global-shortcuts)
    - [Image navigation shortcuts](#image-navigation-shortcuts)
    - [Image zoom shortcuts](#image-zoom-shortcuts)
    - [Shortcuts that operate on a set of selected images](#shortcuts-that-operate-on-a-set-of-selected-images)
- [FAQ](#faq)
- [AI model info](#ai-model-info)
  - [Segmentation models](#segmentation-models)
  - [Classification models](#classification-models)
- [Changelog](#changelog)
- [Roadmap/TODOs](#roadmaptodos)
- [Development](#development)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

<!--TOC-->

## About
Detectorist is a desktop application for macOS, Windows and Linux that finds, crops and identifies animals in large sets of photos. It runs the detection, segmentation and species classification models locally on your computer. Models are currently available for fish and Apoidea. The fish classifier covers the species of the Sulawesi area. The application supports various image formats, including JPG, PNG, BMP, 10-bit HEIF, and Sony RAW (.arw) files.

Detectorist is the right tool for you if you:
- **screen large image sets for the animals you study**, such as the several thousand photos of a dive or a field day. A detection model locates every fish or Apoidea individual, tells sharp from out-of-focus ones, and separates the images with detections from those without.
- **need standardized crops of each detection**, with a fixed aspect ratio and padding, for photo-identification of individuals or as training data for other models.
- **want to know which species you photographed.** A classifier assigns a family, genus and species to each detection and names it down to the deepest rank that reaches a user-set confidence threshold.
- **want to analyze the results further**, e.g. in R or Python. Each export can write CSV files with the detections and, with a classifier, the name and score at each rank. A settings file records the models and thresholds used, so the analysis can be reproduced.

Note: The classifiers only know the species they were trained on (see [AI model info](#ai-model-info)). The identifications are suggestions to be verified by an expert.

![Main application interface](https://github.com/user-attachments/assets/8ba0c70e-4824-4b45-9ea9-49d1cb9d1b5d)


## Download
Download the installer for your operating system and install the application.
- macOS (Apple Silicon with macOS >=26): [Detectorist-macos-arm64.dmg](https://github.com/kenwer/detectorist/releases/latest/download/Detectorist-macos-arm64.dmg)
  - Open the DMG and drag Detectorist into the Applications folder.
  - Note: The macOS app is not signed with a certificate from the Apple Developer Program. But you can still open the app as described in the [FAQ](FAQ.md).
  - Note: Intel Macs are no longer supported. The last release with an Intel build is [v0.11.0](https://github.com/kenwer/detectorist/releases/tag/v0.11.0).
- Windows (x86_64): [Detectorist-windows-x86_64-setup.exe](https://github.com/kenwer/detectorist/releases/latest/download/Detectorist-windows-x86_64-setup.exe)
  - The installer needs no administrator rights and adds Detectorist to the Start menu.
  - Note: The installer is not signed, so Microsoft Defender SmartScreen warns before running it. See the [FAQ](FAQ.md).
  - Note: Windows aarch64 is not supported [yet](https://github.com/microsoft/onnxruntime/issues/27123) because `onnxruntime` doesn't provide wheels for that platform. Windows ARM users might use the x86_64 version via emulation.
- Linux (x86_64): [Detectorist-linux-x86_64.AppImage](https://github.com/kenwer/detectorist/releases/latest/download/Detectorist-linux-x86_64.AppImage)
- Linux (aarch64): [Detectorist-linux-aarch64.AppImage](https://github.com/kenwer/detectorist/releases/latest/download/Detectorist-linux-aarch64.AppImage)
  - Make the AppImage executable (`chmod +x Detectorist-linux-*.AppImage`) and run it. Where FUSE is unavailable, for example in a container, run it with `APPIMAGE_EXTRACT_AND_RUN=1`.
  - Note: On Linux you can also easily run Detectorist from the source as described below.

Updates: at every start the app checks for updates. When a newer version is available, the info at the status bar offers to download it in the background. Once downloaded, select `Install and relaunch` to install it. `Help -> Check for Updates...` checks on demand. Because the app is not signed, macOS may ask again for access to folders such as removable drives after an update.

## Key features
-   **Image browser:** Open a folder, or drop it onto the window to step through its images. The app reads JPG, PNG, BMP, 10-bit HEIC/HEIF and Sony RAW (.arw).
-   **Detection and segmentation:** Bounding box and instance mask are shown for each individual.
-   **Species classification:** Names family, genus and species for each detection, each with its own score.
-   **Species lists:** Restrict a classifier to the species known to occur at a site, with a List fit score that flags objects likely not on the list.
-   **Adjustable thresholds:** Detection and taxon confidence thresholds can be changed interactively to see the effect on detection and classification in real time.
-   **Class filter:** Restricts the displayed and exported detections to one class, e.g. in-focus individuals only.
-   **Results table:** Lists the detections of the current image with their class, taxa and scores.
-   **Cropping:** Various cropping setting (e.g crop of the most centered or best classified species. Padding can be adjusted.
-   **Export:** Crops or whole images, named after their taxa, their class, or both.
-   **CSV data:** `detectorist-detections.csv` has one row per image, and `detectorist-classification.csv` one row per detection, its bounding box, and the name and score at each rank.
-   **Reproducibility:** `detectorist-settings.json` records the models, thresholds and class filter of an export and can be imported to repeat it.
-   **EXIF metadata:** Shows camera, lens, date, GPS coordinates and exposure settings of the current image.
-   **Exposure correction:** Optionally compensates the camera's exposure bias in the displayed and exported images.
-   **Model Manager:** Download, update and remove the models you need.

## Using Detectorist
### Typical usage scenario
-   On first launch, the application will prompt you to download models. Alternatively open the model manager via `File -> Manage Models...` to browse, download, or update available models.
-   In the main UI select the AI model you want to use from the drop down list at the top right.
-   Go to `File -> Open Folder...` or simply drag and drop a folder containing images onto the application window.
-   The folder will be scanned for supported images and the first image will be loaded.
-   The AI model will automatically run, and detection boxes will be drawn on the image.
-   Click on an image item in the list on the left or use the arrow keys to navigate through the image set.
-   Use the slider and spin-box on the right to adjust the **Confidence** threshold. Detections will update automatically.
    - The Confidence threshold specifies the minimum confidence how sure the model must be about detecting an object before it reports that detection.
-   Optionally configure the crop mode, aspect ratio and padding in the `Crop` panel. Frames show the crops on the image, unless hidden with `Show Crop Frames` in the View menu (`C`).
-   Choose `Export...` in the File menu (`Ctrl+E`). The Export dialog names the models and confidences used, previews the files and lets you choose:
    - All images, or only the selected ones.
    - Which image files to write: crops of the detections (`Fish_IMG_0042_crop_1.jpg`, from a RAW image `Fish_IMG_0042_ARW_crop_1.png`), the whole images copied unchanged (`Fish_IMG_0042.jpg`), or none.
    - Whether to write the detections and, with a classifier, the classification as CSV files (the default).
    - What to write image files for: all images, images with detections (the default) or, with a classifier, only detections identified to family. Images left out are still listed in `detectorist-detections.csv`, if written, marked `skipped`.
    - What the file names start with: the class, the taxa (with a classifier), both, or nothing (`Fish_in-focus_Pomacentridae_Amphiprion_ocellaris_IMG_0042_crop_1.jpg`). Taxa name every rank that reaches the taxon confidence and `unidentified` for the rest (`Pomacentridae_Amphiprion_unidentified_IMG_0042_crop_1.jpg`). Images without detections start with `no-detection_`.
    - The output folder: a `processed` subdirectory of the image folder, or another folder. The original images are never changed.
    - Only the detections of the class chosen in `Show` are exported, as the dialog notes.
    - Files from an earlier export are overwritten where the names match and kept otherwise. The CSV files are replaced as a whole, so the dialog asks first.
    - Next to the images go `detectorist-detections.csv` and `detectorist-classification.csv` (with a classifier), unless the CSV files are unchecked, and always `detectorist-settings.json`, which records the settings used, such as models, confidence levels and the Show filter. Import the settings file with `Import Settings...` in the File menu to repeat the export. With the CSV files unchecked, those of an earlier export are kept and may not match the new settings file, as the dialog notes.

### Species lists
A species list restricts a classifier to the species known to occur at a site. Pick the species with the button next to the classifier choice, and switch the list on or off with the checkbox. Each classifier keeps its own list.

With a list, the classifier sets the probability of every unlisted species to 0 and rescales the listed ones to sum to 1. The species, genus and family scores are computed from these rescaled probabilities. They answer the question: if this object is one of the listed species, which one is it? A look-alike outside the list can no longer win, nor lower the score of a listed species.

The rescaling hides how much probability the classifier gave the listed species in the first place. The List fit keeps it: the summed probability of the listed species before rescaling. It is shown in the results table and written to `detectorist-classification.csv`.

Example: the classifier gives an object 0.6 for the unlisted species A, 0.3 for the listed species B and 0.1 for the listed species C. With the list, B gets 0.75 and C 0.25, and the List fit is 0.4. The score of 0.75 for B looks confident, but the List fit shows that the classifier mostly saw a species not on the list.

A low List fit thus points to a species missing from the list, or to an object the classifier does not know. Such detections are worth checking.

The scores and the List fit answer different questions, so the List fit can be higher or lower than any of the scores:
- The scores: if the object is one of the listed species, which one is it?
- The List fit: how likely is the object one of the listed species at all?

For example, a family score of 0.72, no genus and a List fit of 0.83 mean that the object is probably a listed species, but the classifier spreads its probability over several listed genera, so none of them reaches `Min. taxon conf.`

The species score multiplied by the List fit gives the probability the classifier gave that species without the list. In the example above, B has 0.75 × 0.4 = 0.3.

All columns are defined in [Columns and scores](#columns-and-scores).

### Columns and scores
This section defines the columns of the results table and of the CSV files an export writes.

#### How the scores work
- Two models give scores. The detection model scores how sure it is that a box holds an object of its class. The classifier scores the family, genus and species of that object. The two scales come from different models and cannot be compared: a detection score of 0.6 and a species score of 0.6 do not mean the same.
- The classifier gives each species it knows a probability, and these probabilities sum to 1. The score of a genus is the sum of the probabilities of its species. The score of a family is the sum of the probabilities of its species too.
- The names are chosen top-down: the family with the highest score, then the genus with the highest score within that family, then the species with the highest probability within that genus. So the three names always belong together, and the scores never rise going down: family score ≥ genus score ≥ species score.
- The species named is therefore not always the single most probable one. Example: species A of family X gets 0.4, while species B and C of family Y get 0.3 each. Family Y wins with 0.6, and B or C is named with 0.3, although A has 0.4.
- A rank is named only if its score reaches `Min. taxon conf.` and the ranks above it are named. A genus never shows without its family, nor a species without its genus.
- With a species list switched on, the family, genus and species scores are computed over the listed species only (see [Species lists](#species-lists)).
- The scores are not error rates. A species score of 0.9 does not mean that 90% of such identifications are correct. How often they are correct depends on the images, and is best checked against expert identifications of a sample. A classifier also only knows the species it was trained on (see [AI model info](#ai-model-info)). An object of any other species gets the most similar known one, possibly with a high score.
- The results table rounds scores to two decimals and caps them at 0.99, as no score means certainty. Sorting by a score column uses the unrounded values. The CSV files hold the unrounded values.

#### Results table
The table lists the detections shown on the current image, the highest detection score first. Click a column header to sort by that column.

| Column | Meaning |
| --- | --- |
| Detected | The class the detection model assigned, e.g. `Fish` or `Fish_out-of-focus`. |
| Score | The detection model's confidence in that class, from 0 to 1. The model scores each class separately, and the class with the highest score is the one shown. Only detections reaching `Min. detection conf.` are listed. |
| Family | The family with the highest score. `Unidentified` if that score is below `Min. taxon conf.`, and `...` while the classifier is still working on the detection. Empty for a class the classifier does not name (see `Classifies` in [Classification models](#classification-models)). |
| Score | The family score: the summed probability of the family's species. |
| Genus | The genus with the highest score within the named family. Empty if that score is below `Min. taxon conf.` |
| Score | The genus score: the summed probability of the genus's species. At most the family score. |
| Species | The species with the highest probability within the named genus. Empty if that probability is below `Min. taxon conf.` |
| Score | The species score: the probability of the named species. At most the genus score. |
| List fit | Shown only while a species list is switched on. The summed probability of the listed species before they are rescaled, from 0 to 1 (see [Species lists](#species-lists)). Filled even when no rank reaches `Min. taxon conf.` |

The family, genus and species columns are hidden while no classifier is selected.

#### detectorist-classification.csv
Written with a classifier. One row per exported detection whose class the classifier names. Exported detections are those reaching `Min. detection conf.` and matching the `Show` filter.

| Column | Meaning |
| --- | --- |
| Filename | The image's file name, without its folder. |
| Detection | The number of the exported detection within its image, from 1, the highest confidence score first. Detections of classes the classifier does not name get no row, so the numbers can have gaps. It is the number in the names of the crops (`_crop_3` is detection 3), which might have gaps where a detection was not cropped. |
| Class name | The class the detection model assigned, as `Detected` in the results table. |
| Confidence score | The detection model's confidence in that class, as the `Score` next to `Detected` in the results table. |
| x, y | The top-left corner of the bounding box in pixels, counted from the top-left corner of the image. The image is upright, as Detectorist shows it, with any EXIF orientation applied. |
| w, h | The width and height of the bounding box in pixels. The box is cut back to the image where it extends beyond it. |
| Family, Genus, Species | The names as in the results table. Species are written in the model's form, e.g. `Amphiprion_ocellaris`. A rank below `Min. taxon conf.` is empty, so a detection without any named rank has an empty Family (where the results table shows `Unidentified`). `classify-error` in Family means the classifier failed on this detection, and the other taxon columns are empty. |
| Family score, Genus score, Species score | The scores as in the results table. Empty where the name is empty. |
| List fit | As in the results table. Empty without a species list. |

`Min. taxon conf.` and the species list used are recorded in `detectorist-settings.json`.

#### detectorist-detections.csv
One row per image of the export, including images without detections.

| Column | Meaning |
| --- | --- |
| Filename | The image's file name, without its folder. |
| Highest confidence score | The highest confidence score among the image's exported detections. 0 if there are none. |
| Class name | The class of that detection. `N/A` if there are no detections, `load-error` if the image could not be loaded, `process-error` if it could not be processed. |
| Number of detected objects | The number of exported detections in the image. |
| cropped | `yes` if crops were written, `no` if the whole image was copied, `skipped` if the export options left the image out (see [Typical usage scenario](#typical-usage-scenario)), `csv-only` if the export wrote no image files, `n/a` if the image failed. |

### Command line
Detectorist can also export images from a script or a terminal, without opening its window:
```
detectorist export PATH... [options]
```
`PATH` is a folder, or images in one folder. The export writes the same files as the Export dialog, `detectorist-settings.json` included.

The easiest way is to choose the settings in the window, export once, and repeat that export on other folders with `--settings` and the `detectorist-settings.json` it wrote. The options below override single settings. Settings given by neither take the app defaults, not those last used in the window.

| Option | Meaning |
| --- | --- |
| `-o`, `--output DIR` | The output folder, created if missing. Defaults to `processed` in the image folder. It must not be the image folder. |
| `--settings FILE` | Take the settings from a `detectorist-settings.json`, e.g. of an export made in the window. One written by another version of Detectorist is refused if it holds settings this version does not know. |
| `--detection-model NAME` | The detection model, by its name as the app shows it or its file name. Needed if more than one is installed. |
| `--detection-class NAME` | Export only the detections of one class of the detection model, as `Show` does, or `all`. |
| `--classification-model NAME` | The classification model, by name or file name, or `none`. |
| `--species-list FILE` | Name only the species, genera or families listed in a text file, one per line, as in the species list dialog. `all` ignores the species list of the settings file. |
| `--min-detection-conf PCT`, `--min-taxon-conf PCT` | `Min. detection conf.` and `Min. taxon conf.` in percent. |
| `--crop-mode MODE` | `each-object`, `most-confident`, `most-centered` or `best-classification`. |
| `--crop-aspect RATIO` | `source-image`, `detection-frame`, or a ratio such as `3:2`. |
| `--crop-padding PCT` | The padding around a crop in percent. |
| `--image-files FILES` | `crops`, `whole` to copy the images whole, or `none` to write only the CSV and settings files. |
| `--require LEVEL` | What an image file is written for: any image (`none`), images with a `detection`, or detections identified to `family`, which takes a classification model. The detections CSV lists all images either way. |
| `--name-prefix PREFIX` | What the file names start with: the detection `class`, the `taxa`, both (`class+taxa`) or `none`. Without a classification model the class stands in for the taxa. |
| `--[no-]csv` | Whether the CSV files are written. The settings file always is. |
| `--[no-]exposure-correction` | Whether the camera's exposure bias is corrected. |
| `--models-dir DIR` | Use the models in another folder. |
| `-q`, `--quiet` | Print errors only. Progress is printed to stderr otherwise. |
| `-v`, `--verbose` | Also print the log. |

`detectorist export --help` lists all options with their defaults. The exit status is `0` if all images were exported, `1` if some failed (their names are printed), `2` if the export could not run or finish, and `130` if it was interrupted with Ctrl+C.

Examples:
```
# Repeat an export made in the window on another folder
detectorist export ~/dives/2026-11-04 \
    --settings ~/dives/2026-11-03/processed/detectorist-settings.json

# Crop each fish of a dive that is identified to family
detectorist export ~/dives/2026-11-03 --detection-model "Fish Segmentation (Focus-Aware)" \
    --classification-model "Fish Species Classification" --require family
```

The command is `Detectorist.app/Contents/MacOS/Detectorist` on macOS, `Detectorist.exe` in the install folder on Windows, the AppImage on Linux, and `uv run detectorist` from source. `detectorist PATH...` without `export` opens the window with those images loaded.

### Keyboard shortcuts
The shortcuts are also listed in the app's `Help -> Keyboard Shortcuts` menu.

#### Global shortcuts
| Windows | Linux | macOS | Action | Description |
| --- | --- | --- | --- | --- |
| Ctrl+O         | Ctrl+O         | ⌘O  | **Open Image(s)...** | Brings up the file dialog to load one or more images |
| Shift+Ctrl+O   | Shift+Ctrl+O   | ⇧⌘O | **Open Folder...** | Brings up the file dialog to open an entire folder with images |
| Ctrl+E         | Ctrl+E         | ⌘E  | **Export...** | Opens the Export dialog to export all or the selected images, as crops, whole or as CSV files, named by taxon or class |
| Shift+Ctrl+M   | Shift+Ctrl+M   | ⇧⌘M | **Manage Models...** | Opens the Manage Models dialog to download, update or remove detection models |
| Ctrl+Backspace | Ctrl+Backspace | ⌘⌫  | **Clear Image List** | Clears the list of loaded images |
| Alt+F4         | Ctrl+Q         | ⌘Q  | **Quit** | Quits Detectorist |
| Ctrl+/, F1     | Ctrl+/, F1     | ⌘/, ⌘? | **Keyboard Shortcuts** | Shows this list of shortcuts |
| B              | B              | B   | **Show Boxes** | Toggles the visibility of the bounding boxes of detected objects |
| L              | L              | L   | **Show Labels** | Toggles the visibility of the labels naming the family, genus or species of classified objects |
| C              | C              | C   | **Show Crop Frames** | Toggles the visibility of the frames of the crops set in the Crop panel |
| M              | M              | M   | **Show Masks** | Toggles the visibility of the segmentation masks of detected objects |
| H              | H              | H   | **Show/Hide All** | Hides the boxes, labels, masks and crop frames if any of them are shown, otherwise shows all of them |

#### Image navigation shortcuts
| Windows | Linux | macOS | Action | Description |
| --- | --- | --- | --- | --- |
| Right, Down                | Right, Down                | ➡︎, ⬇︎           | **Next Image** | Jumps to the next image in the list |
| Left, Up                   | Left, Up                   | ⬅︎, ⬆︎           | **Previous Image** | Jumps to the previous image in the list |
| Home, Ctrl+Left, Ctrl+Up   | Home, Ctrl+Left, Ctrl+Up   | Fn⬅︎, ⌘⬅︎, ⌘⬆︎ | **First Image** | Jumps to the first image in the list |
| End, Ctrl+Right, Ctrl+Down | End, Ctrl+Right, Ctrl+Down | Fn➡︎, ⌘➡︎, ⌘⬇︎ | **Last Image** | Jumps to the last image in the list |

#### Image zoom shortcuts
| Windows | Linux | macOS | Action | Description |
| --- | --- | --- | --- | --- |
| Ctrl++, Ctrl+=            | Ctrl++, Ctrl+=            | ⌘+, ⌘=                 | **Zoom In** | Zooms into the image |
| Ctrl+-                    | Ctrl+-                    | ⌘-                     | **Zoom Out** | Zooms out of the image |
| Ctrl+1                    | Ctrl+1                    | ⌘1                     | **Actual Size** | Shows one image pixel per screen pixel |
| Ctrl+0                    | Ctrl+0                    | ⌘0                     | **Zoom to Fit** | Fits the whole image into the window |
| Ctrl+Scroll               | Ctrl+Scroll               | ⌘Scroll, Pinch         | **Zoom at Pointer** | Zooms in or out around the mouse pointer |
| Scroll, Drag              | Scroll, Drag              | Scroll, Drag           | **Pan** | Moves a zoomed image |
| Double-click              | Double-click              | Double-click, Two-finger double-tap | **Toggle Zoom** | Switches between Zoom to Fit and Actual Size at the pointer |

#### Shortcuts that operate on a set of selected images
| Windows | Linux | macOS | Action | Description |
| --- | --- | --- | --- | --- |
| Ctrl+R            | Ctrl+R            | ⌘R    | **Reveal in File Manager** | Shows the image in its folder |
| Ctrl+C            | Ctrl+C            | ⌘C    | **Copy Filenames to Clipboard** | Puts the filenames of the selected image(s) into your clipboard |
| Del, Backspace    | Del, Backspace    | ⌫, ⌦ | **Remove selected Images from List** | Removes the selected image(s) from the list (not deleted, just removed from the view) |


## FAQ
Frequently asked questions can be found at the [FAQ page](FAQ.md).
<!-- FAQ_TOC_START -->
- [Q1: When starting the app on macOS, how do I get past the  "*Detectorist.app Not Opened*" message?](FAQ.md#q1-when-starting-the-app-on-macos-how-do-i-get-past-the--detectoristapp-not-opened-message)
- [Q2: When starting the Windows executable, how do I get past the "*Windows protected your PC*" / "*Don't run*" message?](FAQ.md#q2-when-starting-the-windows-executable-how-do-i-get-past-the-windows-protected-your-pc--dont-run-message)
- [Q3: How do I reset the application settings?](FAQ.md#q3-how-do-i-reset-the-application-settings)
  - [macOS:](FAQ.md#macos)
  - [Windows:](FAQ.md#windows)
  - [Linux:](FAQ.md#linux)
<!-- FAQ_TOC_END -->


## AI model info
### Segmentation models
- **Fish Segmentation (Focus-Aware)** - Locates fish using a transformer-based instance segmentation model with two classes that separate in-focus from out-of-focus fish.
- **Apoidea Segmentation (Focus-Aware)** - Locates bees, wasps, and related Apoidea species using a transformer-based instance segmentation model with two classes that separate in-focus from out-of-focus individuals.

Both models are based on the DETR (DEtection TRansformer) architecture.

| Model | Parameters | Precision | Input size | Class indexing | Classes |
|---|---|---|---|---|---|
| **Fish Segmentation (Focus-Aware)** | 32.5 M | FP32 | 504px | 0-indexed | `[0]: 'Fish'`, `[1]: 'Fish_out-of-focus'` |
| **Apoidea Segmentation (Focus-Aware)** | 32.5 M | FP32 | 504px | 0-indexed | `[0]: 'Apoidea_in-focus'`, `[1]: 'Apoidea_out-of-focus'` |

The fish models are trained on underwater photos from University of Tübingen field courses. The Apoidea models are trained on photos from iNaturalist.

### Classification models
- **Fish Species Classification** - Names the family, genus and species of each detected fish. Knows 15100 species in 3733 genera and 579 families worldwide. Used together with a fish segmentation model.
- **Fish Species Classification (Sulawesi)** - Names the family, genus and species of each detected fish. Knows 1196 species in 359 genera and 82 families from the Sulawesi area. Used together with a fish segmentation model.
- **Apoidea Species Classification** - Names the family, genus and species of each detected bee or apoid wasp. Knows 5429 species in 468 genera and 11 families. Used together with an Apoidea segmentation model.

All classifiers are fine-tuned from BioCLIP 2 (ViT-L/14) and look at a 224px crop around each detection. Their weights are stored as 16-bit floats (FP16), which halves the download size compared to FP32. The FP16 models pick the same species as the full-precision model on 99.9% of validation crops. 8-bit quantization (INT8) agreed on only about 95% and is not used.

| Model | Parameters | Precision | Input size | Classifies | Families | Genera | Species |
|---|---|---|---|---|---|---|---|
| **Fish Species Classification** | 315.6 M | FP16 | 224px | `Fish*` | 579 | 3733 | 15100 |
| **Fish Species Classification (Sulawesi)** | 305.8 M | FP16 | 224px | `Fish*` | 82 | 359 | 1196 |
| **Apoidea Species Classification** | 308.1 M | FP16 | 224px | `Apoidea*` | 11 | 468 | 5429 |


## Changelog
The changelog can be found at the [CHANGELOG page](CHANGELOG.md).


## Roadmap/TODOs
- Add more and improved models.


## Development
For instructions on how to run the application from source, build the distributables, or view the changelog, please see the [DEVELOPMENT.md](DEVELOPMENT.md) file.

## Acknowledgements
Many thanks to the following projects and people that made this work possible:

- The High Performance and Cloud Computing Group at the Zentrum für Datenverarbeitung, University of Tübingen, for providing computing resources via [bwForCluster BinAC 2](https://uni-tuebingen.de/en/einrichtungen/zentrum-fuer-datenverarbeitung/dienstleistungen/server/computing/resources/bwforcluster-binac-2/), funded by the state of Baden-Württemberg through bwHPC and the German Research Foundation (DFG) under Project number 455787709.
- [Prof. Dr. Nico Michiels](https://uni-tuebingen.de/en/fakultaeten/mathematisch-naturwissenschaftliche-fakultaet/fachbereiche/biologie/institute/evolution-und-oekologie/lehrbereiche/animal-evolutionary-ecology/people/nico-michiels/) (University of Tübingen) and the participants of the university's marine biodiversity field courses for the more than 40,000 identified underwater photos from Indonesia and Egypt used for training the fish models.
- [Dr. Anja Buttstedt](https://uni-tuebingen.de/fakultaeten/mathematisch-naturwissenschaftliche-fakultaet/fachbereiche/biologie/institute/evolution-und-oekologie/lehrbereiche/vergleichende-zoologie/gruppe/anja-buttstedt/) for Apoidea images and testing the Windows version.
- [iNaturalist](https://www.inaturalist.org) and its community of observers and identifiers.
- [RF-DETR](https://github.com/roboflow/rf-detr) (Robinson et al., [arXiv:2511.09554](https://arxiv.org/abs/2511.09554), 2025)
- [BioCLIP 2](https://imageomics.github.io/bioclip-2/) (Gu et al., [arXiv:2505.23883](https://arxiv.org/abs/2505.23883), 2025)
- [SAM 3](https://ai.meta.com/sam3/) (Carion et al., [arXiv:2511.16719](https://arxiv.org/abs/2511.16719), 2025)
- [CVAT](https://www.cvat.ai)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Qt](https://www.qt.io/) / [PySide6](https://doc.qt.io/qtforpython/)
- [Python](https://www.python.org)
- [OpenCV](https://opencv.org)
- [NumPy](https://numpy.org)
- [Pillow](https://python-pillow.org) / [pillow-heif](https://github.com/bigcat88/pillow_heif) / [libheif](https://github.com/strukturag/libheif)
- [rawpy](https://github.com/letmaik/rawpy) / [LibRaw](https://www.libraw.org)
- [piexif](https://github.com/hMatoba/Piexif)
- [pyqt-toast-notification](https://github.com/niklashenning/pyqttoast)
- [Nuitka](https://nuitka.net)
- [uv](https://docs.astral.sh/uv/)

## Citation
If you use Detectorist in your work, you can [cite](CITATION.cff) it:

```bibtex
@software{Werner_Detectorist_2026,
  author  = {Werner, Ken},
  orcid   = {0009-0008-4940-5080},
  title   = {Detectorist},
  url     = {https://github.com/kenwer/detectorist},
  version = {0.16.0},
  year    = {2026}
}
```

## License
This project is licensed under the AGPL-3.0-or-later license. See the LICENSE file for the full text.
