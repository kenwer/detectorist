## Development

To run the application from source code, I recommend to use `Python 3.14` and `uv`.

1.  **Clone the repository:**
    ```shell
    git clone https://github.com/kenwer/detectorist.git
    cd detectorist
    ```

2.  **Create a virtual environment and install dependencies:**
    This project uses `uv` to manage dependencies. The following command creates a virtual environment in `.venv` and installs all required packages.

    ```shell
    uv venv
    uv sync
    ```

3. **Run from source:**

    Use `poe run` to implicitly compile the .ui and .qrc files:
    ```shell
    uv run poe run
    ```

    The compiled `ui_*.py` and `*_rc.py` files are not checked in, so on a fresh clone run `uv run poe compile-qt` (or `uv run poe run`) once before running it directly:
    ```shell
    uv run detectorist
    # or
    uv run python -m detectorist
    ```


## Testing

The tests use `pytest` with `pytest-qt` and run headless on Qt's offscreen platform.

```shell
uv run poe test                 # the tests CI runs, takes under a minute
uv run poe test-shipped-models  # only the tests that load the shipped models
uv run poe lint
```

`poe test` needs no model files. `Detector` and `Classifier` are tested against tiny ONNX models in `tests/data`, whose outputs are fixed values defined in `tests/tiny_models.py`. After changing those values, regenerate the files with `scripts/make_test_models.py`.

The shipped model tests in `tests/test_shipped_models.py` load every detection model listed in `models/models.json` and every classifier listed in `models/classifiers/models.json`. They only run when asked for with `poe test-shipped-models`, since CI does not fetch the Git LFS model files. A model whose file has not been fetched is skipped.

To run the tests before every push, enable the tracked git hook once per clone:

```shell
uv run poe install-hooks
```


## Model names

The models are listed in `models/models.json` (detection models) and `models/classifiers/models.json` (classifiers). The app fetches both from the main branch, so a pushed change reaches users without a release.

- Display name: `<Taxon> <Task> (<Qualifier>)`, e.g. `Fish Species Classification (Sulawesi)`.
  - Only a model with a narrower scope or a special capability has a qualifier. The broad model of a taxon has none.
  - Coverage goes into the description. Versions and build details are left out.
  - Scripts pass display names to `detectorist export`, so renaming a model breaks them.
- File name: `<taxon>[-<qualifier>]-<task>[-<build details>]-<release date>.onnx.gz`, e.g. `fish-sulawesi-classification-bc2-224-ft-full-fp16-2026-10-17.onnx.gz`.
  - The task is `detection`, `segmentation` or `classification`.
  - Settings and species lists refer to models by file name. Do not rename a released file, as every user would download the same model again.
  - A new version lists the file names it replaces under `supersedes`.
  - `LEGACY_FILENAMES` in `tests/test_models_manifest.py` lists the released files that predate this convention. Remove a name from it once its model is superseded.
- Compress models with `gzip -n`, which leaves the original file name and timestamp out of the file. Repacking the same model with the same gzip then gives the same Git LFS object.


## Building distributables

You can build standalone executables for macOS and Windows. The build process uses `poethepoet` to run scripts defined in `pyproject.toml`.

Make sure you have a python3 and uv installed.

### macOS App Bundle

On macOS:
1.  **Install the prerequisites on macOS:**
    ```shell
    brew install uv python@3.14
    ```

2.  **Set up the build environment and run the build:**
    ```shell
    uv venv -p "$HOMEBREW_PREFIX/bin/python3.14" .venv
    uv sync
    source .venv/bin/activate
    poe build-mac
    ```
    This will use Nuitka to compile the Python code into a `.app` bundle, which dmgbuild (`packaging/macos/dmg_settings.py`) packs into `Detectorist-macos-arm64.dmg` in the `dist/macos-arm64/` directory. After editing the DMG window background `packaging/macos/dmg-background.svg`, regenerate its PNGs with `scripts/render_dmg_background.py`.

### Windows Executable

On Windows:
1.  **Install the prerequisites on Windows:**
    ```shell
    winget install Microsoft.VisualStudio.2022.Community --silent --override "--wait --quiet --addProductLang En-us --add Microsoft.VisualStudio.Workload.NativeDesktop --includeRecommended"
    winget install astral-sh.uv Python.Python.3.14 --scope user
    winget install JRSoftware.InnoSetup
    ```

2.  **Set up the build environment and run the build:**
    ```shell
    uv venv -p 3.14 .venv
    uv sync
    .venv\Scripts\activate
    poe build-windows
    ```
    This will use Nuitka to compile the app into a folder, which Inno Setup (`packaging/windows/detectorist.iss`) wraps into `Detectorist-windows-x86_64-setup.exe` in the `dist/windows-x86_64/` directory.

### Linux Binary

On Linux:
1.  **Ensure you have python3 and uv installed.**
2.  **Set up the build environment and run the build:**
    ```shell
    uv venv -p `which python3` .venv
    uv sync
    source .venv/bin/activate
    poe build-linux
    ```
    This will use Nuitka to compile the app into a folder and wrap it into `Detectorist-linux-<arch>.AppImage` in the `dist/linux-<arch>/` directory.


## Changelog

See [CHANGELOG.md](CHANGELOG.md).
