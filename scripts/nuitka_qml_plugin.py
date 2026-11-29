"""Bundles only the QML modules that image_view.qml uses.

Importing QtQuick makes Nuitka's PySide6 plugin bundle PySide6's whole qml
folder, and every QML plugin in it drags in its Qt libraries: about 90 MB of
Qt3D, Quick3D, Controls styles, VirtualKeyboard and the like. This file does
two jobs:

- Run as a script from the repository root, it prints the Nuitka options that
  leave out the folders below the qml folder that hold none of QML_MODULES, on
  one line, for the build tasks' shell to split.
- Given to Nuitka with --user-plugin, it drops the libraries below those
  left-out folders and their dependencies. Nuitka would otherwise still scan
  them and bundle the Qt libraries they link, or fail on one that only
  PySide6-Addons ships.
"""

import os
import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo

# The QML modules image_view.qml loads, as paths below PySide6's qml folder.
# QtQml.Models and QtQml.WorkerScript are imported by QtQml itself.
QML_MODULES = ("QtQml", "QtQml/Models", "QtQml/WorkerScript", "QtQuick", "QtQuick/Shapes")


def qml_dir() -> Path:
    # Asked from Qt, as the wheels put it at PySide6/qml on Windows and at PySide6/Qt/qml elsewhere
    return Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.QmlImportsPath))


def excluded_folders(root: Path) -> list[str]:
    """The folders below the qml folder, relative to it, that hold none of QML_MODULES."""
    missing = [module for module in QML_MODULES if not (root / module).is_dir()]
    if missing:
        raise SystemExit(f"QML modules not found below {root}: {', '.join(missing)}")
    ancestors = {parent.as_posix() for module in QML_MODULES for parent in Path(module).parents} - {"."}
    excluded: list[str] = []

    def walk(folder: Path) -> None:
        for child in sorted(p for p in folder.iterdir() if p.is_dir()):
            relative = child.relative_to(root).as_posix()
            if relative in QML_MODULES or relative in ancestors:
                walk(child)
            else:
                excluded.append(relative)

    walk(root)
    return excluded


def nuitka_options() -> list[str]:
    options: list[str] = []
    # Nuitka bundles PySide6's qml folder at PySide6/qml on every platform
    for folder in excluded_folders(qml_dir()):
        options += [f"--noinclude-data-files=PySide6/qml/{folder}/*", f"--noinclude-dlls=PySide6/qml/{folder}/*"]
    # Relative to the repository root, so a path with spaces cannot break the shell's word splitting
    options.append(f"--user-plugin={Path(os.path.relpath(__file__)).as_posix()}")
    return options


if __name__ == "__main__":
    # One line without a line break, which Windows would end with a carriage return
    sys.stdout.write(" ".join(nuitka_options()))
else:
    from nuitka.plugins.PluginBase import NuitkaPluginBase
    from nuitka.utils.FileOperations import getDllBasename

    def _resolve(path: str | Path) -> str:
        return os.path.normcase(os.path.realpath(path))

    class QmlExclusionPlugin(NuitkaPluginBase):
        plugin_name = "detectorist-qml-exclusion"
        plugin_desc = "Drop the left-out QML plugins and their dependencies."

        def __init__(self):
            root = qml_dir()
            folders = [root / folder for folder in excluded_folders(root)]
            self.excluded = tuple(os.path.join(_resolve(folder), "") for folder in folders)
            # A left-out plugin can link a Qt library that only PySide6-Addons ships. Calling
            # its missing dependency acceptable makes Nuitka drop the plugin instead of failing.
            self.excluded_basenames = {
                basename for folder in folders for file in folder.rglob("*")
                if file.is_file() and (basename := getDllBasename(file.name)) is not None}

        def isAcceptableMissingDLL(self, package_name, dll_basename):
            return True if dll_basename in self.excluded_basenames else None

        def removeDllDependencies(self, dll_filename, dll_filenames):
            if _resolve(dll_filename).startswith(self.excluded):
                return dll_filenames
            return ()
