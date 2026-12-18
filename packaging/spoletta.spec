# PyInstaller spec for the Spoletta application:  pyinstaller packaging/spoletta.spec
import os
import re
import sys

here = os.path.abspath(SPECPATH)  # noqa: F821  (defined by PyInstaller)
root = os.path.dirname(here)
version = re.search(r'__version__ = "([^"]+)"',
                    open(os.path.join(root, "spoletta", "__init__.py")).read()).group(1)
icon_png = os.path.join(root, "spoletta", "icon.png")
icon = os.path.join(here, "icon.ico") if sys.platform == "win32" else icon_png
from PyInstaller.utils.hooks import collect_data_files  # noqa: E402

a = Analysis(  # noqa: F821
    [os.path.join(here, "launcher.py")],
    pathex=[root],
    datas=[(icon_png, "spoletta")] + collect_data_files("skyfield"),
    hiddenimports=["matplotlib.backends.backend_qtagg", "spoletta.live", "spoletta.record",
                   "sounddevice"],
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "IPython", "pytest", "pandas",
              "pyarrow", "grpc", "sqlalchemy", "sphinx", "jupyter", "notebook"],
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Spoletta",  # noqa: F821
          console=False, icon=icon)
coll = COLLECT(exe, a.binaries, a.datas, name="Spoletta")  # noqa: F821
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Spoletta.app", icon=icon_png,  # noqa: F821
                 bundle_identifier="io.github.fedeb95.spoletta",
                 info_plist={"CFBundleShortVersionString": version,
                             "NSHighResolutionCapable": True})
