"""Entry point of the packaged application (PyInstaller)."""
import sys

from spoletta.app import main

if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if not a.startswith("-")]   # e.g. "Open with"
    sys.exit(main(files[0] if files else None))
