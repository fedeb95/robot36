"""Entry point of the packaged application (PyInstaller)."""
import sys

from spoletta.app import main

if __name__ == "__main__":
    if sys.argv[1:2] == ["--recorder"]:          # the recorder, started by the window
        from spoletta.record import main as record_main
        record_main(sys.argv[2:])
        sys.exit(0)
    files = [a for a in sys.argv[1:] if not a.startswith("-")]   # e.g. "Open with"
    sys.exit(main(files[0] if files else None))
