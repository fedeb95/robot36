"""The ``spoletta`` command: ``spoletta record`` starts without loading the
decoder, so that a recording begins at once."""

import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["record"]:
        from .record import main as record_main
        return record_main(argv[1:])
    from .cli import main as cli_main
    return cli_main(argv)
