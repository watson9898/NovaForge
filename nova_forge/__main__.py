"""Permite executar `python -m nova_forge ...`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
