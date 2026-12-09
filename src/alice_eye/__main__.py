"""Module entrypoint for `python -m alice_eye`."""

import sys

from alice_eye.cli import main

if __name__ == "__main__":
    sys.exit(main())
