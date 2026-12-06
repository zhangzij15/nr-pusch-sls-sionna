"""Module entry point for `python -m sls`."""

import sys

from sls.api import cli_main


if __name__ == "__main__":
    raise SystemExit(cli_main(sys.argv[1:]))
