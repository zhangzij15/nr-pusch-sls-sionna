"""Command-line entry point for the 5G NR Rel-19 Uplink PUSCH System-Level Simulator."""

import sys

from sls.api import cli_main


def main(argv=None) -> int:
    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
