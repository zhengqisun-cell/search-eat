"""Public entry point for Search-Eat 07.

Inputs:
    Command-line options documented by ``python main.py --help``. The most
    important input is ``--case``; all scene decisions remain observation
    driven after generation.

Outputs:
    Console stage logs, an optional MP4/GIF recording, and an optional JSON
    result audit. The process exit code reports task completion.

Program flow:
    Parse CLI -> call ``workflow.run(argv)`` -> return its exit code.
"""

from __future__ import annotations

import sys

import workflow


def main() -> int:
    """Forward the operator's arguments through the single workflow seam."""

    return workflow.run(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
