#!/usr/bin/env python3
"""Unified CLI entry point for EvoSpace v2.

Forwards core commands (`preflight`, `smoke-gate`, `evolve`, `eval-frozen`,
`transfer`) directly to `scripts/run_evospace_acl.py`, and forwards `stages`
to the resumable Stage 1-3 orchestrator in `scripts/run_stage123_acl2027.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] == "stages":
        from scripts import run_stage123_acl2027

        orig_argv = sys.argv
        try:
            sys.argv = [f"{Path(__file__).name} stages", *args[1:]]
            run_stage123_acl2027.main()
        finally:
            sys.argv = orig_argv
        return

    from scripts import run_evospace_acl

    if not args or args[0] in ("-h", "--help"):
        import argparse

        parser = run_evospace_acl.build_parser()
        parser.prog = Path(__file__).name
        parser.formatter_class = argparse.RawDescriptionHelpFormatter
        parser.description = (
            "EvoSpace v2 Unified CLI — Co-Evolving Long-Term Memory Systems "
            "and Their Active Design Spaces"
        )
        parser.epilog = (
            "Stage 1-3 multi-seed orchestrator:\n"
            "  python run_evospace.py stages --help\n"
            "  python scripts/run_stage123_acl2027.py --help"
        )
        parser.print_help()
        return

    orig_argv = sys.argv
    try:
        sys.argv = [Path(__file__).name, *args]
        run_evospace_acl.main()
    finally:
        sys.argv = orig_argv


if __name__ == "__main__":
    main()
