"""Command-line entry point for LexiVision Studio."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from lexivision.app.server import run_studio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lexivision",
        description="LexiVision Studio — From-scratch Multimodal Vision-Language & Visual Grounding Desktop App",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch the LexiVision Studio local desktop Web application")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--db", default="data/studio_gallery.db")
    p_serve.add_argument("--no-browser", action="store_true", help="Start server without auto-opening a browser tab")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        run_studio(host=args.host, port=args.port, db_path=args.db, open_browser=not args.no_browser)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
