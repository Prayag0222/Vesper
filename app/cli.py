"""VESPER command-line interface.

Commands:
  vesper           Start VESPER in continuous conversation mode (default).
  vesper gui       Start VESPER with the GUI window shown.
  vesper init      Initialize VESPER (install preset config).
  vesper --version / -v  Show version.

Presets configure which agents, tools, and integrations are enabled at startup.
No new runtime dependencies are added — argparse from the standard library is used.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

VERSION = "1.0.0-dev"

logger = logging.getLogger("vesper.cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vesper",
        description="VESPER — local-first personal AI assistant.",
    )
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"VESPER {VERSION}",
    )

    sub = parser.add_subparsers(dest="command", help="Command to run")

    # `vesper` (default) — start continuous conversation mode
    start_parser = sub.add_parser("start", help="Start VESPER assistant (default).")
    start_parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run without the pywebview GUI window.",
    )
    start_parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Preset name to load (e.g. chat-simple, code-assistant).",
    )

    # `vesper gui` — alias for start with GUI
    gui_parser = sub.add_parser("gui", help="Start VESPER with the GUI window.")
    gui_parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Preset name to load.",
    )

    # `vesper init` — initialize with a preset
    init_parser = sub.add_parser(
        "init", help="Initialize VESPER config from a preset."
    )
    init_parser.add_argument(
        "--preset",
        type=str,
        required=True,
        choices=["chat-simple", "code-assistant", "deep-research", "scheduled-monitor", "minimal"],
        help="Preset to initialize.",
    )

    return parser


def _load_preset(preset_name: str) -> dict:
    """Load a preset config bundle.

    Presets live in configs/presets/<name>.json. Returns the parsed dict.
    """
    import json

    preset_path = Path("configs/presets") / f"{preset_name}.json"
    if not preset_path.is_file():
        # Fall back to package-relative location if CWD differs.
        alt = Path(__file__).resolve().parents[1] / "configs" / "presets" / f"{preset_name}.json"
        preset_path = alt
    if not preset_path.is_file():
        logger.warning("Preset file not found: %s", preset_path)
        return {}
    return json.loads(preset_path.read_text(encoding="utf-8"))


def _start_vesper(*, with_gui: bool = True, preset_name: str | None = None) -> int:
    """Start the VESPER assistant.

    Delegates to app.main.main() which wires the voice pipeline, agents,
    scheduler, learning loop, and GUI.
    """
    if preset_name:
        preset = _load_preset(preset_name)
        logger.info("Loaded preset %s: %s", preset_name, preset.get("name", preset_name))

    from app.main import main

    main()
    return 0


def _init_preset(preset_name: str) -> int:
    """Initialize VESPER with a preset config bundle."""
    import json

    preset = _load_preset(preset_name)
    if not preset:
        logger.error("Failed to load preset %s", preset_name)
        return 1

    config_dir = Path("configs")
    config_dir.mkdir(parents=True, exist_ok=True)

    out_path = config_dir / "active_preset.json"
    out_path.write_text(json.dumps(preset, indent=2), encoding="utf-8")

    print(f"VESPER initialized with preset '{preset_name}'.")
    print(f"  Config written to: {out_path}")
    print(f"  Description: {preset.get('description', '')}")
    print()
    print("Run 'vesper start' to launch VESPER with this preset.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "start"):
        return _start_vesper(with_gui=getattr(args, "no_gui", True), preset_name=getattr(args, "preset", None))
    if args.command == "gui":
        return _start_vesper(with_gui=True, preset_name=getattr(args, "preset", None))
    if args.command == "init":
        return _init_preset(args.preset)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
