#!/usr/bin/env python3
"""Generate deterministic World 2-5, Cloudy Day (1-12), and R.I.P. (1-1..5-10) routes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pvz_agent.gamedata.routes import generate_campaign_routes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PvZ: Replanted campaign route plans")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/replanted/routes/campaign_routes.json"),
        help="Output JSON file path",
    )
    parser.add_argument("--gamedata-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    routes = generate_campaign_routes(args.gamedata_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(routes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(args.output), "counts": routes["counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
