#!/usr/bin/env python3
"""Compatibility CLI for the packaged pool player."""
from pvz_agent.automation.pool import PoolAutoPlayer, main, parse_args

if __name__ == "__main__":
    raise SystemExit(main())
