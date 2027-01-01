#!/usr/bin/env bash
set -euo pipefail

uv run python scripts/convert_vi_intro.py
uv run python scripts/convert_mean_field_vi.py
