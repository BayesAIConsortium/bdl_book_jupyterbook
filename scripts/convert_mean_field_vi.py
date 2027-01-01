#!/usr/bin/env python3
"""Convert Chapter 13 (Gaussian mean-field variational inference) to MyST Markdown."""

from __future__ import annotations

import argparse
from pathlib import Path

from chapter_conversion import ChapterConfig, convert_chapter
from common import tex_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=tex_path("vi", "mean_field_vi", "main.tex"),
    )
    parser.add_argument("--output", type=Path, default=Path("content/vi/mean_field_vi.md"))
    args = parser.parse_args()
    convert_chapter(
        ChapterConfig(
            title="Gaussian mean-field variational inference",
            label="chap:vi_mean_field_vi",
            input_path=args.input,
            output_path=args.output,
            asset_slug="mean_field_vi",
        )
    )


if __name__ == "__main__":
    main()
