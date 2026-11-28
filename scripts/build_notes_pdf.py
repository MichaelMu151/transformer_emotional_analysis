#!/usr/bin/env python3
"""Build a stable, printable PDF version of the README study notes."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "README.md"
OUTPUT = ROOT / "output" / "pdf" / "transformer_emotional_analysis_notes.pdf"


def convert_github_math_fences(markdown: str) -> str:
    """Convert GitHub's fenced math blocks to Pandoc display math."""

    pattern = re.compile(r"^([ \t]*)```math[ \t]*\n(.*?)^\1```[ \t]*$", re.MULTILINE | re.DOTALL)

    def replace(match: re.Match[str]) -> str:
        indent = match.group(1)
        body = match.group(2).rstrip("\n")
        return f"{indent}$$\n{body}\n{indent}$$"

    return pattern.sub(replace, markdown)


def normalize_inline_math(markdown: str) -> str:
    """Remove padding inside single-dollar math without touching surrounding Markdown."""

    pattern = re.compile(r"(?<!\$)\$[ \t]*(.+?)[ \t]*\$(?!\$)")
    return "\n".join(pattern.sub(lambda match: f"${match.group(1).rstrip()}$", line) for line in markdown.split("\n"))


def main() -> None:
    pandoc = shutil.which("pandoc")
    xelatex = shutil.which("xelatex")
    rsvg_convert = shutil.which("rsvg-convert")
    if not pandoc or not xelatex or not rsvg_convert:
        missing = [
            name
            for name, path in (("pandoc", pandoc), ("xelatex", xelatex), ("rsvg-convert", rsvg_convert))
            if not path
        ]
        raise SystemExit(f"Missing PDF build tools: {', '.join(missing)}")

    markdown = normalize_inline_math(convert_github_math_fences(SOURCE.read_text(encoding="utf-8")))
    # Keep the PDF independent of emoji/math fonts that vary across TeX installations.
    markdown = markdown.replace("⚠️", "注意：").replace("⚠", "注意：")
    markdown = markdown.replace(r"\frac{梯度}{\sqrt{方差}}", r"\frac{g}{\sqrt{v}}")
    markdown = markdown.replace(
        r"\mathbf{Q}、\mathbf{K}、\mathbf{V}",
        r"\mathbf{Q},\mathbf{K},\mathbf{V}",
    )
    markdown = markdown.replace(
        r"\mathbf{W}_Q^i、\mathbf{W}_K^i、\mathbf{W}_V^i、\mathbf{W}_O",
        r"\mathbf{W}_Q^i,\mathbf{W}_K^i,\mathbf{W}_V^i,\mathbf{W}_O",
    )
    metadata = """---
title: Transformer 情感分类学习笔记
subtitle: 从代码实现到 Pre-LN、RMSNorm 与激活函数
lang: zh-CN
documentclass: article
geometry: margin=2.2cm
fontsize: 10pt
toc: true
toc-depth: 3
colorlinks: true
linkcolor: blue
urlcolor: blue
mainfont: Arial Unicode MS
sansfont: Arial Unicode MS
monofont: Menlo
header-includes:
  - |
    ```{=latex}
    \\setlength{\\parindent}{0pt}
    \\setlength{\\parskip}{0.45em}
    ```
---

"""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp_root = ROOT / "tmp" / "pdfs"
    temp_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=temp_root) as temp_dir:
        plot_png = Path(temp_dir) / "activation_functions.png"
        subprocess.run(
            [rsvg_convert, "-f", "png", "-w", "1800", "-o", str(plot_png), str(ROOT / "assets" / "activation_functions.svg")],
            check=True,
        )
        markdown = markdown.replace("assets/activation_functions.svg", str(plot_png))
        prepared = Path(temp_dir) / "notes.md"
        prepared.write_text(metadata + markdown, encoding="utf-8")
        subprocess.run(
            [
                pandoc,
                str(prepared),
                "--from=markdown+tex_math_dollars+raw_tex+pipe_tables+fenced_code_blocks",
                "--standalone",
                "--pdf-engine",
                xelatex,
                "--resource-path",
                str(ROOT),
                "--syntax-highlighting=tango",
                "--output",
                str(OUTPUT),
            ],
            cwd=ROOT,
            check=True,
        )

    print(OUTPUT)


if __name__ == "__main__":
    main()
