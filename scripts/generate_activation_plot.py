"""Generate the activation-function figure used by README.md.

The script intentionally uses only the Python standard library so that the
figure can be reproduced without NumPy or Matplotlib.
"""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "activation_functions.svg"

WIDTH = 1120
HEIGHT = 500
PANEL_WIDTH = 500
PANEL_HEIGHT = 360
TOP = 72
LEFTS = (65, 620)

X_MIN, X_MAX = -4.0, 4.0


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def gelu(x: float) -> float:
    return x * 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def silu(x: float) -> float:
    return x * sigmoid(x)


FUNCTIONS = (
    (
        "Sigmoid",
        "#2563eb",
        sigmoid,
        lambda x: sigmoid(x) * (1.0 - sigmoid(x)),
    ),
    ("ReLU", "#dc2626", lambda x: max(0.0, x), lambda x: 0.0 if x < 0 else 1.0),
    (
        "GELU",
        "#16a34a",
        gelu,
        lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
        + x * math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi),
    ),
    (
        "SiLU / Swish",
        "#9333ea",
        silu,
        lambda x: sigmoid(x) + x * sigmoid(x) * (1.0 - sigmoid(x)),
    ),
)


def map_x(x: float, left: float) -> float:
    return left + (x - X_MIN) / (X_MAX - X_MIN) * PANEL_WIDTH


def map_y(y: float, y_min: float, y_max: float) -> float:
    return TOP + (y_max - y) / (y_max - y_min) * PANEL_HEIGHT


def path_for(function, left: float, y_min: float, y_max: float) -> str:
    points = []
    for index in range(401):
        x = X_MIN + (X_MAX - X_MIN) * index / 400
        y = min(max(function(x), y_min), y_max)
        command = "M" if index == 0 else "L"
        points.append(f"{command}{map_x(x, left):.2f},{map_y(y, y_min, y_max):.2f}")
    return " ".join(points)


def panel(left: float, title: str, derivative: bool) -> str:
    y_min, y_max = (-0.25, 1.25) if derivative else (-1.2, 4.2)
    y_ticks = (-0.2, 0.0, 0.5, 1.0) if derivative else (-1.0, 0.0, 1.0, 2.0, 3.0, 4.0)
    lines = [
        f'<text x="{left}" y="45" class="panel-title">{title}</text>',
        f'<rect x="{left}" y="{TOP}" width="{PANEL_WIDTH}" height="{PANEL_HEIGHT}" class="plot-bg"/>',
    ]

    for x_tick in (-4, -2, 0, 2, 4):
        px = map_x(x_tick, left)
        lines.append(f'<line x1="{px:.2f}" y1="{TOP}" x2="{px:.2f}" y2="{TOP + PANEL_HEIGHT}" class="grid"/>')
        lines.append(f'<text x="{px:.2f}" y="{TOP + PANEL_HEIGHT + 24}" class="tick" text-anchor="middle">{x_tick}</text>')

    for y_tick in y_ticks:
        py = map_y(y_tick, y_min, y_max)
        lines.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left + PANEL_WIDTH}" y2="{py:.2f}" class="grid"/>')
        lines.append(f'<text x="{left - 10}" y="{py + 4:.2f}" class="tick" text-anchor="end">{y_tick:g}</text>')

    zero_x = map_x(0.0, left)
    zero_y = map_y(0.0, y_min, y_max)
    lines.append(f'<line x1="{left}" y1="{zero_y:.2f}" x2="{left + PANEL_WIDTH}" y2="{zero_y:.2f}" class="axis"/>')
    lines.append(f'<line x1="{zero_x:.2f}" y1="{TOP}" x2="{zero_x:.2f}" y2="{TOP + PANEL_HEIGHT}" class="axis"/>')

    for name, color, function, derivative_function in FUNCTIONS:
        chosen = derivative_function if derivative else function
        lines.append(
            f'<path d="{path_for(chosen, left, y_min, y_max)}" '
            f'stroke="{color}" class="curve"><title>{name}</title></path>'
        )
    return "\n".join(lines)


def main() -> None:
    legend_items = []
    legend_x = 275
    for name, color, _, _ in FUNCTIONS:
        legend_items.append(
            f'<line x1="{legend_x}" y1="476" x2="{legend_x + 30}" y2="476" '
            f'stroke="{color}" stroke-width="4"/>'
        )
        legend_items.append(
            f'<text x="{legend_x + 38}" y="481" class="legend">{name}</text>'
        )
        legend_x += 145 if name != "SiLU / Swish" else 175

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">
<title id="title">Activation functions and their derivatives</title>
<desc id="desc">Sigmoid, ReLU, GELU, and SiLU or Swish are compared from minus four to four. The left panel shows function values and the right panel shows derivatives.</desc>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; fill: #111827; }}
  .plot-bg {{ fill: #ffffff; stroke: #d1d5db; }}
  .panel-title {{ font-size: 20px; font-weight: 600; }}
  .tick {{ font-size: 13px; fill: #4b5563; }}
  .legend {{ font-size: 14px; }}
  .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
  .axis {{ stroke: #6b7280; stroke-width: 1.25; }}
  .curve {{ fill: none; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; }}
</style>
<rect width="100%" height="100%" fill="#ffffff"/>
{panel(LEFTS[0], "Function value  f(x)", derivative=False)}
{panel(LEFTS[1], "Derivative  f'(x)", derivative=True)}
{''.join(legend_items)}
</svg>
'''
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(svg, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
