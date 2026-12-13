"""Regenerate a dependency-free SVG figure from summary.csv."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "autoscale_focused" / "summary.csv"
OUT = ROOT / "results" / "autoscale_focused" / "cost_latency.svg"
COLORS = {"static": "#555555", "threshold": "#277da1", "predictive": "#f3722c"}


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    width, height = 1100, 470
    panels = [(75, 45, 450, 330, "SLO attainment", 0.60, 1.02, "fraction"),
              (620, 45, 420, 330, "TTFT p99 (s)", 0.0, 45.0, "seconds")]
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
              f'viewBox="0 0 {width} {height}">',
              '<rect width="100%" height="100%" fill="white"/>',
              '<style>text{font-family:Arial,sans-serif;fill:#222}.small{font-size:11px}'
              '.axis{stroke:#333;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}</style>',
              '<text x="550" y="22" text-anchor="middle" font-size="16" font-weight="bold">'
              'Autoscaling cost and latency · five paired seeds (mean ± SD)</text>']
    for x0, y0, pw, ph, title, ymin, ymax, unit in panels:
        pieces.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" font-size="14">{title}</text>')
        for i in range(6):
            valx = i * 5
            x = x0 + valx / 25 * pw
            pieces.append(f'<line class="grid" x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}"/>')
            pieces.append(f'<text class="small" x="{x:.1f}" y="{y0+ph+18}" text-anchor="middle">{valx}</text>')
        ticks = [0.6, 0.7, 0.8, 0.9, 1.0] if unit == "fraction" else [0, 10, 20, 30, 40]
        for val in ticks:
            y = y0 + ph - (val-ymin)/(ymax-ymin)*ph
            pieces.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}"/>')
            pieces.append(f'<text class="small" x="{x0-9}" y="{y+4:.1f}" text-anchor="end">{val:g}</text>')
        pieces.extend((f'<line class="axis" x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}"/>',
                       f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}"/>',
                       f'<text class="small" x="{x0+pw/2}" y="{y0+ph+40}" text-anchor="middle">GPU-hours</text>'))
        if unit == "fraction":
            yy = y0 + ph - (0.99-ymin)/(ymax-ymin)*ph
            pieces.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#222" stroke-dasharray="5 4"/>')
            pieces.append(f'<text class="small" x="{x0+pw-2}" y="{yy-4:.1f}" text-anchor="end">99% target</text>')
    # Draw mean ± one standard deviation in both dimensions.
    for row in rows:
        cost = float(row["gpu_hours_mean"])
        cost_sd = float(row["gpu_hours_std"])
        for panel, metric, sd_metric in ((panels[0], "slo_attainment_mean", "slo_attainment_std"),
                                         (panels[1], "ttft_p99_mean", "ttft_p99_std")):
            x0, y0, pw, ph, _, ymin, ymax, _ = panel
            mean = float(row[metric])
            sd = float(row[sd_metric])
            x = x0 + cost / 25 * pw
            y = y0 + ph - (mean-ymin)/(ymax-ymin)*ph
            dx = cost_sd / 25 * pw
            dy = sd / (ymax-ymin) * ph
            color = COLORS[row["policy"]]
            pieces.append(f'<g stroke="{color}" fill="{color}" opacity="0.8">'
                          f'<line x1="{x-dx:.1f}" y1="{y:.1f}" x2="{x+dx:.1f}" y2="{y:.1f}"/>'
                          f'<line x1="{x:.1f}" y1="{y-dy:.1f}" x2="{x:.1f}" y2="{y+dy:.1f}"/>'
                          f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4"/></g>')
        if row["policy"] == "static" or (row["policy"] == "threshold" and row["startup_s"] == "61.0"):
            label = f"{row['setting']} / {row['startup_s']}s"
            for panel, metric in ((panels[0], "slo_attainment_mean"), (panels[1], "ttft_p99_mean")):
                x0, y0, pw, ph, _, ymin, ymax, _ = panel
                x = x0 + cost / 25 * pw
                y = y0 + ph - (float(row[metric])-ymin)/(ymax-ymin)*ph
                pieces.append(f'<text class="small" x="{x+5:.1f}" y="{y-5:.1f}">{label}</text>')
    for i, (name, color) in enumerate(COLORS.items()):
        x = 430 + i*105
        pieces.append(f'<circle cx="{x}" cy="440" r="5" fill="{color}"/>')
        pieces.append(f'<text class="small" x="{x+9}" y="444">{name}</text>')
    pieces.append('<text class="small" x="550" y="462" text-anchor="middle">'
                  'Startup values are GPU measurements; fleet outcomes are simulator estimates.</text>')
    pieces.append('</svg>')
    OUT.write_text("\n".join(pieces))
    print(OUT)


if __name__ == "__main__":
    main()
