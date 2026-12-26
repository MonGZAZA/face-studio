"""Generate publication-quality SVG diagnostic plots for CGF-Net v4 in artifacts/v4_campaign/plots/."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "artifacts" / "v4_campaign"
PLOTS = CAMP / "plots"


def _bar_svg(title: str, labels: list[str], values: list[float], ylabel: str, color: str = "#2563eb", width: int = 760, height: int = 340) -> str:
    pad_l, pad_r, pad_t, pad_b = 70, 25, 45, 95
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    vmax = max(values) * 1.15 if values else 1.0
    bw = pw / max(len(labels), 1) * 0.65
    step = pw / max(len(labels), 1)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="600" fill="#111827">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#374151" stroke-width="1.2"/>',
        f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#374151" stroke-width="1.2"/>',
        f'<text x="18" y="{pad_t+ph/2}" transform="rotate(-90 18 {pad_t+ph/2})" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#374151">{ylabel}</text>',
    ]
    for i in range(5):
        yv = vmax * i / 4.0
        y = pad_t + ph - (yv / vmax) * ph
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#4b5563">{yv:.2f}</text>')
    for i, (lbl, val) in enumerate(zip(labels, values)):
        x = pad_l + i * step + (step - bw) / 2
        h = (val / vmax) * ph
        y = pad_t + ph - h
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{color}" rx="3"/>')
        lines.append(f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="600" fill="#111827">{val:.2f}</text>')
        lines.append(f'<text x="{x+bw/2:.1f}" y="{pad_t+ph+14:.1f}" text-anchor="end" transform="rotate(-32 {x+bw/2:.1f} {pad_t+ph+14:.1f})" font-family="sans-serif" font-size="10" fill="#374151">{lbl}</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def _line_svg(title: str, xs: list[float], series: dict[str, tuple[list[float], str]], xlabel: str, ylabel: str, width: int = 700, height: int = 320) -> str:
    pad_l, pad_r, pad_t, pad_b = 65, 160, 45, 55
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    xmin, xmax = min(xs), max(xs)
    all_y = [y for ys, _ in series.values() for y in ys]
    ymin, ymax = min(all_y) * 0.9, max(all_y) * 1.1
    if abs(ymax - ymin) < 1e-6: ymax = ymin + 1.0
    def px(x): return pad_l + ((x - xmin) / max(xmax - xmin, 1e-6)) * pw
    def py(y): return pad_t + ph - ((y - ymin) / max(ymax - ymin, 1e-6)) * ph
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{(width-pad_r+pad_l)/2}" y="26" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="600" fill="#111827">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#374151"/>',
        f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#374151"/>',
        f'<text x="{pad_l+pw/2}" y="{height-12}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#374151">{xlabel}</text>',
        f'<text x="16" y="{pad_t+ph/2}" transform="rotate(-90 16 {pad_t+ph/2})" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#374151">{ylabel}</text>',
    ]
    for x in xs:
        lines.append(f'<text x="{px(x):.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#4b5563">{x:g}</text>')
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4.0
        lines.append(f'<line x1="{pad_l}" y1="{py(yv):.1f}" x2="{pad_l+pw}" y2="{py(yv):.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{pad_l-8}" y="{py(yv)+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#4b5563">{yv:.2f}</text>')
    li = 0
    for name, (ys, col) in series.items():
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{pts}"/>')
        for x, y in zip(xs, ys):
            lines.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4" fill="{col}"/>')
        ly = pad_t + 20 + li * 22
        lines.append(f'<rect x="{pad_l+pw+14}" y="{ly-8}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{pad_l+pw+32}" y="{ly+2}" font-family="sans-serif" font-size="11" fill="#111827">{name}</text>')
        li += 1
    lines.append('</svg>')
    return "\n".join(lines)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((CAMP / "phase_1_stage1.json").read_text(encoding="utf-8"))
    p3 = json.loads((CAMP / "phase_3_pareto.json").read_text(encoding="utf-8"))
    p4 = json.loads((CAMP / "phase_4_full.json").read_text(encoding="utf-8"))

    # 1. Ablation Whole & Nose RMSE bar chart
    abl = p4["ablationCV_n232"]
    lbls = [k.replace("A", "").replace("_", " ").strip() for k in abl.keys()]
    wholes = [v["wholeRmseMm"] for v in abl.values()]
    noses = [v["noseRmseMm"] for v in abl.values()]
    (PLOTS / "ablation_whole_rmse.svg").write_text(_bar_svg("CGF-Net v4 Ablation: Whole-Face RMSE (RDF-232 5-Fold CV)", lbls, wholes, "RMSE (mm)", "#2563eb"), encoding="utf-8")
    (PLOTS / "ablation_nose_rmse.svg").write_text(_bar_svg("CGF-Net v4 Ablation: Nose RMSE (RDF-232 5-Fold CV)", lbls, noses, "RMSE (mm)", "#059669"), encoding="utf-8")

    # 2. Pareto slope curve
    ls = [float(x) for x in p3["lambdas"]]
    tips = [p3["sweep"][str(x)]["cv"]["tipProjSlope"] for x in p3["lambdas"]]
    alars = [p3["sweep"][str(x)]["cv"]["alarSlope"] for x in p3["lambdas"]]
    (PLOTS / "pareto_slopes.svg").write_text(_line_svg("Morphometric-Nullspace Pareto Slope Sweep", ls, {"tipProjSlope": (tips, "#dc2626"), "alarSlope": (alars, "#2563eb")}, "lambda_struct", "Regression Slope"), encoding="utf-8")

    # 3. View-count baseline scaling
    sc = p1["viewCountBaselineScaling_RDF11"]
    ks = [2, 3, 4, 5]
    sw = [sc[f"N={k}_wide"]["wholeRmseMm"] for k in ks]
    st = [sc[f"N={k}_wide"]["tipSlope"] for k in ks]
    (PLOTS / "view_count_scaling.svg").write_text(_line_svg("Stage-1 View-Count Scaling (RDF-11 Wide Yaw)", ks, {"Whole RMSE (mm)": (sw, "#7c3aed")}, "Number of Views N", "Whole RMSE (mm)"), encoding="utf-8")

    # 4. Corruption stress curve
    cs = p4["corruptionStress_RDF11"]
    ck = [0, 1, 2, 3]
    (PLOTS / "corruption_stress.svg").write_text(_line_svg("Corrupted-View Stress Test (RDF-11)", ck, {
        "B0": ([cs[str(k)]["B0"]["wholeRmseMm"] for k in ck], "#6b7280"),
        "v4-E3-Control": ([cs[str(k)]["CGF-v4-E3-Control"]["wholeRmseMm"] for k in ck], "#f59e0b"),
        "CGF-v4-Full": ([cs[str(k)]["CGF-v4-Full"]["wholeRmseMm"] for k in ck], "#059669"),
    }, "Corrupted Views (k)", "Whole RMSE (mm)"), encoding="utf-8")
    print(f"wrote 5 SVG plots to {PLOTS}")


if __name__ == "__main__":
    main()
