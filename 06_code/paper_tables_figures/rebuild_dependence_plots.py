from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


BASE = Path(r"D:\Desktop\GBD")
PROCESSED = BASE / "work" / "processed"
OUT = BASE / "outputs"


FONT_REG = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")


def font(size: int, bold: bool = False):
    path = FONT_BOLD if bold and FONT_BOLD.exists() else FONT_REG
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def viridis_like(t: float):
    stops = [
        (68, 1, 84),
        (59, 82, 139),
        (33, 145, 140),
        (94, 201, 98),
        (253, 231, 37),
    ]
    t = float(np.clip(t, 0.0, 1.0))
    pos = t * (len(stops) - 1)
    i = int(np.floor(pos))
    if i >= len(stops) - 1:
        return stops[-1]
    return lerp(stops[i], stops[i + 1], pos - i)


def nice_ticks(vmin: float, vmax: float, n: int = 5):
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return [0.0]
    if abs(vmax - vmin) < 1e-12:
        return [vmin]
    return np.linspace(vmin, vmax, n)


def fmt_tick(v: float):
    if abs(v) >= 100 or float(v).is_integer():
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def draw_rotated_text(base: Image.Image, xy, text: str, fnt, fill, angle=90):
    tmp = Image.new("RGBA", (1, 1), (255, 255, 255, 0))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=fnt)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    tmp = Image.new("RGBA", (w + 8, h + 8), (255, 255, 255, 0))
    d = ImageDraw.Draw(tmp)
    d.text((4, 4), text, font=fnt, fill=fill)
    rot = tmp.rotate(angle, expand=True)
    base.alpha_composite(rot, xy)


def draw_dependence_image(x, y, c, *, feature_name: str, color_name: str, out_path: Path):
    W, H = 1500, 1060
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = font(26, True)
    f_axis = font(20, False)
    f_tick = font(17, False)
    f_cb = font(18, False)

    left, right, top, bottom = 135, 250, 95, 135
    plot_x0, plot_y0 = left, top
    plot_x1, plot_y1 = W - right, H - bottom
    plot_w, plot_h = plot_x1 - plot_x0, plot_y1 - plot_y0

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    c = np.asarray(c, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    x = x[mask]
    y = y[mask]
    c = c[mask]

    if len(x) == 0:
        return

    x_pad = max((x.max() - x.min()) * 0.05, 1e-6)
    y_pad = max((y.max() - y.min()) * 0.08, 1e-6)
    xmin, xmax = x.min() - x_pad, x.max() + x_pad
    ymin, ymax = y.min() - y_pad, y.max() + y_pad
    if abs(xmax - xmin) < 1e-9:
        xmin -= 1.0
        xmax += 1.0
    if abs(ymax - ymin) < 1e-9:
        ymin -= 1.0
        ymax += 1.0

    xticks = nice_ticks(xmin, xmax, 6)
    yticks = nice_ticks(ymin, ymax, 6)

    # grid
    grid_color = (230, 230, 230, 255)
    axis_color = (80, 80, 80, 255)
    for xv in xticks:
        px = plot_x0 + (xv - xmin) / (xmax - xmin) * plot_w
        draw.line((px, plot_y0, px, plot_y1), fill=grid_color, width=1)
    for yv in yticks:
        py = plot_y1 - (yv - ymin) / (ymax - ymin) * plot_h
        draw.line((plot_x0, py, plot_x1, py), fill=grid_color, width=1)

    # axes
    draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=axis_color, width=2)
    draw.line((plot_x0, plot_y0, plot_x0, plot_y1), fill=axis_color, width=2)

    # scatter
    cmin, cmax = float(np.min(c)), float(np.max(c))
    if abs(cmax - cmin) < 1e-12:
        cmax = cmin + 1.0
    r = 5
    for xv, yv, cv in zip(x, y, c):
        px = plot_x0 + (xv - xmin) / (xmax - xmin) * plot_w
        py = plot_y1 - (yv - ymin) / (ymax - ymin) * plot_h
        col = viridis_like((cv - cmin) / (cmax - cmin))
        draw.ellipse((px - r, py - r, px + r, py + r), fill=col + (190,), outline=None)

    # title and labels
    title = f"SHAP dependence: {feature_name}"
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 26), title, font=f_title, fill=(30, 30, 30, 255))

    xlabel = feature_name
    xb = draw.textbbox((0, 0), xlabel, font=f_axis)
    draw.text(((plot_x0 + plot_x1 - (xb[2] - xb[0])) / 2, H - 88), xlabel, font=f_axis, fill=(50, 50, 50, 255))
    draw_rotated_text(canvas, (22, int((plot_y0 + plot_y1) / 2) - 120), "SHAP value", f_axis, (50, 50, 50, 255), angle=90)

    # ticks
    for xv in xticks:
        px = plot_x0 + (xv - xmin) / (xmax - xmin) * plot_w
        draw.line((px, plot_y1, px, plot_y1 + 8), fill=axis_color, width=2)
        txt = fmt_tick(float(xv))
        bb = draw.textbbox((0, 0), txt, font=f_tick)
        draw.text((px - (bb[2] - bb[0]) / 2, plot_y1 + 13), txt, font=f_tick, fill=(60, 60, 60, 255))
    for yv in yticks:
        py = plot_y1 - (yv - ymin) / (ymax - ymin) * plot_h
        draw.line((plot_x0 - 8, py, plot_x0, py), fill=axis_color, width=2)
        txt = fmt_tick(float(yv))
        bb = draw.textbbox((0, 0), txt, font=f_tick)
        draw.text((plot_x0 - 15 - (bb[2] - bb[0]), py - (bb[3] - bb[1]) / 2), txt, font=f_tick, fill=(60, 60, 60, 255))

    # colorbar
    cb_x0 = W - 95
    cb_x1 = W - 55
    cb_y0 = plot_y0 + 40
    cb_y1 = plot_y1 - 20
    for i in range(int(cb_y0), int(cb_y1)):
        t = 1 - (i - cb_y0) / max(1, (cb_y1 - cb_y0))
        draw.line((cb_x0, i, cb_x1, i), fill=viridis_like(t), width=1)
    draw.rectangle((cb_x0, cb_y0, cb_x1, cb_y1), outline=(70, 70, 70, 255), width=1)
    draw.text((cb_x0 - 8, cb_y0 - 28), color_name, font=f_cb, fill=(50, 50, 50, 255))
    draw.text((cb_x1 + 8, cb_y1 - 10), fmt_tick(cmin), font=f_tick, fill=(60, 60, 60, 255))
    draw.text((cb_x1 + 8, cb_y0 - 10), fmt_tick(cmax), font=f_tick, fill=(60, 60, 60, 255))

    canvas.convert("RGB").save(out_path, quality=95)


def rebuild_one(age_key: str):
    suffix = f"{age_key}_daly_v1"
    fig_dir = OUT / f"shap_{suffix}"
    summary = json.loads((fig_dir / "shap_summary.json").read_text(encoding="utf-8"))
    top_feature = summary["top_feature"]
    n_explained = int(summary["n_explained"])
    seed = 42

    input_path = PROCESSED / f"model_input_{age_key}_daly.csv"
    df = pd.read_csv(input_path)
    test_df = df[df["year"] >= 2020].copy()
    if test_df.empty:
        test_df = df.copy()
    explain_df = test_df.sample(min(n_explained, len(test_df)), random_state=seed).copy()

    shap_df = pd.read_csv(fig_dir / "sample_shap_values.csv")
    shap_vals = shap_df[top_feature].to_numpy(dtype=float)
    color_col = "sdi" if "sdi" in explain_df.columns else "year"
    draw_dependence_image(
        explain_df[top_feature].to_numpy(dtype=float),
        shap_vals,
        explain_df[color_col].to_numpy(dtype=float),
        feature_name=top_feature,
        color_name="SDI" if color_col == "sdi" else "Year",
        out_path=fig_dir / f"dependence_{top_feature}.png",
    )


def main():
    for age_key in ["10_14", "15_19", "20_24"]:
        rebuild_one(age_key)
        print(age_key)


if __name__ == "__main__":
    main()
