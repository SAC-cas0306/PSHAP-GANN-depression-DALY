from __future__ import annotations

from pathlib import Path
import math

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


BASE = Path(r"D:\Desktop\GBD")
OUT_DIR = BASE / "outputs" / "paper_assets" / "generated_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


FONT_REG = font(r"C:\Windows\Fonts\NotoSansSC-VF.ttf", 28)
FONT_REG_SM = font(r"C:\Windows\Fonts\NotoSansSC-VF.ttf", 22)
FONT_BOLD = font(r"C:\Windows\Fonts\simhei.ttf", 34)
FONT_BOLD_SM = font(r"C:\Windows\Fonts\simhei.ttf", 26)
FONT_NUM = font(r"C:\Windows\Fonts\simhei.ttf", 28)
FONT_AXIS = font(r"C:\Windows\Fonts\NotoSansSC-VF.ttf", 22)
FONT_PANEL = font(r"C:\Windows\Fonts\simhei.ttf", 28)
FONT_LEGEND = font(r"C:\Windows\Fonts\NotoSansSC-VF.ttf", 20)
FONT_TICK = font(r"C:\Windows\Fonts\NotoSansSC-VF.ttf", 18)
FONT_VALUE = font(r"C:\Windows\Fonts\simhei.ttf", 18)


BLUE = (48, 113, 198)
BLUE_DARK = (36, 83, 150)
BLUE_LIGHT = (235, 244, 252)
ORANGE = (227, 115, 20)
GRAY = (92, 101, 115)
LINE = (160, 172, 186)
BG = (255, 255, 255)
BOX_FILL = (247, 250, 253)
BOX_FILL2 = (243, 248, 252)
BOX_BORDER = (134, 167, 209)
BOX_BORDER2 = (170, 188, 214)
GRID = (224, 229, 235)
TEXT = (25, 31, 40)
MUTED = (97, 108, 121)


def textbbox(draw: ImageDraw.ImageDraw, txt: str, font_obj) -> tuple[int, int, int, int]:
    return draw.multiline_textbbox((0, 0), txt, font=font_obj, spacing=6, align="center")


def draw_centered_multiline(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    txt: str,
    font_obj,
    fill=TEXT,
    spacing: int = 6,
) -> None:
    x, y, w, h = box
    bbox = draw.multiline_textbbox((0, 0), txt, font=font_obj, spacing=spacing, align="center")
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.multiline_text(
        (x + (w - tw) / 2, y + (h - th) / 2),
        txt,
        font=font_obj,
        fill=fill,
        spacing=spacing,
        align="center",
    )


def draw_arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, fill=LINE, width: int = 5) -> None:
    draw.line((x1, y1, x2, y2), fill=fill, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    ah = 16
    aw = 8
    p1 = (x2, y2)
    p2 = (x2 - ah * math.cos(ang) + aw * math.sin(ang), y2 - ah * math.sin(ang) - aw * math.cos(ang))
    p3 = (x2 - ah * math.cos(ang) - aw * math.sin(ang), y2 - ah * math.sin(ang) + aw * math.cos(ang))
    draw.polygon([p1, p2, p3], fill=fill)


def save_figure_1() -> Path:
    w, h = 1700, 2060
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)

    draw_centered_multiline(
        d,
        (220, 20, 1260, 80),
        "分年龄组生态学面板分析\n1990-2023 年，204 个国家/地区",
        FONT_BOLD_SM,
        fill=BLUE_DARK,
        spacing=8,
    )

    left = 250
    box_w = 1200
    box_h = 188
    start_y = 125
    step_gap = 78

    steps = [
        ("1. 数据来源", "GBD 2023\nGBD SDI\nWorld Bank"),
        ("2. 变量合并", "国家/地区-年份-年龄组面板"),
        ("3. 缺失处理", "结构性缺失剔除\n训练集均值/标准差标准化\n残余缺失填补为 0"),
        ("4. 时间切分", "1990-2016 训练\n2017-2019 验证\n2020-2023 测试"),
        ("5. 模型训练与选择", "group_attention_v1 / v2\n按年龄组独立训练\n以测试集 R2_log 选主模型"),
        ("6. SHAP 解释", "permutation SHAP\n64 背景样本\n80 解释样本"),
        ("7. 输出", "Table 1-3\nFigure 2-4\nSupplementary Tables/Figures"),
    ]

    for i, (title, body) in enumerate(steps):
        y = start_y + i * (box_h + step_gap)
        fillc = BOX_FILL if i % 2 == 0 else BOX_FILL2
        border = BOX_BORDER if i % 2 == 0 else BOX_BORDER2
        cx, cy = 152, y + box_h / 2
        d.ellipse((cx - 36, cy - 36, cx + 36, cy + 36), fill=BLUE, outline=BLUE_DARK, width=4)
        bbox = d.textbbox((0, 0), str(i + 1), font=FONT_NUM)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        d.text((cx - tw / 2, cy - th / 2 - 2), str(i + 1), font=FONT_NUM, fill="white")

        d.rounded_rectangle((left, y, left + box_w, y + box_h), radius=26, fill=fillc, outline=border, width=4)
        d.text((left + 44, y + 26), title, font=FONT_BOLD, fill=BLUE_DARK)
        draw_centered_multiline(d, (left + 28, y + 66, box_w - 56, box_h - 82), body, FONT_REG, fill=TEXT, spacing=8)

        if i < len(steps) - 1:
            y2 = y + box_h + step_gap - 18
            draw_arrow(d, w // 2, y + box_h + 10, w // 2, y2, fill=LINE, width=6)

    footer = "结局：年龄组别抑郁症 DALY 率（log1p 变换）"
    fb = d.textbbox((0, 0), footer, font=FONT_AXIS)
    d.text(((w - (fb[2] - fb[0])) / 2, h - 62), footer, font=FONT_AXIS, fill=MUTED)
    out = OUT_DIR / "figure1_workflow_cn.png"
    img.save(out, quality=95)
    return out


def save_figure_2() -> Path:
    comp = pd.read_csv(BASE / "work" / "models" / "model_comparison_daly.csv")
    ages = ["10_14", "15_19", "20_24"]
    age_labels = {"10_14": "10-14", "15_19": "15-19", "20_24": "20-24"}
    metrics = [
        ("R2_log", "测试集 R2_log"),
        ("RMSE_log", "测试集 RMSE_log"),
        ("MAE_log", "测试集 MAE_log"),
    ]
    metric_map = {"R2_log": "test_r2_log", "RMSE_log": "test_rmse_log", "MAE_log": "test_mae_log"}

    values = {m[0]: {age: {} for age in ages} for m in metrics}
    for _, row in comp.iterrows():
        age = row["age_key"]
        model = row["model_tag"]
        for m, _ in metrics:
            values[m][age][model] = float(row[metric_map[m]])

    W, H = 2300, 610
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((40, 18), "图2. 模型性能对照图（测试集，log1p 尺度）", font=FONT_BOLD, fill=BLUE_DARK)
    legend_y = 70
    legend_x = 1540
    for idx, (lab, col) in enumerate([("v1", BLUE), ("v2", ORANGE)]):
        x = legend_x + idx * 180
        d.rectangle((x, legend_y, x + 28, legend_y + 18), fill=col, outline=col)
        d.text((x + 38, legend_y - 2), lab, font=FONT_LEGEND, fill=TEXT)

    panel_w = 700
    panel_h = 470
    panel_y = 110
    panel_gap = 35

    for panel_idx, (metric_key, panel_title) in enumerate(metrics):
        x0 = 40 + panel_idx * (panel_w + panel_gap)
        y0 = panel_y
        x1 = x0 + panel_w
        y1 = y0 + panel_h
        d.rounded_rectangle((x0, y0, x1, y1), radius=22, fill="white", outline=GRID, width=3)
        d.text((x0 + 20, y0 + 16), f"{chr(65 + panel_idx)}. {panel_title}", font=FONT_PANEL, fill=BLUE_DARK)

        lm, rm, tm, bm = 76, 28, 64, 72
        px0, py0 = x0 + lm, y0 + tm
        px1, py1 = x1 - rm, y1 - bm
        pw, ph = px1 - px0, py1 - py0

        v1 = [values[metric_key][age]["v1"] for age in ages]
        v2 = [values[metric_key][age]["v2"] for age in ages]
        all_vals = v1 + v2
        minv = min(all_vals)
        maxv = max(all_vals)
        if metric_key == "R2_log":
            minv = min(minv, -0.8)
            maxv = max(maxv, 0.7)
            ticks = [-0.8, -0.4, 0.0, 0.4, 0.8]
        else:
            minv = 0
            maxv = maxv * 1.15
            step = maxv / 4
            ticks = [0, step, step * 2, step * 3, step * 4]

        def y_for(val: float) -> float:
            return py1 - (val - minv) / (maxv - minv) * ph

        for t in ticks:
            yy = y_for(t)
            d.line((px0, yy, px1, yy), fill=GRID, width=1)
            label = f"{t:.2f}" if abs(t) < 10 else f"{t:.1f}"
            tb = d.textbbox((0, 0), label, font=FONT_TICK)
            d.text((px0 - 14 - (tb[2] - tb[0]), yy - 10), label, font=FONT_TICK, fill=MUTED)

        d.line((px0, py0, px0, py1), fill=GRAY, width=2)
        d.line((px0, py1, px1, py1), fill=GRAY, width=2)

        group_centers = [px0 + pw * (i + 0.5) / 3 for i in range(3)]
        bar_w = 22
        gap = 10
        baseline = y_for(0)

        for j, age in enumerate(ages):
            gc = group_centers[j]
            label = age_labels[age]
            tb = d.textbbox((0, 0), label, font=FONT_AXIS)
            d.text((gc - (tb[2] - tb[0]) / 2, py1 + 20), label, font=FONT_AXIS, fill=TEXT)
            for k, model in enumerate(["v1", "v2"]):
                val = values[metric_key][age][model]
                col = BLUE if model == "v1" else ORANGE
                x_left = gc - (bar_w * 2 + gap) / 2 + k * (bar_w + gap)
                x_right = x_left + bar_w
                y_val = y_for(val)
                if val >= 0:
                    rect = (x_left, y_val, x_right, baseline)
                    txt_y = y_val - 22
                else:
                    rect = (x_left, baseline, x_right, y_val)
                    txt_y = y_val + 4
                d.rectangle(rect, fill=col, outline=col)
                label_val = f"{val:.3f}"
                tb = d.textbbox((0, 0), label_val, font=FONT_VALUE)
                tx = x_left + (bar_w - (tb[2] - tb[0])) / 2
                d.text((tx, txt_y), label_val, font=FONT_VALUE, fill=TEXT)

        d.text((px0 + pw / 2 - 48, y1 - 28), "年龄组", font=FONT_AXIS, fill=MUTED)

    out = OUT_DIR / "figure2_model_performance_cn.png"
    canvas.save(out, quality=95)
    return out


def make_composite(paths: list[Path], labels: list[str], out_path: Path, title: str) -> Path:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    target_w = max(im.width for im in imgs)
    scaled = []
    for im in imgs:
        ratio = target_w / im.width
        new_size = (target_w, int(round(im.height * ratio)))
        scaled.append(im.resize(new_size, Image.Resampling.LANCZOS))
    title_h = 70
    gaps = 30
    total_h = title_h + sum(im.height for im in scaled) + gaps * (len(scaled) - 1) + 20 * len(scaled)
    out = Image.new("RGB", (target_w + 80, total_h + 40), BG)
    d = ImageDraw.Draw(out)
    y = 20
    d.text((20, y), title, font=FONT_BOLD_SM, fill=BLUE_DARK)
    y += title_h
    for im, label in zip(scaled, labels):
        d.text((22, y), label, font=FONT_PANEL, fill=BLUE_DARK)
        y += 34
        out.paste(im, (20, y))
        y += im.height + gaps
    out.save(out_path, quality=95)
    return out_path


def build_all() -> dict[str, Path]:
    paths = {}
    paths["fig1"] = save_figure_1()
    paths["fig2"] = save_figure_2()
    # Supplementary figures are generated by _make_supp_figs_grid.py so they
    # stay in a landscape-friendly grid layout for DOCX/PDF rendering.
    return paths
    paths["supp_s1"] = make_composite(
        [
            BASE / "outputs" / "shap_10_14_daly_v1" / "group_importance.png",
            BASE / "outputs" / "shap_15_19_daly_v1" / "group_importance.png",
            BASE / "outputs" / "shap_20_24_daly_v1" / "group_importance.png",
        ],
        ["A. 10-14 years", "B. 15-19 years", "C. 20-24 years"],
        OUT_DIR / "supp_fig_s1_group_importance_composite.png",
        "Supplementary Figure S1. 分年龄组社会生态分组 SHAP 重要性图",
    )
    paths["supp_s2"] = make_composite(
        [
            BASE / "outputs" / "shap_10_14_daly_v1" / "waterfall_top_case.png",
            BASE / "outputs" / "shap_15_19_daly_v1" / "waterfall_top_case.png",
            BASE / "outputs" / "shap_20_24_daly_v1" / "waterfall_top_case.png",
        ],
        ["A. 10-14 years", "B. 15-19 years", "C. 20-24 years"],
        OUT_DIR / "supp_fig_s2_waterfall_composite.png",
        "Supplementary Figure S2. 分年龄组代表性样本 waterfall 解释图",
    )
    paths["supp_s3"] = make_composite(
        [
            BASE / "outputs" / "shap_10_14_daly_v1" / "control_importance.png",
            BASE / "outputs" / "shap_15_19_daly_v1" / "control_importance.png",
            BASE / "outputs" / "shap_20_24_daly_v1" / "control_importance.png",
        ],
        ["A. 10-14 years", "B. 15-19 years", "C. 20-24 years"],
        OUT_DIR / "supp_fig_s3_control_importance_composite.png",
        "Supplementary Figure S3. 分年龄组上下文控制变量重要性图",
    )
    return paths


if __name__ == "__main__":
    paths = build_all()
    for name, path in paths.items():
        print(name, path)
