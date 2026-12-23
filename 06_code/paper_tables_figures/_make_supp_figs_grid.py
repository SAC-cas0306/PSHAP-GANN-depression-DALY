from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


BASE = Path(r"D:\Desktop\GBD")
OUT_DIR = BASE / "outputs" / "paper_assets" / "generated_assets"
BG = (255, 255, 255)
ACCENT = (36, 83, 150)
LINE = (214, 222, 233)
TEXT = (25, 31, 40)


def font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


FONT_TITLE = font(r"C:\Windows\Fonts\simhei.ttf", 30)
FONT_PANEL = font(r"C:\Windows\Fonts\simhei.ttf", 24)


def resize_to_width(image: Image.Image, width: int) -> Image.Image:
    ratio = width / image.width
    return image.resize((width, int(round(image.height * ratio))), Image.Resampling.LANCZOS)


def make_grid(paths: list[Path], labels: list[str], title: str, out_path: Path) -> Path:
    source = [Image.open(path).convert("RGB") for path in paths]
    cell_w = 1230
    panels = [resize_to_width(image, cell_w) for image in source]
    panel_h = max(image.height for image in panels)
    margin = 42
    gap = 34
    title_h = 68
    label_h = 34
    cell_h = label_h + panel_h
    canvas_w = margin * 2 + cell_w * 2 + gap
    canvas_h = margin + title_h + cell_h * 2 + gap + margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((margin, margin - 8), title, font=FONT_TITLE, fill=ACCENT)

    positions = [
        (margin, margin + title_h),
        (margin + cell_w + gap, margin + title_h),
        ((canvas_w - cell_w) // 2, margin + title_h + cell_h + gap),
    ]
    for panel, label, (x, y) in zip(panels, labels, positions):
        draw.text((x, y), label, font=FONT_PANEL, fill=ACCENT)
        y_img = y + label_h
        draw.rectangle((x - 1, y_img - 1, x + cell_w + 1, y_img + panel.height + 1), outline=LINE, width=2)
        canvas.paste(panel, (x, y_img))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=95)
    return out_path


def main():
    specs = [
        (
            [
                BASE / "outputs" / "shap_10_14_daly_v1" / "group_importance.png",
                BASE / "outputs" / "shap_15_19_daly_v1" / "group_importance.png",
                BASE / "outputs" / "shap_20_24_daly_v1" / "group_importance.png",
            ],
            ["A. 10-14 岁组", "B. 15-19 岁组", "C. 20-24 岁组"],
            "补充图 S1. 分年龄组社会生态分组 SHAP 重要性图",
            OUT_DIR / "supp_fig_s1_group_importance_composite.png",
        ),
        (
            [
                BASE / "outputs" / "shap_10_14_daly_v1" / "waterfall_top_case.png",
                BASE / "outputs" / "shap_15_19_daly_v1" / "waterfall_top_case.png",
                BASE / "outputs" / "shap_20_24_daly_v1" / "waterfall_top_case.png",
            ],
            ["A. 10-14 岁组", "B. 15-19 岁组", "C. 20-24 岁组"],
            "补充图 S2. 分年龄组代表性样本 waterfall 解释图",
            OUT_DIR / "supp_fig_s2_waterfall_composite.png",
        ),
        (
            [
                BASE / "outputs" / "shap_10_14_daly_v1" / "control_importance.png",
                BASE / "outputs" / "shap_15_19_daly_v1" / "control_importance.png",
                BASE / "outputs" / "shap_20_24_daly_v1" / "control_importance.png",
            ],
            ["A. 10-14 岁组", "B. 15-19 岁组", "C. 20-24 岁组"],
            "补充图 S3. 分年龄组上下文控制变量重要性图",
            OUT_DIR / "supp_fig_s3_control_importance_composite.png",
        ),
    ]

    for paths, labels, title, out_path in specs:
        print(make_grid(paths, labels, title, out_path))


if __name__ == "__main__":
    main()
