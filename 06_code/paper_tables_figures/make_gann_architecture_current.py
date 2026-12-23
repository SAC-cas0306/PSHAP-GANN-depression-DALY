from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(
    r"D:\Desktop\GBD\outputs\paper_assets\generated_assets\figure_gann_architecture_current_formula.png"
)


def get_font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf" if bold else r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def rounded(draw, box, fill, outline, radius=22, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def centered_text(draw, box, text, font, fill=(35, 43, 56), gap=8):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    heights = [draw.textbbox((0, 0), line, font=font)[3] for line in lines]
    total = sum(heights) + gap * max(0, len(lines) - 1)
    y = y0 + (y1 - y0 - total) / 2
    for line, height in zip(lines, heights):
        width = draw.textbbox((0, 0), line, font=font)[2]
        draw.text((x0 + (x1 - x0 - width) / 2, y), line, font=font, fill=fill)
        y += height + gap


def arrow(draw, start, end, fill=(58, 72, 93), width=4):
    draw.line([start, end], fill=fill, width=width)
    x0, y0 = start
    x1, y1 = end
    if abs(x1 - x0) >= abs(y1 - y0):
        direction = 1 if x1 >= x0 else -1
        points = [
            (x1, y1),
            (x1 - direction * 18, y1 - 10),
            (x1 - direction * 18, y1 + 10),
        ]
    else:
        direction = 1 if y1 >= y0 else -1
        points = [
            (x1, y1),
            (x1 - 10, y1 - direction * 18),
            (x1 + 10, y1 - direction * 18),
        ]
    draw.polygon(points, fill=fill)


def make():
    width, height = 2900, 1500
    image = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(image)

    title = get_font(48, bold=True)
    section = get_font(28, bold=True)
    label = get_font(26, bold=True)
    body = get_font(24)
    small = get_font(21)
    formula = get_font(23)
    note = get_font(20)

    navy = (28, 57, 105)
    blue_fill, blue_edge = (235, 244, 255), (61, 105, 170)
    green_fill, green_edge = (237, 249, 240), (71, 139, 91)
    orange_fill, orange_edge = (255, 246, 229), (195, 131, 40)
    purple_fill, purple_edge = (244, 239, 255), (116, 87, 165)
    gray_fill, gray_edge = (241, 245, 248), (112, 129, 147)

    draw.text((60, 42), "GANN 分组注意力神经网络架构", font=title, fill=navy)
    draw.text(
        (63, 105),
        "按社会生态分组编码，学习组间注意力，并融合国家/地区与年份上下文",
        font=body,
        fill=(88, 101, 119),
    )

    # Main data path.
    input_box = (55, 420, 300, 780)
    split_box = (350, 285, 585, 915)
    enc_x0, enc_x1 = 955, 1250
    group_x0, group_x1 = 625, 915
    y_centers = [345, 520, 695, 870]
    group_names = ["个体/行为\nx_1", "暴力暴露\nx_2", "环境\nx_3", "社会经济\nx_4"]

    rounded(draw, input_box, blue_fill, blue_edge)
    centered_text(draw, input_box, "标准化输入\nx\nlog1p(DALY) 目标", label, gap=10)

    rounded(draw, split_box, green_fill, green_edge)
    centered_text(draw, split_box, "按社会生态\n分组切分\nx_1, x_2, x_3, x_4", label, gap=10)

    for y, name in zip(y_centers, group_names):
        group_box = (group_x0, y - 60, group_x1, y + 60)
        enc_box = (enc_x0, y - 60, enc_x1, y + 60)
        rounded(draw, group_box, green_fill, green_edge, radius=18, width=2)
        centered_text(draw, group_box, name, label, gap=5)
        rounded(draw, enc_box, orange_fill, orange_edge, radius=18, width=2)
        centered_text(draw, enc_box, "独立 MLP 编码器 E_g\nz_g = E_g(x_g)", body, gap=5)

    arrow(draw, (300, 600), (350, 600))
    for y in y_centers:
        arrow(draw, (585, 600), (625, y), width=3)
        arrow(draw, (915, y), (955, y), width=3)

    # Attention block.
    att_box = (1350, 245, 1900, 1000)
    rounded(draw, att_box, purple_fill, purple_edge, radius=25, width=3)
    draw.text((1500, 280), "分组注意力层", font=section, fill=(87, 54, 131))

    score_box = (1440, 395, 1810, 590)
    aggregate_box = (1430, 720, 1820, 920)
    rounded(draw, score_box, (255, 255, 255), purple_edge, radius=18, width=2)
    rounded(draw, aggregate_box, (255, 255, 255), purple_edge, radius=18, width=2)

    for i, y in enumerate(y_centers, 1):
        arrow(draw, (1250, y), (1365, y), width=3)
        draw.text((1380, y - 20), f"z_{i}", font=formula, fill=(50, 43, 75))
        draw.line([(1415, y), (1440, 470)], fill=purple_edge, width=2)

    centered_text(
        draw,
        score_box,
        "组级评分与归一化\n"
        "e_g = v_a^T tanh(W_a z_g + b_a)\n"
        "alpha_g = softmax(e_g)",
        formula,
        gap=8,
    )
    arrow(draw, (1625, 590), (1625, 720), fill=purple_edge, width=4)
    centered_text(
        draw,
        aggregate_box,
        "加权汇聚\n"
        "h = sum(g = 1 to 4) alpha_g z_g\n"
        "社会生态总体表征 h",
        label,
        gap=10,
    )

    # Context branch.
    context_box = (690, 1040, 1280, 1370)
    rounded(draw, context_box, gray_fill, gray_edge, radius=25, width=3)
    draw.text((835, 1070), "上下文控制支路", font=section, fill=(62, 76, 94))

    loc_box = (730, 1140, 960, 1300)
    year_box = (1010, 1140, 1240, 1300)
    rounded(draw, loc_box, blue_fill, blue_edge, radius=18, width=2)
    rounded(draw, year_box, blue_fill, blue_edge, radius=18, width=2)
    centered_text(draw, loc_box, "location_id\nEmbedding → l", body, gap=7)
    centered_text(draw, year_box, "year\nψ(year) → t", body, gap=7)
    draw.rounded_rectangle((870, 1320, 1080, 1360), radius=12, fill=(255, 255, 255), outline=gray_edge, width=2)
    centered_text(draw, (870, 1320, 1080, 1360), "c = l + t", formula, gap=0)
    arrow(draw, (845, 1300), (940, 1320), width=3)
    arrow(draw, (1125, 1300), (1010, 1320), width=3)

    # Fusion and output.
    fusion_box = (1980, 510, 2240, 820)
    output_box = (2290, 510, 2570, 820)
    final_box = (2620, 510, 2860, 820)
    rounded(draw, fusion_box, blue_fill, blue_edge, radius=22, width=3)
    centered_text(draw, fusion_box, "融合\n[h, c]", label, gap=10)
    rounded(draw, output_box, green_fill, green_edge, radius=22, width=3)
    centered_text(draw, output_box, "输出层\nmu = f_out([h, c])", body, gap=10)
    rounded(draw, final_box, blue_fill, blue_edge, radius=18, width=2)
    centered_text(draw, final_box, "DALY_hat\n= exp(mu) - 1", small, gap=8)

    arrow(draw, (1625, 920), (1980, 665), width=4)
    arrow(draw, (1280, 1340), (2030, 820), width=4)
    arrow(draw, (2240, 665), (2290, 665), width=4)
    arrow(draw, (2570, 665), (2620, 665), width=4)

    # Formula footer.
    footer = (55, 1410, 2845, 1470)
    draw.rounded_rectangle(footer, radius=14, fill=(255, 255, 255), outline=(205, 213, 224), width=2)
    footer_text = (
        "核心计算：z_g = E_g(x_g)；α_g = softmax(e_g)；h = Σ α_g z_g；"
        "c = l + t；μ = f_out([h, c])；DALY_hat = exp(μ) - 1"
    )
    draw.text((85, 1427), footer_text, font=note, fill=(52, 65, 82))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, dpi=(300, 300))
    print(OUT)


if __name__ == "__main__":
    make()
