from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(
    r"D:\Desktop\GBD\outputs\paper_assets\generated_assets"
    r"\figure_pshap_explanation_flow_v2_formula.png"
)


def get_font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def text_size(draw, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered(draw, box, text, font, fill=(28, 37, 52), gap=10):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    heights = [text_size(draw, line, font)[1] for line in lines]
    total_height = sum(heights) + gap * max(0, len(lines) - 1)
    current_y = y0 + (y1 - y0 - total_height) / 2
    for line, height in zip(lines, heights):
        width, _ = text_size(draw, line, font)
        draw.text(
            (x0 + (x1 - x0 - width) / 2, current_y),
            line,
            font=font,
            fill=fill,
        )
        current_y += height + gap


def rounded_box(draw, box, text, fill, outline, font, width=3):
    draw.rounded_rectangle(box, radius=24, fill=fill, outline=outline, width=width)
    draw_centered(draw, box, text, font)


def arrow(draw, start, end, fill=(73, 86, 108), width=5):
    draw.line([start, end], fill=fill, width=width)
    x0, y0 = start
    x1, y1 = end
    if abs(x1 - x0) >= abs(y1 - y0):
        direction = 1 if x1 >= x0 else -1
        points = [
            (x1, y1),
            (x1 - direction * 22, y1 - 12),
            (x1 - direction * 22, y1 + 12),
        ]
    else:
        direction = 1 if y1 >= y0 else -1
        points = [
            (x1, y1),
            (x1 - 12, y1 - direction * 22),
            (x1 + 12, y1 - direction * 22),
        ]
    draw.polygon(points, fill=fill)


def main():
    image = Image.new("RGB", (2400, 1450), (248, 250, 252))
    draw = ImageDraw.Draw(image)

    title = get_font(54, bold=True)
    subtitle = get_font(29)
    node_font = get_font(29, bold=True)
    formula_font = get_font(28, bold=True)
    small_font = get_font(24)
    note_font = get_font(23)

    draw.text(
        (90, 55),
        "PSHAP 置换归因与社会生态分组汇总",
        font=title,
        fill=(19, 45, 81),
    )
    draw.text(
        (94, 132),
        "变量层面归因 → 平均绝对贡献 → 组级 PSHAP",
        font=subtitle,
        fill=(84, 99, 121),
    )

    # Row 1: background and explanation samples lead to permutation-based SHAP.
    b_box = (80, 285, 400, 535)
    x_box = (470, 285, 790, 535)
    perm_box = (860, 250, 1240, 570)
    phi_box = (1310, 285, 1620, 535)
    i_box = (1690, 245, 2050, 570)

    rounded_box(
        draw,
        b_box,
        "训练集\n背景样本 B\n基线输出分布",
        (230, 240, 255),
        (102, 129, 173),
        node_font,
    )
    rounded_box(
        draw,
        x_box,
        "测试集\n解释样本 X\n2020—2023",
        (236, 253, 245),
        (82, 148, 115),
        node_font,
    )
    rounded_box(
        draw,
        perm_box,
        "置换输入特征 j\n比较扰动前后\n模型输出变化",
        (255, 248, 226),
        (188, 143, 63),
        node_font,
    )
    rounded_box(
        draw,
        phi_box,
        "变量层面\nSHAP 值 φ_j",
        (244, 239, 255),
        (126, 102, 188),
        node_font,
    )
    rounded_box(
        draw,
        i_box,
        "变量平均绝对归因强度 I_j\nI_j = mean(|φ_j|)",
        (232, 250, 241),
        (73, 155, 104),
        small_font,
    )

    arrow(draw, (440, 410), (510, 410))
    arrow(draw, (860, 410), (930, 410))
    arrow(draw, (1330, 410), (1400, 410))
    arrow(draw, (1750, 410), (1820, 410))

    # Row 2: aggregation to group-level PSHAP.
    group_box = (1680, 700, 2110, 925)
    pshap_box = (1080, 680, 1570, 970)
    rounded_box(
        draw,
        group_box,
        "依据预设社会生态分组 G\n将同组变量贡献加总",
        (255, 248, 226),
        (188, 143, 63),
        node_font,
    )
    rounded_box(
        draw,
        pshap_box,
        "组级归因 PSHAP_G\nPSHAP_G = Σ(j∈G) I_j\n= Σ(j∈G) mean(|φ_j|)",
        (232, 250, 241),
        (73, 155, 104),
        formula_font,
    )
    arrow(draw, (1870, 570), (1895, 700))
    arrow(draw, (1680, 812), (1570, 812))

    # Four social-ecological groups are the reporting level of PSHAP.
    group_y = 1150
    group_w = 470
    group_h = 90
    group_specs = [
        (60, "个体/行为"),
        (610, "暴力暴露"),
        (1160, "环境"),
        (1710, "社会经济"),
    ]
    for x, label in group_specs:
        draw.rounded_rectangle(
            (x, group_y, x + group_w, group_y + group_h),
            radius=18,
            fill=(255, 255, 255),
            outline=(185, 195, 210),
            width=2,
        )
        draw_centered(
            draw,
            (x, group_y, x + group_w, group_y + group_h),
            label,
            small_font,
            fill=(45, 55, 72),
            gap=0,
        )
        arrow(draw, (1325, 970), (x + group_w / 2, group_y))

    # Context variables are reported separately and are not included in G.
    context_box = (80, 700, 730, 925)
    draw.rounded_rectangle(
        context_box,
        radius=18,
        fill=(242, 247, 250),
        outline=(111, 126, 145),
        width=2,
    )
    draw_centered(
        draw,
        context_box,
        "上下文控制变量\nlocation_id + year\n单独报告，不纳入 G",
        small_font,
        fill=(45, 55, 72),
        gap=8,
    )
    # A separate dashed connector indicates that context variables are handled
    # alongside the main explanation path, not summed into PSHAP_G.
    for y in range(535, 700, 18):
        draw.line([(630, y), (630, y + 9)], fill=(111, 126, 145), width=3)

    footer = (80, 1320, 2320, 1390)
    draw.rounded_rectangle(
        footer,
        radius=16,
        fill=(255, 255, 255),
        outline=(205, 213, 224),
        width=2,
    )
    draw_centered(
        draw,
        footer,
        "变量层面 I_j → 组层面 PSHAP_G；上下文控制变量独立报告，不解释为可干预暴露",
        note_font,
        fill=(45, 55, 72),
        gap=0,
    )

    image.save(OUT, dpi=(300, 300))
    print(OUT)


if __name__ == "__main__":
    main()
