from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(
    r"D:\Desktop\GBD\outputs\paper_assets\generated_assets"
    r"\figure_pshap_gann_coordination_v2_formula.png"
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


def measure(draw, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def centered(draw, box, text, font, fill=(29, 39, 55), gap=8):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    heights = [measure(draw, line, font)[1] for line in lines]
    total = sum(heights) + gap * max(0, len(lines) - 1)
    y = y0 + (y1 - y0 - total) / 2
    for line, height in zip(lines, heights):
        width, _ = measure(draw, line, font)
        draw.text(
            (x0 + (x1 - x0 - width) / 2, y),
            line,
            font=font,
            fill=fill,
        )
        y += height + gap


def node(draw, box, text, fill, outline, font, width=3, radius=20):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
    centered(draw, box, text, font)


def arrow(draw, start, end, fill=(74, 86, 107), width=5):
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


def dashed_line(draw, start, end, fill=(111, 126, 145), width=3, dash=14, gap=10):
    x0, y0 = start
    x1, y1 = end
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if length == 0:
        return
    ux = (x1 - x0) / length
    uy = (y1 - y0) / length
    pos = 0
    while pos < length:
        end_pos = min(pos + dash, length)
        draw.line(
            [
                (x0 + ux * pos, y0 + uy * pos),
                (x0 + ux * end_pos, y0 + uy * end_pos),
            ],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def main():
    image = Image.new("RGB", (2600, 1550), (248, 250, 252))
    draw = ImageDraw.Draw(image)

    title = get_font(54, bold=True)
    subtitle = get_font(28)
    section = get_font(29, bold=True)
    node_font = get_font(25, bold=True)
    small = get_font(22)
    formula = get_font(23, bold=True)
    note = get_font(22)

    draw.text(
        (90, 48),
        "PSHAP-GANN 表征学习与分组归因协同框架",
        font=title,
        fill=(19, 45, 81),
    )
    draw.text(
        (94, 125),
        "GANN 学习社会生态变量的非线性负担表征，PSHAP 对训练完成后的模型输出进行变量与分组归因",
        font=subtitle,
        fill=(84, 99, 121),
    )

    # Section A: GANN representation learning.
    draw.text((95, 205), "A  GANN 分组注意力表征学习", font=section, fill=(39, 105, 82))

    input_box = (90, 300, 350, 540)
    split_box = (420, 300, 720, 540)
    group_box = (790, 260, 1120, 580)
    encoder_box = (1190, 300, 1500, 540)
    att_box = (1570, 275, 1900, 565)
    context_box = (1190, 680, 1500, 850)
    fusion_box = (1570, 680, 1900, 850)
    output_box = (2010, 330, 2500, 560)

    node(
        draw,
        input_box,
        "标准化输入 x\n国家-年份-年龄组面板",
        (230, 240, 255),
        (102, 129, 173),
        node_font,
    )
    node(
        draw,
        split_box,
        "按社会生态层级\n切分变量",
        (236, 253, 245),
        (82, 148, 115),
        node_font,
    )
    node(
        draw,
        group_box,
        "四个变量组 x_g\n个体/行为\n暴力暴露\n环境\n社会经济",
        (255, 248, 226),
        (188, 143, 63),
        small,
    )
    node(
        draw,
        encoder_box,
        "组内 MLP 编码\nz_g = φ_g(W_g x_g + b_g)",
        (239, 246, 255),
        (87, 128, 186),
        small,
    )
    node(
        draw,
        att_box,
        "分组注意力层\nα_g = softmax(e_g)\nh = Σ_g α_g z_g",
        (244, 239, 255),
        (126, 102, 188),
        formula,
    )
    node(
        draw,
        context_box,
        "上下文控制 c\nlocation_id embedding + year",
        (242, 247, 250),
        (111, 126, 145),
        small,
    )
    node(
        draw,
        fusion_box,
        "上下文融合\n[h, c, h⊙c]",
        (239, 246, 255),
        (87, 128, 186),
        node_font,
    )
    node(
        draw,
        output_box,
        "GANN 输出\nŷ = f_out([h,c,h⊙c])\nlog1p(DALY) 负担表征\n还原：exp(ŷ)-1",
        (232, 250, 241),
        (73, 155, 104),
        small,
    )

    arrow(draw, (350, 420), (420, 420))
    arrow(draw, (720, 420), (790, 420))
    arrow(draw, (1120, 420), (1190, 420))
    arrow(draw, (1500, 420), (1570, 420))
    arrow(draw, (1900, 420), (2010, 420))
    arrow(draw, (1345, 680), (1345, 540))
    arrow(draw, (1500, 765), (1570, 765))

    # Section B: post-hoc PSHAP explanation.
    draw.text((95, 930), "B  PSHAP 训练后置换归因与社会生态汇总", font=section, fill=(166, 94, 28))

    background_box = (90, 1030, 390, 1240)
    explain_box = (530, 1030, 830, 1240)
    perm_box = (900, 1000, 1250, 1270)
    phi_box = (1320, 1030, 1580, 1240)
    importance_box = (1650, 1000, 1980, 1270)
    aggregate_box = (2050, 1000, 2470, 1270)

    node(
        draw,
        background_box,
        "训练集背景样本 B\n估计基线输出分布",
        (230, 240, 255),
        (102, 129, 173),
        small,
    )
    node(
        draw,
        explain_box,
        "测试集解释样本 X\n2020—2023",
        (236, 253, 245),
        (82, 148, 115),
        small,
    )
    node(
        draw,
        perm_box,
        "置换单个特征 j\n比较扰动前后\nGANN 输出变化",
        (255, 248, 226),
        (188, 143, 63),
        node_font,
    )
    node(
        draw,
        phi_box,
        "变量层面\nSHAP 值 φ_j",
        (244, 239, 255),
        (126, 102, 188),
        node_font,
    )
    node(
        draw,
        importance_box,
        "变量归因强度\nI_j = mean(|φ_j|)",
        (232, 250, 241),
        (73, 155, 104),
        small,
    )
    node(
        draw,
        aggregate_box,
        "组级 PSHAP_G\nPSHAP_G = Σ(j∈G) I_j\n= Σ(j∈G) mean(|φ_j|)",
        (255, 248, 226),
        (188, 143, 63),
        formula,
    )

    arrow(draw, (390, 1135), (530, 1135))
    arrow(draw, (830, 1135), (900, 1135))
    arrow(draw, (1250, 1135), (1320, 1135))
    arrow(draw, (1580, 1135), (1650, 1135))
    arrow(draw, (1980, 1135), (2050, 1135))

    # Explicitly connect trained GANN output to the post-hoc explainer.
    dashed_line(draw, (2255, 560), (2255, 1000), fill=(184, 105, 43), width=4)
    arrow(draw, (2255, 1000), (2255, 1000), fill=(184, 105, 43), width=4)
    draw.text(
        (2290, 710),
        "训练完成后\n对 GANN 输出解释",
        font=note,
        fill=(166, 94, 28),
    )

    # Reporting endpoints.
    report_box = (300, 1305, 1180, 1435)
    context_report_box = (1330, 1305, 2300, 1435)
    node(
        draw,
        report_box,
        "社会生态分组结果\n个体/行为 · 暴力暴露 · 环境 · 社会经济",
        (255, 255, 255),
        (185, 195, 210),
        small,
    )
    node(
        draw,
        context_report_box,
        "上下文控制变量单独报告\nlocation_id 与 year 不纳入 G，也不解释为可干预暴露",
        (242, 247, 250),
        (111, 126, 145),
        small,
    )
    arrow(draw, (2260, 1270), (740, 1305))
    arrow(draw, (2260, 1270), (1815, 1305))

    footer = (90, 1470, 2510, 1525)
    draw.rounded_rectangle(
        footer,
        radius=14,
        fill=(255, 255, 255),
        outline=(205, 213, 224),
        width=2,
    )
    centered(
        draw,
        footer,
        "协同逻辑：GANN 负责非线性表征与组间权重学习；PSHAP 负责训练后变量归因和社会生态分组汇总。",
        note,
        fill=(45, 55, 72),
        gap=0,
    )

    image.save(OUT, dpi=(300, 300))
    print(OUT)


if __name__ == "__main__":
    main()
