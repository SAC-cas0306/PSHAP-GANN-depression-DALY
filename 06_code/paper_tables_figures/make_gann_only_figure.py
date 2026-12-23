from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(r"D:\Desktop\GBD\outputs\paper_assets\generated_assets\figure_gann_only_architecture.png")


def font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def rounded(draw, xy, fill, outline=(145, 155, 170), width=2, radius=18):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def text_center(draw, box, text, fnt, fill=(30, 38, 52), line_gap=6):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    heights = [draw.textbbox((0, 0), line, font=fnt)[3] for line in lines]
    total_h = sum(heights) + line_gap * (len(lines) - 1)
    y = y0 + (y1 - y0 - total_h) / 2
    for line, h in zip(lines, heights):
        w = draw.textbbox((0, 0), line, font=fnt)[2]
        draw.text((x0 + (x1 - x0 - w) / 2, y), line, font=fnt, fill=fill)
        y += h + line_gap


def arrow(draw, start, end, fill=(75, 86, 105), width=3):
    draw.line([start, end], fill=fill, width=width)
    x0, y0 = start
    x1, y1 = end
    if abs(x1 - x0) >= abs(y1 - y0):
        sign = 1 if x1 > x0 else -1
        pts = [(x1, y1), (x1 - sign * 14, y1 - 7), (x1 - sign * 14, y1 + 7)]
    else:
        sign = 1 if y1 > y0 else -1
        pts = [(x1, y1), (x1 - 7, y1 - sign * 14), (x1 + 7, y1 - sign * 14)]
    draw.polygon(pts, fill=fill)


def make():
    W, H = 1800, 1080
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    title = font(40, bold=True)
    subtitle = font(24)
    box_font = font(25, bold=True)
    small = font(21)
    formula = font(20)

    draw.text((70, 48), "GANN 分组注意力神经网络架构", font=title, fill=(20, 44, 78))
    draw.text((72, 104), "用于国家/地区-年份面板数据的青少年抑郁症 DALY 负担表征", font=subtitle, fill=(83, 99, 120))

    # Main boxes
    input_box = (70, 250, 310, 520)
    split_box = (390, 250, 650, 520)
    group_boxes = [
        (750, 180, 1010, 260, "个体/行为组\nx_g"),
        (750, 300, 1010, 380, "暴力暴露组\nx_g"),
        (750, 420, 1010, 500, "环境组\nx_g"),
        (750, 540, 1010, 620, "社会经济组\nx_g"),
    ]
    encoder_boxes = [
        (1110, 180, 1350, 260, "MLP 编码\nz_g"),
        (1110, 300, 1350, 380, "MLP 编码\nz_g"),
        (1110, 420, 1350, 500, "MLP 编码\nz_g"),
        (1110, 540, 1350, 620, "MLP 编码\nz_g"),
    ]
    att_box = (1450, 275, 1715, 525)
    context_box = (520, 760, 880, 910)
    output_box = (1125, 750, 1510, 920)

    rounded(draw, input_box, (230, 240, 255), (115, 139, 175))
    text_center(draw, input_box, "标准化输入变量\nx", box_font)

    rounded(draw, split_box, (236, 253, 245), (85, 150, 118))
    text_center(draw, split_box, "按社会生态层级\n切分变量", box_font)

    for box in group_boxes:
        rounded(draw, box[:4], (255, 248, 226), (190, 148, 66))
        text_center(draw, box[:4], box[4], small)
    for box in encoder_boxes:
        rounded(draw, box[:4], (239, 246, 255), (87, 128, 186))
        text_center(draw, box[:4], box[4], small)

    rounded(draw, att_box, (244, 239, 255), (127, 103, 190))
    text_center(draw, att_box, "分组注意力层\nα_g = softmax(e_g)\nh = Σ α_g z_g", small)

    rounded(draw, context_box, (242, 247, 250), (110, 126, 145))
    text_center(draw, context_box, "上下文控制信息\nlocation_id embedding + year", small)

    rounded(draw, output_box, (232, 250, 241), (74, 155, 104))
    text_center(draw, output_box, "输出层\nlog1p(DALY) 点估计\n还原：exp(y_hat)-1", small)

    # Arrows
    arrow(draw, (310, 385), (390, 385))
    for y in [220, 340, 460, 580]:
        arrow(draw, (650, 385), (750, y))
    for gy, ey in zip([220, 340, 460, 580], [220, 340, 460, 580]):
        arrow(draw, (1010, gy), (1110, ey))
        arrow(draw, (1350, ey), (1450, min(max(ey, 325), 475)))
    arrow(draw, (1580, 525), (1300, 750))
    arrow(draw, (880, 835), (1125, 835))

    # Formula strip
    strip = (70, 965, 1730, 1030)
    draw.rounded_rectangle(strip, radius=14, fill=(255, 255, 255), outline=(205, 213, 224), width=1)
    draw.text(
        (98, 985),
        "核心计算：z_g = phi_g(W_g x_g + b_g)；alpha_g = exp(e_g)/sum exp(e_k)；h = sum_g alpha_g z_g；y_hat = f_out([h, c, h*c])",
        font=formula,
        fill=(48, 58, 74),
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    make()
