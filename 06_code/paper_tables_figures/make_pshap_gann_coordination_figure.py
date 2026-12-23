from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(r"D:\Desktop\GBD\outputs\paper_assets\generated_assets\figure_pshap_gann_coordination.png")


def font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if p and Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def center(draw, box, text, fnt, fill=(30, 39, 54), gap=7):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    heights = [draw.textbbox((0, 0), line, font=fnt)[3] for line in lines]
    total = sum(heights) + gap * (len(lines) - 1)
    y = y0 + (y1 - y0 - total) / 2
    for line, h in zip(lines, heights):
        w = draw.textbbox((0, 0), line, font=fnt)[2]
        draw.text((x0 + (x1 - x0 - w) / 2, y), line, font=fnt, fill=fill)
        y += h + gap


def box(draw, xy, text, fill, outline, fnt):
    draw.rounded_rectangle(xy, radius=18, fill=fill, outline=outline, width=2)
    center(draw, xy, text, fnt)


def arrow(draw, start, end):
    color = (72, 84, 104)
    draw.line([start, end], fill=color, width=4)
    x0, y0 = start
    x1, y1 = end
    if abs(x1 - x0) >= abs(y1 - y0):
        sign = 1 if x1 > x0 else -1
        pts = [(x1, y1), (x1 - sign * 16, y1 - 8), (x1 - sign * 16, y1 + 8)]
    else:
        sign = 1 if y1 > y0 else -1
        pts = [(x1, y1), (x1 - 8, y1 - sign * 16), (x1 + 8, y1 - sign * 16)]
    draw.polygon(pts, fill=color)


def main():
    img = Image.new("RGB", (1680, 940), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    title = font(40, True)
    sub = font(23)
    fnt = font(25, True)
    small = font(20)

    draw.text((70, 44), "PSHAP-GANN 构建关系与协同机制", font=title, fill=(19, 45, 81))
    draw.text((72, 102), "表征学习、外推评价与分组归因的闭环框架", font=sub, fill=(84, 99, 121))

    boxes = {
        "input": ((80, 255, 345, 425), "社会生态变量\n分组输入", (230, 240, 255), (101, 128, 174)),
        "gann": ((445, 230, 760, 450), "GANN\n分组编码 + 注意力表征\n输出 DALY 点估计", (236, 253, 245), (82, 148, 115)),
        "context": ((445, 555, 760, 705), "上下文控制\nlocation_id + year", (242, 247, 250), (111, 126, 145)),
        "eval": ((875, 230, 1165, 450), "性能评价\nRMSE / MAE / R2\n检验时间外推", (255, 248, 226), (188, 143, 63)),
        "pshap": ((875, 555, 1165, 705), "PSHAP\n变量归因 + 分组汇总\n训练后解释", (244, 239, 255), (126, 102, 188)),
        "explain": ((1280, 345, 1585, 595), "公共卫生解释\n年龄组差异\n社会生态层级贡献\n非因果归因", (232, 250, 241), (73, 155, 104)),
    }
    for xy, text, fill, outline in boxes.values():
        box(draw, xy, text, fill, outline, fnt if "\n" in text else small)

    arrow(draw, (345, 340), (445, 340))
    arrow(draw, (760, 340), (875, 340))
    arrow(draw, (760, 630), (875, 630))
    arrow(draw, (605, 555), (605, 450))
    arrow(draw, (1165, 340), (1280, 440))
    arrow(draw, (1165, 630), (1280, 515))
    arrow(draw, (1020, 555), (1020, 450))

    footer = (80, 820, 1585, 880)
    draw.rounded_rectangle(footer, radius=14, fill=(255, 255, 255), outline=(205, 213, 224), width=1)
    draw.text(
        (110, 838),
        "协同逻辑：GANN 学习非线性负担表征；性能评价检验外推；PSHAP 将模型输出解释为变量和社会生态分组归因。",
        font=small,
        fill=(45, 55, 72),
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
