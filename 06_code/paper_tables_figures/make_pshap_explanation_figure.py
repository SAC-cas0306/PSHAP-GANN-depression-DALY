from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(r"D:\Desktop\GBD\outputs\paper_assets\generated_assets\figure_pshap_explanation_flow.png")


def font(size, bold=False):
    paths = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in paths:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def center(draw, box, text, fnt, fill=(28, 37, 52), gap=7):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    sizes = [draw.textbbox((0, 0), line, font=fnt) for line in lines]
    heights = [s[3] - s[1] for s in sizes]
    total_h = sum(heights) + gap * (len(lines) - 1)
    y = y0 + (y1 - y0 - total_h) / 2
    for line, h in zip(lines, heights):
        w = draw.textbbox((0, 0), line, font=fnt)[2]
        draw.text((x0 + (x1 - x0 - w) / 2, y), line, font=fnt, fill=fill)
        y += h + gap


def box(draw, xy, text, fill, outline, fnt):
    draw.rounded_rectangle(xy, radius=18, fill=fill, outline=outline, width=2)
    center(draw, xy, text, fnt)


def arrow(draw, start, end, fill=(70, 82, 101)):
    draw.line([start, end], fill=fill, width=4)
    x0, y0 = start
    x1, y1 = end
    sign = 1 if x1 >= x0 else -1
    draw.polygon([(x1, y1), (x1 - sign * 16, y1 - 8), (x1 - sign * 16, y1 + 8)], fill=fill)


def main():
    img = Image.new("RGB", (1680, 900), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    title = font(40, True)
    sub = font(23)
    fnt = font(25, True)
    small = font(20)
    formula = font(21)

    draw.text((70, 44), "PSHAP 置换归因解释流程", font=title, fill=(19, 45, 81))
    draw.text((72, 102), "将 permutation SHAP 的变量归因汇总到社会生态分组层级", font=sub, fill=(84, 99, 121))

    boxes = [
        ((70, 250, 310, 440), "训练集\n背景样本", (230, 240, 255), (102, 129, 173)),
        ((390, 250, 660, 440), "测试集\n解释样本", (236, 253, 245), (82, 148, 115)),
        ((740, 250, 1020, 440), "置换单个变量\n估计边际贡献", (255, 248, 226), (188, 143, 63)),
        ((1100, 250, 1340, 440), "计算\nmean(|SHAP|)", (244, 239, 255), (126, 102, 188)),
        ((1420, 250, 1610, 440), "分组汇总\nPSHAP", (232, 250, 241), (73, 155, 104)),
    ]
    for xy, text, fill, outline in boxes:
        box(draw, xy, text, fill, outline, fnt)
    for start, end in [((310, 345), (390, 345)), ((660, 345), (740, 345)), ((1020, 345), (1100, 345)), ((1340, 345), (1420, 345))]:
        arrow(draw, start, end)

    lower_boxes = [
        ((210, 590, 520, 710), "变量层面\nfeature PSHAP", (255, 255, 255), (185, 195, 210)),
        ((685, 590, 995, 710), "社会生态分组\n组层面 PSHAP", (255, 255, 255), (185, 195, 210)),
        ((1170, 590, 1480, 710), "上下文控制\nlocation_id / year", (255, 255, 255), (185, 195, 210)),
    ]
    for xy, text, fill, outline in lower_boxes:
        box(draw, xy, text, fill, outline, small)
    arrow(draw, (1515, 440), (1325, 590))
    arrow(draw, (1515, 440), (840, 590))
    arrow(draw, (1515, 440), (365, 590))

    strip = (70, 790, 1610, 850)
    draw.rounded_rectangle(strip, radius=14, fill=(255, 255, 255), outline=(205, 213, 224), width=1)
    draw.text(
        (98, 808),
        "核心公式：PSHAP_G = sum_{j in G} mean(|phi_j|)；context controls 单独报告，不解释为可干预暴露",
        font=formula,
        fill=(45, 55, 72),
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
