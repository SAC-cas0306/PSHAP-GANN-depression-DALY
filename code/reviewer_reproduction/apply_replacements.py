from pathlib import Path
import re
src=Path(r"C:/Users/师雨欣/.codex/attachments/9323455d-5201-427e-b458-5fa5a4e6acfc/已粘贴的文本.txt").read_text(encoding="utf8")
rep=Path(__file__).with_name("replacement_text_cn.md").read_text(encoding="utf8")
blocks={}
for m in re.finditer(r"^## ([a-z]+)\n(.*?)(?=^## |\Z)",rep,re.M|re.S):
    blocks[m.group(1)]=m.group(2).strip()
mapping=[
("填入重估计后三个年龄组在 2017–2019 年验证集上分组注意力主架构与候选交互架构的具体指标，确认主架构在验证集上即稳定优于参数量翻倍但泛化退化的候选交互架构","selection"),
("填入三个年龄组“仅含上下文控制变量模型”的测试集指标，以及纳入四组社会生态变量后的净拟合优度提升量与配对预测误差检验显著性结果","context"),
("填入统一 120 轮训练条件下上述四种插补策略在三个年龄组的拟合优度、均方根误差及核心变量归因排名一致性结果","missing"),
("填入修正符号重估计后四个生态组注意力权重的分布变化及对应测试集预测指标","entropy"),
("核对原始数据提取参数记录，在修订稿表 1 中逐一列明这 5 项暴露指标在 2023 年全球疾病负担结果数据库中的精确度量名称与物理单位","gbd"),
("填入三个年龄组在 2017–2019 年验证集与独立测试集上的重估计性能指标","selection"),
("填入三个年龄组剔除国家标识后的预测误差指标，以及无国家标识模型与原模型在社会生态变量归因排序上的斯皮尔曼秩相关系数及首位特征对比","noid"),
("填入三个年龄组在五折国家留出交叉验证中的拟合优度与均方根误差均值±标准差，以及跨折首位归因特征统计","country"),
("填入各年龄组残差全局莫兰指数统计量与 p 值变化，以及引入空间滞后特征后的跨国留出泛化提升幅度","space"),
("填入重新估计后三种设定在三个年龄组上的四组平均注意力权重百分比、验证集与测试集拟合优度及均方根误差，并说明更新后的主模型全部图表数值与特征归因排序的一致性结果","entropy"),
("填入不同插补策略及 2000–2023 高覆盖现代子面板下各年龄组预测性能及互联网用户占比、高体重指数首位归因排名的稳健性数值","missing"),
("更新表 4 及附表，完整呈现三个年龄组全覆盖的敏感性分析结果矩阵","matrix"),
("填入已上传并开放访问的代码与复现脚本永久仓库地址","repo"),
]
for phrase,key in mapping:
    patterns=[
        r"\s*"+chr(96)+r"\[需补充/核实："+re.escape(phrase)+r"\]"+chr(96),
        r"\s*\[需补充/核实："+re.escape(phrase)+r"\]",
    ]
    n=0
    for pattern in patterns:
        src,n=re.subn(pattern,"\n\n"+blocks[key],src,count=1)
        if n: break
    if n != 1: raise RuntimeError("placeholder not replaced: "+phrase)
src=src.replace("凡需填入重跑实验最终统计值或公开代码仓库地址之处，均以 [需补充/核实：...] 标出。","已将可核实结果和证据边界直接写入对应回复，尚无外部永久仓库链接的部分已如实说明。")
out=Path(__file__).with_name("latest_response_filled_cn.md")
out.write_text(src,encoding="utf8")
left=re.findall(r"\[需补充/核实：.*?\]",src)
print(out)
print("remaining_placeholders",len(left))
if left: print("\n".join(left))
