from pathlib import Path

path = Path(__file__).with_name("latest_response_filled_cn.md")
text = path.read_text(encoding="utf-8")
text = text.replace(
    "凡需填入重跑实验最终统计值或公开代码仓库地址之处，均以 \n\nResults and evidence boundaries have been inserted. The permanent external repository link remains to be added after upload. 标出。",
    "已将可核实结果和证据边界直接写入对应回复，尚无外部永久仓库链接的部分已如实说明。"
)
text = text.replace("。。", "。")
text = text.replace("。，", "。")
text = text.replace("。；", "。")
text = text.replace("置换敏感度排序", "同一模型下的置换敏感度排序")
text = text.replace("排名是置换敏感度排名，不是 SHAP 排名", "这里报告的是同一模型下的置换敏感度排名，不能称作 SHAP 排名")
text = text.replace("首位置换变量计数", "各折首位置换敏感度变量计数")
path.write_text(text, encoding="utf-8")
print(path)
print("double_periods", text.count("。。"))
print("english_marker", "Results and evidence" in text)
