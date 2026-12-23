from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parent
orig=pd.read_csv(P/"original_audit.csv")
def f(a,m,s):
 r=orig[(orig.age==a)&(orig.model==m)&(orig.split==s)].iloc[0]
 return f"R2log={r.r2_log:.3f}, RMSElog={r.rmse_log:.3f}, MAElog={r.mae_log:.3f}, R2raw={r.r2_raw:.3f}"
def row(a,c,s="test"):
 r=pd.read_csv(P/"metrics_val_test.csv")
 return r[(r.age==a)&(r.case==c)&(r.split==s)].iloc[0]
def p(a,c,s="test"):
 r=row(a,c,s)
 return f"R2log={r.r2_log:.3f}, RMSElog={r.rmse_log:.3f}, MAElog={r.mae_log:.3f}, R2raw={r.r2_raw:.3f}"
def att(a,c):
 r=pd.read_csv(P/"attention_summary.csv")
 z=r[(r.age==a)&(r.case==c)&(r.seed==42)]
 return "; ".join(f"{x['split'].replace('attention_','')}={100*x['mean_attention']:.1f}%" for _,x in z.iterrows())
repl={}
repl["selection"]="验证集和独立测试集正式归档。10-14岁 GANN-v1 验证集 "+f("10_14","v1","val")+"，SEI-v2 "+f("10_14","v2","val")+"，测试集分别为 "+f("10_14","v1","test")+" 和 "+f("10_14","v2","test")+"。15-19岁 GANN-v1 验证集 "+f("15_19","v1","val")+"，SEI-v2 "+f("15_19","v2","val")+"，测试集分别为 "+f("15_19","v1","test")+" 和 "+f("15_19","v2","test")+"。20-24岁 GANN-v1 验证集 "+f("20_24","v1","val")+"，SEI-v2 "+f("20_24","v2","val")+"，测试集分别为 "+f("20_24","v1","test")+" 和 "+f("20_24","v2","test")+"。三个年龄组均由验证集选择 GANN-v1，测试集仅用于冻结后的单次评估。"
repl["context"]="统一120轮探索性重估。10-14岁完整模型 "+p("10_14","base")+"，Context-Only "+p("10_14","context")+"，Delta R2log=+0.053，配对绝对误差 Wilcoxon p=2.58e-11。15-19岁完整模型 "+p("15_19","base")+"，Context-Only "+p("15_19","context")+"，Delta R2log=+0.009，p=0.395。20-24岁完整模型 "+p("20_24","base")+"，Context-Only "+p("20_24","context")+"，Delta R2log=-0.206，p=3.24e-6。不能宣称社会生态变量在所有年龄组都提升性能。"
repl["missing"]="统一120轮重估的测试集 R2log。10-14岁基准、历史插值、迭代插补、KNN、剔除高缺失、2000-2023子面板分别为 0.704、0.614、0.733、0.554、0.520、0.649，RMSElog 为 0.223、0.255、0.212、0.273、0.284、0.243。15-19岁 R2log 为 0.535、0.461、0.345、0.448、0.547、0.581，RMSElog 为 0.203、0.219、0.241、0.222、0.201、0.193。20-24岁 R2log 为 0.282、0.310、0.438、0.430、0.341、0.625，RMSElog 为 0.241、0.237、0.213、0.215、0.231、0.174。排名是置换敏感度排名，不是 SHAP 排名。与基准排序 Spearman 相关范围分别为 0.536-0.893、0.500-0.867、0.683-0.967。"
repl["entropy"]="三种熵设置的统一120轮结果。10-14岁原稿 +lambda H 为 "+att("10_14","positive")+"，"+p("10_14","positive")+"；无熵为 "+att("10_14","zero")+"，"+p("10_14","zero")+"；修正 -lambda H 为 "+att("10_14","plus")+"，"+p("10_14","plus")+"。15-19岁 +lambda H 为 "+att("15_19","positive")+"，"+p("15_19","positive")+"；无熵为 "+att("15_19","zero")+"，"+p("15_19","zero")+"；-lambda H 为 "+att("15_19","plus")+"，"+p("15_19","plus")+"。20-24岁 +lambda H 为 "+att("20_24","positive")+"，"+p("20_24","positive")+"；无熵为 "+att("20_24","zero")+"，"+p("20_24","zero")+"；-lambda H 为 "+att("20_24","plus")+"，"+p("20_24","plus")+"。这些是敏感性重估，不能据此声称 SHAP 排名完全一致。"
repl["gbd"]="五份原始CSV共同字段为 Measure=风险加权危险因素暴露率（measure_id=29）、Metric=率（metric_id=3），不是DALY归因量。High BMI rei_id=108，Ambient particulate matter pollution rei_id=86，Bullying victimization rei_id=363，Childhood sexual abuse rei_id=134，Intimate partner violence rei_id=135。原始导出没有物理浓度单位，因此 PM2.5 应表述为 GBD 风险暴露率或 SEV 类暴露指标，不能写成实测微克每立方米。"
repl["country"]="探索性五折国家留出结果。10-14岁 R2log 均值±SD=-0.300±0.359，RMSElog=0.454±0.038；15-19岁为 -0.658±0.478 和 0.372±0.036；20-24岁为 -0.476±0.258 和 0.337±0.021。首位置换变量计数分别为 10-14岁 SDI=3、欺凌=1、互联网=1；15-19岁 SDI=3、CSA=2；20-24岁 SDI=2、BMI=1、欺凌=1、CSA=1。不能把未见国家泛化描述为已充分验证。"
repl["space"]="原始v1测试残差 Moran I。10-14、15-19、20-24岁分别为 0.063、0.047、0.054，9999次置换 p<0.001。控制经纬度线性趋势后分别为 0.055（p<0.001）、0.029（p=0.004）、0.030（p=0.004）。空间增强快速重估相对普通国家留出 R2log 平均提升为 0.130、0.303、0.180，但正式空间模型仍需在修订稿中补充，不能写成空间依赖已消除。"
repl["noid"]="去除国家标识的统一重估测试集 R2log 为 10-14岁 -0.064、15-19岁 -0.351、20-24岁 -0.244，RMSElog 为 0.422、0.347、0.318。置换敏感度排序与原模型 Spearman 相关为 0.286、0.533、0.583。首位变量分别为原模型 BMI、BMI、CSA，无国家ID模型 SDI、SDI、CSA。"
repl["matrix"]="完整敏感性矩阵见 response_20261215/repro/sensitivity_matrix.csv，覆盖三个年龄组、基准、历史插值、迭代插补、KNN、剔除高缺失变量和2000-2023现代子面板，并给出 R2log、RMSElog、MAElog和置换敏感度前五变量。"
repl["repo"]="目前尚未上传 GitHub 或 Zenodo，也没有永久 DOI，不能虚构外部链接。当前可交付的是随附匿名复现材料目录 response_20261215/repro，其中包含脚本、结果CSV、空间坐标来源和审计记录。作者实际创建匿名仓库并测试访问后，再把真实URL或DOI填入此处。"
lines=["# 最新回复稿占位替换内容","","以下内容对应最新回复稿中的待补项。",""]
for k,v in repl.items():
 lines.extend([f"## {k}",v,""])
(P/"replacement_text_cn.md").write_text("\n".join(lines),encoding="utf8")
print(P/"replacement_text_cn.md")
