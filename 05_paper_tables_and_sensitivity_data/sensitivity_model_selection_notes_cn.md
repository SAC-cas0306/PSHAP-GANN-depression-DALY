# 敏感性分析结果说明

本次补充完成了模型选择敏感性分析：在既有 GANN-v1 与 SEI-v2 深度学习结果基础上，加入 Ridge、RandomForest、HistGradientBoosting、LightGBM 和线性混合模型作为基准学习器。XGBoost 若在当前 Python 环境不可用，则暂不写入正文结果，不影响其余基准模型比较。

## 各年龄组 R2_log 排名前三模型

### 10-14
- GANN-v1: R2_log=0.588, RMSE_log=0.263, MAE_log=0.229, R2_raw=0.647
- LMM_location_random_intercept_year_linear: R2_log=0.536, RMSE_log=0.279, MAE_log=0.253, R2_raw=0.601
- Ridge: R2_log=0.494, RMSE_log=0.291, MAE_log=0.264, R2_raw=0.544

### 15-19
- GANN-v1: R2_log=0.457, RMSE_log=0.220, MAE_log=0.195, R2_raw=0.537
- LMM_location_random_intercept_year_linear: R2_log=0.203, RMSE_log=0.266, MAE_log=0.247, R2_raw=0.336
- Ridge: R2_log=0.179, RMSE_log=0.270, MAE_log=0.250, R2_raw=0.294

### 20-24
- GANN-v1: R2_log=0.267, RMSE_log=0.244, MAE_log=0.221, R2_raw=0.374
- HistGradientBoosting: R2_log=0.153, RMSE_log=0.262, MAE_log=0.234, R2_raw=0.195
- Ridge: R2_log=0.085, RMSE_log=0.272, MAE_log=0.254, R2_raw=0.229

## 未完成或跳过项
- 10_14 LightGBM: failed；OSError: exception: access violation reading 0x0000000000000000
- 15_19 LightGBM: failed；OSError: exception: access violation reading 0x0000000000000000
- 20_24 LightGBM: failed；OSError: exception: access violation reading 0x0000000000000000

建议将核心结果整理为正文表4，并在表下直接解释 GANN-v1 与最佳传统基准模型的差异；不另设补充表。