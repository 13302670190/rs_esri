# 湿润山地型改进遥感生态指数（RSEI）构建与生态响应分析

以广东省封开县为案例区，构建适配湿润山地的改进 RSEI 模型（EVI + WET/MNDWI + IBI + LST），结合机器学习重构（ML-RSEI），分析 2005—2025 年生态质量时空动态、驱动机制与土地利用生态响应。

## 仓库内容

- `scripts/` — 全流程 Python 脚本（ArcGIS Pro Python 3 环境，arcpy + rasterio + scikit-learn）
  - 预处理：`07_preprocess_selected.py`、`11_preprocess_new_rs.py`
  - 指标计算：`03_calculate_rsei_indicators.py`、`12_calculate_rsei_indicators_new.py`
  - PCA-RSEI：`09_pca_rsei.py`、`13_pca_rsei_new.py`、`13b_fix_2005_direction.py`
  - SQI（熵权法）：`08_calculate_sqi.py`
  - 驱动因子：`10_preprocess_driving_factors.py`、`14_preprocess_driving_factors_new.py`、`14b_process_nightlight_new.py`
  - ML-RSEI：`15_ml_rsei.py`、`15b_fix_ml_rsei_rasters.py`
  - 动态分析 / Geodetector / 土地利用响应：`16_dynamic_analysis.py`、`17_geodetector.py`、`18_landuse_response.py`、`18b_landuse_detail_stats.py`
  - 图件：`19_make_figures.py`
- `figures/` — 研究报告图件（300 dpi）
- `05_pca_rsei_new/`、`07_ml_rsei/`、`08_dynamic_analysis/`、`09_geodetector/`、`10_landuse_response/` — 统计结果表（CSV）
- 报告文档：`研究报告.md`、`研究技术流程与逻辑链.md`、`研究结果分析.md`、各阶段执行报告

> 栅格数据（GeoTIFF）与模型文件（.pkl）体积较大，未纳入仓库；可用 `scripts/` 按报告文档复现。

## 方法概要

1. **改进 RSEI**：EVI 替代 NDVI 缓解湿润区高植被覆盖饱和；WET+MNDWI 强化水体贡献；PCA 客观赋权（PC1 方差贡献率 63%–76%）。
2. **ML-RSEI**：以 PCA-RSEI 为目标，DEM/坡度/坡向/年均温/年降水/SQI/夜间灯光为特征，随机森林回归重构。
3. **分析**：等级转移矩阵、ΔRSEI 变化检测、Theil-Sen+MK 趋势、Geodetector 因子/交互探测、三调土地利用分区统计。

## 主要结论

- 封开县 2005—2025 年生态质量显著改善，"优"等级面积占比 0.9% → 80.9%；
- 地形（DEM）为生态格局第一主导因子（RF 重要性 0.21–0.31，Geodetector q 0.14–0.23），多因子交互均为增强效应；
- 地类 RSEI 排序：林地 > 水域 > 园地 > 耕地 ≈ 建设用地，验证模型在湿润山地的适用性。
