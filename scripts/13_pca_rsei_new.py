# -*- coding: utf-8 -*-
"""
PCA-RSEI 建模（新数据版本）
- 输入：03_indicators_new/YYYY/ 下的指标栅格
- 2005/2010：EVI、WET、IBI（三指标，无 LST）
- 2015/2020/2025：EVI、WET、LST、IBI（四指标）
- 输出：05_pca_rsei_new/YYYY/ 下的 PC1.tif、RSEI0.tif、pca_loadings.csv、valid_pixels.csv
"""
import arcpy
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
INDICATOR_DIR = os.path.join(BASE_DIR, "03_indicators_new")
OUT_DIR = os.path.join(BASE_DIR, "05_pca_rsei_new")
NODATA_VALUE = -9999

YEARS_CONFIG = {
    "2005": ["EVI", "WET", "IBI"],
    "2010": ["EVI", "WET", "IBI"],
    "2015": ["EVI", "WET", "LST", "IBI"],
    "2020": ["EVI", "WET", "LST", "IBI"],
    "2025": ["EVI", "WET", "LST", "IBI"],
}


def safe_save(ras, out_path, dtype="32_BIT_FLOAT"):
    """保存栅格并正确设置 NoData 为 -9999"""
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
    ras_fixed.save(temp_path)
    arcpy.management.SetRasterProperties(temp_path, nodata=f"1 {NODATA_VALUE}")
    arcpy.management.CopyRaster(
        in_raster=temp_path,
        out_rasterdataset=out_path,
        pixel_type=dtype,
        format="TIFF"
    )
    arcpy.management.SetRasterProperties(out_path, nodata=f"1 {NODATA_VALUE}")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    return out_path


def read_year(year, bands):
    """读取某年指标栅格，返回数组、模板 raster、lower_left、cell_size"""
    year_dir = os.path.join(INDICATOR_DIR, year)
    arrays = []
    template = None
    path_last = None
    for b in bands:
        path = os.path.join(year_dir, f"{b}.tif")
        path_last = path
        r = arcpy.sa.Raster(path)
        if template is None:
            template = r
        arr = arcpy.RasterToNumPyArray(path, nodata_to_value=NODATA_VALUE)
        arrays.append(arr)
    desc = arcpy.Describe(path_last)
    lower_left = desc.extent.lowerLeft
    cell_size = template.meanCellWidth
    return arrays, template, lower_left, cell_size


def process_year(year):
    bands = YEARS_CONFIG[year]
    print(f"\n[{year}] PCA-RSEI 开始，使用指标：{bands} ...")
    year_out = os.path.join(OUT_DIR, year)
    os.makedirs(year_out, exist_ok=True)

    arrays, template, lower_left, cell_size = read_year(year, bands)
    rows, cols = arrays[0].shape

    X = np.stack([a.ravel() for a in arrays], axis=1).astype(np.float64)
    valid_mask = np.all(X != NODATA_VALUE, axis=1)

    # 阈值剔除异常值
    thresholds = {
        "EVI": (-1.0, 1.0),
        "WET": (-1.5, 1.5),
        "IBI": (-1.0, 1.0),
        "LST": (-20.0, 80.0),
    }
    for i, b in enumerate(bands):
        lo, hi = thresholds[b]
        valid_mask &= (X[:, i] >= lo) & (X[:, i] <= hi)

    X_valid = X[valid_mask]
    print(f"[{year}] 有效像素：{X_valid.shape[0]} / {X.shape[0]} ({X_valid.shape[0]/X.shape[0]:.2%})")

    if X_valid.shape[0] < 100:
        raise ValueError(f"[{year}] 有效像素过少，无法执行 PCA")

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_valid)

    pca = PCA(n_components=len(bands))
    pc_all = pca.fit_transform(X_std)
    pc1 = pc_all[:, 0]
    loadings = pca.components_[0].copy()

    print(f"[{year}] PC1 方差贡献率：{pca.explained_variance_ratio_[0]:.4f}")
    print(f"[{year}] PC1 原始载荷：")
    for b, w in zip(bands, loadings):
        print(f"    {b}: {w:+.4f}")

    # 方向调整：EVI、WET 与 PC1 正相关；LST、IBI 与 PC1 负相关
    # 如果 EVI 和 WET 的载荷符号和为负，则反转 PC1
    evi_idx = bands.index("EVI")
    wet_idx = bands.index("WET")
    evi_wet_sign = np.sign(loadings[evi_idx]) + np.sign(loadings[wet_idx])
    if evi_wet_sign < 0:
        print(f"[{year}] PC1 方向反转（EVI/WET 负载荷）")
        pc1 = -pc1
        loadings = -loadings
    else:
        print(f"[{year}] PC1 方向保持")

    print(f"[{year}] PC1 最终载荷：")
    for b, w in zip(bands, loadings):
        print(f"    {b}: {w:+.4f}")

    pc1_full = np.full(X.shape[0], NODATA_VALUE, dtype=np.float32)
    pc1_full[valid_mask] = pc1.astype(np.float32)
    pc1_arr = pc1_full.reshape(rows, cols)

    pc1_path = os.path.join(year_out, "PC1.tif")
    pc1_ras = arcpy.NumPyArrayToRaster(pc1_arr, lower_left, cell_size, cell_size, NODATA_VALUE)
    safe_save(pc1_ras, pc1_path)
    print(f"[{year}] PC1 栅格已保存：{pc1_path}")

    pc1_min, pc1_max = pc1.min(), pc1.max()
    rsei0 = (pc1 - pc1_min) / (pc1_max - pc1_min) if pc1_max > pc1_min else np.zeros_like(pc1)
    rsei0_full = np.full(X.shape[0], NODATA_VALUE, dtype=np.float32)
    rsei0_full[valid_mask] = rsei0.astype(np.float32)
    rsei0_arr = rsei0_full.reshape(rows, cols)

    rsei0_path = os.path.join(year_out, "RSEI0.tif")
    rsei0_ras = arcpy.NumPyArrayToRaster(rsei0_arr, lower_left, cell_size, cell_size, NODATA_VALUE)
    safe_save(rsei0_ras, rsei0_path)
    print(f"[{year}] RSEI0 栅格已保存：{rsei0_path}")

    loadings_df = pd.DataFrame({
        "Indicator": bands,
        "PC1_loading": loadings,
        "PC1_loading_abs": np.abs(loadings),
    })
    loadings_df.loc[len(loadings_df.index)] = ["Explained_variance_ratio", pca.explained_variance_ratio_[0], np.nan]
    loadings_df.to_csv(os.path.join(year_out, "pca_loadings.csv"), index=False, encoding="utf-8-sig")

    df = pd.DataFrame(X_valid, columns=bands)
    df["PC1"] = pc1
    df["RSEI0"] = rsei0
    df["row"] = np.where(valid_mask)[0] // cols
    df["col"] = np.where(valid_mask)[0] % cols
    csv_path = os.path.join(year_out, "valid_pixels.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[{year}] 有效像素 CSV 已保存：{csv_path}")

    print(f"[{year}] RSEI0 统计：min={rsei0.min():.4f}, max={rsei0.max():.4f}, mean={rsei0.mean():.4f}, std={rsei0.std():.4f}")


def main():
    print("=" * 60)
    print("PCA-RSEI 建模（新数据）")
    print("=" * 60)
    for year in YEARS_CONFIG.keys():
        process_year(year)
    print("\n所有年份 PCA-RSEI 建模完成。")


if __name__ == "__main__":
    main()
