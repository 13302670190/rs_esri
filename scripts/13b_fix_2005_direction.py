# -*- coding: utf-8 -*-
"""
修复 2005 年 RSEI 方向反转问题
- 2005 年 EVI 载荷≈0，方向判定规则失效，导致 RSEI0 与 WET 负相关、与 IBI 正相关（方向反了）
- 修复：RSEI0' = 1 - RSEI0，PC1' = -PC1，载荷取反，valid_pixels.csv 同步更新
"""
import arcpy
import os
import numpy as np
import pandas as pd

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
PCA_YEAR_DIR = os.path.join(BASE_DIR, "05_pca_rsei_new", "2005")
NODATA_VALUE = -9999


def safe_save(ras, out_path, dtype="32_BIT_FLOAT"):
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
    ras_fixed.save(temp_path)
    arcpy.management.DefineProjection(temp_path, arcpy.SpatialReference(4525))
    arcpy.management.SetRasterProperties(temp_path, nodata=f"1 {NODATA_VALUE}")
    arcpy.management.CopyRaster(temp_path, out_path, pixel_type=dtype, format="TIFF")
    arcpy.management.SetRasterProperties(out_path, nodata=f"1 {NODATA_VALUE}")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    return out_path


def flip_raster(name):
    """RSEI0: 1-x；PC1: -x"""
    path = os.path.join(PCA_YEAR_DIR, name)
    arr = arcpy.RasterToNumPyArray(path, nodata_to_value=NODATA_VALUE).astype(np.float64)
    ref = arcpy.Raster(path)
    out = np.full(arr.shape, NODATA_VALUE, dtype=np.float32)
    m = arr != NODATA_VALUE
    if name == "RSEI0.tif":
        out[m] = (1.0 - arr[m]).astype(np.float32)
    else:  # PC1
        out[m] = (-arr[m]).astype(np.float32)
    ras = arcpy.NumPyArrayToRaster(out, ref.extent.lowerLeft,
                                   ref.meanCellWidth, ref.meanCellHeight, NODATA_VALUE)
    safe_save(ras, path)
    v = out[m]
    print(f"  {name}: mean={v.mean():.4f} std={v.std():.4f}")


def main():
    print("翻转 2005 年 PC1 / RSEI0 ...")
    flip_raster("PC1.tif")
    flip_raster("RSEI0.tif")

    # 载荷取反
    lp = os.path.join(PCA_YEAR_DIR, "pca_loadings.csv")
    df = pd.read_csv(lp)
    m = df["Indicator"] != "Explained_variance_ratio"
    df.loc[m, "PC1_loading"] = -df.loc[m, "PC1_loading"]
    df.to_csv(lp, index=False, encoding="utf-8-sig")
    print("  pca_loadings.csv 已取反")
    print(df.to_string(index=False))

    # valid_pixels.csv：PC1 取反、RSEI0 = 1-RSEI0
    vp = os.path.join(PCA_YEAR_DIR, "valid_pixels.csv")
    vdf = pd.read_csv(vp)
    vdf["PC1"] = -vdf["PC1"]
    vdf["RSEI0"] = 1.0 - vdf["RSEI0"]
    vdf.to_csv(vp, index=False, encoding="utf-8-sig")
    print(f"  valid_pixels.csv 已更新（{len(vdf)} 行）")

    # 验证相关性
    r = arcpy.RasterToNumPyArray(os.path.join(PCA_YEAR_DIR, "RSEI0.tif"),
                                 nodata_to_value=NODATA_VALUE).astype(np.float64)
    for ind in ["EVI", "WET", "IBI"]:
        a = arcpy.RasterToNumPyArray(
            os.path.join(BASE_DIR, "03_indicators_new", "2005", f"{ind}.tif"),
            nodata_to_value=NODATA_VALUE).astype(np.float64)
        mm = (r != NODATA_VALUE) & (a != NODATA_VALUE)
        print(f"  corr(RSEI0, {ind}) = {np.corrcoef(r[mm], a[mm])[0,1]:.3f}")


if __name__ == "__main__":
    main()
