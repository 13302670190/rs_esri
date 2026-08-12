# -*- coding: utf-8 -*-
"""
修复 ML-RSEI 栅格：
1. predict_raster 中未将 -9999 转为 NaN，导致研究区外也被填充预测值。
   重新加载已保存的模型/scaler，按正确掩膜重新预测。
2. NumPyArrayToRaster 输出无坐标系，定义 EPSG:4525。
"""
import arcpy
import os
import numpy as np
import joblib

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
PCA_DIR = os.path.join(BASE_DIR, "05_pca_rsei_new")
DF_DIR = os.path.join(BASE_DIR, "06_driving_factors_new")
OUT_DIR = os.path.join(BASE_DIR, "07_ml_rsei")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999

import sys
YEARS = sys.argv[1:] if len(sys.argv) > 1 else ["2005", "2010", "2015", "2020", "2025"]

STATIC_FACTORS = {
    "DEM": "DEM.tif",
    "SLOPE": "SLOPE.tif",
    "ASPECT": "ASPECT.tif",
    "TAVG": "TAVG.tif",
    "PREC": "PREC.tif",
    "SQI": "SQI.tif",
}

FEATURE_NAMES = ["DEM", "SLOPE", "ASPECT", "TAVG", "PREC", "SQI", "NIGHT"]


def safe_save(ras, out_path, dtype="32_BIT_FLOAT"):
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
    ras_fixed.save(temp_path)
    arcpy.management.DefineProjection(temp_path, TARGET_SR)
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


def repredict_year(year):
    print(f"\n[{year}] re-predicting ...")
    model = joblib.load(os.path.join(OUT_DIR, year, "ml_model.pkl"))
    scaler = joblib.load(os.path.join(OUT_DIR, year, "scaler.pkl"))

    r = arcpy.Raster(os.path.join(PCA_DIR, year, "RSEI0.tif"))
    rows, cols = r.height, r.width
    lower_left = r.extent.lowerLeft
    cell_size = r.meanCellWidth

    factor_arrays = {}
    for name, filename in STATIC_FACTORS.items():
        factor_arrays[name] = arcpy.RasterToNumPyArray(
            os.path.join(DF_DIR, filename), nodata_to_value=NODATA_VALUE
        ).astype(np.float32)
    factor_arrays["NIGHT"] = arcpy.RasterToNumPyArray(
        os.path.join(DF_DIR, f"NIGHT_{year}.tif"), nodata_to_value=NODATA_VALUE
    ).astype(np.float32)

    X_full = np.zeros((rows * cols, len(FEATURE_NAMES)), dtype=np.float32)
    for i, name in enumerate(FEATURE_NAMES):
        X_full[:, i] = factor_arrays[name].ravel()
    # 关键修复：-9999 -> NaN
    X_full[X_full == NODATA_VALUE] = np.nan

    valid_mask = np.all(np.isfinite(X_full), axis=1)
    X_valid_s = scaler.transform(X_full[valid_mask])
    y_pred = model.predict(X_valid_s)

    y_full = np.full(rows * cols, NODATA_VALUE, dtype=np.float32)
    y_full[valid_mask] = y_pred
    y_arr = y_full.reshape(rows, cols)

    pred_ras = arcpy.NumPyArrayToRaster(y_arr, lower_left, cell_size, cell_size, NODATA_VALUE)
    # 再用研究区边界掩膜一次，确保外部为 NoData
    pred_ras = arcpy.sa.ExtractByMask(pred_ras, SHP_PATH)
    out_path = os.path.join(OUT_DIR, year, "ML_RSEI.tif")
    safe_save(pred_ras, out_path)

    # 统计
    arr = arcpy.RasterToNumPyArray(out_path, nodata_to_value=NODATA_VALUE).astype(float)
    v = arr[arr != NODATA_VALUE]
    print(f"  valid={v.size/arr.size*100:.2f}% min={v.min():.4f} max={v.max():.4f} "
          f"mean={v.mean():.4f} std={v.std():.4f}")


def main():
    for year in YEARS:
        repredict_year(year)
    print("\nAll years re-predicted.")


if __name__ == "__main__":
    main()
