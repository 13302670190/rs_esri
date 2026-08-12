# -*- coding: utf-8 -*-
"""
气候因子预处理（rasterio 裁剪窗口 + ArcPy 投影对齐）
- 输入：WorldClim 月平均气温/降水
- 输出：06_driving_factors/ 下 TAVG.tif、PREC.tif（EPSG:4525, 30m, 与研究区对齐）
"""
import arcpy
import rasterio
import numpy as np
import os
import glob

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
OUT_DIR = os.path.join(BASE_DIR, "06_driving_factors")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999
SNAP_RASTER = os.path.join(BASE_DIR, "03_indicators", "2004", "EVI.tif")

CLIM_TAVG_DIR = r"E:\05paper\04RS\rs_data\data_clim\wc2.1_30s_tavg"
CLIM_PREC_DIR = r"E:\05paper\04RS\rs_data\data_clim\wc2.1_30s_prec"

# 研究区经纬度范围（约 5km 缓冲）
LON_MIN, LON_MAX = 111.30, 112.05
LAT_MIN, LAT_MAX = 23.20, 24.00


def safe_delete(path):
    if os.path.exists(path):
        try:
            arcpy.management.Delete(path)
        except Exception:
            pass


def safe_save(ras, out_path, dtype="32_BIT_FLOAT"):
    """保存栅格并正确设置 NoData 为 -9999"""
    safe_delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    safe_delete(temp_path)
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
    safe_delete(temp_path)
    return out_path


def align_and_clip(in_raster, out_path, resampling="BILINEAR", cell_size="30 30"):
    """重投影、对齐、裁剪到研究区"""
    safe_delete(out_path)
    temp_proj = out_path.replace(".tif", "_proj.tif")
    safe_delete(temp_proj)
    arcpy.env.snapRaster = SNAP_RASTER
    arcpy.management.ProjectRaster(in_raster, temp_proj, TARGET_SR, resampling, cell_size)
    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    safe_save(out_extract, out_path)
    safe_delete(temp_proj)
    return out_path


def aggregate_climate_window(in_dir, out_name, agg="mean"):
    """用 rasterio 读取全球气候数据的局部窗口，聚合后写出小 TIFF，再 ArcPy 投影"""
    files = sorted(glob.glob(os.path.join(in_dir, "*.tif")))
    assert len(files) == 12, f"Expected 12 files, got {len(files)}"

    print(f"\n[{out_name}] Reading 12 months window ...")
    arrays = []
    for fpath in files:
        with rasterio.open(fpath) as src:
            xres = src.transform.a
            yres = -src.transform.e
            col_start = int((LON_MIN - src.bounds.left) / xres)
            col_stop = int((LON_MAX - src.bounds.left) / xres)
            row_start = int((src.bounds.top - LAT_MAX) / yres)
            row_stop = int((src.bounds.top - LAT_MIN) / yres)
            window = rasterio.windows.Window.from_slices(
                (row_start, row_stop), (col_start, col_stop)
            )
            arr = src.read(1, window=window)
            arrays.append(arr)
            profile = src.profile
            transform = src.window_transform(window)

    stack = np.stack(arrays, axis=0).astype(np.float32)
    if agg == "mean":
        agg_arr = stack.mean(axis=0)
    elif agg == "sum":
        agg_arr = stack.sum(axis=0)
    else:
        raise ValueError(f"Unknown agg: {agg}")

    # 写出小 TIFF（WGS84）
    temp_path = os.path.join(OUT_DIR, f"_{out_name}_wgs84.tif")
    safe_delete(temp_path)
    profile.update(
        driver="GTiff",
        height=agg_arr.shape[0],
        width=agg_arr.shape[1],
        count=1,
        dtype=agg_arr.dtype,
        transform=transform,
        nodata=NODATA_VALUE,
        crs=None,
        compress="deflate",
    )
    with rasterio.open(temp_path, "w", **profile) as dst:
        dst.write(agg_arr, 1)
    # 使用 ArcPy 设置 CRS（WGS84）
    arcpy.management.DefineProjection(temp_path, arcpy.SpatialReference(4326))

    print(f"[{out_name}] Project to EPSG:4525 and clip ...")
    out_path = os.path.join(OUT_DIR, f"{out_name}.tif")
    align_and_clip(temp_path, out_path, resampling="BILINEAR")
    safe_delete(temp_path)
    print(f"[{out_name}] Done: {out_path}")
    return out_path


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 60)
    print("气候因子预处理（rasterio + ArcPy）")
    print("=" * 60)
    aggregate_climate_window(CLIM_TAVG_DIR, "TAVG", agg="mean")
    aggregate_climate_window(CLIM_PREC_DIR, "PREC", agg="sum")
    print("\n气候因子预处理完成。")


if __name__ == "__main__":
    main()
