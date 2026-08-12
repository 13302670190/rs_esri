# -*- coding: utf-8 -*-
"""
驱动因子预处理（新数据版本，对齐到 03_indicators_new 网格）
- 输入：DEM、WorldClim 月平均气温/降水、夜间灯光、SQI
- 输出：06_driving_factors_new/ 下与研究区网格对齐的 30m 驱动因子栅格
- 夜间灯光年份：2005/2010/2015/2020/2025
"""
import arcpy
import os
import glob
import numpy as np

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
OUT_DIR = os.path.join(BASE_DIR, "06_driving_factors_new")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999

# 与 RSEI 新指标栅格对齐
SNAP_RASTER = os.path.join(BASE_DIR, "03_indicators_new", "2005", "EVI.tif")
DEM_PATH = r"E:\05paper\04RS\rs_data\dem\DEM.tif"
CLIM_TAVG_DIR = r"E:\05paper\04RS\rs_data\data_clim\wc2.1_30s_tavg"
CLIM_PREC_DIR = r"E:\05paper\04RS\rs_data\data_clim\wc2.1_30s_prec"
NIGHT_DIR = r"E:\05paper\04RS\rs_data\夜间灯光数据"
SQI_PATH = os.path.join(BASE_DIR, "04_sqi", "SQI.tif")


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


def process_dem():
    print("\n[1/4] DEM 地形因子 ...")
    dem_out = os.path.join(OUT_DIR, "DEM.tif")
    align_and_clip(DEM_PATH, dem_out, resampling="BILINEAR")
    dem_ras = arcpy.sa.Raster(dem_out)

    slope_out = os.path.join(OUT_DIR, "SLOPE.tif")
    safe_delete(slope_out)
    slope = arcpy.sa.Slope(dem_ras, "DEGREE")
    safe_save(slope, slope_out)
    print(f"  SLOPE -> {slope_out}")

    aspect_out = os.path.join(OUT_DIR, "ASPECT.tif")
    safe_delete(aspect_out)
    aspect = arcpy.sa.Aspect(dem_ras)
    safe_save(aspect, aspect_out)
    print(f"  ASPECT -> {aspect_out}")


def process_climate():
    print("\n[2/4] 气候因子（年均温、年降水） ...")
    # 用 rasterio 读窗口求和/平均，再 ArcPy 投影
    import rasterio

    LON_MIN, LON_MAX = 111.30, 112.05
    LAT_MIN, LAT_MAX = 23.20, 24.00

    def aggregate_climate_window(in_dir, out_name, agg="mean"):
        files = sorted(glob.glob(os.path.join(in_dir, "*.tif")))
        assert len(files) == 12, f"Expected 12 files, got {len(files)}"
        arrays = []
        profile = None
        transform = None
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
        temp_path = os.path.join(OUT_DIR, f"_{out_name}_wgs84.tif")
        safe_delete(temp_path)
        profile.update(
            driver="GTiff", height=agg_arr.shape[0], width=agg_arr.shape[1],
            count=1, dtype=agg_arr.dtype, transform=transform,
            nodata=NODATA_VALUE, crs=None, compress="deflate",
        )
        with rasterio.open(temp_path, "w", **profile) as dst:
            dst.write(agg_arr, 1)
        arcpy.management.DefineProjection(temp_path, arcpy.SpatialReference(4326))
        out_path = os.path.join(OUT_DIR, f"{out_name}.tif")
        align_and_clip(temp_path, out_path, resampling="BILINEAR")
        safe_delete(temp_path)
        print(f"  {out_name} -> {out_path}")
        return out_path

    aggregate_climate_window(CLIM_TAVG_DIR, "TAVG", agg="mean")
    aggregate_climate_window(CLIM_PREC_DIR, "PREC", agg="sum")


def process_nightlight():
    print("\n[3/4] 夜间灯光 ...")
    night_files = {
        "2005": os.path.join(NIGHT_DIR, "2004.tif"),
        "2010": os.path.join(NIGHT_DIR, "2010.tif"),
        "2015": os.path.join(NIGHT_DIR, "2015.tif"),
        "2020": os.path.join(NIGHT_DIR, "DMSP-like2020.tif"),
        "2025": os.path.join(NIGHT_DIR, "DMSP-like2015.tif"),
    }
    for year, path in night_files.items():
        if not os.path.exists(path):
            print(f"  Warning: {path} not found, skipping {year}")
            continue
        out_path = os.path.join(OUT_DIR, f"NIGHT_{year}.tif")
        align_and_clip(path, out_path, resampling="BILINEAR")
        print(f"  NIGHT_{year} -> {out_path}")


def process_sqi():
    print("\n[4/4] SQI 对齐 ...")
    sqi_out = os.path.join(OUT_DIR, "SQI.tif")
    if os.path.exists(SQI_PATH):
        align_and_clip(SQI_PATH, sqi_out, resampling="BILINEAR")
    else:
        print(f"  Warning: {SQI_PATH} not found")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 60)
    print("驱动因子预处理（新数据版本）")
    print("=" * 60)
    process_dem()
    process_climate()
    process_nightlight()
    process_sqi()
    print("\n驱动因子预处理完成。")


if __name__ == "__main__":
    main()
