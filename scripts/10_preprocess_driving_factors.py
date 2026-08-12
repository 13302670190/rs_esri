# -*- coding: utf-8 -*-
"""
驱动因子预处理（优化版：先裁剪到研究区缓冲区再投影，避免全局栅格运算）
- 输入：DEM、WorldClim 月平均气温/降水、夜间灯光、SQI
- 输出：06_driving_factors/ 下与研究区网格对齐的 30m 驱动因子栅格
"""
import arcpy
import os
import glob
import numpy as np

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
OUT_DIR = os.path.join(BASE_DIR, "06_driving_factors")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999

SNAP_RASTER = os.path.join(BASE_DIR, "03_indicators", "2004", "EVI.tif")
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


def get_study_extent_buffer(sr, buffer_m=5000):
    """获取研究区在目标 CRS 下的外接矩形并缓冲"""
    desc = arcpy.Describe(SHP_PATH)
    ext = desc.extent
    if desc.spatialReference.factoryCode != sr.factoryCode:
        ext = ext.projectAs(sr)
    x_min = ext.XMin - buffer_m
    y_min = ext.YMin - buffer_m
    x_max = ext.XMax + buffer_m
    y_max = ext.YMax + buffer_m
    return arcpy.Extent(x_min, y_min, x_max, y_max)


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

    # 坡度
    slope_out = os.path.join(OUT_DIR, "SLOPE.tif")
    safe_delete(slope_out)
    slope = arcpy.sa.Slope(dem_ras, "DEGREE")
    safe_save(slope, slope_out)
    print(f"  SLOPE -> {slope_out}")

    # 坡向
    aspect_out = os.path.join(OUT_DIR, "ASPECT.tif")
    safe_delete(aspect_out)
    aspect = arcpy.sa.Aspect(dem_ras)
    safe_save(aspect, aspect_out)
    print(f"  ASPECT -> {aspect_out}")

    return dem_out


def process_climate_monthly(month_files, out_name, agg="mean"):
    """先按研究区缓冲区裁剪每个月，再聚合，最后投影对齐"""
    print(f"\n  处理 {out_name} ...")
    os.makedirs(os.path.join(OUT_DIR, "_temp"), exist_ok=True)

    # 创建缓冲区矩形
    buf_ext = get_study_extent_buffer(TARGET_SR, buffer_m=10000)
    buf_geom = buf_ext.polygon
    temp_buf_shp = os.path.join(OUT_DIR, "_temp", f"buffer_{out_name}.shp")
    safe_delete(temp_buf_shp)
    arcpy.management.CopyFeatures(buf_geom, temp_buf_shp)

    clipped = []
    for i, fpath in enumerate(month_files):
        print(f"    裁剪 {os.path.basename(fpath)} ...")
        temp_clip = os.path.join(OUT_DIR, "_temp", f"{out_name}_{i:02d}_clip.tif")
        safe_delete(temp_clip)
        arcpy.management.Clip(fpath, "", temp_clip, temp_buf_shp, nodata_value=str(NODATA_VALUE))
        clipped.append(arcpy.sa.Raster(temp_clip))

    print(f"    聚合 ({agg}) ...")
    if agg == "mean":
        agg_ras = sum(clipped) / len(clipped)
    else:
        agg_ras = sum(clipped)

    out_path = os.path.join(OUT_DIR, f"{out_name}.tif")
    align_and_clip(agg_ras, out_path, resampling="BILINEAR")

    # 清理临时裁剪文件
    for i in range(len(clipped)):
        safe_delete(os.path.join(OUT_DIR, "_temp", f"{out_name}_{i:02d}_clip.tif"))
    safe_delete(temp_buf_shp)
    return out_path


def process_climate():
    print("\n[2/4] 气候因子（年均温、年降水） ...")
    tavg_files = sorted(glob.glob(os.path.join(CLIM_TAVG_DIR, "*.tif")))
    prec_files = sorted(glob.glob(os.path.join(CLIM_PREC_DIR, "*.tif")))
    assert len(tavg_files) == 12, f"tavg files count != 12: {len(tavg_files)}"
    assert len(prec_files) == 12, f"prec files count != 12: {len(prec_files)}"

    tavg_out = process_climate_monthly(tavg_files, "TAVG", agg="mean")
    print(f"  TAVG -> {tavg_out}")
    prec_out = process_climate_monthly(prec_files, "PREC", agg="sum")
    print(f"  PREC -> {prec_out}")
    return tavg_out, prec_out


def process_nightlight():
    print("\n[3/4] 夜间灯光 ...")
    night_files = {
        "2004": os.path.join(NIGHT_DIR, "2004.tif"),
        "2010": os.path.join(NIGHT_DIR, "2010.tif"),
        "2015": os.path.join(NIGHT_DIR, "2015.tif"),
        "2020": os.path.join(NIGHT_DIR, "DMSP-like2020.tif"),
        "2023": os.path.join(NIGHT_DIR, "DMSP-like2023.tif"),
    }
    out_paths = {}
    for year, path in night_files.items():
        if not os.path.exists(path):
            print(f"  Warning: {path} not found, skipping {year}")
            continue
        out_path = os.path.join(OUT_DIR, f"NIGHT_{year}.tif")
        align_and_clip(path, out_path, resampling="BILINEAR")
        print(f"  NIGHT_{year} -> {out_path}")
        out_paths[year] = out_path
    return out_paths


def process_sqi():
    print("\n[4/4] SQI 对齐 ...")
    sqi_out = os.path.join(OUT_DIR, "SQI.tif")
    if os.path.exists(SQI_PATH):
        align_and_clip(SQI_PATH, sqi_out, resampling="BILINEAR")
    else:
        print(f"  Warning: {SQI_PATH} not found")
    return sqi_out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 60)
    print("驱动因子预处理")
    print("=" * 60)
    process_dem()
    process_climate()
    process_nightlight()
    process_sqi()
    print("\n驱动因子预处理完成。")


if __name__ == "__main__":
    main()
