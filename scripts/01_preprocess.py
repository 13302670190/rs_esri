# -*- coding: utf-8 -*-
"""
RSEI 遥感影像预处理脚本
- 合并每年两景影像
- 去除黑边（NoData=0）
- 重投影到研究区坐标系 EPSG:4523
- 按研究区矢量裁剪
- 输出到 02_preprocess/YYYY/

使用 ArcGIS Pro 自带 Python 环境运行
"""
import arcpy
import os
import re
import glob

arcpy.env.overwriteOutput = True

# ---------------------- 配置 ----------------------
BASE_DIR = r"E:\05paper\04RS\RSEI_project"
RAW_DIR = os.path.join(BASE_DIR, "01_raw_organized")
OUT_DIR = os.path.join(BASE_DIR, "02_preprocess")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)  # CGCS2000_3_Degree_GK_Zone_37 (中央经线 111°)
NODATA_VALUE = 0

# 输出波段定义：名称 -> 输入文件通配模式
# 注意：模式是用于匹配每个 scene 文件夹中的文件
BAND_PATTERNS = {
    # Landsat 8/9 OLI 地表反射率
    "L8_SR_B2": "*SR_B2.TIF",   # Blue
    "L8_SR_B3": "*SR_B3.TIF",   # Green
    "L8_SR_B4": "*SR_B4.TIF",   # Red
    "L8_SR_B5": "*SR_B5.TIF",   # NIR
    "L8_SR_B6": "*SR_B6.TIF",   # SWIR1
    "L8_SR_B7": "*SR_B7.TIF",   # SWIR2
    "L8_ST_B10": "*ST_B10.TIF", # LST
    "L8_QA_PIXEL": "*QA_PIXEL.TIF",
    # Landsat 7 ETM+ 地表反射率（L2SP）
    "L7_SR_B1": "*SR_B1.TIF",
    "L7_SR_B2": "*SR_B2.TIF",
    "L7_SR_B3": "*SR_B3.TIF",
    "L7_SR_B4": "*SR_B4.TIF",
    "L7_SR_B5": "*SR_B5.TIF",
    "L7_SR_B7": "*SR_B7.TIF",
    "L7_ST_B6": "*ST_B6.TIF",
    "L7_QA_PIXEL": "*QA_PIXEL.TIF",
    # Landsat 5 TM 原始 DN（L1）
    "L5_B1": "*_B1.TIF",
    "L5_B2": "*_B2.TIF",
    "L5_B3": "*_B3.TIF",
    "L5_B4": "*_B4.TIF",
    "L5_B5": "*_B5.TIF",
    "L5_B6": "*_B6.TIF",
    "L5_B7": "*_B7.TIF",
    "L5_BQA": "*_BQA.TIF",
}


def find_band_files(scene_dir, pattern):
    """在 scene 目录中查找匹配 pattern 的波段文件，排除 old/ 等临时文件"""
    files = glob.glob(os.path.join(scene_dir, pattern))
    files = [f for f in files if os.path.isfile(f)]
    # 优先选不含 old 命名的文件
    files = [f for f in files if "_old" not in f.lower()]
    return files


def mosaic_scenes(scene_dirs, out_path, band_name, pixel_type="32_BIT_FLOAT"):
    """
    对两个 scene 的同一波段进行镶嵌，去黑边，投影，裁剪
    """
    if len(scene_dirs) == 1:
        rasters = scene_dirs
    else:
        rasters = scene_dirs

    # 若输出文件已存在，删除
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)

    temp_mosaic = os.path.join(os.path.dirname(out_path), f"_mosaic_{band_name}.tif")
    temp_project = os.path.join(os.path.dirname(out_path), f"_proj_{band_name}.tif")

    for p in [temp_mosaic, temp_project]:
        if os.path.exists(p):
            arcpy.management.Delete(p)

    # 镶嵌
    if len(rasters) == 1:
        arcpy.management.CopyRaster(rasters[0], temp_mosaic, nodata_value=NODATA_VALUE)
    else:
        arcpy.management.MosaicToNewRaster(
            input_rasters=rasters,
            output_location=os.path.dirname(temp_mosaic),
            raster_dataset_name_with_extension=os.path.basename(temp_mosaic),
            coordinate_system_for_the_raster=None,
            pixel_type=pixel_type,
            cellsize=None,
            number_of_bands=1,
            mosaic_method="MEAN",
            mosaic_colormap_mode="FIRST"
        )

    # 设置 NoData
    arcpy.management.SetRasterProperties(temp_mosaic, nodata="1 0")

    # 重投影
    arcpy.management.ProjectRaster(
        in_raster=temp_mosaic,
        out_raster=temp_project,
        out_coor_system=TARGET_SR,
        resampling_type="NEAREST" if "QA" in band_name else "BILINEAR",
        cell_size="30 30"
    )

    # 裁剪（按掩膜提取）
    out_extract = arcpy.sa.ExtractByMask(temp_project, SHP_PATH)
    out_extract.save(out_path)

    # 清理临时文件
    for p in [temp_mosaic, temp_project]:
        if os.path.exists(p):
            arcpy.management.Delete(p)

    return out_path


def process_year(year):
    """处理某一年份的影像"""
    year_dir = os.path.join(RAW_DIR, year)
    out_year_dir = os.path.join(OUT_DIR, year)
    os.makedirs(out_year_dir, exist_ok=True)

    scenes = [d for d in os.listdir(year_dir) if os.path.isdir(os.path.join(year_dir, d))]
    scenes.sort()
    print(f"\n[{year}] Scenes: {scenes}")

    # 判断传感器类型：根据 scene 名称
    sensor_type = None
    for s in scenes:
        if s.startswith("LC08") or s.startswith("LC09"):
            sensor_type = "L8"
            break
        elif s.startswith("LE07"):
            sensor_type = "L7"
            break
        elif s.startswith("LT05"):
            sensor_type = "L5"
            break

    if sensor_type == "L8":
        bands = ["L8_SR_B2", "L8_SR_B3", "L8_SR_B4", "L8_SR_B5", "L8_SR_B6", "L8_SR_B7", "L8_ST_B10", "L8_QA_PIXEL"]
    elif sensor_type == "L7":
        bands = ["L7_SR_B1", "L7_SR_B2", "L7_SR_B3", "L7_SR_B4", "L7_SR_B5", "L7_SR_B7", "L7_ST_B6", "L7_QA_PIXEL"]
    elif sensor_type == "L5":
        # 2004 年是 L1，需要单独处理
        bands = ["L5_B1", "L5_B2", "L5_B3", "L5_B4", "L5_B5", "L5_B6", "L5_B7", "L5_BQA"]
    else:
        print(f"  Unknown sensor type for {year}")
        return

    for band_name in bands:
        pattern = BAND_PATTERNS[band_name]
        raster_files = []
        for s in scenes:
            sdir = os.path.join(year_dir, s)
            matches = find_band_files(sdir, pattern)
            if matches:
                # 如果匹配到多个，取第一个
                raster_files.append(matches[0])
            else:
                print(f"  Warning: no match for {band_name} in {s}")

        if not raster_files:
            print(f"  Skipping {band_name}: no files found")
            continue

        out_name = f"{band_name}.tif"
        out_path = os.path.join(out_year_dir, out_name)

        print(f"  Processing {band_name}: {len(raster_files)} scene(s) -> {out_name}")
        try:
            mosaic_scenes(raster_files, out_path, band_name)
            print(f"    Done: {out_path}")
        except Exception as e:
            print(f"    ERROR: {e}")


def main():
    years = ["2004", "2010", "2015", "2020", "2023"]
    for year in years:
        process_year(year)
    print("\nAll done!")


if __name__ == "__main__":
    main()
