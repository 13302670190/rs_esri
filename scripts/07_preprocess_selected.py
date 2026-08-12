# -*- coding: utf-8 -*-
"""
按选定多源互补方案重新预处理所有年份
- 2004: 保留已有预处理结果（02_preprocess/2004）
- 2005: source3 L7 ETM+ 多波段 GeoTIFF
- 2010: source1 L7 + L5 混合传感器组合
- 2015: source3 L8 OLI 多波段 GeoTIFF
- 2020: source3 L8 OLI 多波段 GeoTIFF
- 2023: source1 S2 光学 + source3 LST
"""
import arcpy
import os
import glob
import numpy as np

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
RAW_DIR = os.path.join(BASE_DIR, "01_raw_organized")
OUT_DIR = os.path.join(BASE_DIR, "02_preprocess")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999


def safe_delete(path):
    if os.path.exists(path):
        try:
            arcpy.management.Delete(path)
        except Exception:
            pass


def clip_to_study_area(in_raster, out_path, resampling="BILINEAR", cell_size="30 30"):
    """重投影并裁剪到研究区（输入可能已是 4525）"""
    safe_delete(out_path)
    temp_proj = out_path.replace(".tif", "_proj.tif")
    safe_delete(temp_proj)
    r = arcpy.sa.Raster(in_raster)
    # 如果已经是目标 CRS，跳过投影
    if r.spatialReference.factoryCode == 4525:
        proj_ras = in_raster
    else:
        arcpy.management.ProjectRaster(in_raster, temp_proj, TARGET_SR, resampling, cell_size)
        proj_ras = temp_proj
    out_extract = arcpy.sa.ExtractByMask(proj_ras, SHP_PATH)
    out_extract.save(out_path)
    safe_delete(temp_proj)
    return out_path


def set_fill_to_nodata(ras):
    """把 0 和 65535 填充值设为 NoData（source3 GEE 导出数据）"""
    r = arcpy.sa.Raster(ras)
    return arcpy.sa.SetNull((r == 0) | (r == 65535), r)


def save_single_band(ras, out_path, dtype="32_BIT_FLOAT"):
    """保存单波段并设置 NoData 为 -9999"""
    safe_delete(out_path)
    temp = out_path.replace(".tif", "_tmp.tif")
    safe_delete(temp)
    # 将 SetNull 产生的内部 NoData 转换为 -9999
    ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
    ras_fixed.save(temp)
    arcpy.management.SetRasterProperties(temp, nodata=f"1 {NODATA_VALUE}")
    arcpy.management.CopyRaster(temp, out_path, pixel_type=dtype, format="TIFF")
    arcpy.management.SetRasterProperties(out_path, nodata=f"1 {NODATA_VALUE}")
    safe_delete(temp)
    return out_path


def process_source3_year(year, in_file, band_map, out_prefix):
    """处理 source3 多波段 GeoTIFF"""
    print(f"\n[{year}] Processing source3 multiband: {in_file}")
    year_out = os.path.join(OUT_DIR, year)
    os.makedirs(year_out, exist_ok=True)

    in_raster = arcpy.Raster(in_file)
    desc = arcpy.Describe(in_file)
    available_bands = {b.name: b.name for b in desc.children}
    print(f"  Available bands: {list(available_bands.keys())}")

    for out_name, band_name in band_map.items():
        if band_name not in available_bands:
            print(f"  Warning: band {band_name} not found, skipping {out_name}")
            continue
        print(f"  Extracting {band_name} -> {out_name}")
        band_ras = arcpy.sa.Raster(os.path.join(in_file, band_name))
        # 0 和 65535 填充值设 NoData
        masked = set_fill_to_nodata(band_ras)
        # 裁剪
        out_path = os.path.join(year_out, f"{out_prefix}{out_name}.tif")
        safe_delete(out_path)
        # 先保存临时文件再裁剪
        temp_path = os.path.join(year_out, f"_tmp_{out_name}.tif")
        save_single_band(masked, temp_path)
        clip_to_study_area(temp_path, out_path, resampling="NEAREST" if "QA" in out_name else "BILINEAR")
        safe_delete(temp_path)
        print(f"    Done: {out_path}")


def mosaic_bands(raster_files, out_path, resampling="BILINEAR"):
    """镶嵌多个 scene 的同一波段"""
    safe_delete(out_path)
    temp_dir = os.path.dirname(out_path)
    temp_mosaic = os.path.join(temp_dir, f"_mosaic_{os.path.basename(out_path)}")
    safe_delete(temp_mosaic)

    if len(raster_files) == 1:
        arcpy.management.CopyRaster(raster_files[0], temp_mosaic, nodata_value=NODATA_VALUE)
    else:
        arcpy.management.MosaicToNewRaster(
            raster_files, temp_dir, os.path.basename(temp_mosaic),
            None, "32_BIT_FLOAT", None, 1, "MEAN", "FIRST"
        )
    clip_to_study_area(temp_mosaic, out_path, resampling=resampling)
    safe_delete(temp_mosaic)
    return out_path


def process_2010():
    """处理 2010 年 L7 + L5 混合传感器组合"""
    print("\n[2010] Processing L7 + L5 combination ...")
    year_out = os.path.join(OUT_DIR, "2010")
    os.makedirs(year_out, exist_ok=True)

    # L7 20101222
    l7_dir = os.path.join(RAW_DIR, "2010", "L7_20101222", "scene")
    # L5 20101230
    l5_dir = os.path.join(RAW_DIR, "2010", "L5_20101230", "scene")

    # 共同输出波段（统一到 L7 命名）
    bands = {
        "L7_SR_B1": ([l7_dir], [l5_dir], "*SR_B1.TIF", "*SR_B1.TIF"),
        "L7_SR_B2": ([l7_dir], [l5_dir], "*SR_B2.TIF", "*SR_B2.TIF"),
        "L7_SR_B3": ([l7_dir], [l5_dir], "*SR_B3.TIF", "*SR_B3.TIF"),
        "L7_SR_B4": ([l7_dir], [l5_dir], "*SR_B4.TIF", "*SR_B4.TIF"),
        "L7_SR_B5": ([l7_dir], [l5_dir], "*SR_B5.TIF", "*SR_B5.TIF"),
        "L7_SR_B7": ([l7_dir], [l5_dir], "*SR_B7.TIF", "*SR_B7.TIF"),
        "L7_ST_B6": ([l7_dir], [l5_dir], "*ST_B6.TIF", "*ST_B6.TIF"),
        "L7_QA_PIXEL": ([l7_dir], [l5_dir], "*QA_PIXEL.TIF", "*QA_PIXEL.TIF"),
    }

    def find_band(scene_dir, pattern):
        files = glob.glob(os.path.join(scene_dir, pattern))
        files = [f for f in files if os.path.isfile(f) and "_old" not in f.lower()]
        return files[0] if files else None

    for out_name, (l7_dirs, l5_dirs, l7_pat, l5_pat) in bands.items():
        files = []
        for d in l7_dirs:
            f = find_band(d, l7_pat)
            if f:
                files.append(f)
        for d in l5_dirs:
            f = find_band(d, l5_pat)
            if f:
                files.append(f)
        if not files:
            print(f"  Warning: no files for {out_name}")
            continue
        print(f"  Processing {out_name}: {len(files)} scene(s)")
        out_path = os.path.join(year_out, f"{out_name}.tif")
        mosaic_bands(files, out_path, resampling="NEAREST" if "QA" in out_name else "BILINEAR")
        print(f"    Done: {out_path}")


def process_2023_s2():
    """处理 2023 年 Sentinel-2 光学 + source3 LST"""
    print("\n[2023] Processing S2 optical + source3 LST ...")
    year_out = os.path.join(OUT_DIR, "2023")
    os.makedirs(year_out, exist_ok=True)
    temp_dir = os.path.join(year_out, "_temp")
    os.makedirs(temp_dir, exist_ok=True)

    # S2 波段定义
    s2_bands = {
        "S2_SR_B2": ("R10m", "*_B02_10m.jp2"),
        "S2_SR_B3": ("R10m", "*_B03_10m.jp2"),
        "S2_SR_B4": ("R10m", "*_B04_10m.jp2"),
        "S2_SR_B8": ("R10m", "*_B08_10m.jp2"),
        "S2_SR_B11": ("R20m", "*_B11_20m.jp2"),
        "S2_SR_B12": ("R20m", "*_B12_20m.jp2"),
    }
    scl_pattern = "*_SCL_20m.jp2"

    def find_s2_file(safe_dir, pattern):
        files = glob.glob(os.path.join(safe_dir, "GRANULE", "*", "IMG_DATA", "**", pattern), recursive=True)
        files = [f for f in files if os.path.isfile(f)]
        return files[0] if files else None

    scenes = [
        os.path.join(RAW_DIR, "2023", "S2A_20230407", "S2A_20230407.SAFE"),
        os.path.join(RAW_DIR, "2023", "S2B_20230611", "S2B_20230611.SAFE"),
    ]

    # 逐个 scene 处理
    scene_results = {}
    for scene in scenes:
        scene_name = os.path.basename(scene).replace(".SAFE", "")
        print(f"  Processing S2 scene: {scene_name}")
        scl_path = find_s2_file(scene, scl_pattern)
        if scl_path is None:
            raise FileNotFoundError(f"SCL not found in {scene}")
        scl = arcpy.sa.Raster(scl_path)
        scl_10m_path = os.path.join(temp_dir, f"{scene_name}_SCL_10m.tif")
        arcpy.management.Resample(scl, scl_10m_path, "10 10", "NEAREST")
        scl_10m = arcpy.sa.Raster(scl_10m_path)
        valid_mask = (scl_10m == 4) | (scl_10m == 5) | (scl_10m == 6)

        for out_name, (res, pattern) in s2_bands.items():
            fpath = find_s2_file(scene, pattern)
            if fpath is None:
                raise FileNotFoundError(f"{out_name} not found in {scene}")
            ras = arcpy.sa.Raster(fpath)
            if res == "R20m":
                resampled_path = os.path.join(temp_dir, f"{scene_name}_{out_name}_10m.tif")
                arcpy.management.Resample(ras, resampled_path, "10 10", "BILINEAR")
                ras = arcpy.sa.Raster(resampled_path)
            masked = arcpy.sa.Con(valid_mask == 1, ras * 0.0001, NODATA_VALUE)
            temp_path = os.path.join(temp_dir, f"{scene_name}_{out_name}_masked.tif")
            save_single_band(masked, temp_path)
            scene_results.setdefault(out_name, []).append(temp_path)

    # 镶嵌并裁剪
    for out_name in s2_bands.keys():
        print(f"  Mosaicking {out_name} ...")
        files = scene_results[out_name]
        temp_mosaic = os.path.join(temp_dir, f"mosaic_{out_name}.tif")
        safe_delete(temp_mosaic)
        if len(files) == 1:
            arcpy.management.CopyRaster(files[0], temp_mosaic, nodata_value=NODATA_VALUE)
        else:
            arcpy.management.MosaicToNewRaster(
                files, temp_dir, os.path.basename(temp_mosaic),
                None, "32_BIT_FLOAT", None, 1, "MEAN", "FIRST"
            )
        out_path = os.path.join(year_out, f"{out_name}.tif")
        clip_to_study_area(temp_mosaic, out_path)
        safe_delete(temp_mosaic)
        print(f"    Done: {out_path}")

    # 处理 LST
    lst_file = os.path.join(RAW_DIR, "2023", "LST_2023_fengkai.tif")
    print(f"  Processing LST from {lst_file}")
    band_ras = arcpy.sa.Raster(os.path.join(lst_file, "ST_B10"))
    masked = set_fill_to_nodata(band_ras)
    temp_path = os.path.join(temp_dir, "_lst_tmp.tif")
    save_single_band(masked, temp_path)
    out_path = os.path.join(year_out, "S2_LST_B10.tif")
    clip_to_study_area(temp_path, out_path)
    safe_delete(temp_path)
    print(f"    Done: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 2005: source3 L7 ETM+ L2SP
    l7_2005 = os.path.join(RAW_DIR, "2005", "L7_2005_fengkai.tif")
    process_source3_year("2005", l7_2005, {
        "SR_B1": "SR_B1",
        "SR_B2": "SR_B2",
        "SR_B3": "SR_B3",
        "SR_B4": "SR_B4",
        "SR_B5": "SR_B5",
        "SR_B7": "SR_B7",
        "ST_B6": "ST_B6",
        "QA_PIXEL": "QA_PIXEL",
    }, "L7_")

    # 2010: source1 L7 + L5
    process_2010()

    # 2015: source3 L8 OLI
    l8_2015 = os.path.join(RAW_DIR, "2015", "L8_2015_fengkai.tif")
    process_source3_year("2015", l8_2015, {
        "SR_B2": "SR_B2",
        "SR_B3": "SR_B3",
        "SR_B4": "SR_B4",
        "SR_B5": "SR_B5",
        "SR_B6": "SR_B6",
        "SR_B7": "SR_B7",
        "ST_B10": "ST_B10",
        "QA_PIXEL": "QA_PIXEL",
    }, "L8_")

    # 2020: source3 L8 OLI
    l8_2020 = os.path.join(RAW_DIR, "2020", "L8_2020_fengkai.tif")
    process_source3_year("2020", l8_2020, {
        "SR_B2": "SR_B2",
        "SR_B3": "SR_B3",
        "SR_B4": "SR_B4",
        "SR_B5": "SR_B5",
        "SR_B6": "SR_B6",
        "SR_B7": "SR_B7",
        "ST_B10": "ST_B10",
        "QA_PIXEL": "QA_PIXEL",
    }, "L8_")

    # 2023: S2 + LST
    process_2023_s2()

    print("\nAll selected preprocessing finished.")


if __name__ == "__main__":
    main()
