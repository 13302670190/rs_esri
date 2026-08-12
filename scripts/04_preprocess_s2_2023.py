# -*- coding: utf-8 -*-
"""
2023 年 Sentinel-2 光学数据 + Landsat-9 LST 预处理
- S2 L2A: 读取 jp2，SCL 去云，10m 波段镶嵌后重投影/重采样到 30m EPSG:4525
- LC09 LST: 读取 ST_B10，重投影/裁剪到 30m EPSG:4525
"""
import arcpy
import os
import glob

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
RAW_DIR = os.path.join(BASE_DIR, "01_raw_organized", "2023")
OUT_DIR = os.path.join(BASE_DIR, "02_preprocess", "2023")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999

# Sentinel-2 波段定义：输出名 -> (SAFE 内分辨率, SAFE 文件名模式)
S2_BANDS = {
    "S2_SR_B2": ("R10m", "*_B02_10m.jp2"),   # Blue
    "S2_SR_B3": ("R10m", "*_B03_10m.jp2"),   # Green
    "S2_SR_B4": ("R10m", "*_B04_10m.jp2"),   # Red
    "S2_SR_B8": ("R10m", "*_B08_10m.jp2"),   # NIR
    "S2_SR_B11": ("R20m", "*_B11_20m.jp2"),  # SWIR1
    "S2_SR_B12": ("R20m", "*_B12_20m.jp2"),  # SWIR2
}
S2_SCL = ("R20m", "*_SCL_20m.jp2")


def find_file(scene_dir, pattern):
    """在 SAFE 目录中查找文件"""
    files = glob.glob(os.path.join(scene_dir, "GRANULE", "*", "IMG_DATA", "**", pattern), recursive=True)
    files = [f for f in files if os.path.isfile(f)]
    return files[0] if files else None


def preprocess_s2_scene(scene_dir, temp_dir):
    """对单个 S2 scene 做波段提取、20m 重采样、SCL 掩膜"""
    scene_name = os.path.basename(scene_dir)
    print(f"  Preprocessing S2 scene: {scene_name}")

    # 处理 SCL（20m -> 10m）
    scl_path = find_file(scene_dir, S2_SCL[1])
    if scl_path is None:
        raise FileNotFoundError(f"SCL not found in {scene_dir}")
    scl_20m = arcpy.sa.Raster(scl_path)
    scl_10m_path = os.path.join(temp_dir, f"{scene_name}_SCL_10m.tif")
    arcpy.management.Resample(scl_20m, scl_10m_path, "10 10", "NEAREST")
    scl_10m = arcpy.sa.Raster(scl_10m_path)
    # 生成有效掩膜：植被=4, 裸土=5, 水体=6
    valid_mask = (scl_10m == 4) | (scl_10m == 5) | (scl_10m == 6)

    band_files = {}
    for out_name, (res, pattern) in S2_BANDS.items():
        fpath = find_file(scene_dir, pattern)
        if fpath is None:
            raise FileNotFoundError(f"{out_name} not found in {scene_dir}")
        ras = arcpy.sa.Raster(fpath)

        # 若 20m 则重采样到 10m
        if res == "R20m":
            resampled_path = os.path.join(temp_dir, f"{scene_name}_{out_name}_10m.tif")
            arcpy.management.Resample(ras, resampled_path, "10 10", "BILINEAR")
            ras = arcpy.sa.Raster(resampled_path)

        # SCL 掩膜（有效像素保留，否则 NoData）
        masked = arcpy.sa.Con(valid_mask == 1, ras * 0.0001, NODATA_VALUE)
        out_path = os.path.join(temp_dir, f"{scene_name}_{out_name}_masked.tif")
        if os.path.exists(out_path):
            arcpy.management.Delete(out_path)
        masked.save(out_path)
        band_files[out_name] = out_path

    return band_files


def mosaic_bands(scene_results, out_name, temp_dir):
    """对两个 scene 的同一波段进行镶嵌"""
    rasters = [res[out_name] for res in scene_results]
    temp_mosaic = os.path.join(temp_dir, f"mosaic_{out_name}.tif")
    if os.path.exists(temp_mosaic):
        arcpy.management.Delete(temp_mosaic)

    if len(rasters) == 1:
        arcpy.management.CopyRaster(rasters[0], temp_mosaic, nodata_value=NODATA_VALUE)
    else:
        arcpy.management.MosaicToNewRaster(
            rasters, os.path.dirname(temp_mosaic), os.path.basename(temp_mosaic),
            None, "32_BIT_FLOAT", None, 1, "MEAN", "FIRST"
        )
    return temp_mosaic


def project_clip(in_raster, out_path, resampling="BILINEAR", cell_size="30 30"):
    """重投影并裁剪"""
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_proj = out_path.replace(".tif", "_proj.tif")
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    arcpy.management.ProjectRaster(in_raster, temp_proj, TARGET_SR, resampling, cell_size)
    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    out_extract.save(out_path)
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    return out_path


def preprocess_lst(temp_dir):
    """预处理 LC09 的 ST_B10，应用 QA_PIXEL 掩膜"""
    lst_dir = r"E:\05paper\04RS\rs_data\2023_1\2023"
    matches = glob.glob(os.path.join(lst_dir, "*_ST_B10.TIF"))
    qa_matches = glob.glob(os.path.join(lst_dir, "*_QA_PIXEL.TIF"))
    if not matches:
        raise FileNotFoundError(f"LST source not found in {lst_dir}")
    lst_src = matches[0]
    qa_src = qa_matches[0] if qa_matches else None
    print(f"  Preprocessing LC09 LST from {os.path.basename(lst_src)} ...")

    temp_proj = os.path.join(temp_dir, "lst_proj.tif")
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    arcpy.management.ProjectRaster(lst_src, temp_proj, TARGET_SR, "BILINEAR", "30 30")

    lst_proj = arcpy.sa.Raster(temp_proj)
    if qa_src is not None:
        qa_proj = os.path.join(temp_dir, "qa_proj.tif")
        if os.path.exists(qa_proj):
            arcpy.management.Delete(qa_proj)
        arcpy.management.ProjectRaster(qa_src, qa_proj, TARGET_SR, "NEAREST", "30 30")
        qa_ras = arcpy.sa.Raster(qa_proj)
        # 去除 fill/cloud/shadow/cirrus/snow (bit0-5)
        lst_proj = arcpy.sa.SetNull(arcpy.sa.BitwiseAnd(qa_ras, 0b00111111) != 0, lst_proj)

    out_path = os.path.join(OUT_DIR, "S2_LST_B10.tif")
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    out_extract = arcpy.sa.ExtractByMask(lst_proj, SHP_PATH)
    out_extract.save(out_path)
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    print(f"  Done: {out_path}")
    return out_path
    temp_proj = os.path.join(temp_dir, "lst_proj.tif")
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    arcpy.management.ProjectRaster(lst_src, temp_proj, TARGET_SR, "BILINEAR", "30 30")

    out_path = os.path.join(OUT_DIR, "S2_LST_B10.tif")
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    out_extract.save(out_path)
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    print(f"  Done: {out_path}")
    return out_path


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    temp_dir = os.path.join(OUT_DIR, "_temp")
    os.makedirs(temp_dir, exist_ok=True)

    scenes = [os.path.join(RAW_DIR, d) for d in os.listdir(RAW_DIR)
              if os.path.isdir(os.path.join(RAW_DIR, d))]
    scenes.sort()
    print(f"[2023 S2] Scenes: {[os.path.basename(s) for s in scenes]}")

    # 逐个 scene 预处理
    scene_results = []
    for scene in scenes:
        res = preprocess_s2_scene(scene, temp_dir)
        scene_results.append(res)

    # 镶嵌并投影裁剪每个波段
    for out_name in S2_BANDS.keys():
        print(f"Mosaicking & projecting {out_name} ...")
        mosaic = mosaic_bands(scene_results, out_name, temp_dir)
        out_path = os.path.join(OUT_DIR, f"{out_name}.tif")
        project_clip(mosaic, out_path)
        print(f"  Done: {out_path}")

    # 处理 LST
    preprocess_lst(temp_dir)

    print("2023 Sentinel-2 + LST preprocessing finished.")


if __name__ == "__main__":
    main()
