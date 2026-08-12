# -*- coding: utf-8 -*-
"""
2004 年 Landsat 5 TM L1 数据预处理
- 基于 MTL 参数手动辐射定标
- DOS 大气校正
- 单窗算法 LST
- 镶嵌、重投影、裁剪
"""
import arcpy
import os
import glob
import re
import numpy as np

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
RAW_DIR = os.path.join(BASE_DIR, "01_raw_organized", "2004")
OUT_DIR = os.path.join(BASE_DIR, "02_preprocess", "2004")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)  # CGCS2000_3_Degree_GK_Zone_37
NODATA_VALUE = 0


def parse_mtl(mtl_path):
    """解析 Landsat MTL 文件，返回参数字典"""
    params = {}
    with open(mtl_path, 'r') as f:
        for line in f:
            line = line.strip()
            if '=' in line and 'END_GROUP' not in line and 'GROUP' not in line:
                key, val = line.split('=', 1)
                params[key.strip()] = val.strip().strip('"')
    return params


def get_mtl_path(scene_dir):
    """查找 scene 目录中的 MTL 文件"""
    files = glob.glob(os.path.join(scene_dir, '*_MTL.txt'))
    return files[0] if files else None


def find_band_file(scene_dir, band_num):
    """查找波段文件"""
    patterns = [
        os.path.join(scene_dir, f"*_B{band_num}.TIF"),
    ]
    for p in patterns:
        files = glob.glob(p)
        files = [f for f in files if "_old" not in f.lower()]
        if files:
            return files[0]
    return None


# Landsat 5 TM 平均太阳辐照度（W/m²/μm）
ESUN_L5 = {
    1: 1957.0,
    2: 1825.0,
    3: 1557.0,
    4: 1032.0,
    5: 214.7,
    7: 80.53,
}


def get_param(params, key, default=None):
    """安全获取 MTL 参数"""
    return params.get(key, default)


def dn_to_toa_refl(dn_raster, mtl_params, band_num):
    """DN 转 TOA 反射率（兼容新旧版 MTL）"""
    refl_mult_key = f"REFLECTANCE_MULT_BAND_{band_num}"
    refl_add_key = f"REFLECTANCE_ADD_BAND_{band_num}"

    if refl_mult_key in mtl_params and refl_add_key in mtl_params:
        # 新版 MTL：直接有反射率定标系数
        mult = float(mtl_params[refl_mult_key])
        add = float(mtl_params[refl_add_key])
        ras = arcpy.sa.Raster(dn_raster)
        refl = ras * mult + add
    else:
        # 旧版 MTL：只有辐射亮度系数，需要手动转反射率
        rad_mult = float(mtl_params[f"RADIANCE_MULT_BAND_{band_num}"])
        rad_add = float(mtl_params[f"RADIANCE_ADD_BAND_{band_num}"])
        sun_elev = float(mtl_params["SUN_ELEVATION"])
        earth_sun_dist = float(mtl_params.get("EARTH_SUN_DISTANCE", 0.98443))
        esun = ESUN_L5[band_num]

        ras = arcpy.sa.Raster(dn_raster)
        L = ras * rad_mult + rad_add  # TOA radiance
        theta_z = 90.0 - sun_elev  # 太阳天顶角
        theta_z_rad = theta_z * 3.14159265358979 / 180.0
        refl = (np.pi * L * (earth_sun_dist ** 2)) / (esun * np.cos(theta_z_rad))
    return refl


def dos_correction(refl_raster, out_raster):
    """DOS 大气校正：减去 1% 分位数暗像元反射率"""
    if os.path.exists(out_raster):
        arcpy.management.Delete(out_raster)

    arr = arcpy.RasterToNumPyArray(refl_raster, nodata_to_value=np.nan)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        raise ValueError(f"No valid pixels in {refl_raster}")

    haze = np.percentile(valid, 1)
    if haze < 0:
        haze = 0

    ras = arcpy.sa.Raster(refl_raster)
    corrected = ras - haze
    corrected.save(out_raster)
    return out_raster


def dn_to_lst(dn_raster, mtl_params):
    """DN 转 LST（单窗算法简化版，兼容缺少 K1/K2 的旧版 MTL）"""
    # 热红外定标系数
    mult_key = "RADIANCE_MULT_BAND_6"
    add_key = "RADIANCE_ADD_BAND_6"
    if mult_key not in mtl_params and "RADIANCE_MULT_BAND_6_VCID_1" in mtl_params:
        mult_key = "RADIANCE_MULT_BAND_6_VCID_1"
        add_key = "RADIANCE_ADD_BAND_6_VCID_1"
    mult = float(mtl_params[mult_key])
    add = float(mtl_params[add_key])

    # Landsat 5 TM 热红外定标常数（部分旧版 MTL 缺失）
    k1 = float(mtl_params.get("K1_CONSTANT_BAND_6", 607.76))
    k2 = float(mtl_params.get("K2_CONSTANT_BAND_6", 1260.56))

    ras = arcpy.sa.Raster(dn_raster)
    L = ras * mult + add  # TOA radiance
    BT = k2 / arcpy.sa.Ln(k1 / L + 1) - 273.15  # brightness temperature in Celsius

    # 单窗算法简化：假设比辐射率 ε = 0.97
    eps = 0.97
    lam = 11.5  # μm
    rho = 14388.0
    lst = BT / (1 + (lam * BT / rho) * arcpy.sa.Ln(eps))
    return lst


def process_reflective_band(scene_dirs, band_num, out_name):
    """处理反射率波段"""
    out_path = os.path.join(OUT_DIR, out_name)
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)

    temp_dir = os.path.join(OUT_DIR, "_temp")
    os.makedirs(temp_dir, exist_ok=True)

    sr_files = []
    for scene in scene_dirs:
        bfile = find_band_file(scene, band_num)
        if bfile is None:
            print(f"  Warning: no B{band_num} in {os.path.basename(scene)}")
            continue
        mtl = get_mtl_path(scene)
        if mtl is None:
            raise FileNotFoundError(f"MTL not found in {scene}")
        params = parse_mtl(mtl)

        scene_name = os.path.basename(scene)
        print(f"    {scene_name} B{band_num}: DN->TOA->DOS")

        # DN -> TOA reflectance
        refl = dn_to_toa_refl(bfile, params, band_num)
        refl_temp = os.path.join(temp_dir, f"{scene_name}_B{band_num}_toa_refl.tif")
        if os.path.exists(refl_temp):
            arcpy.management.Delete(refl_temp)
        refl.save(refl_temp)

        # DOS 校正
        sr_temp = os.path.join(temp_dir, f"{scene_name}_B{band_num}_sr.tif")
        dos_correction(refl_temp, sr_temp)
        sr_files.append(sr_temp)

    if not sr_files:
        print(f"  Skipping B{band_num}: no files processed")
        return None

    # 镶嵌
    temp_mosaic = os.path.join(temp_dir, f"mosaic_B{band_num}.tif")
    if os.path.exists(temp_mosaic):
        arcpy.management.Delete(temp_mosaic)
    if len(sr_files) == 1:
        arcpy.management.CopyRaster(sr_files[0], temp_mosaic, nodata_value=NODATA_VALUE)
    else:
        arcpy.management.MosaicToNewRaster(
            sr_files, os.path.dirname(temp_mosaic), os.path.basename(temp_mosaic),
            None, "32_BIT_FLOAT", None, 1, "MEAN", "FIRST"
        )

    # 投影
    temp_proj = os.path.join(temp_dir, f"proj_B{band_num}.tif")
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    arcpy.management.ProjectRaster(temp_mosaic, temp_proj, TARGET_SR, "BILINEAR", "30 30")

    # 裁剪
    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    out_extract.save(out_path)

    print(f"  Done: {out_path}")
    return out_path


def process_thermal_band(scene_dirs, out_name):
    """处理热红外波段 B6"""
    out_path = os.path.join(OUT_DIR, out_name)
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)

    temp_dir = os.path.join(OUT_DIR, "_temp")
    os.makedirs(temp_dir, exist_ok=True)

    lst_files = []
    for scene in scene_dirs:
        bfile = find_band_file(scene, 6)
        if bfile is None:
            print(f"  Warning: no B6 in {os.path.basename(scene)}")
            continue
        mtl = get_mtl_path(scene)
        params = parse_mtl(mtl)

        scene_name = os.path.basename(scene)
        print(f"    {scene_name} B6: DN->LST")

        lst = dn_to_lst(bfile, params)
        lst_temp = os.path.join(temp_dir, f"{scene_name}_B6_lst.tif")
        if os.path.exists(lst_temp):
            arcpy.management.Delete(lst_temp)
        lst.save(lst_temp)
        lst_files.append(lst_temp)

    if not lst_files:
        print("  Skipping B6: no files processed")
        return None

    temp_mosaic = os.path.join(temp_dir, "mosaic_B6.tif")
    if os.path.exists(temp_mosaic):
        arcpy.management.Delete(temp_mosaic)
    if len(lst_files) == 1:
        arcpy.management.CopyRaster(lst_files[0], temp_mosaic, nodata_value=NODATA_VALUE)
    else:
        arcpy.management.MosaicToNewRaster(
            lst_files, os.path.dirname(temp_mosaic), os.path.basename(temp_mosaic),
            None, "32_BIT_FLOAT", None, 1, "MEAN", "FIRST"
        )

    temp_proj = os.path.join(temp_dir, "proj_B6.tif")
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    arcpy.management.ProjectRaster(temp_mosaic, temp_proj, TARGET_SR, "BILINEAR", "30 30")

    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    out_extract.save(out_path)

    print(f"  Done: {out_path}")
    return out_path


def process_bqa(scene_dirs, out_name="L5_BQA.tif"):
    """处理 BQA 波段（不解校）"""
    out_path = os.path.join(OUT_DIR, out_name)
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)

    temp_dir = os.path.join(OUT_DIR, "_temp")
    os.makedirs(temp_dir, exist_ok=True)

    bqa_files = []
    for scene in scene_dirs:
        f = find_band_file(scene, "QA")
        if f is None:
            # 尝试 BQA 命名
            fs = glob.glob(os.path.join(scene, "*_BQA.TIF"))
            if fs:
                f = fs[0]
        if f:
            bqa_files.append(f)

    if not bqa_files:
        print("  Skipping BQA: no files found")
        return None

    temp_mosaic = os.path.join(temp_dir, "mosaic_BQA.tif")
    temp_proj = os.path.join(temp_dir, "proj_BQA.tif")
    for p in [temp_mosaic, temp_proj]:
        if os.path.exists(p):
            arcpy.management.Delete(p)

    if len(bqa_files) == 1:
        arcpy.management.CopyRaster(bqa_files[0], temp_mosaic, nodata_value=NODATA_VALUE)
    else:
        arcpy.management.MosaicToNewRaster(
            bqa_files, os.path.dirname(temp_mosaic), os.path.basename(temp_mosaic),
            None, "16_BIT_UNSIGNED", None, 1, "FIRST", "FIRST"
        )

    arcpy.management.ProjectRaster(temp_mosaic, temp_proj, TARGET_SR, "NEAREST", "30 30")
    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    out_extract.save(out_path)

    print(f"  Done: {out_path}")
    return out_path


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    scenes = [os.path.join(RAW_DIR, d) for d in os.listdir(RAW_DIR)
              if os.path.isdir(os.path.join(RAW_DIR, d))]
    scenes.sort()
    print(f"[2004] Scenes: {[os.path.basename(s) for s in scenes]}")

    for b in [1, 2, 3, 4, 5, 7]:
        print(f"Processing B{b} (reflective)...")
        process_reflective_band(scenes, b, f"L5_SR_B{b}.tif")

    print("Processing B6 (thermal -> LST)...")
    process_thermal_band(scenes, "L5_ST_B6.tif")

    print("Processing BQA...")
    process_bqa(scenes)

    print("2004 preprocessing finished.")


if __name__ == "__main__":
    main()
