# -*- coding: utf-8 -*-
"""
新遥感数据预处理（替换 2005/2010/2015/2020/2025）
- 输入：E:\05paper\04RS\rs_data\rs_data_new
- 输出：E:\05paper\04RS\RSEI_project\02_preprocess_new\YYYY\
- 目标坐标系：EPSG:4525，30m，与研究区边界对齐
"""
import arcpy
import os
import re
import glob
import numpy as np
import shutil

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
RAW_DIR = r"E:\05paper\04RS\rs_data\rs_data_new"
OUT_DIR = os.path.join(BASE_DIR, "02_preprocess_new")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999

# 用于对齐的参考栅格，脚本运行过程中若不存在则自动创建
SNAP_RASTER = os.path.join(OUT_DIR, "_snap.tif")

# Landsat Collection 2 L2SP 缩放系数
SR_SCALE_C2 = 2.75e-05
SR_OFFSET_C2 = -0.2
ST_SCALE_C2 = 0.00341802
ST_OFFSET_C2 = 149.0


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


def create_snap_raster():
    """创建对齐用参考栅格"""
    if os.path.exists(SNAP_RASTER):
        return SNAP_RASTER
    os.makedirs(OUT_DIR, exist_ok=True)
    desc = arcpy.Describe(SHP_PATH)
    ext = desc.extent
    arcpy.env.extent = ext
    arcpy.env.outputCoordinateSystem = TARGET_SR
    snap = arcpy.sa.CreateConstantRaster(0, "INTEGER", 30, ext)
    snap.save(SNAP_RASTER)
    arcpy.management.DefineProjection(SNAP_RASTER, TARGET_SR)
    arcpy.env.extent = None
    arcpy.env.outputCoordinateSystem = None
    return SNAP_RASTER


def clip_to_4525(in_raster, out_path, resampling="BILINEAR", cell_size="30 30"):
    """投影到 EPSG:4525 并对齐、裁剪到研究区"""
    safe_delete(out_path)
    temp_proj = out_path.replace(".tif", "_proj.tif")
    safe_delete(temp_proj)
    arcpy.env.snapRaster = SNAP_RASTER
    arcpy.management.ProjectRaster(in_raster, temp_proj, TARGET_SR, resampling, cell_size)
    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    safe_save(out_extract, out_path)
    safe_delete(temp_proj)
    return out_path


def set_fill_to_nodata(ras, fill_values):
    """把指定填充值设为 NoData"""
    cond = None
    for v in fill_values:
        if cond is None:
            cond = ras == v
        else:
            cond = cond | (ras == v)
    return arcpy.sa.SetNull(cond, ras)


# ------------------------------------------------------------------------------
# 2005：8-bit L7 ETM+ mosaic
# ------------------------------------------------------------------------------
def process_2005():
    print("\n[2005] Processing 8-bit L7 ETM+ mosaic ...")
    year_out = os.path.join(OUT_DIR, "2005")
    os.makedirs(year_out, exist_ok=True)
    mosaic = os.path.join(RAW_DIR, "2005", "mosaic_2005_all_bands.tif")
    desc = arcpy.Describe(mosaic)
    band_count = desc.bandCount
    print(f"  Mosaic: {band_count} bands")

    # 用户确认顺序：B1, B2, B3, B4, B5, B6(thermal), B7
    band_map = {
        1: "L7_SR_B1",
        2: "L7_SR_B2",
        3: "L7_SR_B3",
        4: "L7_SR_B4",
        5: "L7_SR_B5",
        6: "L7_SR_B6",  # 热红外，但 8-bit 数据无法反演真实 LST，仅保留
        7: "L7_SR_B7",
    }

    for i in range(1, band_count + 1):
        band_ras = arcpy.sa.Raster(os.path.join(mosaic, f"Band_{i}"))
        # 0 设为 NoData；8-bit 值除以 255 归一化到 [0,1]
        masked = set_fill_to_nodata(band_ras, [0])
        if i == 6:
            # 热红外不做 0-1 归一化，保留原始 8-bit 拉伸值；后续不用于 LST
            norm = masked
        else:
            norm = masked / 255.0
        out_path = os.path.join(year_out, f"{band_map[i]}.tif")
        clip_to_4525(norm, out_path, resampling="BILINEAR")
        print(f"  {band_map[i]} -> {out_path}")


# ------------------------------------------------------------------------------
# 2010：16-bit mosaic（缺少热红外）
# ------------------------------------------------------------------------------
def process_2010():
    print("\n[2010] Processing 16-bit mosaic (no thermal) ...")
    year_out = os.path.join(OUT_DIR, "2010")
    os.makedirs(year_out, exist_ok=True)
    mosaic = os.path.join(RAW_DIR, "2010", "mosaic_2010_all_bands.tif")
    desc = arcpy.Describe(mosaic)
    band_count = desc.bandCount
    print(f"  Mosaic: {band_count} bands")

    # 假设 6 波段为 L5 TM 顺序 B1-B5, B7
    band_map = {
        1: "L5_SR_B1",
        2: "L5_SR_B2",
        3: "L5_SR_B3",
        4: "L5_SR_B4",
        5: "L5_SR_B5",
        6: "L5_SR_B7",
    }

    # 尝试寻找 MTL 做辐射定标；mosaic 目录没有 MTL，故采用 min-max 拉伸到 [0,1]
    print("  未找到 mosaic 对应 MTL，采用 min-max 拉伸作为近似反射率。")
    for i in range(1, band_count + 1):
        band_ras = arcpy.sa.Raster(os.path.join(mosaic, f"Band_{i}"))
        masked = set_fill_to_nodata(band_ras, [0, 65535])
        min_v = float(masked.minimum)
        max_v = float(masked.maximum)
        if max_v - min_v > 0:
            norm = (masked - min_v) / (max_v - min_v)
        else:
            norm = masked * 0
        out_path = os.path.join(year_out, f"{band_map[i]}.tif")
        clip_to_4525(norm, out_path, resampling="BILINEAR")
        print(f"  {band_map[i]} -> {out_path} (min={min_v:.1f}, max={max_v:.1f})")


# ------------------------------------------------------------------------------
# 2015/2020：Landsat 8 Collection 1 L1TP
# ------------------------------------------------------------------------------
def parse_mtl(mtl_path):
    """解析 Landsat MTL txt 文件，返回参数字典"""
    params = {}
    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("END"):
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"')
                params[key] = val
    return params


def process_l8_c1(year, scene_dir, scene_id):
    """处理 L8 C1 L1TP：辐射定标 + DOS + 单窗 LST"""
    print(f"\n[{year}] Processing L8 Collection 1 L1TP: {scene_id} ...")
    year_out = os.path.join(OUT_DIR, year)
    os.makedirs(year_out, exist_ok=True)

    mtl_path = os.path.join(scene_dir, f"{scene_id}_MTL.txt")
    if not os.path.exists(mtl_path):
        mtl_path = os.path.join(scene_dir, f"{scene_id}_MTL.txt")
    p = parse_mtl(mtl_path)

    sun_elev = float(p.get("SUN_ELEVATION", 0))
    esun = {
        "B2": 2067.0, "B3": 1893.0, "B4": 1603.0,
        "B5": 972.6, "B6": 245.0, "B7": 79.72
    }
    d2 = float(p.get("EARTH_SUN_DISTANCE", 1.0)) ** 2
    theta = np.radians(90.0 - sun_elev)
    cos_theta = np.cos(theta)

    # 光学波段
    refl_bands = ["B2", "B3", "B4", "B5", "B6", "B7"]
    for b in refl_bands:
        fn = os.path.join(scene_dir, f"{scene_id}_{b}.TIF")
        if not os.path.exists(fn):
            fn = os.path.join(scene_dir, f"{scene_id}_{b.upper()}.TIF")
        if not os.path.exists(fn):
            print(f"  Warning: {fn} not found, skipping")
            continue

        dn = arcpy.sa.Raster(fn)
        mult_ref = float(p.get(f"REFLECTANCE_MULT_BAND_{b[-1]}", 2.0e-05))
        add_ref = float(p.get(f"REFLECTANCE_ADD_BAND_{b[-1]}", -0.1))
        toa_ref = dn * mult_ref + add_ref

        mult_rad = float(p.get(f"RADIANCE_MULT_BAND_{b[-1]}", 1.0))
        add_rad = float(p.get(f"RADIANCE_ADD_BAND_{b[-1]}", 0.0))
        rad = dn * mult_rad + add_rad
        toa_ref2 = (np.pi * rad * d2) / (esun[b] * cos_theta)

        # 优先使用反射率系数；若系数异常则使用辐射亮度转换
        if mult_ref > 1e-6:
            refl = toa_ref
        else:
            refl = toa_ref2

        # DOS 暗像元校正（1% 暗像元）
        arr = arcpy.RasterToNumPyArray(fn, nodata_to_value=0)
        valid = arr[arr > 0].astype(np.float32) * mult_ref + add_ref
        dark = np.percentile(valid, 1.0)
        dark = max(0.0, dark)
        dos_ref = arcpy.sa.Con(refl - dark < 0, 0, refl - dark)

        out_path = os.path.join(year_out, f"L8_SR_{b}.tif")
        clip_to_4525(dos_ref, out_path, resampling="BILINEAR")
        print(f"  L8_SR_{b} -> {out_path}")

    # 热红外 B10 -> LST（单窗算法）
    b10_fn = os.path.join(scene_dir, f"{scene_id}_B10.TIF")
    if os.path.exists(b10_fn):
        dn = arcpy.sa.Raster(b10_fn)
        mult_rad = float(p.get("RADIANCE_MULT_BAND_10", 3.3420e-04))
        add_rad = float(p.get("RADIANCE_ADD_BAND_10", 0.1))
        k1 = float(p.get("K1_CONSTANT_BAND_10", 774.89))
        k2 = float(p.get("K2_CONSTANT_BAND_10", 1321.08))

        rad = dn * mult_rad + add_rad
        bt = k2 / arcpy.sa.Ln(k1 / rad + 1.0)

        # 单窗算法：LST = BT / (1 + (λ * BT / ρ) * lnε)
        lam = 10.9e-6  # m
        rho = 1.438e-2  # m·K
        eps = 0.97
        lst = bt / (1.0 + (lam * bt / rho) * np.log(1.0 / eps))
        lst = lst - 273.15

        out_path = os.path.join(year_out, "L8_ST_B10.tif")
        clip_to_4525(lst, out_path, resampling="BILINEAR")
        print(f"  L8_ST_B10 -> {out_path}")

    # BQA
    bqa_fn = os.path.join(scene_dir, f"{scene_id}_BQA.TIF")
    if os.path.exists(bqa_fn):
        out_path = os.path.join(year_out, "L8_BQA.tif")
        clip_to_4525(bqa_fn, out_path, resampling="NEAREST")
        print(f"  L8_BQA -> {out_path}")


# ------------------------------------------------------------------------------
# 2025：Landsat 8/9 Collection 2 L2SP
# ------------------------------------------------------------------------------
def process_2025():
    print("\n[2025] Processing L8 Collection 2 L2SP ...")
    year_out = os.path.join(OUT_DIR, "2025")
    os.makedirs(year_out, exist_ok=True)
    scene_dir = os.path.join(RAW_DIR, "2025", "LC08_L2SP_123044_20250105_20250111_02_T1")
    scene_id = "LC08_L2SP_123044_20250105_20250111_02_T1"

    # 反射率波段 B2-B7
    for b in ["B2", "B3", "B4", "B5", "B6", "B7"]:
        fn = os.path.join(scene_dir, f"{scene_id}_SR_{b}.TIF")
        dn = arcpy.sa.Raster(fn)
        sr = dn * SR_SCALE_C2 + SR_OFFSET_C2
        out_path = os.path.join(year_out, f"L8_SR_{b}.tif")
        clip_to_4525(sr, out_path, resampling="BILINEAR")
        print(f"  L8_SR_{b} -> {out_path}")

    # 地表温度 B10
    fn = os.path.join(scene_dir, f"{scene_id}_ST_B10.TIF")
    dn = arcpy.sa.Raster(fn)
    st = dn * ST_SCALE_C2 + ST_OFFSET_C2 - 273.15
    out_path = os.path.join(year_out, "L8_ST_B10.tif")
    clip_to_4525(st, out_path, resampling="BILINEAR")
    print(f"  L8_ST_B10 -> {out_path}")

    # QA_PIXEL
    fn = os.path.join(scene_dir, f"{scene_id}_QA_PIXEL.TIF")
    out_path = os.path.join(year_out, "L8_QA_PIXEL.tif")
    clip_to_4525(fn, out_path, resampling="NEAREST")
    print(f"  L8_QA_PIXEL -> {out_path}")


def main():
    print("=" * 60)
    print("新遥感数据预处理")
    print("=" * 60)
    create_snap_raster()
    process_2025()  # 先处理 2025，作为 snap 参考
    process_2005()
    process_2010()
    process_l8_c1("2015", os.path.join(RAW_DIR, "2015", "LC81230442015106LGN00"), "LC81230442015106LGN00")
    process_l8_c1("2020", os.path.join(RAW_DIR, "2020", "LC81230442020120LGN00"), "LC08_L1TP_123044_20200429_20200509_01_T1")
    print("\n预处理完成。")


if __name__ == "__main__":
    main()
