# -*- coding: utf-8 -*-
"""
计算 RSEI 指标（新数据版本）
- 输入：02_preprocess_new/YYYY/ 下预处理后的单波段影像
- 输出：03_indicators_new/YYYY/ 下的 EVI.tif、WET.tif、MNDWI.tif、IBI.tif、LST.tif
- 年份：2005、2010、2015、2020、2025
"""
import arcpy
import os
import numpy as np

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
PREPROCESS_DIR = os.path.join(BASE_DIR, "02_preprocess_new")
OUT_DIR = os.path.join(BASE_DIR, "03_indicators_new")
NODATA_VALUE = -9999

# Landsat Collection 2 L2SP 缩放系数
SR_SCALE = 2.75e-05
SR_OFFSET = -0.2
ST_SCALE = 0.00341802
ST_OFFSET = 149.0


def safe_divide(num, den, threshold=1e-8):
    """安全除法，分母过小时返回 NoData"""
    return arcpy.sa.SetNull(arcpy.sa.Abs(den) <= threshold, num / den)


def safe_save(ras, out_path, dtype="32_BIT_FLOAT"):
    """保存栅格并正确设置 NoData 为 -9999"""
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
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
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    return out_path


# 传感器配置：年份 -> 配置字典
SENSOR_CONFIG = {
    "2005": {
        "sensor": "L7",
        "scaled": False,
        "bands": {
            "blue": "L7_SR_B1.tif",
            "green": "L7_SR_B2.tif",
            "red": "L7_SR_B3.tif",
            "nir": "L7_SR_B4.tif",
            "swir1": "L7_SR_B5.tif",
            "swir2": "L7_SR_B7.tif",
        },
        "tcw": {"B1": 0.0351, "B2": 0.2064, "B3": 0.3107, "B4": 0.1546, "B5": -0.6832, "B7": -0.6100},
    },
    "2010": {
        "sensor": "L5",
        "scaled": False,
        "bands": {
            "blue": "L5_SR_B1.tif",
            "green": "L5_SR_B2.tif",
            "red": "L5_SR_B3.tif",
            "nir": "L5_SR_B4.tif",
            "swir1": "L5_SR_B5.tif",
            "swir2": "L5_SR_B7.tif",
        },
        "tcw": {"B1": 0.0315, "B2": 0.2021, "B3": 0.3102, "B4": 0.1594, "B5": -0.6806, "B7": -0.6109},
    },
    "2015": {
        "sensor": "L8",
        "scaled": False,
        "bands": {
            "blue": "L8_SR_B2.tif",
            "green": "L8_SR_B3.tif",
            "red": "L8_SR_B4.tif",
            "nir": "L8_SR_B5.tif",
            "swir1": "L8_SR_B6.tif",
            "swir2": "L8_SR_B7.tif",
            "thermal": "L8_ST_B10.tif",
        },
        "tcw": {"B2": 0.1511, "B3": 0.1973, "B4": 0.3283, "B5": 0.3407, "B6": -0.7117, "B7": -0.4559},
    },
    "2020": {
        "sensor": "L8",
        "scaled": False,
        "bands": {
            "blue": "L8_SR_B2.tif",
            "green": "L8_SR_B3.tif",
            "red": "L8_SR_B4.tif",
            "nir": "L8_SR_B5.tif",
            "swir1": "L8_SR_B6.tif",
            "swir2": "L8_SR_B7.tif",
            "thermal": "L8_ST_B10.tif",
        },
        "tcw": {"B2": 0.1511, "B3": 0.1973, "B4": 0.3283, "B5": 0.3407, "B6": -0.7117, "B7": -0.4559},
    },
    "2025": {
        "sensor": "L8",
        "scaled": False,
        "thermal_scaled": False,
        "bands": {
            "blue": "L8_SR_B2.tif",
            "green": "L8_SR_B3.tif",
            "red": "L8_SR_B4.tif",
            "nir": "L8_SR_B5.tif",
            "swir1": "L8_SR_B6.tif",
            "swir2": "L8_SR_B7.tif",
            "thermal": "L8_ST_B10.tif",
        },
        "tcw": {"B2": 0.1511, "B3": 0.1973, "B4": 0.3283, "B5": 0.3407, "B6": -0.7117, "B7": -0.4559},
    },
}


def load_band(year_dir, filename, scaled=False, scale=1.0, offset=0.0):
    path = os.path.join(year_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Band not found: {path}")
    ras = arcpy.sa.Raster(path)
    if scaled:
        ras = ras * scale + offset
    return ras


def get_qa_path(year_dir, sensor, year):
    if sensor == "L7":
        fn = "L7_QA_PIXEL.tif"
    elif sensor == "L8":
        if year == "2015" or year == "2020":
            fn = "L8_BQA.tif"
        else:
            fn = "L8_QA_PIXEL.tif"
    else:
        return None
    p = os.path.join(year_dir, fn)
    return p if os.path.exists(p) else None


def apply_qa_mask(ras, qa_ras, year, sensor):
    """用 QA_PIXEL/BQA 掩膜去除 fill/cloud/shadow/cirrus/snow"""
    if sensor == "L8" and (year == "2015" or year == "2020"):
        # Collection 1 BQA：只去除高置信度云/阴影
        # bits 4-5 = cloud confidence (3=high); bits 2-3 = shadow confidence (3=high)
        # 用整数除法实现右移
        cloud_conf = arcpy.sa.BitwiseAnd(qa_ras / 16, 3)
        shadow_conf = arcpy.sa.BitwiseAnd(qa_ras / 4, 3)
        return arcpy.sa.SetNull((cloud_conf == 3) | (shadow_conf == 3), ras)
    else:
        # Collection 2 QA_PIXEL
        return arcpy.sa.SetNull(arcpy.sa.BitwiseAnd(qa_ras, 0b00111111) != 0, ras)


def mask_invalid_refl(ras):
    """去除反射率中的异常值（<0 或 >1.5）"""
    return arcpy.sa.SetNull((ras < 0) | (ras > 1.5), ras)


def mask_invalid_temp(ras):
    """去除温度异常值"""
    return arcpy.sa.SetNull((ras < -50) | (ras > 80), ras)


def calculate_evi(bands):
    blue = mask_invalid_refl(bands["blue"])
    red = mask_invalid_refl(bands["red"])
    nir = mask_invalid_refl(bands["nir"])
    den = nir + 6.0 * red - 7.5 * blue + 1.0
    evi = safe_divide(2.5 * (nir - red), den)
    evi = arcpy.sa.Con(evi > 1, 1, arcpy.sa.Con(evi < -1, -1, evi))
    return evi


def calculate_wet(sensor, bands, tcw_coef):
    blue = mask_invalid_refl(bands["blue"])
    green = mask_invalid_refl(bands["green"])
    red = mask_invalid_refl(bands["red"])
    nir = mask_invalid_refl(bands["nir"])
    swir1 = mask_invalid_refl(bands["swir1"])
    swir2 = mask_invalid_refl(bands["swir2"])

    if sensor in ("L5", "L7"):
        wet = (tcw_coef["B1"] * blue + tcw_coef["B2"] * green + tcw_coef["B3"] * red +
               tcw_coef["B4"] * nir + tcw_coef["B5"] * swir1 + tcw_coef["B7"] * swir2)
    else:
        wet = (tcw_coef["B2"] * blue + tcw_coef["B3"] * green + tcw_coef["B4"] * red +
               tcw_coef["B5"] * nir + tcw_coef["B6"] * swir1 + tcw_coef["B7"] * swir2)
    return wet


def calculate_mndwi(bands):
    green = mask_invalid_refl(bands["green"])
    swir1 = mask_invalid_refl(bands["swir1"])
    mndwi = safe_divide(green - swir1, green + swir1)
    mndwi = arcpy.sa.Con(mndwi > 1, 1, arcpy.sa.Con(mndwi < -1, -1, mndwi))
    return mndwi


def calculate_ibi(bands):
    green = mask_invalid_refl(bands["green"])
    red = mask_invalid_refl(bands["red"])
    nir = mask_invalid_refl(bands["nir"])
    swir1 = mask_invalid_refl(bands["swir1"])

    bi = safe_divide(2.0 * swir1, swir1 + nir)
    si = (safe_divide(nir, nir + red) + safe_divide(green, green + swir1)) / 2.0
    ibi = safe_divide(bi - si, bi + si)
    ibi = arcpy.sa.Con(ibi > 1, 1, arcpy.sa.Con(ibi < -1, -1, ibi))
    return ibi


def calculate_lst(sensor, thermal_ras, scaled=False):
    if scaled:
        lst = thermal_ras * ST_SCALE + ST_OFFSET - 273.15
    else:
        lst = thermal_ras
    return mask_invalid_temp(lst)


def process_year(year):
    cfg = SENSOR_CONFIG[year]
    year_in = os.path.join(PREPROCESS_DIR, year)
    year_out = os.path.join(OUT_DIR, year)
    os.makedirs(year_out, exist_ok=True)

    print(f"\n[{year}] Loading bands for {cfg['sensor']} ...")
    bands = {}
    for name, filename in cfg["bands"].items():
        if name == "thermal":
            bands[name] = load_band(year_in, filename, scaled=False)
        else:
            bands[name] = load_band(year_in, filename, scaled=cfg["scaled"],
                                    scale=SR_SCALE, offset=SR_OFFSET)
        print(f"  {name}: {filename}")

    # QA 掩膜
    qa_path = get_qa_path(year_in, cfg["sensor"], year)
    qa_ras = arcpy.sa.Raster(qa_path) if qa_path else None
    if qa_ras is not None:
        print(f"[{year}] QA mask loaded")

    # EVI
    print(f"[{year}] Calculating EVI ...")
    evi = calculate_evi(bands)
    if qa_ras is not None:
        evi = apply_qa_mask(evi, qa_ras, year, cfg["sensor"])
    safe_save(evi, os.path.join(year_out, "EVI.tif"))

    # WET
    print(f"[{year}] Calculating WET ...")
    wet = calculate_wet(cfg["sensor"], bands, cfg["tcw"])
    if qa_ras is not None:
        wet = apply_qa_mask(wet, qa_ras, year, cfg["sensor"])
    safe_save(wet, os.path.join(year_out, "WET.tif"))

    # MNDWI
    print(f"[{year}] Calculating MNDWI ...")
    mndwi = calculate_mndwi(bands)
    if qa_ras is not None:
        mndwi = apply_qa_mask(mndwi, qa_ras, year, cfg["sensor"])
    safe_save(mndwi, os.path.join(year_out, "MNDWI.tif"))

    # IBI
    print(f"[{year}] Calculating IBI ...")
    ibi = calculate_ibi(bands)
    if qa_ras is not None:
        ibi = apply_qa_mask(ibi, qa_ras, year, cfg["sensor"])
    safe_save(ibi, os.path.join(year_out, "IBI.tif"))

    # LST
    if "thermal" in cfg["bands"]:
        print(f"[{year}] Calculating LST ...")
        thermal_scaled = cfg.get("thermal_scaled", cfg["scaled"])
        lst = calculate_lst(cfg["sensor"], bands["thermal"], scaled=thermal_scaled)
        if qa_ras is not None:
            lst = apply_qa_mask(lst, qa_ras, year, cfg["sensor"])
        safe_save(lst, os.path.join(year_out, "LST.tif"))
    else:
        print(f"[{year}] No thermal band, skipping LST")

    print(f"[{year}] Indicators saved to {year_out}")


def main():
    for year in ["2005", "2010", "2015", "2020", "2025"]:
        process_year(year)
    print("\nAll indicator calculations finished.")


if __name__ == "__main__":
    main()
