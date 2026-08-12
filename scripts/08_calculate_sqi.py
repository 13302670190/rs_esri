# -*- coding: utf-8 -*-
"""
土壤质量指数 SQI 计算
- 输入：土壤类型、土壤质地、有机质、耕作层厚度
- 方法：四项指标评分/归一化后，用熵权法确定权重，加权求和得到 SQI
- 输出：04_sqi/SQI.tif
"""
import arcpy
import os
import glob
import numpy as np

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
SOIL_DIR = r"E:\05paper\04RS\rs_data\soil_data"
OUT_DIR = os.path.join(BASE_DIR, "04_sqi")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
TARGET_SR = arcpy.SpatialReference(4525)
NODATA_VALUE = -9999
SNAP_RASTER = os.path.join(BASE_DIR, "02_preprocess", "2004", "L5_SR_B1.tif")

# 土壤类型名称 -> 评分（0-1）
SOIL_TYPE_NAMES = {
    1: "",
    2: "均黏壤灰潮土",
    3: "薄腐薄层砂泥",
    4: "壤质中层砂泥",
    5: "均黏质灰潮土",
    6: "均壤质灰潮土",
    7: "壤质中层麻砂",
    8: "均砂壤灰潮土",
    9: "薄腐厚层砂泥",
    10: "砂体黏灰潮土",
    11: "薄腐薄层麻砂",
    12: "薄腐厚层麻砂",
    13: "中腐厚层麻砂",
    14: "薄腐中层麻砂",
    15: "壤质厚层麻砂",
    16: "砂壤厚层麻砂",
    17: "厚腐薄层麻砂",
    18: "厚腐厚层麻砂",
    19: "厚腐中层麻砂",
    20: "壤质厚层砂泥",
    21: "薄腐中层砂泥",
    22: "厚腐薄层砂泥",
    23: "厚腐厚层砂泥",
    24: "厚腐中层砂泥",
    25: "中腐厚层砂泥",
    26: "麻砂质酸性粗",
    27: "砂泥质酸性粗",
    28: "薄腐薄层麻砂",
    29: "薄腐厚层麻砂",
    30: "薄腐中层麻砂",
    31: "厚腐薄层麻砂",
    32: "砂壤厚层麻砂",
    33: "薄腐薄层砂泥",
    34: "薄腐中层砂泥",
    35: "厚腐薄层砂泥",
    36: "厚腐中层砂泥",
    37: "薄腐薄层麻砂",
    38: "厚腐薄层麻砂",
    39: "薄腐薄层砂泥",
    40: "运移扰动土",
    41: "薄层壤质山地",
    42: "薄腐薄层灰泥",
    43: "薄腐厚层灰泥",
    44: "厚腐厚层灰泥",
    45: "黏质厚层灰泥",
    46: "壤质厚层灰泥",
    47: "麻砂质酸性石",
    48: "均黏质青潮泥",
    49: "均壤质砂泥田",
    50: "均壤质青潮泥",
    51: "均黏质青潮泥",
    52: "均黏壤渗灰泥",
    53: "均壤质渗灰泥",
    54: "均黏壤渗麻砂",
    55: "均壤质渗麻砂",
    56: "均黏质渗麻砂",
    57: "均黏质渗砂泥",
    58: "壤底黏渗砂泥",
    59: "均黏壤潮泥砂",
    60: "壤体黏渗砂泥",
    61: "均壤质紫泥田",
    62: "砂壤体黏渗砂",
    63: "均黏壤浅麻砂",
    64: "均砂壤浅麻砂",
    65: "均砂壤浅砂泥",
    66: "均壤质浅麻砂",
    67: "均黏质浅砂泥",
    68: "均壤质浅砂泥",
    69: "壤体砂潮泥砂",
    70: "均壤质渗砂泥",
    71: "均黏壤浅紫泥",
    72: "均壤质浅紫泥",
    73: "均黏质潮泥砂",
    74: "均壤质潮泥砂",
    75: "均砂壤潮泥砂",
    76: "黏壤体砂壤潮",
    77: "黏夹壤潮泥砂",
    78: "黏夹砂壤潮泥",
    79: "深潜均黏壤潮",
    80: "壤底砂潮泥砂",
    81: "壤体黏潮泥砂",
    82: "砂壤夹黏壤潮",
    83: "砂体黏潮泥砂",
    84: "砂体黏壤潮泥",
    85: "深潜均黏质潮",
    86: "深潜黏夹砂潮",
    87: "深潜砂壤体黏",
    88: "均黏壤潮泥田",
    89: "均黏质潮泥田",
    90: "均壤质麻砂泥",
    91: "黏壤体砂壤渗",
    92: "壤体黏砂泥田",
    93: "均砂壤潮泥田",
    94: "砂壤体黏壤砂",
    95: "均黏壤紫泥田",
    96: "厚层黏质酸性",
    97: "厚层壤质酸性",
    98: "均黏壤渗砂泥",
}

# 土壤质地评分
SOIL_TEXTURE_SCORES = {
    1: 0.40,  # 砂土及砂壤土
    2: 0.50,  # 砂壤
    3: 1.00,  # 壤土
    4: 0.90,  # 粉壤
    5: 0.60,  # 砂黏壤
    6: 0.75,  # 黏壤
    7: 0.70,  # 粉黏壤
    8: 0.55,  # 砂黏土
    9: 0.65,  # 壤黏土
    10: 0.60, # 粉黏土
    11: 0.45, # 黏土
    12: 0.30, # 重黏土
}


def score_soil_type_by_name(name):
    """根据土壤类型名称关键词评分"""
    if not name or name.strip() == "":
        return np.nan
    score = 0.5
    # 土地类型加分
    if "田" in name:
        score += 0.25
    if "潮土" in name or "潮泥" in name or "青潮泥" in name:
        score += 0.15
    if "灰潮土" in name or "灰泥" in name:
        score += 0.10
    # 低质量类型减分
    if "山地" in name or "石质" in name or "酸性粗" in name or "酸性石" in name or "扰动土" in name:
        score -= 0.30
    # 腐殖质厚度
    if "厚腐" in name:
        score += 0.10
    elif "中腐" in name:
        score += 0.05
    elif "薄腐" in name:
        score += 0.00
    # 土层厚度
    if "厚层" in name:
        score += 0.10
    elif "中层" in name:
        score += 0.05
    elif "薄层" in name:
        score += 0.00
    # 质地（壤质最优）
    if "壤质" in name or "壤" in name:
        score += 0.05
    if "黏质" in name:
        score += 0.00
    if "砂" in name and "砂泥" not in name:
        score -= 0.05
    return max(0.0, min(1.0, score))


def build_soil_type_score_dict():
    scores = {}
    for code, name in SOIL_TYPE_NAMES.items():
        if code == 1:
            scores[code] = np.nan
        else:
            scores[code] = score_soil_type_by_name(name)
    return scores


def preprocess_soil_raster(in_path, out_path, resampling="BILINEAR"):
    """重投影土壤栅格到 EPSG:4525 并裁剪到研究区"""
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_proj = out_path.replace(".tif", "_proj.tif")
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)

    # 设置 snap raster 保证与遥感数据网格对齐
    arcpy.env.snapRaster = SNAP_RASTER
    arcpy.management.ProjectRaster(in_path, temp_proj, TARGET_SR, resampling, "30 30")
    out_extract = arcpy.sa.ExtractByMask(temp_proj, SHP_PATH)
    out_extract.save(out_path)
    if os.path.exists(temp_proj):
        arcpy.management.Delete(temp_proj)
    return out_path


def save_with_nodata(ras, out_path, dtype="32_BIT_FLOAT"):
    """保存栅格并设置 NoData"""
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp):
        arcpy.management.Delete(temp)
    # 将内部 NoData 转换为 -9999
    ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
    ras_fixed.save(temp)
    arcpy.management.SetRasterProperties(temp, nodata=f"1 {NODATA_VALUE}")
    arcpy.management.CopyRaster(temp, out_path, pixel_type=dtype, format="TIFF")
    arcpy.management.SetRasterProperties(out_path, nodata=f"1 {NODATA_VALUE}")
    if os.path.exists(temp):
        arcpy.management.Delete(temp)
    return out_path


def reclassify_by_dict(in_ras, score_dict, out_path, default_nan=True):
    """用 numpy 根据字典重分类栅格"""
    r = arcpy.sa.Raster(in_ras)
    desc = arcpy.Describe(in_ras)
    lower_left = desc.extent.lowerLeft
    cell_size = r.meanCellWidth
    nodata = r.noDataValue if r.noDataValue is not None else NODATA_VALUE

    arr = arcpy.RasterToNumPyArray(in_ras, nodata_to_value=NODATA_VALUE)
    out_arr = np.full(arr.shape, NODATA_VALUE, dtype=np.float32)

    for code, score in score_dict.items():
        if np.isnan(score):
            out_arr[arr == code] = NODATA_VALUE
        else:
            out_arr[arr == code] = score

    # 原始 NoData
    out_arr[arr == NODATA_VALUE] = NODATA_VALUE

    out_ras = arcpy.NumPyArrayToRaster(out_arr, lower_left, cell_size, cell_size, NODATA_VALUE)
    save_with_nodata(out_ras, out_path)
    return out_path


def reclassify_soil_type(in_ras, score_dict, out_path):
    """土壤类型重分类为评分"""
    reclassify_by_dict(in_ras, score_dict, out_path)
    return out_path


def reclassify_soil_texture(in_ras, out_path):
    """土壤质地重分类为评分"""
    reclassify_by_dict(in_ras, SOIL_TEXTURE_SCORES, out_path)
    return out_path


def normalize_continuous(in_ras, out_path, cap_min=None, cap_max=None):
    """连续变量截断后 min-max 归一化"""
    ras = arcpy.sa.Raster(in_ras)
    if cap_min is not None and cap_max is not None:
        ras = arcpy.sa.Con(ras < cap_min, cap_min, arcpy.sa.Con(ras > cap_max, cap_max, ras))
    min_v = float(ras.minimum)
    max_v = float(ras.maximum)
    if max_v - min_v == 0:
        norm = ras * 0
    else:
        norm = (ras - min_v) / (max_v - min_v)
    save_with_nodata(norm, out_path)
    return out_path


def entropy_weights(arrays):
    """
    熵权法计算权重
    arrays: list of 1D numpy arrays，已归一化到 [0,1]，已排除 NoData
    返回：weights list
    """
    n = len(arrays[0])
    weights = []
    for arr in arrays:
        # 避免 log(0)，将 0 替换为极小值
        p = arr / arr.sum()
        p = np.where(p == 0, 1e-10, p)
        k = 1.0 / np.log(n)
        e = -k * np.sum(p * np.log(p))
        d = 1 - e
        weights.append(d)
    weights = np.array(weights)
    weights = weights / weights.sum()
    return weights.tolist()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    arcpy.env.snapRaster = SNAP_RASTER

    print("=" * 60)
    print("SQI 计算流程")
    print("=" * 60)

    # 1. 预处理土壤栅格
    print("\n[1/6] 预处理土壤栅格（重投影+裁剪）...")
    soil_type_proj = preprocess_soil_raster(os.path.join(SOIL_DIR, "土壤类型.tif"), os.path.join(OUT_DIR, "soil_type_proj.tif"), "NEAREST")
    soil_texture_proj = preprocess_soil_raster(os.path.join(SOIL_DIR, "土壤质地.tif"), os.path.join(OUT_DIR, "soil_texture_proj.tif"), "NEAREST")
    soil_om_proj = preprocess_soil_raster(os.path.join(SOIL_DIR, "有机质.tif"), os.path.join(OUT_DIR, "soil_om_proj.tif"), "BILINEAR")
    soil_depth_proj = preprocess_soil_raster(os.path.join(SOIL_DIR, "耕作层厚度.tif"), os.path.join(OUT_DIR, "soil_depth_proj.tif"), "BILINEAR")

    # 2. 土壤类型评分
    print("\n[2/6] 土壤类型评分...")
    type_score_dict = build_soil_type_score_dict()
    print("  部分类型评分示例：")
    for code in [2, 3, 9, 20, 41, 47, 61, 88]:
        print(f"    {code:2d} {SOIL_TYPE_NAMES[code]:12s} -> {type_score_dict[code]:.3f}")
    soil_type_score_path = reclassify_soil_type(soil_type_proj, type_score_dict, os.path.join(OUT_DIR, "soil_type_score.tif"))

    # 3. 土壤质地评分
    print("\n[3/6] 土壤质地评分...")
    soil_texture_score_path = reclassify_soil_texture(soil_texture_proj, os.path.join(OUT_DIR, "soil_texture_score.tif"))

    # 4. 有机质与耕作层厚度归一化
    print("\n[4/6] 有机质与耕作层厚度归一化...")
    soil_om_norm_path = normalize_continuous(soil_om_proj, os.path.join(OUT_DIR, "soil_om_norm.tif"), cap_min=0, cap_max=60)
    soil_depth_norm_path = normalize_continuous(soil_depth_proj, os.path.join(OUT_DIR, "soil_depth_norm.tif"), cap_min=0, cap_max=30)

    # 5. 熵权法计算权重
    print("\n[5/6] 熵权法计算权重...")
    type_arr = arcpy.RasterToNumPyArray(soil_type_score_path, nodata_to_value=np.nan)
    texture_arr = arcpy.RasterToNumPyArray(soil_texture_score_path, nodata_to_value=np.nan)
    om_arr = arcpy.RasterToNumPyArray(soil_om_norm_path, nodata_to_value=np.nan)
    depth_arr = arcpy.RasterToNumPyArray(soil_depth_norm_path, nodata_to_value=np.nan)

    valid_mask = (~np.isnan(type_arr)) & (~np.isnan(texture_arr)) & (~np.isnan(om_arr)) & (~np.isnan(depth_arr))
    arrays = [
        type_arr[valid_mask],
        texture_arr[valid_mask],
        om_arr[valid_mask],
        depth_arr[valid_mask],
    ]
    weights = entropy_weights(arrays)
    labels = ["土壤类型", "土壤质地", "有机质", "耕作层厚度"]
    print("  熵权法权重：")
    for label, w in zip(labels, weights):
        print(f"    {label}: {w:.4f}")

    # 6. 计算 SQI
    print("\n[6/6] 计算 SQI...")
    type_ras = arcpy.sa.Raster(soil_type_score_path)
    texture_ras = arcpy.sa.Raster(soil_texture_score_path)
    om_ras = arcpy.sa.Raster(soil_om_norm_path)
    depth_ras = arcpy.sa.Raster(soil_depth_norm_path)

    sqi = (weights[0] * type_ras +
           weights[1] * texture_ras +
           weights[2] * om_ras +
           weights[3] * depth_ras)
    sqi_path = save_with_nodata(sqi, os.path.join(OUT_DIR, "SQI.tif"))

    # 统计
    sqi_arr = arcpy.RasterToNumPyArray(sqi_path, nodata_to_value=np.nan)
    valid = sqi_arr[~np.isnan(sqi_arr)]
    print(f"\nSQI 统计：")
    print(f"  有效像素：{valid.size/sqi_arr.size:.2%}")
    print(f"  最小值：{valid.min():.4f}")
    print(f"  最大值：{valid.max():.4f}")
    print(f"  均值：{valid.mean():.4f}")
    print(f"  标准差：{valid.std():.4f}")
    print(f"\nSQI 已保存至：{sqi_path}")


if __name__ == "__main__":
    main()
