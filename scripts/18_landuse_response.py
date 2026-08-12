# -*- coding: utf-8 -*-
"""
2025 土地利用生态响应分析
- 输入：E:\\05paper\\04RS\\rs_data\\data_landuse\\landuse.tif（三调 DLBM，5m，EPSG:4525 带带号37）
       05_pca_rsei_new/2025/RSEI0.tif、07_ml_rsei/2025/ML_RSEI.tif
- 处理：
  1. 重采样 5m->30m（MAJORITY，snap 到 RSEI 网格），裁剪到研究区
  2. DLBM 归并为核心地类：耕地/园地/林地/草地/建设用地/水域及水利设施/未利用地
  3. 分区统计：各地类 RSEI 均值/标准差、等级结构
- 输出：10_landuse_response/
"""
import arcpy
import os
import numpy as np
import pandas as pd

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
OUT_DIR = os.path.join(BASE_DIR, "10_landuse_response")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
LULC_PATH = r"E:\05paper\04RS\rs_data\data_landuse\landuse.tif"
PCA_RSEI = os.path.join(BASE_DIR, "05_pca_rsei_new", "2025", "RSEI0.tif")
ML_RSEI = os.path.join(BASE_DIR, "07_ml_rsei", "2025", "ML_RSEI.tif")
SNAP_RASTER = os.path.join(BASE_DIR, "03_indicators_new", "2005", "EVI.tif")
NODATA_VALUE = -9999

# DLBM（三调工作分类）-> 归并地类
DLBM_MAP = {
    "耕地": ["0101", "0102", "0103"],
    "园地": ["0201", "0201K", "0202", "0203", "0204", "0204K"],
    "林地": ["0301", "0302", "0305", "0307"],
    "草地": ["0401", "0402", "0403", "0404"],
    "建设用地": ["05H1", "0508", "0601", "0602", "0701", "0702",
               "08H1", "08H2", "0809", "0810", "0810A", "09",
               "1002", "1003", "1004", "1005", "1006", "1008", "1009", "1201"],
    "水域及水利设施用地": ["1101", "1103", "1104", "1104A", "1104K",
                     "1106", "1107", "1107A", "1109"],
    "未利用地": ["1202", "1206", "1207"],
}
CLASS_IDS = {name: i + 1 for i, name in enumerate(DLBM_MAP)}
CELL_AREA_KM2 = 30 * 30 / 1e6

LEVEL_NAMES = {1: "差", 2: "较差", 3: "中", 4: "良", 5: "优"}
LEVEL_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def safe_save(ras, out_path, dtype="8_BIT_UNSIGNED"):
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
    ras_fixed.save(temp_path)
    arcpy.management.DefineProjection(temp_path, arcpy.SpatialReference(4525))
    arcpy.management.CopyRaster(temp_path, out_path, pixel_type=dtype, format="TIFF")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    return out_path


def resample_landuse():
    """5m -> 30m 众数重采样 + 研究区裁剪（保留原始 Value 编码）"""
    print("[1] Resample landuse 5m -> 30m ...")
    raw30 = os.path.join(OUT_DIR, "landuse_30m_raw.tif")
    arcpy.env.snapRaster = SNAP_RASTER
    arcpy.env.extent = SNAP_RASTER
    arcpy.management.Resample(LULC_PATH, raw30, "30 30", "MAJORITY")
    clipped = arcpy.sa.ExtractByMask(raw30, SHP_PATH)
    out = os.path.join(OUT_DIR, "landuse_30m_raw_clip.tif")
    safe_save(clipped, out)
    arcpy.management.Delete(raw30)
    r = arcpy.Raster(out)
    print(f"  {r.width}x{r.height}, SR={r.spatialReference.factoryCode}")
    return out


def aggregate_classes(raw30_path):
    """按 DLBM 归并为核心地类"""
    print("[2] Aggregate DLBM -> core classes ...")
    # 读 VAT：Value -> DLBM
    value2dlbm = {}
    for row in arcpy.da.SearchCursor(LULC_PATH, ["Value", "DLBM"]):
        value2dlbm[int(row[0])] = str(row[1])

    dlbm2cls = {}
    for name, codes in DLBM_MAP.items():
        for c in codes:
            dlbm2cls[c] = CLASS_IDS[name]

    value2cls = {v: dlbm2cls.get(dlbm, 0) for v, dlbm in value2dlbm.items()}

    arr = arcpy.RasterToNumPyArray(raw30_path, nodata_to_value=127)
    out = np.zeros(arr.shape, dtype=np.uint8)
    for v, cls in value2cls.items():
        out[arr == v] = cls
    # 127 / 未映射 -> 0 (NoData 由后续掩膜处理)
    ref = arcpy.Raster(SNAP_RASTER)
    ras = arcpy.NumPyArrayToRaster(out.astype(np.float32), ref.extent.lowerLeft,
                                   ref.meanCellWidth, ref.meanCellHeight, 255)
    # 与研究区边界再裁一次
    ras = arcpy.sa.ExtractByMask(ras, SHP_PATH)
    out_path = os.path.join(OUT_DIR, "LULC_2025.tif")
    safe_save(ras, out_path)
    return out_path


def zonal_stats(lulc_path):
    """各地类 RSEI 均值/标准差 + 等级结构"""
    print("[3] Zonal statistics ...")
    lulc = arcpy.RasterToNumPyArray(lulc_path, nodata_to_value=255)
    pca = arcpy.RasterToNumPyArray(PCA_RSEI, nodata_to_value=NODATA_VALUE).astype(np.float64)
    ml = arcpy.RasterToNumPyArray(ML_RSEI, nodata_to_value=NODATA_VALUE).astype(np.float64)

    id2name = {v: k for k, v in CLASS_IDS.items()}
    recs = []
    level_recs = []
    for cls_id, name in sorted(id2name.items(), key=lambda x: x[0]):
        mask_cls = lulc == cls_id
        n_total = int(np.sum(mask_cls))
        for label, rsei in [("PCA", pca), ("ML", ml)]:
            m = mask_cls & (rsei != NODATA_VALUE)
            v = rsei[m]
            if len(v) == 0:
                continue
            recs.append({
                "Class": name, "Source": label, "Pixels": int(len(v)),
                "Area_km2": n_total * CELL_AREA_KM2,
                "RSEI_mean": float(v.mean()), "RSEI_std": float(v.std()),
                "RSEI_min": float(v.min()), "RSEI_max": float(v.max()),
            })
            if label == "PCA":
                clipped = np.clip(v, 0, 1)
                lv = np.digitize(clipped, LEVEL_EDGES[1:-1], right=False) + 1
                for k in range(1, 6):
                    level_recs.append({
                        "Class": name, "Level": LEVEL_NAMES[k],
                        "Pct": float(np.sum(lv == k) / len(v) * 100),
                    })
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT_DIR, "landuse_rsei_zonal_stats.csv"),
              index=False, encoding="utf-8-sig")
    df_lv = pd.DataFrame(level_recs)
    df_lv.to_csv(os.path.join(OUT_DIR, "landuse_rsei_level_structure.csv"),
                 index=False, encoding="utf-8-sig")
    return df, df_lv


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw30 = resample_landuse()
    lulc = aggregate_classes(raw30)
    df, df_lv = zonal_stats(lulc)
    print("\n各地类 RSEI 分区统计：")
    print(df.pivot_table(index="Class", columns="Source",
                         values="RSEI_mean").round(4).to_string())
    print("\n面积：")
    print(df[df.Source == "PCA"][["Class", "Area_km2"]].to_string(index=False))
    print("\n等级结构（PCA，%）：")
    print(df_lv.pivot_table(index="Class", columns="Level",
                            values="Pct").round(2).to_string())
    print("\n土地利用生态响应分析完成。")


if __name__ == "__main__":
    main()
