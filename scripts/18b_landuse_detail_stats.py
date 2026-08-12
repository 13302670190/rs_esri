# -*- coding: utf-8 -*-
"""
按细类（DLBM 编码）统计 2025 RSEI
- 输入：10_landuse_response/landuse_30m_raw_clip.tif（30m 原始编码）
       dlbm_code_mapping.csv（编码-名称-归并对照）
       05_pca_rsei_new/2025/RSEI0.tif、07_ml_rsei/2025/ML_RSEI.tif
- 输出：10_landuse_response/landuse_rsei_zonal_stats_detail.csv
"""
import arcpy
import os
import numpy as np
import pandas as pd

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
OUT_DIR = os.path.join(BASE_DIR, "10_landuse_response")
RAW30 = os.path.join(OUT_DIR, "landuse_30m_raw_clip.tif")
PCA_RSEI = os.path.join(BASE_DIR, "05_pca_rsei_new", "2025", "RSEI0.tif")
ML_RSEI = os.path.join(BASE_DIR, "07_ml_rsei", "2025", "ML_RSEI.tif")
NODATA_VALUE = -9999
CELL_AREA_KM2 = 30 * 30 / 1e6


def main():
    mapping = pd.read_csv(os.path.join(OUT_DIR, "dlbm_code_mapping.csv"),
                          dtype={"DLBM": str}, encoding="utf-8")
    # Value(栅格值) -> DLBM
    value2dlbm = {}
    for row in arcpy.da.SearchCursor(
            r"E:\05paper\04RS\rs_data\data_landuse\landuse.tif", ["Value", "DLBM"]):
        value2dlbm[int(row[0])] = str(row[1])

    lulc = arcpy.RasterToNumPyArray(RAW30, nodata_to_value=127)
    pca = arcpy.RasterToNumPyArray(PCA_RSEI, nodata_to_value=NODATA_VALUE).astype(np.float64)
    ml = arcpy.RasterToNumPyArray(ML_RSEI, nodata_to_value=NODATA_VALUE).astype(np.float64)

    dlbm2info = mapping.set_index("DLBM")[["地类名称", "归并地类"]].to_dict("index")

    recs = []
    for value, dlbm in sorted(value2dlbm.items(), key=lambda x: x[1]):
        if dlbm not in dlbm2info:
            continue
        mask_cls = lulc == value
        n = int(np.sum(mask_cls))
        if n == 0:
            continue
        rec = {"DLBM": dlbm,
               "地类名称": dlbm2info[dlbm]["地类名称"],
               "归并地类": dlbm2info[dlbm]["归并地类"],
               "Pixels": n, "Area_km2": n * CELL_AREA_KM2}
        for label, rsei in [("PCA", pca), ("ML", ml)]:
            v = rsei[mask_cls & (rsei != NODATA_VALUE)]
            rec[f"RSEI_{label}_mean"] = float(v.mean()) if len(v) else np.nan
            rec[f"RSEI_{label}_std"] = float(v.std()) if len(v) else np.nan
        recs.append(rec)

    df = pd.DataFrame(recs)
    out = os.path.join(OUT_DIR, "landuse_rsei_zonal_stats_detail.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    pd.set_option("display.unicode.east_asian_width", True)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
