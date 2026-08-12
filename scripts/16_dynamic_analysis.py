# -*- coding: utf-8 -*-
"""
生态质量动态分析
- 输入：05_pca_rsei_new/YYYY/RSEI0.tif（PCA-RSEI）、07_ml_rsei/YYYY/ML_RSEI.tif（ML-RSEI）
- 内容：
  1. RSEI 五级划分（差/较差/中/良/优，等间距 0.2）
  2. 各等级面积统计（逐年）
  3. 等级转移矩阵（相邻年份 + 2005→2025）
  4. 变化检测（ΔRSEI 分级）
  5. Theil-Sen 斜率 + Mann-Kendall 显著性检验（逐像元，5 期）
- 输出：08_dynamic_analysis/
"""
import arcpy
import os
import numpy as np
import pandas as pd
from scipy import stats

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
PCA_DIR = os.path.join(BASE_DIR, "05_pca_rsei_new")
ML_DIR = os.path.join(BASE_DIR, "07_ml_rsei")
OUT_DIR = os.path.join(BASE_DIR, "08_dynamic_analysis")
NODATA_VALUE = -9999
YEARS = ["2005", "2010", "2015", "2020", "2025"]
CELL_AREA_KM2 = 30 * 30 / 1e6  # 30m -> km2

LEVEL_NAMES = {1: "差", 2: "较差", 3: "中", 4: "良", 5: "优"}
LEVEL_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def safe_save(ras, out_path, dtype="32_BIT_FLOAT"):
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
    ras_fixed.save(temp_path)
    arcpy.management.DefineProjection(temp_path, arcpy.SpatialReference(4525))
    arcpy.management.SetRasterProperties(temp_path, nodata=f"1 {NODATA_VALUE}")
    arcpy.management.CopyRaster(temp_path, out_path, pixel_type=dtype, format="TIFF")
    arcpy.management.SetRasterProperties(out_path, nodata=f"1 {NODATA_VALUE}")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    return out_path


def load_rsei(source, year):
    if source == "pca":
        p = os.path.join(PCA_DIR, year, "RSEI0.tif")
    else:
        p = os.path.join(ML_DIR, year, "ML_RSEI.tif")
    arr = arcpy.RasterToNumPyArray(p, nodata_to_value=NODATA_VALUE).astype(np.float32)
    return arr


def classify_level(arr):
    """RSEI -> 1..5 级；NoData/越界 -> 0"""
    lvl = np.zeros(arr.shape, dtype=np.int8)
    valid = (arr != NODATA_VALUE) & (arr >= 0) & (arr <= 1)
    clipped = np.clip(arr, 0, 1)
    lvl[valid] = np.digitize(clipped[valid], LEVEL_EDGES[1:-1], right=False) + 1
    return lvl


def level_area_stats(levels_dict, source):
    """逐年各等级面积统计"""
    records = []
    for year in YEARS:
        lvl = levels_dict[year]
        total = np.sum(lvl > 0)
        for k in range(1, 6):
            n = np.sum(lvl == k)
            records.append({
                "Year": year, "Level": k, "LevelName": LEVEL_NAMES[k],
                "Pixels": int(n), "Area_km2": n * CELL_AREA_KM2,
                "Pct": n / total * 100 if total else 0,
            })
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT_DIR, f"{source}_level_area_stats.csv"),
              index=False, encoding="utf-8-sig")
    return df


def transition_matrix(lvl_a, lvl_b, year_a, year_b, source):
    """等级转移矩阵：a -> b"""
    both = (lvl_a > 0) & (lvl_b > 0)
    a = lvl_a[both].astype(int)
    b = lvl_b[both].astype(int)
    mat = np.zeros((5, 5), dtype=np.int64)
    for i in range(5):
        for j in range(5):
            mat[i, j] = np.sum((a == i + 1) & (b == j + 1))
    df = pd.DataFrame(
        mat,
        index=[f"{LEVEL_NAMES[i+1]}({year_a})" for i in range(5)],
        columns=[f"{LEVEL_NAMES[j+1]}({year_b})" for j in range(5)],
    )
    df_km2 = df * CELL_AREA_KM2
    out = os.path.join(OUT_DIR, f"{source}_transition_{year_a}_{year_b}.csv")
    df_km2.to_csv(out, encoding="utf-8-sig")
    return df_km2


def change_detection(rsei_dict, source):
    """ΔRSEI 分级变化检测（首尾年份 + 相邻年份）"""
    pairs = [("2005", "2025")]
    pairs += [(YEARS[i], YEARS[i + 1]) for i in range(len(YEARS) - 1)]
    summary = []
    ref = arcpy.Raster(os.path.join(PCA_DIR, "2005", "RSEI0.tif"))
    lower_left = ref.extent.lowerLeft
    cs = ref.meanCellWidth

    for ya, yb in pairs:
        a = rsei_dict[ya].astype(np.float64)
        b = rsei_dict[yb].astype(np.float64)
        both = (a != NODATA_VALUE) & (b != NODATA_VALUE)
        delta = np.full(a.shape, NODATA_VALUE, dtype=np.float32)
        delta[both] = (b - a)[both].astype(np.float32)

        # 分级：显著变差<=-0.15, 变差(-0.15,-0.05], 基本不变(-0.05,0.05), 变好[0.05,0.15), 显著变好>=0.15
        cls = np.zeros(a.shape, dtype=np.int8)
        cls[both & (delta <= -0.15)] = 1
        cls[both & (delta > -0.15) & (delta <= -0.05)] = 2
        cls[both & (delta > -0.05) & (delta < 0.05)] = 3
        cls[both & (delta >= 0.05) & (delta < 0.15)] = 4
        cls[both & (delta >= 0.15)] = 5

        out_tif = os.path.join(OUT_DIR, f"{source}_change_{ya}_{yb}.tif")
        ras = arcpy.NumPyArrayToRaster(cls.astype(np.float32), lower_left, cs, cs, NODATA_VALUE)
        safe_save(ras, out_tif)

        n = np.sum(both)
        names = {1: "显著变差", 2: "变差", 3: "基本不变", 4: "变好", 5: "显著变好"}
        for k in range(1, 6):
            cnt = int(np.sum(cls == k))
            summary.append({
                "Period": f"{ya}-{yb}", "ChangeClass": k, "Name": names[k],
                "Pixels": cnt, "Area_km2": cnt * CELL_AREA_KM2,
                "Pct": cnt / n * 100 if n else 0,
            })
        d = delta[both]
        summary.append({
            "Period": f"{ya}-{yb}", "ChangeClass": -1, "Name": "ΔRSEI均值",
            "Pixels": int(n), "Area_km2": float(d.mean()), "Pct": float(d.std()),
        })
    df = pd.DataFrame(summary)
    df.to_csv(os.path.join(OUT_DIR, f"{source}_change_summary.csv"),
              index=False, encoding="utf-8-sig")
    return df


def theil_sen_mk(rsei_dict, source):
    """逐像元 Theil-Sen + Mann-Kendall（仅 5 期均有效的像元）"""
    stack = np.stack([rsei_dict[y].astype(np.float64) for y in YEARS], axis=0)  # (5, rows, cols)
    valid_all = np.all(stack != NODATA_VALUE, axis=0)
    x = np.array([2005, 2010, 2015, 2020, 2025], dtype=np.float64)

    rows, cols = stack.shape[1], stack.shape[2]
    slope = np.full((rows, cols), NODATA_VALUE, dtype=np.float32)
    zscore = np.full((rows, cols), NODATA_VALUE, dtype=np.float32)
    trend_cls = np.zeros((rows, cols), dtype=np.int8)

    ys, xs_idx = np.where(valid_all)
    print(f"  {source}: {len(ys)} pixels valid in all 5 years")
    series = stack[:, ys, xs_idx].T  # (N, 5)

    # Theil-Sen：所有两两斜率的中位数
    slopes = []
    for i in range(5):
        for j in range(i + 1, 5):
            slopes.append((series[:, j] - series[:, i]) / (x[j] - x[i]))
    ts = np.median(np.stack(slopes, axis=1), axis=1)

    # Mann-Kendall
    n = 5
    S = np.zeros(len(ys))
    for i in range(n):
        for j in range(i + 1, n):
            S += np.sign(series[:, j] - series[:, i])
    # 无结数据近似：Var(S) = n(n-1)(2n+5)/18
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    Z = np.where(S > 0, (S - 1) / np.sqrt(var_s),
                 np.where(S < 0, (S + 1) / np.sqrt(var_s), 0.0))

    slope[ys, xs_idx] = ts.astype(np.float32)
    zscore[ys, xs_idx] = Z.astype(np.float32)

    # 分类：1=显著退化(Z<=-1.96 & slope<0), 2=轻微退化(slope<0),
    #       3=基本稳定(slope==0), 4=轻微改善(slope>0), 5=显著改善(Z>=1.96 & slope>0)
    sig = np.abs(Z) >= 1.96
    cls = np.full(len(ys), 3, dtype=np.int8)
    cls[(ts < 0) & ~sig] = 2
    cls[(ts < 0) & sig] = 1
    cls[(ts > 0) & ~sig] = 4
    cls[(ts > 0) & sig] = 5
    trend_cls[ys, xs_idx] = cls

    ref = arcpy.Raster(os.path.join(PCA_DIR, "2005", "RSEI0.tif"))
    lower_left = ref.extent.lowerLeft
    cs = ref.meanCellWidth
    safe_save(arcpy.NumPyArrayToRaster(slope, lower_left, cs, cs, NODATA_VALUE),
              os.path.join(OUT_DIR, f"{source}_theilsen_slope.tif"))
    safe_save(arcpy.NumPyArrayToRaster(zscore, lower_left, cs, cs, NODATA_VALUE),
              os.path.join(OUT_DIR, f"{source}_mk_zscore.tif"))
    safe_save(arcpy.NumPyArrayToRaster(trend_cls.astype(np.float32), lower_left, cs, cs, NODATA_VALUE),
              os.path.join(OUT_DIR, f"{source}_trend_class.tif"))

    names = {1: "显著退化", 2: "轻微退化", 3: "基本稳定", 4: "轻微改善", 5: "显著改善"}
    total = len(ys)
    recs = []
    for k in range(1, 6):
        cnt = int(np.sum(cls == k))
        recs.append({"TrendClass": k, "Name": names[k], "Pixels": cnt,
                     "Area_km2": cnt * CELL_AREA_KM2, "Pct": cnt / total * 100})
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT_DIR, f"{source}_trend_summary.csv"),
              index=False, encoding="utf-8-sig")
    return df


def rsei_mean_stats(rsei_dict, source):
    recs = []
    for year in YEARS:
        arr = rsei_dict[year]
        v = arr[arr != NODATA_VALUE]
        recs.append({"Year": year, "Mean": float(v.mean()), "Std": float(v.std()),
                     "Min": float(v.min()), "Max": float(v.max()),
                     "ValidPixels": int(v.size)})
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT_DIR, f"{source}_rsei_stats.csv"),
              index=False, encoding="utf-8-sig")
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for source in ["pca", "ml"]:
        print(f"\n===== {source.upper()} =====")
        rsei_dict = {y: load_rsei(source, y) for y in YEARS}
        print(rsei_mean_stats(rsei_dict, source).to_string(index=False))

        levels = {y: classify_level(rsei_dict[y]) for y in YEARS}
        df_area = level_area_stats(levels, source)
        print(df_area.pivot_table(index="Year", columns="LevelName",
                                  values="Pct").round(2).to_string())

        for i in range(len(YEARS) - 1):
            transition_matrix(levels[YEARS[i]], levels[YEARS[i + 1]],
                              YEARS[i], YEARS[i + 1], source)
        transition_matrix(levels["2005"], levels["2025"], "2005", "2025", source)

        print(change_detection(rsei_dict, source).to_string(index=False))
        print(theil_sen_mk(rsei_dict, source).to_string(index=False))

    print("\n动态分析完成。")


if __name__ == "__main__":
    main()
