# -*- coding: utf-8 -*-
"""
Geodetector 驱动因子分析
- 输入：07_ml_rsei/YYYY/training_samples.csv（row, col, RSEI0）+ 06_driving_factors_new/ 因子栅格
- 内容：
  1. 因子探测器：各因子 q 值与显著性（F 检验近似）
  2. 交互探测器：21 组因子对交互类型判定
- 输出：09_geodetector/
"""
import arcpy
import os
import itertools
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
DF_DIR = os.path.join(BASE_DIR, "06_driving_factors_new")
ML_DIR = os.path.join(BASE_DIR, "07_ml_rsei")
OUT_DIR = os.path.join(BASE_DIR, "09_geodetector")
NODATA_VALUE = -9999
YEARS = ["2005", "2010", "2015", "2020", "2025"]
N_STRATA = 6  # 分位数离散化层数

STATIC_FACTORS = {
    "DEM": "DEM.tif",
    "SLOPE": "SLOPE.tif",
    "ASPECT": "ASPECT.tif",
    "TAVG": "TAVG.tif",
    "PREC": "PREC.tif",
    "SQI": "SQI.tif",
}
FEATURE_NAMES = ["DEM", "SLOPE", "ASPECT", "TAVG", "PREC", "SQI", "NIGHT"]


def load_year_data(year):
    """读取样本点处的因子值与 RSEI0"""
    csv_path = os.path.join(ML_DIR, year, "training_samples.csv")
    df = pd.read_csv(csv_path)
    rows = df["row"].values.astype(int)
    cols = df["col"].values.astype(int)
    y = df["RSEI0"].values.astype(np.float64)

    X = {}
    for name in FEATURE_NAMES:
        fname = STATIC_FACTORS[name] if name in STATIC_FACTORS else f"NIGHT_{year}.tif"
        arr = arcpy.RasterToNumPyArray(os.path.join(DF_DIR, fname),
                                       nodata_to_value=NODATA_VALUE).astype(np.float32)
        v = arr[rows, cols].astype(np.float64)
        v[v == NODATA_VALUE] = np.nan
        X[name] = v

    valid = np.isfinite(y)
    for name in FEATURE_NAMES:
        valid &= np.isfinite(X[name])
    y = y[valid]
    X = {k: v[valid] for k, v in X.items()}
    return X, y


def discretize(v, n_strata=N_STRATA):
    """分位数离散化为 1..n_strata 层"""
    qs = np.quantile(v, np.linspace(0, 1, n_strata + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    qs = np.unique(qs)
    return np.digitize(v, qs[1:-1], right=False) + 1


def q_stat(y, strata):
    """q = 1 - Σ_h N_h σ²_h / (N σ²)"""
    n = len(y)
    var_total = np.var(y, ddof=0)
    if var_total == 0:
        return 0.0, 1
    ssw = 0.0
    for h in np.unique(strata):
        yh = y[strata == h]
        if len(yh) > 1:
            ssw += len(yh) * np.var(yh, ddof=0)
    q = 1 - ssw / (n * var_total)
    return max(q, 0.0), len(np.unique(strata))


def q_pvalue(q, n, n_strata):
    """F 近似检验"""
    if q >= 1 or n_strata < 2:
        return 0.0
    f = (n - n_strata) / (n_strata - 1) * q / (1 - q)
    return 1 - stats.f.cdf(f, n_strata - 1, n - n_strata)


def factor_detector(X, y, year):
    recs = []
    strata_dict = {}
    for name in FEATURE_NAMES:
        s = discretize(X[name])
        strata_dict[name] = s
        q, l = q_stat(y, s)
        p = q_pvalue(q, len(y), l)
        recs.append({"Year": year, "Factor": name, "q": q, "p": p,
                     "Significant": "Yes" if p < 0.05 else "No"})
    df = pd.DataFrame(recs).sort_values("q", ascending=False)
    df.to_csv(os.path.join(OUT_DIR, f"factor_detector_{year}.csv"),
              index=False, encoding="utf-8-sig")
    return df, strata_dict


def interaction_type(qa, qb, qab):
    if qab < min(qa, qb):
        return "非线性减弱"
    if qab < max(qa, qb):
        return "单因子非线性减弱"
    if qab > qa + qb:
        return "非线性增强"
    if abs(qab - (qa + qb)) < 1e-9:
        return "相互独立"
    return "双因子增强"


def interaction_detector(X, y, strata_dict, year):
    qs = {}
    for name in FEATURE_NAMES:
        qs[name], _ = q_stat(y, strata_dict[name])
    recs = []
    for a, b in itertools.combinations(FEATURE_NAMES, 2):
        combined = strata_dict[a] * 100 + strata_dict[b]
        qab, _ = q_stat(y, combined)
        recs.append({"Year": year, "FactorA": a, "FactorB": b,
                     "q(A)": qs[a], "q(B)": qs[b], "q(A∩B)": qab,
                     "Interaction": interaction_type(qs[a], qs[b], qab)})
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT_DIR, f"interaction_detector_{year}.csv"),
              index=False, encoding="utf-8-sig")
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_factor, all_inter = [], []
    for year in YEARS:
        print(f"\n===== {year} =====")
        X, y = load_year_data(year)
        print(f"  samples: {len(y)}")
        df_f, strata_dict = factor_detector(X, y, year)
        print(df_f.to_string(index=False))
        df_i = interaction_detector(X, y, strata_dict, year)
        top = df_i.sort_values("q(A∩B)", ascending=False).head(8)
        print(top.to_string(index=False))
        all_factor.append(df_f)
        all_inter.append(df_i)

    pd.concat(all_factor).to_csv(os.path.join(OUT_DIR, "factor_detector_all.csv"),
                                 index=False, encoding="utf-8-sig")
    pd.concat(all_inter).to_csv(os.path.join(OUT_DIR, "interaction_detector_all.csv"),
                                index=False, encoding="utf-8-sig")
    print("\nGeodetector 分析完成。")


if __name__ == "__main__":
    main()
