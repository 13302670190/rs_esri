# -*- coding: utf-8 -*-
"""
ML-RSEI 建模
- 输入：PCA-RSEI 的 valid_pixels.csv（目标变量 RSEI0）、驱动因子栅格
- 输出：07_ml_rsei/ 下的训练好的模型、ML-RSEI 栅格、特征重要性、模型评估指标
"""
import arcpy
import os
import glob
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
PCA_DIR = os.path.join(BASE_DIR, "05_pca_rsei_new")
DF_DIR = os.path.join(BASE_DIR, "06_driving_factors_new")
OUT_DIR = os.path.join(BASE_DIR, "07_ml_rsei")
NODATA_VALUE = -9999

YEARS = ["2005", "2010", "2015", "2020", "2025"]

# 驱动因子文件名（静态 + 年份相关）
STATIC_FACTORS = {
    "DEM": "DEM.tif",
    "SLOPE": "SLOPE.tif",
    "ASPECT": "ASPECT.tif",
    "TAVG": "TAVG.tif",
    "PREC": "PREC.tif",
    "SQI": "SQI.tif",
}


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


def load_factor_array(path):
    """加载驱动因子栅格为 numpy 数组"""
    arr = arcpy.RasterToNumPyArray(path, nodata_to_value=NODATA_VALUE).astype(np.float32)
    return arr


def build_training_data(year, sample_ratio=0.1, random_state=42):
    """
    构建某年份的训练数据
    - 读取 valid_pixels.csv
    - 对每个有效像素，读取对应位置的驱动因子值
    - 按 sample_ratio 随机采样
    """
    print(f"\n[{year}] Building training data ...")
    csv_path = os.path.join(PCA_DIR, year, "valid_pixels.csv")
    df = pd.read_csv(csv_path)

    # 读取驱动因子栅格
    factor_arrays = {}
    for name, filename in STATIC_FACTORS.items():
        path = os.path.join(DF_DIR, filename)
        arr = load_factor_array(path)
        factor_arrays[name] = arr
        print(f"  Loaded {name}: shape {arr.shape}")

    # 年份相关的夜间灯光
    night_path = os.path.join(DF_DIR, f"NIGHT_{year}.tif")
    if os.path.exists(night_path):
        factor_arrays["NIGHT"] = load_factor_array(night_path)
        print(f"  Loaded NIGHT_{year}")
    else:
        print(f"  Warning: NIGHT_{year} not found")

    # 提取每个有效像素的驱动因子值
    rows = df["row"].values.astype(int)
    cols = df["col"].values.astype(int)

    feature_names = list(STATIC_FACTORS.keys())
    if "NIGHT" in factor_arrays:
        feature_names.append("NIGHT")

    X = np.zeros((len(df), len(feature_names)), dtype=np.float32)
    for i, name in enumerate(feature_names):
        arr = factor_arrays[name]
        vals = arr[rows, cols]
        # 无效值设为 NaN
        vals[vals == NODATA_VALUE] = np.nan
        X[:, i] = vals

    y = df["RSEI0"].values.astype(np.float32)

    # 删除任何含有 NaN 的样本
    valid_mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X = X[valid_mask]
    y = y[valid_mask]
    rows = rows[valid_mask]
    cols = cols[valid_mask]

    print(f"  Total valid pixels: {len(y)}")

    # 随机采样
    if sample_ratio < 1.0:
        n_samples = max(int(len(y) * sample_ratio), 1000)
        np.random.seed(random_state)
        idx = np.random.choice(len(y), size=n_samples, replace=False)
        X = X[idx]
        y = y[idx]
        rows = rows[idx]
        cols = cols[idx]
        print(f"  Sampled {n_samples} pixels for training")

    return X, y, feature_names, rows, cols


def train_model(X, y, feature_names):
    """训练随机森林模型，用 GridSearchCV 调参"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 标准化特征
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 随机森林（限制并行与参数网格，避免内存溢出）
    print("\n  Training Random Forest ...")
    param_grid = {
        "n_estimators": [200],
        "max_depth": [20, None],
        "min_samples_split": [2],
    }
    rf = RandomForestRegressor(random_state=42, n_jobs=2)
    grid = GridSearchCV(rf, param_grid, cv=3, scoring="r2", n_jobs=1)
    grid.fit(X_train_s, y_train)
    best_rf = grid.best_estimator_
    y_pred = best_rf.predict(X_test_s)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"  RF best params: {grid.best_params_}")
    print(f"  RF R2: {r2:.4f}, RMSE: {rmse:.4f}")

    # 梯度提升
    print("\n  Training Gradient Boosting ...")
    gb = GradientBoostingRegressor(random_state=42, n_estimators=200, max_depth=4, learning_rate=0.1)
    gb.fit(X_train_s, y_train)
    y_pred_gb = gb.predict(X_test_s)
    r2_gb = r2_score(y_test, y_pred_gb)
    rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
    print(f"  GB R2: {r2_gb:.4f}, RMSE: {rmse_gb:.4f}")

    # 选择表现更好的模型
    if r2_gb > r2:
        best_model = gb
        best_name = "GradientBoosting"
        best_r2 = r2_gb
        best_rmse = rmse_gb
    else:
        best_model = best_rf
        best_name = "RandomForest"
        best_r2 = r2
        best_rmse = rmse

    print(f"\n  Best model: {best_name} (R2={best_r2:.4f}, RMSE={best_rmse:.4f})")

    # 特征重要性
    importance = best_model.feature_importances_
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importance})
    imp_df = imp_df.sort_values("Importance", ascending=False)
    print("\n  Feature importance:")
    for _, row in imp_df.iterrows():
        print(f"    {row['Feature']}: {row['Importance']:.4f}")

    return best_model, best_name, best_r2, best_rmse, imp_df, scaler


def predict_raster(year, model, scaler, feature_names, out_path):
    """用训练好的模型预测全研究区栅格"""
    print(f"\n[{year}] Predicting full raster ...")
    r = arcpy.Raster(os.path.join(PCA_DIR, year, "RSEI0.tif"))
    rows, cols = r.height, r.width
    lower_left = r.extent.lowerLeft
    cell_size = r.meanCellWidth

    factor_arrays = {}
    for name, filename in STATIC_FACTORS.items():
        factor_arrays[name] = load_factor_array(os.path.join(DF_DIR, filename))
    night_path = os.path.join(DF_DIR, f"NIGHT_{year}.tif")
    if os.path.exists(night_path):
        factor_arrays["NIGHT"] = load_factor_array(night_path)

    X_full = np.zeros((rows * cols, len(feature_names)), dtype=np.float32)
    for i, name in enumerate(feature_names):
        arr = factor_arrays[name]
        X_full[:, i] = arr.ravel()

    valid_mask = np.all(np.isfinite(X_full), axis=1)
    X_valid = X_full[valid_mask]
    X_valid_s = scaler.transform(X_valid)
    y_pred = model.predict(X_valid_s)

    y_full = np.full(rows * cols, NODATA_VALUE, dtype=np.float32)
    y_full[valid_mask] = y_pred
    y_arr = y_full.reshape(rows, cols)

    pred_ras = arcpy.NumPyArrayToRaster(y_arr, lower_left, cell_size, cell_size, NODATA_VALUE)
    safe_save(pred_ras, out_path)
    print(f"  ML-RSEI saved: {out_path}")


def process_year(year):
    year_out = os.path.join(OUT_DIR, year)
    os.makedirs(year_out, exist_ok=True)

    X, y, feature_names, rows, cols = build_training_data(year, sample_ratio=0.1)
    model, model_name, r2, rmse, imp_df, scaler = train_model(X, y, feature_names)

    # 保存模型和 scaler
    joblib.dump(model, os.path.join(year_out, "ml_model.pkl"))
    joblib.dump(scaler, os.path.join(year_out, "scaler.pkl"))
    imp_df.to_csv(os.path.join(year_out, "feature_importance.csv"), index=False, encoding="utf-8-sig")

    # 保存评估指标
    metrics = pd.DataFrame({
        "Model": [model_name],
        "R2": [r2],
        "RMSE": [rmse],
    })
    metrics.to_csv(os.path.join(year_out, "metrics.csv"), index=False, encoding="utf-8-sig")

    # 保存训练样本索引和预测（用于 Geodetector）
    sample_df = pd.DataFrame({
        "row": rows,
        "col": cols,
        "RSEI0": y,
    })
    sample_df.to_csv(os.path.join(year_out, "training_samples.csv"), index=False, encoding="utf-8-sig")

    # 预测全栅格
    predict_raster(year, model, scaler, feature_names, os.path.join(year_out, "ML_RSEI.tif"))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 60)
    print("ML-RSEI 建模")
    print("=" * 60)
    for year in YEARS:
        done_file = os.path.join(OUT_DIR, year, "ML_RSEI.tif")
        if os.path.exists(done_file):
            print(f"\n[{year}] already done, skip.")
            continue
        process_year(year)
    print("\n所有年份 ML-RSEI 建模完成。")


if __name__ == "__main__":
    main()
