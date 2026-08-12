# -*- coding: utf-8 -*-
"""
研究报告图件生成
输出：figures/*.png（300 dpi，中文标注）
"""
import arcpy
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

BASE = r"E:\05paper\04RS\RSEI_project"
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)
NODATA = -9999
YEARS = ["2005", "2010", "2015", "2020", "2025"]


def load(path):
    arr = arcpy.RasterToNumPyArray(path, nodata_to_value=NODATA).astype(np.float64)
    return np.where(arr == NODATA, np.nan, arr)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ---------- 图1 研究区 DEM ----------
dem = load(os.path.join(BASE, "06_driving_factors_new", "DEM.tif"))
fig, ax = plt.subplots(figsize=(7, 8))
im = ax.imshow(dem, cmap="terrain")
ax.set_title("封开县数字高程模型（DEM）", fontsize=14)
cb = fig.colorbar(im, ax=ax, shrink=0.7, label="高程 (m)")
ax.set_xlabel("列"); ax.set_ylabel("行")
save(fig, "fig01_研究区DEM.png")

# ---------- 图2 五期 PCA-RSEI 空间分布 ----------
fig, axes = plt.subplots(2, 3, figsize=(16, 12))
for i, y in enumerate(YEARS):
    ax = axes.flat[i]
    r = load(os.path.join(BASE, "05_pca_rsei_new", y, "RSEI0.tif"))
    im = ax.imshow(r, cmap="RdYlGn", vmin=0, vmax=1)
    v = r[~np.isnan(r)]
    ax.set_title(f"{y} 年（均值 {v.mean():.3f}）", fontsize=13)
    ax.axis("off")
axes.flat[5].axis("off")
fig.suptitle("2005—2025 年封开县 PCA-RSEI 空间分布", fontsize=16)
fig.colorbar(im, ax=axes, shrink=0.6, label="RSEI", location="right")
save(fig, "fig02_PCA-RSEI空间分布.png")

# ---------- 图3 RSEI 均值变化 ----------
pca_stats = pd.read_csv(os.path.join(BASE, "08_dynamic_analysis", "pca_rsei_stats.csv"))
ml_stats = pd.read_csv(os.path.join(BASE, "08_dynamic_analysis", "ml_rsei_stats.csv"))
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(YEARS, pca_stats["Mean"], "o-", lw=2, label="PCA-RSEI")
ax.plot(YEARS, ml_stats["Mean"], "s--", lw=2, label="ML-RSEI")
for x, yv in zip(YEARS, pca_stats["Mean"]):
    ax.annotate(f"{yv:.3f}", (x, yv), textcoords="offset points", xytext=(0, 8), ha="center")
ax.set_xlabel("年份"); ax.set_ylabel("RSEI 均值")
ax.set_title("2005—2025 年封开县生态质量均值变化")
ax.legend(); ax.grid(alpha=0.3)
save(fig, "fig03_RSEI均值变化.png")

# ---------- 图4 等级结构堆叠柱状图 ----------
lv = pd.read_csv(os.path.join(BASE, "08_dynamic_analysis", "pca_level_area_stats.csv"))
pivot = lv.pivot_table(index="Year", columns="LevelName", values="Pct", fill_value=0)
order = ["差", "较差", "中", "良", "优"]
colors = ["#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a9850"]
fig, ax = plt.subplots(figsize=(9, 5.5))
bottom = np.zeros(len(pivot))
idx = pivot.index.values
for name, c in zip(order, colors):
    vals = pivot[name].values
    ax.bar(idx, vals, bottom=bottom, label=name, color=c, edgecolor="white")
    for i, v in enumerate(vals):
        if v > 4:
            ax.text(idx[i], bottom[i] + v / 2, f"{v:.1f}", ha="center", va="center", fontsize=9)
    bottom += vals
ax.set_ylabel("面积占比 (%)"); ax.set_xlabel("年份")
ax.set_title("2005—2025 年封开县生态等级结构演变")
ax.legend(title="生态等级", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
save(fig, "fig04_生态等级结构.png")

# ---------- 图5 变化检测图（2020-2025、2005-2025）----------
cmap_ch = ListedColormap(["#d73027", "#fc8d59", "#ffffbf", "#91cf60", "#1a9850"])
norm_ch = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap_ch.N)
labels_ch = ["显著变差", "变差", "基本不变", "变好", "显著变好"]
for period, tag in [("2020_2025", "2020—2025"), ("2005_2025", "2005—2025")]:
    arr = load(os.path.join(BASE, "08_dynamic_analysis", f"pca_change_{period}.tif"))
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(arr, cmap=cmap_ch, norm=norm_ch)
    ax.set_title(f"封开县生态质量变化检测（{tag} 年）", fontsize=14)
    ax.axis("off")
    cb = fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4, 5], shrink=0.6)
    cb.ax.set_yticklabels(labels_ch)
    save(fig, f"fig05_变化检测_{period}.png")

# ---------- 图6 趋势分布 ----------
tr = load(os.path.join(BASE, "08_dynamic_analysis", "pca_trend_class.tif"))
cmap_tr = ListedColormap(["#d73027", "#fc8d59", "#ffffbf", "#91cf60", "#1a9850"])
labels_tr = ["显著退化", "轻微退化", "基本稳定", "轻微改善", "显著改善"]
fig, ax = plt.subplots(figsize=(7, 8))
im = ax.imshow(tr, cmap=cmap_tr, norm=norm_ch)
ax.set_title("封开县生态质量变化趋势（Theil-Sen + MK，2005—2025）", fontsize=13)
ax.axis("off")
cb = fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4, 5], shrink=0.6)
cb.ax.set_yticklabels(labels_tr)
save(fig, "fig06_变化趋势.png")

# ---------- 图7 特征重要性 ----------
fig, ax = plt.subplots(figsize=(10, 5.5))
factors = ["DEM", "SLOPE", "ASPECT", "TAVG", "PREC", "SQI", "NIGHT"]
labels_f = ["DEM", "坡度", "坡向", "年均温", "年降水", "SQI", "夜间灯光"]
x = np.arange(len(factors))
w = 0.16
for i, y in enumerate(YEARS):
    fi = pd.read_csv(os.path.join(BASE, "07_ml_rsei", y, "feature_importance.csv"))
    vals = [fi.set_index("Feature").loc[f, "Importance"] for f in factors]
    ax.bar(x + (i - 2) * w, vals, w, label=y)
ax.set_xticks(x); ax.set_xticklabels(labels_f)
ax.set_ylabel("特征重要性"); ax.set_title("随机森林特征重要性（2005—2025）")
ax.legend(title="年份"); ax.grid(axis="y", alpha=0.3)
save(fig, "fig07_特征重要性.png")

# ---------- 图8 Geodetector q 值 ----------
fig, ax = plt.subplots(figsize=(10, 5.5))
for i, y in enumerate(YEARS):
    q = pd.read_csv(os.path.join(BASE, "09_geodetector", f"factor_detector_{y}.csv"))
    vals = [q.set_index("Factor").loc[f, "q"] for f in factors]
    ax.bar(x + (i - 2) * w, vals, w, label=y)
ax.set_xticks(x); ax.set_xticklabels(labels_f)
ax.set_ylabel("q 值"); ax.set_title("Geodetector 因子探测 q 值（2005—2025）")
ax.legend(title="年份"); ax.grid(axis="y", alpha=0.3)
save(fig, "fig08_因子探测q值.png")

# ---------- 图9 交互探测热力图（2025）----------
inter = pd.read_csv(os.path.join(BASE, "09_geodetector", "interaction_detector_2025.csv"))
mat = np.full((7, 7), np.nan)
for _, r in inter.iterrows():
    i, j = factors.index(r["FactorA"]), factors.index(r["FactorB"])
    mat[i, j] = mat[j, i] = r["q(A∩B)"]
q2025 = pd.read_csv(os.path.join(BASE, "09_geodetector", "factor_detector_2025.csv")).set_index("Factor")
for i, f in enumerate(factors):
    mat[i, i] = q2025.loc[f, "q"]
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(mat, cmap="YlOrRd", vmin=0)
ax.set_xticks(x); ax.set_xticklabels(labels_f, rotation=45)
ax.set_yticks(x); ax.set_yticklabels(labels_f)
for i in range(7):
    for j in range(7):
        if not np.isnan(mat[i, j]):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("Geodetector 交互探测（2025 年，q 值）")
fig.colorbar(im, ax=ax, shrink=0.8, label="q 值")
save(fig, "fig09_交互探测_2025.png")

# ---------- 图10 土地利用图 ----------
lulc = load(os.path.join(BASE, "10_landuse_response", "LULC_2025.tif"))
cls_names = ["耕地", "园地", "林地", "草地", "建设用地", "水域及水利设施用地", "未利用地"]
cls_colors = ["#ffe680", "#f4a460", "#228b22", "#7cfc00", "#e41a1c", "#377eb8", "#bdbdbd"]
cmap_lu = ListedColormap(cls_colors)
norm_lu = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], cmap_lu.N)
fig, ax = plt.subplots(figsize=(7, 8))
im = ax.imshow(lulc, cmap=cmap_lu, norm=norm_lu)
ax.set_title("封开县土地利用现状（2025 年）", fontsize=14)
ax.axis("off")
cb = fig.colorbar(im, ax=ax, ticks=range(1, 8), shrink=0.6)
cb.ax.set_yticklabels(cls_names)
save(fig, "fig10_土地利用.png")

# ---------- 图11 分地类 RSEI ----------
zs = pd.read_csv(os.path.join(BASE, "10_landuse_response", "landuse_rsei_zonal_stats.csv"))
p = zs.pivot_table(index="Class", columns="Source", values="RSEI_mean")
p = p.sort_values("PCA", ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
xx = np.arange(len(p))
ax.bar(xx - 0.2, p["PCA"], 0.38, label="PCA-RSEI", color="#41ab5d")
ax.bar(xx + 0.2, p["ML"], 0.38, label="ML-RSEI", color="#807dba")
for i, (a, b) in enumerate(zip(p["PCA"], p["ML"])):
    ax.text(i - 0.2, a + 0.005, f"{a:.3f}", ha="center", fontsize=9)
    ax.text(i + 0.2, b + 0.005, f"{b:.3f}", ha="center", fontsize=9)
ax.set_xticks(xx); ax.set_xticklabels(p.index)
ax.set_ylabel("RSEI 均值"); ax.set_ylim(0.65, 0.92)
ax.set_title("2025 年封开县各地类生态质量对比")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig11_地类RSEI对比.png")

# ---------- 图12 PCA 载荷 ----------
inds = ["EVI", "WET", "LST", "IBI"]
fig, ax = plt.subplots(figsize=(9, 5))
xx = np.arange(len(inds))
for i, y in enumerate(YEARS):
    ld = pd.read_csv(os.path.join(BASE, "05_pca_rsei_new", y, "pca_loadings.csv"))
    ld = ld[ld["Indicator"].isin(inds)].set_index("Indicator")
    vals = [ld.loc[k, "PC1_loading"] if k in ld.index else np.nan for k in inds]
    ax.bar(xx + (i - 2) * w, vals, w, label=y)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(xx); ax.set_xticklabels(inds)
ax.set_ylabel("PC1 载荷"); ax.set_title("各年份 PC1 指标载荷（方向校正后）")
ax.legend(title="年份"); ax.grid(axis="y", alpha=0.3)
save(fig, "fig12_PCA载荷.png")

# ---------- 图13 等级转移矩阵热力图（2005→2025）----------
tm = pd.read_csv(os.path.join(BASE, "08_dynamic_analysis", "pca_transition_2005_2025.csv"), index_col=0)
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(tm.values, cmap="YlGn")
ax.set_xticks(range(5)); ax.set_xticklabels(["差", "较差", "中", "良", "优"])
ax.set_yticks(range(5)); ax.set_yticklabels(["差", "较差", "中", "良", "优"])
for i in range(5):
    for j in range(5):
        v = tm.values[i, j]
        if v > 0.05:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=10)
ax.set_xlabel("2025 年等级"); ax.set_ylabel("2005 年等级")
ax.set_title("生态等级转移矩阵（2005→2025，km²）")
fig.colorbar(im, ax=ax, shrink=0.8, label="面积 (km²)")
save(fig, "fig13_等级转移矩阵.png")

print("\n全部图件生成完毕。")
