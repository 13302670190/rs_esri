# 土壤质量指数（SQI）计算过程记录

**执行时间**：2026-08-10  
**项目路径**：`E:\05paper\04RS\RSEI_project`  
**输入数据**：`E:\05paper\04RS\rs_data\soil_data`  
**输出路径**：`E:\05paper\04RS\RSEI_project\04_sqi\SQI.tif`  
**执行脚本**：`scripts/08_calculate_sqi.py`

---

## 一、输入数据说明

`soil_data` 文件夹内包含 4 个 30m 分辨率栅格：

| 文件名 | 含义 | 单位 | 数据类型 |
|--------|------|------|---------|
| `土壤类型.tif` | 土壤类型编码 | — | S8（有符号 8 位整型） |
| `土壤质地.tif` | 土壤质地编码 | — | U8（无符号 8 位整型） |
| `有机质.tif` | 土壤有机质含量 | g/kg | F32 |
| `耕作层厚度.tif` | 土壤耕作层厚度 | cm | F32 |

用户说明：
- 编码 1 为空值，代表无土壤分布的地类；
- 土壤类型共 98 个编码，已提供完整对照表；
- 土壤质地共 12 个编码，已提供完整对照表；
- 不需要重采样到 30m，但需要统一坐标系到 EPSG:4525。

---

## 二、数据检查

使用 ArcGIS Pro Python 读取各栅格属性：

```python
土壤类型.tif:
  CRS: CGCS2000_GK_Zone_19 (EPSG:4497)
  像元大小: 30m × 30m
  取值范围: 1 – 98
  均值: 22.74

土壤质地.tif:
  CRS: CGCS2000_GK_Zone_19 (EPSG:4497)
  像元大小: 30m × 30m
  取值范围: 2 – 12

有机质.tif:
  CRS: CGCS2000_GK_Zone_19 (EPSG:4497)
  取值范围: 0.00087 – 273.04 g/kg
  均值: 21.67 g/kg

耕作层厚度.tif:
  CRS: CGCS2000_GK_Zone_19 (EPSG:4497)
  取值范围: 0.003 – 39.31 cm
  均值: 15.49 cm
```

**发现**：
1. 土壤数据坐标系为 EPSG:4497，与研究区 EPSG:4525 不一致，必须重投影；
2. `有机质` 和 `耕作层厚度` 存在少量极端异常大值（273 g/kg、39.3 cm），需要在归一化时截断处理；
3. 土壤类型编码 1 为空值，需设为 NoData；
4. 土壤类型栅格范围（2287×2842）与质地/有机质/厚度（2355×2909）不完全一致，需统一裁剪到研究区边界。

---

## 三、SQI 计算流程

### 3.1 数据预处理

对 4 个土壤栅格执行：
1. **重投影**：从 EPSG:4497 投影到 EPSG:4525；
2. **重采样**：保持 30m 分辨率；
3. **裁剪**：按研究区矢量 `XZQ_Dissolve.shp` 裁剪；
4. **对齐**：以 `02_preprocess/2004/L5_SR_B1.tif` 为 snap raster，保证与遥感数据网格对齐。

各波段重采样方式：
- 土壤类型、土壤质地：NEAREST（分类数据）
- 有机质、耕作层厚度：BILINEAR（连续数据）

### 3.2 土壤类型评分

根据用户提供的土壤类型名称，采用关键词规则评分（0–1）：

| 评分规则 | 分值变化 |
|---------|---------|
| 名称含“田” | +0.25 |
| 名称含“潮土/潮泥/青潮泥” | +0.15 |
| 名称含“灰潮土/灰泥” | +0.10 |
| 名称含“山地/石质/酸性粗/酸性石/扰动土” | -0.30 |
| 名称含“厚腐” | +0.10 |
| 名称含“中腐” | +0.05 |
| 名称含“厚层” | +0.10 |
| 名称含“中层” | +0.05 |
| 名称含“壤质/壤” | +0.05 |
| 名称含“砂”（不含“砂泥”） | -0.05 |

基础分 0.5，最终结果截断到 [0, 1]。编码 1（空值）设为 NoData。

部分类型评分示例：

| 编码 | 土壤名称 | 评分 |
|------|---------|------|
| 2 | 均黏壤灰潮土 | 0.800 |
| 3 | 薄腐薄层砂泥 | 0.500 |
| 9 | 薄腐厚层砂泥 | 0.600 |
| 20 | 壤质厚层砂泥 | 0.650 |
| 41 | 薄层壤质山地 | 0.250 |
| 47 | 麻砂质酸性石 | 0.150 |
| 61 | 均壤质紫泥田 | 0.800 |
| 88 | 均黏壤潮泥田 | 0.950 |

### 3.3 土壤质地评分

根据用户提供的土壤质地对照表直接赋值：

| 编码 | 质地名称 | 评分 |
|------|---------|------|
| 1 | 砂土及砂壤土 | 0.40 |
| 2 | 砂壤 | 0.50 |
| 3 | 壤土 | 1.00 |
| 4 | 粉壤 | 0.90 |
| 5 | 砂黏壤 | 0.60 |
| 6 | 黏壤 | 0.75 |
| 7 | 粉黏壤 | 0.70 |
| 8 | 砂黏土 | 0.55 |
| 9 | 壤黏土 | 0.65 |
| 10 | 粉黏土 | 0.60 |
| 11 | 黏土 | 0.45 |
| 12 | 重黏土 | 0.30 |

### 3.4 有机质含量归一化

由于存在极端异常值（最大 273 g/kg），采用截断后 min-max 归一化：
- 截断范围：0 – 60 g/kg
- 归一化公式：`OM_norm = (OM - min) / (max - min)`

### 3.5 耕作层厚度归一化

同样采用截断后 min-max 归一化：
- 截断范围：0 – 30 cm
- 归一化公式：`Depth_norm = (Depth - min) / (max - min)`

### 3.6 熵权法确定权重

对四个指标的有效像素（排除 NoData）计算熵权法权重：

```python
def entropy_weights(arrays):
    n = len(arrays[0])
    weights = []
    for arr in arrays:
        p = arr / arr.sum()
        p = np.where(p == 0, 1e-10, p)
        k = 1.0 / np.log(n)
        e = -k * np.sum(p * np.log(p))
        d = 1 - e
        weights.append(d)
    weights = np.array(weights)
    weights = weights / weights.sum()
    return weights.tolist()
```

计算结果：

| 指标 | 熵权法权重 |
|------|-----------|
| 土壤类型 | 0.2659 |
| 土壤质地 | 0.0467 |
| 有机质含量 | **0.5062** |
| 耕作层厚度 | 0.1812 |

**结果解读**：有机质含量权重最高，说明其在研究区内空间变异最大，对 SQI 区分度贡献最大；土壤质地权重最低，空间变异最小。

### 3.7 SQI 加权求和

```
SQI = 0.2659 × 土壤类型评分
    + 0.0467 × 土壤质地评分
    + 0.5062 × 有机质归一化
    + 0.1812 × 耕作层厚度归一化
```

---

## 四、试错与修正过程

### 问题 1：ArcGIS Reclassify 无法处理 98 个分类

**现象**：使用 `arcpy.sa.Reclassify` 对土壤类型 98 个编码进行重分类时，报错 `ERROR 000622/000628`，提示 remap 字符串无效或过长。

**原因**：土壤类型编码多达 98 个，生成的 remap 字符串过长，超出 Reclassify 工具的处理限制。

**修正**：改用 numpy 逐像素重分类。核心逻辑：

```python
arr = arcpy.RasterToNumPyArray(in_ras, nodata_to_value=NODATA_VALUE)
out_arr = np.full(arr.shape, NODATA_VALUE, dtype=np.float32)
for code, score in score_dict.items():
    if np.isnan(score):
        out_arr[arr == code] = NODATA_VALUE
    else:
        out_arr[arr == code] = score
out_ras = arcpy.NumPyArrayToRaster(out_arr, lower_left, cell_size, cell_size, NODATA_VALUE)
```

### 问题 2：SetNull 产生的内部 NoData 在 numpy 中读取异常

**现象**：SQI 计算完成后，用 `RasterToNumPyArray` 读取统计时，出现 `-3.402823466e38` 和 `-inf`，有效像素比例显示为 100%。

**原因**：`arcpy.sa.SetNull` 产生的 NoData 在 ArcGIS 内部表示为 `-3.4e38`。虽然保存时设置了 `nodata=-9999`，但 ArcGIS 内部 NoData 标记优先级更高，导致 numpy 读取时未能正确识别。

**修正**：在 `save_with_nodata` 函数中，保存前先执行 `Con(IsNull(ras), -9999, ras)`，强制把内部 NoData 转为 -9999：

```python
ras_fixed = arcpy.sa.Con(arcpy.sa.IsNull(ras), NODATA_VALUE, ras)
ras_fixed.save(temp)
arcpy.management.SetRasterProperties(temp, nodata=f"1 {NODATA_VALUE}")
arcpy.management.CopyRaster(temp, out_path, pixel_type="32_BIT_FLOAT", format="TIFF")
```

---

## 五、最终结果

### 5.1 输出文件

| 文件 | 说明 |
|------|------|
| `04_sqi/SQI.tif` | 土壤质量指数 |
| `04_sqi/soil_type_score.tif` | 土壤类型评分（0–1） |
| `04_sqi/soil_texture_score.tif` | 土壤质地评分（0–1） |
| `04_sqi/soil_om_norm.tif` | 有机质归一化（0–1） |
| `04_sqi/soil_depth_norm.tif` | 耕作层厚度归一化（0–1） |

### 5.2 SQI 统计特征

| 统计量 | 数值 |
|--------|------|
| 有效像素比例 | 44.02% |
| 最小值 | 0.1875 |
| 最大值 | 0.8686 |
| 均值 | 0.4410 |
| 标准差 | 0.0400 |
| 10% 分位数 | 0.4016 |
| 25% 分位数 | 0.4229 |
| 50% 分位数 | 0.4404 |
| 75% 分位数 | 0.4587 |
| 90% 分位数 | 0.4757 |

### 5.3 结果说明

- SQI 整体呈近似正态分布，均值 0.44，空间差异较小（标准差 0.04）；
- 有效像素比例为 44.02%，与研究区边界范围一致；
- 高值区主要分布在耕作条件较好的水田、潮土区；低值区主要分布在山地、石质土和扰动土区域。

---

## 六、后续工作建议

SQI 已计算完成，下一步可继续：
1. **PCA-RSEI 建模**：以 EVI、WET、LST、IBI 计算主成分，构建 PCA-RSEI；
2. **ML-RSEI 建模**：将 SQI、地形、气象、夜间灯光等作为驱动因子，以 PCA-RSEI 为回归目标训练机器学习模型；
3. **Geodetector 驱动因子分析**：分析生态质量空间分异及其驱动机制。

---

**记录完毕。**
