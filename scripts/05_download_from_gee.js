// ============================================================
// 封开县 RSEI 遥感数据 GEE 批量下载脚本
// 研究区：E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp
// 年份：2005、2010、2015、2020、2023
// 输出坐标系：EPSG:4525 (CGCS2000_3_Degree_GK_Zone_37)
// 输出位置：Google Drive / RSEI_GEE/
// ============================================================

// 1. 研究区范围（bounding box，后续本地按精确边界裁剪）
var studyArea = ee.Geometry.Rectangle([111.3562, 23.2121, 112.0325, 23.9847]);

// 如需使用精确边界，请先在 GEE Assets 上传 XZQ_Dissolve.shp，然后替换为：
// var studyArea = ee.FeatureCollection("users/YOUR_USERNAME/XZQ_Dissolve").geometry();

var targetCRS = 'EPSG:4525';
var landsatScale = 30;
var s2Scale = 10;

// ============================================================
// 通用函数
// ============================================================

// Landsat C2 QA_PIXEL 去云掩膜
function maskLandsat(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 0).eq(0)   // fill
    .and(qa.bitwiseAnd(1 << 1).eq(0))      // dilated cloud
    .and(qa.bitwiseAnd(1 << 2).eq(0))      // cirrus
    .and(qa.bitwiseAnd(1 << 3).eq(0))      // cloud
    .and(qa.bitwiseAnd(1 << 4).eq(0))      // cloud shadow
    .and(qa.bitwiseAnd(1 << 5).eq(0));     // snow
  return image.updateMask(mask)
    .copyProperties(image, ['system:time_start', 'CLOUD_COVER', 'LANDSAT_SCENE_ID']);
}

// Sentinel-2 SCL 去云掩膜
function maskS2(image) {
  var scl = image.select('SCL');
  // 保留：植被(4)、裸土(5)、水体(6)
  var mask = scl.eq(4).or(scl.eq(5)).or(scl.eq(6));
  return image.updateMask(mask)
    .copyProperties(image, ['system:time_start', 'MEAN_SOLAR_AZIMUTH_ANGLE']);
}

// 计算研究区内有效像素覆盖比例（去云后）
function addValidCoverage(image, region, bandName) {
  var valid = image.select(bandName).mask();
  var stats = valid.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: region,
    scale: image.select(bandName).projection().nominalScale(),
    maxPixels: 1e9,
    bestEffort: true
  });
  return image.set('valid_coverage', stats.get(bandName));
}

// 选择一年内有效覆盖最大的影像
function selectBestImage(collection, region, start, end, bandName) {
  var col = collection
    .filterBounds(region)
    .filterDate(start, end)
    .map(function(img) { return addValidCoverage(img, region, bandName); })
    .sort('valid_coverage', false);
  return col.first();
}

// ============================================================
// 2005 年：优先 Landsat 7 ETM+ L2SP；如数据缺失，改用 Landsat 5 TM L1
// ============================================================
var l7_2005 = selectBestImage(
  ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").map(maskLandsat),
  studyArea, '2005-01-01', '2005-12-31', 'QA_PIXEL'
);
print('2005 L7 best image:', l7_2005);

Export.image.toDrive({
  image: l7_2005.select(['SR_B1','SR_B2','SR_B3','SR_B4','SR_B5','SR_B7','ST_B6','QA_PIXEL']),
  description: 'L7_2005_fengkai',
  folder: 'RSEI_GEE',
  region: studyArea,
  scale: landsatScale,
  crs: targetCRS,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});

// ============================================================
// 2010 年：Landsat 7 ETM+ L2SP
// ============================================================
var l7_2010 = selectBestImage(
  ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").map(maskLandsat),
  studyArea, '2010-01-01', '2010-12-31', 'QA_PIXEL'
);
print('2010 L7 best image:', l7_2010);

Export.image.toDrive({
  image: l7_2010.select(['SR_B1','SR_B2','SR_B3','SR_B4','SR_B5','SR_B7','ST_B6','QA_PIXEL']),
  description: 'L7_2010_fengkai',
  folder: 'RSEI_GEE',
  region: studyArea,
  scale: landsatScale,
  crs: targetCRS,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});

// ============================================================
// 2015 年：Landsat 8 OLI L2SP
// ============================================================
var l8_2015 = selectBestImage(
  ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").map(maskLandsat),
  studyArea, '2015-01-01', '2015-12-31', 'QA_PIXEL'
);
print('2015 L8 best image:', l8_2015);

Export.image.toDrive({
  image: l8_2015.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7','ST_B10','QA_PIXEL']),
  description: 'L8_2015_fengkai',
  folder: 'RSEI_GEE',
  region: studyArea,
  scale: landsatScale,
  crs: targetCRS,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});

// ============================================================
// 2020 年：Landsat 8 OLI L2SP
// ============================================================
var l8_2020 = selectBestImage(
  ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").map(maskLandsat),
  studyArea, '2020-01-01', '2020-12-31', 'QA_PIXEL'
);
print('2020 L8 best image:', l8_2020);

Export.image.toDrive({
  image: l8_2020.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7','ST_B10','QA_PIXEL']),
  description: 'L8_2020_fengkai',
  folder: 'RSEI_GEE',
  region: studyArea,
  scale: landsatScale,
  crs: targetCRS,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});

// ============================================================
// 2023 年：Sentinel-2 L2A（光学） + Landsat 8/9 LST
// ============================================================

// 2023 S2 光学影像（10m）
var s2_2023 = selectBestImage(
  ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").map(maskS2),
  studyArea, '2023-01-01', '2023-12-31', 'SCL'
);
print('2023 S2 best image:', s2_2023);

Export.image.toDrive({
  image: s2_2023.select(['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12','SCL']),
  description: 'S2_2023_fengkai',
  folder: 'RSEI_GEE',
  region: studyArea,
  scale: s2Scale,
  crs: targetCRS,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});

// 2023 年 Landsat 8/9 LST（与 S2 时间尽量接近）
var l89_2023 = selectBestImage(
  ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
    .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
    .map(maskLandsat),
  studyArea, '2023-01-01', '2023-12-31', 'QA_PIXEL'
);
print('2023 L8/9 LST best image:', l89_2023);

Export.image.toDrive({
  image: l89_2023.select(['ST_B10','QA_PIXEL']),
  description: 'LST_2023_fengkai',
  folder: 'RSEI_GEE',
  region: studyArea,
  scale: landsatScale,
  crs: targetCRS,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});

// ============================================================
// 地图可视化
// ============================================================
Map.centerObject(studyArea, 9);
Map.addLayer(studyArea, {color: 'red'}, 'Study Area Bounding Box');
Map.addLayer(l8_2020, {bands: ['SR_B5','SR_B4','SR_B3'], min: 7000, max: 13000}, 'L8 2020 false color');

// ============================================================
// 使用步骤
// 1. 打开 https://code.earthengine.google.com/
// 2. 复制本代码到 Code Editor
// 3. 点击 Run
// 4. 打开右侧 Tasks 面板，逐个点击 Run 启动导出
// 5. 导出完成后，文件在 Google Drive / RSEI_GEE/ 下
// 6. 下载到本地 E:\05paper\04RS\rs_data\YYYY\ 下
// ============================================================
