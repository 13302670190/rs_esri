# -*- coding: utf-8 -*-
"""
夜间灯光因子处理（pyproj + scipy 双线性插值）
- 输入：WGS84 Albers 1000m 夜间灯光
- 输出：EPSG:4525 30m，与研究区 RSEI 栅格对齐
"""
import arcpy
import numpy as np
import os
from scipy.interpolate import RegularGridInterpolator
from pyproj import Transformer

arcpy.env.overwriteOutput = True

BASE_DIR = r"E:\05paper\04RS\RSEI_project"
OUT_DIR = os.path.join(BASE_DIR, "06_driving_factors_new")
SHP_PATH = r"E:\05paper\04RS\rs_data\area\XZQ_Dissolve.shp"
NIGHT_DIR = r"E:\05paper\04RS\rs_data\夜间灯光数据"
NODATA_VALUE = -9999

SNAP_RASTER = os.path.join(BASE_DIR, "03_indicators_new", "2005", "EVI.tif")


def get_target_grid():
    """从参考栅格获取目标网格参数"""
    r = arcpy.Raster(SNAP_RASTER)
    extent = r.extent
    rows, cols = r.height, r.width
    x_min, y_min = extent.XMin, extent.YMin
    x_max, y_max = extent.XMax, extent.YMax
    xres = (x_max - x_min) / cols
    yres = (y_max - y_min) / rows
    # 目标网格中心坐标
    x_coords = np.linspace(x_min + xres / 2, x_max - xres / 2, cols)
    y_coords = np.linspace(y_max - yres / 2, y_min + yres / 2, rows)
    return x_coords, y_coords, (rows, cols), (x_min, y_min, xres, yres)


def reproject_nightlight(in_path, out_path):
    """用 pyproj + scipy 重投影夜间灯光到目标网格"""
    r = arcpy.Raster(in_path)
    arr = arcpy.RasterToNumPyArray(in_path, nodata_to_value=NODATA_VALUE).astype(np.float32)
    rows_src, cols_src = arr.shape
    cell = r.meanCellWidth
    x_min = r.extent.XMin
    y_max = r.extent.YMax
    # 源网格中心坐标
    x_src = np.linspace(x_min + cell / 2, x_min + cell * cols_src - cell / 2, cols_src)
    y_src = np.linspace(y_max - cell / 2, y_max - cell * rows_src + cell / 2, rows_src)

    # 坐标转换：pyproj 正向 EPSG:4525 失败，改用反向 EPSG:4525 -> 源 Albers
    from pyproj import CRS
    src_crs = CRS.from_wkt(r.spatialReference.exportToString())
    transformer = Transformer.from_crs("EPSG:4525", src_crs, always_xy=True)

    x_target, y_target, shape_target, geotrans = get_target_grid()
    rows_tgt, cols_tgt = shape_target
    xv, yv = np.meshgrid(x_target, y_target)
    x_src_coords, y_src_coords = transformer.transform(xv, yv)

    # 插值
    interp = RegularGridInterpolator((y_src, x_src), arr, method="linear",
                                      bounds_error=False, fill_value=NODATA_VALUE)
    pts = np.vstack([y_src_coords.ravel(), x_src_coords.ravel()]).T
    out_arr = interp(pts).reshape(rows_tgt, cols_tgt)

    # 裁剪到研究区
    desc = arcpy.Describe(SHP_PATH)
    mask = arcpy.sa.ExtractByMask(arcpy.NumPyArrayToRaster(out_arr, arcpy.Point(geotrans[0], geotrans[1]),
                                                            geotrans[2], geotrans[3], NODATA_VALUE),
                                  SHP_PATH)

    # 保存并设置 NoData
    if os.path.exists(out_path):
        arcpy.management.Delete(out_path)
    temp_path = out_path.replace(".tif", "_tmp.tif")
    if os.path.exists(temp_path):
        arcpy.management.Delete(temp_path)
    fixed = arcpy.sa.Con(arcpy.sa.IsNull(mask), NODATA_VALUE, mask)
    fixed.save(temp_path)
    arcpy.management.SetRasterProperties(temp_path, nodata=f"1 {NODATA_VALUE}")
    arcpy.management.CopyRaster(temp_path, out_path, pixel_type="32_BIT_FLOAT", format="TIFF")
    arcpy.management.SetRasterProperties(out_path, nodata=f"1 {NODATA_VALUE}")
    arcpy.management.Delete(temp_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    night_files = {
        "2005": os.path.join(NIGHT_DIR, "2004.tif"),
        "2010": os.path.join(NIGHT_DIR, "2010.tif"),
        "2015": os.path.join(NIGHT_DIR, "2015.tif"),
        "2020": os.path.join(NIGHT_DIR, "DMSP-like2020.tif"),
        "2025": os.path.join(NIGHT_DIR, "DMSP-like2015.tif"),
    }
    for year, path in night_files.items():
        print(f"\n[{year}] Reprojecting night light ...")
        out_path = os.path.join(OUT_DIR, f"NIGHT_{year}.tif")
        reproject_nightlight(path, out_path)
        print(f"  Done: {out_path}")


if __name__ == "__main__":
    main()
