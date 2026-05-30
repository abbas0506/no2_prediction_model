from __future__ import annotations

import json
import time
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "datasets"
OUTPUT_DIR = DATASETS_DIR / "anthro_features"
PAKISTAN_SHP = ROOT / "borders" / "Pakistan" / "Pakistan.shp"
TARGET_RESOLUTION_DEG = 0.05
GEE_WORLDCOVER_COLLECTION = "ESA/WorldCover/v200"
GEE_VIIRS_COLLECTION = "NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG"


def initialize_gee() -> None:
    """Authenticate and initialize Earth Engine on the high-volume endpoint."""
    hv_url = "https://earthengine-highvolume.googleapis.com"
    try:
        ee.Initialize(opt_url=hv_url)
        print("GEE initialized on high-volume endpoint.")
    except Exception:
        print("No GEE credentials found. Running ee.Authenticate() ...")
        ee.Authenticate()
        ee.Initialize(opt_url=hv_url)
        print("GEE authenticated and initialized on high-volume endpoint.")


def load_pakistan_geometry() -> tuple[ee.Geometry, tuple[float, float, float, float]]:
    """Load Pakistan boundary in WGS84 and convert it to an Earth Engine geometry."""
    if not PAKISTAN_SHP.exists():
        raise FileNotFoundError(f"Pakistan boundary shapefile not found: {PAKISTAN_SHP}")

    gdf = gpd.read_file(PAKISTAN_SHP)
    if gdf.crs is None:
        raise ValueError("Pakistan boundary shapefile has no CRS.")
    if gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    dissolved = gdf.dissolve()
    bounds = tuple(float(value) for value in dissolved.total_bounds)
    geom_dict = dissolved.geometry.iloc[0].__geo_interface__
    gee_geom = ee.Geometry(json.loads(json.dumps(geom_dict)))
    return gee_geom, bounds


def build_target_grid(bounds: tuple[float, float, float, float]) -> tuple[dict, np.ndarray, np.ndarray]:
    """Build the fixed WGS84 grid used by computePixels and the output rasters."""
    west, south, east, north = bounds
    width = int(round((east - west) / TARGET_RESOLUTION_DEG))
    height = int(round((north - south) / TARGET_RESOLUTION_DEG))

    affine = {
        "scaleX": TARGET_RESOLUTION_DEG,
        "shearX": 0.0,
        "translateX": west,
        "shearY": 0.0,
        "scaleY": -TARGET_RESOLUTION_DEG,
        "translateY": north,
    }
    grid = {
        "dimensions": {"width": width, "height": height},
        "affineTransform": affine,
        "crsCode": "EPSG:4326",
    }

    lons = west + (np.arange(width) + 0.5) * TARGET_RESOLUTION_DEG
    lats = north - (np.arange(height) + 0.5) * TARGET_RESOLUTION_DEG
    return grid, lats.astype("float64"), lons.astype("float64")


def fetch_static_gee_array(image: ee.Image, band_id: str, gee_geom: ee.Geometry, grid: dict, max_retries: int = 4) -> np.ndarray:
    """Fetch a single-band static GEE image as a float32 NumPy array."""
    request = {
        "expression": image.select(band_id).clip(gee_geom).toFloat(),
        "fileFormat": "GEO_TIFF",
        "grid": grid,
        "bandIds": [band_id],
    }

    delay_seconds = 1.0
    for attempt in range(max_retries):
        try:
            tif_bytes = ee.data.computePixels(request)
            with MemoryFile(tif_bytes) as memfile, memfile.open() as src:
                array = src.read(1).astype("float32")
            array[~np.isfinite(array)] = np.nan
            return array
        except ee.ee_exception.EEException:
            if attempt == max_retries - 1:
                raise
            time.sleep(delay_seconds)
            delay_seconds *= 2

    raise RuntimeError(f"Failed to fetch static GEE band: {band_id}")


def distance_raster_from_binary(binary_array: np.ndarray) -> np.ndarray:
    """Create a distance-to-feature raster in kilometres from a binary presence grid."""
    if np.nanmax(binary_array) <= 0:
        return np.full(binary_array.shape, np.nan, dtype="float32")

    distance_cells = distance_transform_edt(binary_array <= 0)
    cell_size_km = TARGET_RESOLUTION_DEG * 111.32
    return (distance_cells * cell_size_km).astype("float32")


def write_static_raster(array: np.ndarray, lats: np.ndarray, lons: np.ndarray, output_path: Path) -> None:
    """Write a 2D predictor array as a WGS84 GeoTIFF."""
    resolution_x = float(np.round(np.diff(lons).mean(), 6))
    resolution_y = float(np.round(np.abs(np.diff(lats).mean()), 6))
    west = float(lons.min() - resolution_x / 2)
    north = float(lats.max() + resolution_y / 2)
    transform = from_origin(west, north, resolution_x, resolution_y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        compress="deflate",
        nodata=np.nan,
    ) as dst:
        dst.write(array.astype("float32"), 1)


def download_anthro_lulc_from_gee(overwrite: bool = False) -> Path:
    """Download static anthropogenic and LULC proxy rasters from GEE."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    expected_outputs = [
        OUTPUT_DIR / "built_up_presence.tif",
        OUTPUT_DIR / "cropland_presence.tif",
        OUTPUT_DIR / "nightlights_mean.tif",
        OUTPUT_DIR / "high_nightlight_presence.tif",
        OUTPUT_DIR / "distance_to_built_up_km.tif",
        OUTPUT_DIR / "distance_to_high_nightlights_km.tif",
    ]
    if all(path.exists() for path in expected_outputs) and not overwrite:
        print(f"Anthropogenic/LULC rasters already exist in {OUTPUT_DIR}")
        return OUTPUT_DIR

    initialize_gee()
    gee_geom, bounds = load_pakistan_geometry()
    grid, lats, lons = build_target_grid(bounds)

    worldcover = ee.ImageCollection(GEE_WORLDCOVER_COLLECTION).first()
    built_up_image = worldcover.select("Map").eq(50).rename("built_up_presence")
    cropland_image = worldcover.select("Map").eq(40).rename("cropland_presence")

    nightlights_image = (
        ee.ImageCollection(GEE_VIIRS_COLLECTION)
        .filterDate("2022-01-01", "2024-01-01")
        .select("avg_rad")
        .mean()
        .rename("nightlights_mean")
    )
    high_nightlight_image = nightlights_image.gt(10.0).rename("high_nightlight_presence")

    built_up_presence = fetch_static_gee_array(built_up_image, "built_up_presence", gee_geom, grid)
    cropland_presence = fetch_static_gee_array(cropland_image, "cropland_presence", gee_geom, grid)
    nightlights_mean = fetch_static_gee_array(nightlights_image, "nightlights_mean", gee_geom, grid)
    high_nightlight_presence = fetch_static_gee_array(high_nightlight_image, "high_nightlight_presence", gee_geom, grid)

    built_up_presence = np.nan_to_num(built_up_presence, nan=0.0)
    cropland_presence = np.nan_to_num(cropland_presence, nan=0.0)
    high_nightlight_presence = np.nan_to_num(high_nightlight_presence, nan=0.0)
    distance_to_built_up = distance_raster_from_binary(built_up_presence)
    distance_to_high_nightlights = distance_raster_from_binary(high_nightlight_presence)

    write_static_raster(built_up_presence, lats, lons, OUTPUT_DIR / "built_up_presence.tif")
    write_static_raster(cropland_presence, lats, lons, OUTPUT_DIR / "cropland_presence.tif")
    write_static_raster(nightlights_mean, lats, lons, OUTPUT_DIR / "nightlights_mean.tif")
    write_static_raster(high_nightlight_presence, lats, lons, OUTPUT_DIR / "high_nightlight_presence.tif")
    write_static_raster(distance_to_built_up, lats, lons, OUTPUT_DIR / "distance_to_built_up_km.tif")
    write_static_raster(distance_to_high_nightlights, lats, lons, OUTPUT_DIR / "distance_to_high_nightlights_km.tif")

    print(f"Anthropogenic/LULC rasters ready in: {OUTPUT_DIR}")
    return OUTPUT_DIR


if __name__ == "__main__":
    download_anthro_lulc_from_gee(overwrite=False)