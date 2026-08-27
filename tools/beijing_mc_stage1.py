from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import pandas as pd
import pyogrio
import requests
from huggingface_hub import snapshot_download
from pyproj import CRS, Transformer
from shapely.geometry import Polygon
from shapely.ops import transform as shapely_transform

ROOT = Path.cwd()
CACHE = ROOT / "_beijing_mc_cache"
OUT = ROOT / "beijing_mc_stage1"

GEOFABRIK_URL = "https://download.geofabrik.de/asia/china/beijing-latest-free.gpkg.zip"
CMAB_REPO = "DannHiroaki/China-Building-Footprints-CMAB-Mirror"
SRTM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/N39/N39E116.hgt.gz"

RING4_CONTROL_WGS84 = [
    (39.97355,116.27845),(39.983694,116.294112),(39.985115,116.334524),
    (39.986189,116.372276),(39.986503,116.381346),(39.986668,116.387459),
    (39.987081,116.401321),(39.986321,116.436347),(39.9796549844,116.4484372746),
    (39.9701694,116.4630694),(39.966099,116.48383),(39.906885,116.483747),
    (39.881739,116.48378),(39.874751,116.483466),(39.869992,116.482756),
    (39.84711,116.478625),(39.840914,116.472364),(39.830869,116.432084),
    (39.830853,116.395026),(39.829861,116.363586),(39.829746,116.339761),
    (39.82925,116.307098),(39.830126,116.284645),(39.86416,116.277326),
    (39.87409,116.272105),(39.895667,116.267992),(39.90622,116.26803),
    (39.922977,116.269198),(39.933221,116.268603),(39.945513,116.268636),
    (39.968643,116.269627),
]


def ring_wgs84() -> Polygon:
    return Polygon([(lon, lat) for lat, lon in RING4_CONTROL_WGS84]).buffer(0)


def project_geom(geom, src: str | int, dst: str | int):
    transformer = Transformer.from_crs(src, dst, always_xy=True)
    return shapely_transform(transformer.transform, geom)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[reuse] {dst} ({dst.stat().st_size/1e6:.1f} MB)")
        return dst
    part = dst.with_suffix(dst.suffix + ".part")
    resume = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={resume}-"} if resume else {}
    mode = "ab" if resume else "wb"
    print(f"[download] {url}")
    with requests.get(url, stream=True, timeout=(30, 300), headers=headers) as r:
        r.raise_for_status()
        if resume and r.status_code != 206:
            mode = "wb"
        with part.open(mode) as f:
            for chunk in r.iter_content(4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    part.replace(dst)
    return dst


def extract_zip(src: Path, dst: Path) -> Path:
    marker = dst / ".done"
    if marker.exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zf:
        zf.extractall(dst)
    marker.write_text("ok\n", encoding="utf-8")
    return dst


def bbox_for_crs(geom_wgs84, crs) -> tuple[float, float, float, float]:
    if crs is None:
        return geom_wgs84.bounds
    target = CRS.from_user_input(crs)
    if target == CRS.from_epsg(4326):
        return geom_wgs84.bounds
    return project_geom(geom_wgs84, 4326, target).bounds


def normalize_valid(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    try:
        gdf.geometry = gdf.geometry.make_valid()
    except Exception:
        gdf.geometry = gdf.geometry.buffer(0)
    return gdf[~gdf.geometry.is_empty].copy()


def clip_to_ring(gdf: gpd.GeoDataFrame, ring: Polygon) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf
    if gdf.crs is None:
        raise ValueError("Dataset has no CRS")
    wgs = gdf.to_crs(4326)
    idx = wgs.sindex.query(ring, predicate="intersects")
    wgs = wgs.iloc[idx].copy()
    if wgs.empty:
        return wgs
    wgs.geometry = wgs.geometry.intersection(ring)
    return normalize_valid(wgs)


def select_cmab_columns(fields: Iterable[str]) -> list[str]:
    exact = {
        "shape_id", "pred_h_r", "floor", "mean_h", "height", "type_2023",
        "predict", "age", "xzcity_id", "xzcity_nme", "xzcity_nm", "xzcity_nmx",
        "shape_a", "shape_l", "rect_area", "aspect_rat", "bu_area", "block_id",
    }
    keywords = ("colour", "color", "style", "structure", "function", "func", "material")
    selected: list[str] = []
    for field in fields:
        low = str(field).lower()
        if low in exact or any(k in low for k in keywords):
            selected.append(str(field))
    return selected[:40]


def acquire_cmab(ring: Polygon) -> tuple[gpd.GeoDataFrame, dict]:
    cmab_dir = CACHE / "cmab"
    print("[CMAB] snapshot_download beijing/*")
    repo_root = Path(snapshot_download(
        repo_id=CMAB_REPO,
        repo_type="dataset",
        allow_patterns=["beijing/*", "metadata.csv", "README.md", "README.txt"],
        local_dir=cmab_dir,
    ))
    beijing = repo_root / "beijing"
    shapefiles = sorted(beijing.glob("*.shp"))
    if not shapefiles:
        raise RuntimeError("CMAB mirror downloaded, but no Beijing .shp files were found")

    frames: list[gpd.GeoDataFrame] = []
    file_stats = []
    for i, shp in enumerate(shapefiles, 1):
        info = pyogrio.read_info(shp)
        crs = info.get("crs") or "EPSG:3857"
        fields = [str(x) for x in info.get("fields", [])]
        columns = select_cmab_columns(fields)
        bbox = bbox_for_crs(ring, crs)
        try:
            df = pyogrio.read_dataframe(shp, bbox=bbox, columns=columns)
        except Exception as exc:
            print(f"[CMAB] retry without column filter: {shp.name}: {exc}")
            df = pyogrio.read_dataframe(shp, bbox=bbox)
        if df.crs is None:
            df = df.set_crs(crs, allow_override=True)
        clipped = clip_to_ring(df, ring)
        if not clipped.empty:
            clipped["cmab_shard"] = shp.stem
            frames.append(clipped)
        file_stats.append({"file": shp.name, "bbox_rows": int(len(df)), "ring_rows": int(len(clipped))})
        print(f"[CMAB] {i}/{len(shapefiles)} {shp.name}: {len(clipped):,}")

    if not frames:
        raise RuntimeError("CMAB files were readable, but no buildings intersected the Fourth Ring mask")
    merged = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True, sort=False), crs=4326)
    merged = normalize_valid(merged)
    id_col = next((c for c in merged.columns if str(c).lower() == "shape_id"), None)
    if id_col:
        merged = merged.drop_duplicates(subset=[id_col], keep="first")
    else:
        merged["__geom_wkb"] = merged.geometry.to_wkb(hex=True)
        merged = merged.drop_duplicates(subset=["__geom_wkb"]).drop(columns=["__geom_wkb"])
    meta = {
        "repo": CMAB_REPO,
        "shapefile_count": len(shapefiles),
        "selected_buildings": int(len(merged)),
        "files": file_stats,
        "columns": [str(c) for c in merged.columns],
    }
    return merged, meta


def osm_roles(layer_names: list[str]) -> dict[str, list[str]]:
    roles = {"roads": [], "railways": [], "water": [], "waterways": [], "landuse": [], "buildings": [], "pois": []}
    for name in layer_names:
        low = name.lower()
        if "road" in low:
            roles["roads"].append(name)
        elif "rail" in low:
            roles["railways"].append(name)
        elif "waterway" in low:
            roles["waterways"].append(name)
        elif "water" in low:
            roles["water"].append(name)
        elif "landuse" in low or "natural" in low:
            roles["landuse"].append(name)
        elif "building" in low:
            roles["buildings"].append(name)
        elif any(k in low for k in ("poi", "places", "traffic", "transport")):
            roles["pois"].append(name)
    return roles


def acquire_osm(ring: Polygon) -> tuple[dict[str, gpd.GeoDataFrame], dict]:
    zip_path = download(GEOFABRIK_URL, CACHE / "osm" / "beijing-latest-free.gpkg.zip")
    extracted = extract_zip(zip_path, CACHE / "osm" / "gpkg")
    gpkg_files = list(extracted.rglob("*.gpkg"))
    if not gpkg_files:
        raise RuntimeError("Geofabrik archive contained no GPKG")
    gpkg = gpkg_files[0]
    layers = [str(x[0]) for x in pyogrio.list_layers(gpkg)]
    roles = osm_roles(layers)
    output: dict[str, gpd.GeoDataFrame] = {}
    layer_stats = []
    for role, names in roles.items():
        frames = []
        for layer in names:
            info = pyogrio.read_info(gpkg, layer=layer)
            crs = info.get("crs") or "EPSG:4326"
            bbox = bbox_for_crs(ring, crs)
            try:
                df = pyogrio.read_dataframe(gpkg, layer=layer, bbox=bbox)
                if df.crs is None:
                    df = df.set_crs(crs, allow_override=True)
                df = clip_to_ring(df, ring)
                if not df.empty:
                    df["osm_layer"] = layer
                    frames.append(df)
                layer_stats.append({"layer": layer, "role": role, "ring_rows": int(len(df))})
                print(f"[OSM] {layer}: {len(df):,}")
            except Exception as exc:
                layer_stats.append({"layer": layer, "role": role, "error": repr(exc)})
                print(f"[OSM] skip {layer}: {exc}")
        if frames:
            output[role] = normalize_valid(gpd.GeoDataFrame(pd.concat(frames, ignore_index=True, sort=False), crs=4326))
        else:
            output[role] = gpd.GeoDataFrame(geometry=[], crs=4326)
    meta = {
        "url": GEOFABRIK_URL,
        "archive_sha256": sha256(zip_path),
        "gpkg": gpkg.name,
        "layers": layer_stats,
    }
    return output, meta


def write_geoparquet(gdf: gpd.GeoDataFrame, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gdf.empty:
        return {"path": None, "rows": 0}
    gdf.to_parquet(path, compression="zstd", index=False)
    return {"path": path.name, "rows": int(len(gdf)), "bytes": path.stat().st_size, "sha256": sha256(path)}


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ring = ring_wgs84()
    ring_utm = project_geom(ring, 4326, 32650)

    audit = {
        "schema_version": "1.0",
        "purpose": "Beijing Fourth Ring 1:1 Minecraft source stage",
        "ring_control_area_km2": ring_utm.area / 1_000_000,
        "ring_bbox_wgs84": list(ring.bounds),
        "sources": {},
        "outputs": {},
        "limitations": [
            "The acquisition mask uses a validated Fourth Ring control polygon; downstream processing must refine it from OSM carriageways.",
            "CMAB and OSM provide GIS/LoD1 geometry, not complete facade or interior reconstruction.",
        ],
    }

    ring_gdf = gpd.GeoDataFrame({"name": ["Beijing Fourth Ring acquisition mask"]}, geometry=[ring], crs=4326)
    audit["outputs"]["ring_wgs84"] = write_geoparquet(ring_gdf, OUT / "ring_fourth_control_wgs84.parquet")
    audit["outputs"]["ring_utm50n"] = write_geoparquet(ring_gdf.to_crs(32650), OUT / "ring_fourth_control_utm50n.parquet")

    buildings, cmab_meta = acquire_cmab(ring)
    audit["sources"]["cmab"] = cmab_meta
    audit["outputs"]["cmab_buildings"] = write_geoparquet(buildings, OUT / "cmab_buildings_fourth_ring_wgs84.parquet")
    sample = buildings.head(min(1000, len(buildings))).copy()
    sample.to_file(OUT / "cmab_buildings_sample.geojson", driver="GeoJSON")

    osm, osm_meta = acquire_osm(ring)
    audit["sources"]["osm"] = osm_meta
    for role, df in osm.items():
        audit["outputs"][f"osm_{role}"] = write_geoparquet(df, OUT / f"osm_{role}_fourth_ring_wgs84.parquet")

    srtm = download(SRTM_URL, OUT / "N39E116.hgt.gz")
    audit["sources"]["srtm"] = {"url": SRTM_URL}
    audit["outputs"]["srtm"] = {"path": srtm.name, "bytes": srtm.stat().st_size, "sha256": sha256(srtm)}

    (OUT / "README.txt").write_text(
        "Beijing Fourth Ring 1:1 Minecraft Stage-1 source bundle\n"
        "All vector layers are GeoParquet in EPSG:4326 unless the filename says UTM50N.\n"
        "CMAB: CC BY 4.0. Geofabrik OSM: ODbL. SRTM: source attribution required.\n"
        "This is a GIS/LoD1 source bundle; it is not a finished Minecraft behavior pack.\n",
        encoding="utf-8",
    )
    (OUT / "acquisition_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected_buildings": len(buildings), "outputs": audit["outputs"]}, indent=2))


if __name__ == "__main__":
    main()
