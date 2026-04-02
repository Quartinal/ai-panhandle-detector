# data/render.py
"""
Renders every labeled region to PNG/SVG using GeoPandas + Natural Earth GeoJSON
hosted on GitHub raw (no CDN, no 403).

Instead of downloading extra web images, this script generates multiple
augmented variants of each region to bulk up the training set:
  - original
  - rotated versions (90, 180, 270 degrees)
  - horizontally and vertically flipped
  - slightly zoomed in/out
  - different projections (where applicable)

Outputs:
  dataset/bitmaps/   -> white-on-black PNGs
  dataset/svgs/      -> SVG outlines (original only)
  dataset/labels.csv -> unified manifest
"""

import os
import io
import csv
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import cv2
from shapely.geometry import Polygon
from shapely.affinity import rotate as shapely_rotate, scale as shapely_scale
import logging
import urllib.request

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

OUT_BITMAP = "dataset/bitmaps"
OUT_SVG    = "dataset/svgs"
OUT_CSV    = "dataset/labels.csv"
IMG_SIZE   = 256

os.makedirs(OUT_BITMAP, exist_ok=True)
os.makedirs(OUT_SVG,    exist_ok=True)

# ── URLs — Natural Earth GeoJSON on GitHub raw (no auth, no 403) ─────────────

COUNTRIES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_110m_admin_0_countries.geojson"
)
ADM1_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_10m_admin_1_states_provinces.geojson"
)

_COUNTRIES_CACHE = None
_ADM1_CACHE      = None


# ── Download helpers ──────────────────────────────────────────────────────────

def _fetch_geojson(url: str, label: str) -> gpd.GeoDataFrame:
    log.info(f"Downloading {label} ...")
    log.info(f"  {url}")
    req = urllib.request.Request(
        url, headers={"User-Agent": "panhandle-detector/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    log.info(f"  {len(data)/1024/1024:.1f} MB received — parsing ...")
    gdf = gpd.read_file(io.BytesIO(data))
    log.info(f"  {len(gdf)} features loaded.")
    return gdf


def _get_countries() -> gpd.GeoDataFrame:
    global _COUNTRIES_CACHE
    if _COUNTRIES_CACHE is None:
        _COUNTRIES_CACHE = _fetch_geojson(COUNTRIES_URL, "110m countries")
    return _COUNTRIES_CACHE


def _get_adm1() -> gpd.GeoDataFrame:
    global _ADM1_CACHE
    if _ADM1_CACHE is None:
        _ADM1_CACHE = _fetch_geojson(ADM1_URL, "10m admin-1 states/provinces")
    return _ADM1_CACHE


# ── Utilities ─────────────────────────────────────────────────────────────────

def _slug(name: str) -> str:
    return (name.lower()
                .replace(" ", "_")
                .replace(".", "")
                .replace("'", "")
                .replace("(", "")
                .replace(")", ""))


def _get_col(gdf: gpd.GeoDataFrame, candidates: list) -> str:
    for c in candidates:
        if c in gdf.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(gdf.columns)}")


# ── Core renderer ─────────────────────────────────────────────────────────────

def _render_geom_to_array(geom, size: int = IMG_SIZE) -> np.ndarray:
    """Render a shapely geometry to a white-on-black numpy uint8 array."""
    fig, ax = plt.subplots(figsize=(size / 100, size / 100), dpi=100)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    ax.axis("off")

    minx, miny, maxx, maxy = geom.bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    span   = max(maxx - minx, maxy - miny) * 1.05
    ax.set_xlim(cx - span / 2, cx + span / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)

    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for poly in polys:
        if not isinstance(poly, Polygon) or poly.is_empty:
            continue
        xs, ys = poly.exterior.xy
        ax.fill(xs, ys, color="white", linewidth=0)
        for interior in poly.interiors:
            hx, hy = interior.xy
            ax.fill(hx, hy, color="black", linewidth=0)

    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100,
                facecolor="black", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    arr = np.frombuffer(buf.read(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (size, size))


def _save_png(arr: np.ndarray, path: str):
    cv2.imwrite(path, arr)


def _array_to_svg(arr: np.ndarray, path: str, size: int = IMG_SIZE):
    """Save the bitmap array as a simple SVG (embedded raster, not vector paths).
    For training purposes this is sufficient."""
    import base64
    _, buf = cv2.imencode(".png", arr)
    b64 = base64.b64encode(buf).decode()
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{size}" height="{size}">'
        f'<rect width="{size}" height="{size}" fill="black"/>'
        f'<image href="data:image/png;base64,{b64}" '
        f'width="{size}" height="{size}"/>'
        f'</svg>'
    )
    with open(path, "w") as f:
        f.write(svg)


# ── Augmentation variants ─────────────────────────────────────────────────────

def _augmented_variants(geom):
    """
    Yield (variant_suffix, augmented_geometry) tuples.
    All augmentations are done in geometry space (before rasterizing)
    so each variant is geometrically distinct — not just a pixel transform.
    The panhandle relationship is preserved under rotation/reflection.
    """
    cx = (geom.bounds[0] + geom.bounds[2]) / 2
    cy = (geom.bounds[1] + geom.bounds[3]) / 2

    yield "orig", geom

    # Cardinal rotations
    for angle in [90, 180, 270]:
        yield f"rot{angle}", shapely_rotate(geom, angle, origin=(cx, cy))

    # Horizontal flip (mirror left-right)
    yield "fliph", shapely_scale(geom, xfact=-1, yfact=1, origin=(cx, cy))

    # Vertical flip (mirror top-bottom)
    yield "flipv", shapely_scale(geom, xfact=1, yfact=-1, origin=(cx, cy))

    # Diagonal flip (rotate 90 + fliph)
    rot90 = shapely_rotate(geom, 90, origin=(cx, cy))
    cx2   = (rot90.bounds[0] + rot90.bounds[2]) / 2
    cy2   = (rot90.bounds[1] + rot90.bounds[3]) / 2
    yield "rot90fliph", shapely_scale(rot90, xfact=-1, yfact=1, origin=(cx2, cy2))

    # Slight zoom in (scale up 1.3× — crops edges, emphasises panhandle)
    yield "zoom13", shapely_scale(geom, xfact=1.3, yfact=1.3, origin=(cx, cy))

    # Slight zoom out (scale down 0.75× — more whitespace around shape)
    yield "zoom075", shapely_scale(geom, xfact=0.75, yfact=0.75, origin=(cx, cy))


# ── Render pipeline ───────────────────────────────────────────────────────────

def render_group(gdf: gpd.GeoDataFrame, name_col: str,
                 label_dict: dict, group_tag: str, records: list,
                 augment: bool = True):
    """Render every labeled region in gdf, with augmented variants."""
    if gdf is None or gdf.empty:
        log.warning(f"Skipping {group_tag} — GeoDataFrame is None or empty")
        return

    if gdf.crs is not None:
        gdf = gdf.to_crs(epsg=4326)

    for _, row in gdf.iterrows():
        region_name = str(row[name_col])
        if region_name not in label_dict:
            continue

        label = label_dict[region_name]
        slug  = _slug(region_name)
        geom  = row.geometry

        if geom is None or geom.is_empty:
            log.warning(f"  Empty geometry: {region_name}")
            continue

        variants = list(_augmented_variants(geom)) if augment else [("orig", geom)]

        first = True
        for suffix, vgeom in variants:
            fname    = f"{group_tag}__{slug}__{suffix}"
            png_path = os.path.join(OUT_BITMAP, fname + ".png")
            svg_path = os.path.join(OUT_SVG,    fname + ".svg")

            try:
                arr = _render_geom_to_array(vgeom)
                _save_png(arr, png_path)

                # Only write SVG for the original (saves disk space)
                if suffix == "orig":
                    _array_to_svg(arr, svg_path)
                else:
                    svg_path = ""

                records.append({
                    "name":     region_name,
                    "group":    group_tag,
                    "variant":  suffix,
                    "label":    label,
                    "png_path": png_path,
                    "svg_path": svg_path,
                })

                if first:
                    log.info(f"  ✓ {region_name} (label={label}) — "
                             f"{len(variants)} variants")
                    first = False

            except Exception as e:
                log.error(f"  ✗ {region_name} [{suffix}]: {e}")


def render_all():
    from data.labels import (US_STATE_LABELS, COUNTRY_LABELS,
                              CANADA_PROVINCE_LABELS, AUSTRALIA_STATE_LABELS)
    records = []

    # ── World countries ───────────────────────────────────────────────────────
    log.info("=== Rendering world countries ===")
    world    = _get_countries()
    name_col = _get_col(world, ["NAME", "name", "ADMIN", "admin", "NAME_LONG"])
    render_group(world, name_col, COUNTRY_LABELS, "country", records)

    # ── US states ─────────────────────────────────────────────────────────────
    log.info("=== Rendering US states ===")
    adm1 = _get_adm1()   # cached — no second download

    iso_col  = _get_col(adm1, ["iso_a2", "adm0_a3"])
    us       = adm1[adm1[iso_col] == "US"].copy()
    if us.empty:
        adm_col = _get_col(adm1, ["admin", "adm0_name", "geonunit"])
        us = adm1[adm1[adm_col].str.lower() == "united states of america"].copy()

    if not us.empty:
        name_col_us = _get_col(us, ["name", "NAME", "gn_name"])
        render_group(us, name_col_us, US_STATE_LABELS, "us_state", records)

    # ── Canadian provinces ────────────────────────────────────────────────────
    log.info("=== Rendering Canadian provinces ===")
    ca = adm1[adm1[iso_col] == "CA"].copy()
    if not ca.empty:
        name_col_ca = _get_col(ca, ["name", "NAME", "gn_name"])
        render_group(ca, name_col_ca, CANADA_PROVINCE_LABELS, "ca_province", records)

    # ── Australian states ─────────────────────────────────────────────────────
    log.info("=== Rendering Australian states ===")
    au = adm1[adm1[iso_col] == "AU"].copy()
    if not au.empty:
        name_col_au = _get_col(au, ["name", "NAME", "gn_name"])
        render_group(au, name_col_au, AUSTRALIA_STATE_LABELS, "au_state", records)

    # ── Write CSV manifest ────────────────────────────────────────────────────
    fieldnames = ["name", "group", "variant", "label", "png_path", "svg_path"]
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    pos = sum(1 for r in records if int(r["label"]) == 1)
    neg = sum(1 for r in records if int(r["label"]) == 0)
    log.info(f"\nDone! {len(records)} images — {pos} positive, {neg} negative")
    log.info(f"Labels saved to {OUT_CSV}")
    return records


if __name__ == "__main__":
    render_all()