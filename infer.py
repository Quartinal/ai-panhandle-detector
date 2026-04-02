# infer.py
"""
Run the trained model on any image:
    python infer.py path/to/image.png
    python infer.py path/to/country.svg
    python infer.py --name "Namibia"
    python infer.py --name "Oklahoma"
    python infer.py --name "China"
    python infer.py --name "Chile" --cam
"""

import os
import argparse
import sys
import io
import urllib.request
import numpy as np
import cv2
import torch
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon as ShapelyPolygon

from train import PanhandleDetector, extract_geo_features, DEVICE, IMG_SIZE

CHECKPOINT = "checkpoints/panhandle_model.pt"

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


# ── Data fetchers ─────────────────────────────────────────────────────────────

def _fetch_geojson(url: str, label: str) -> gpd.GeoDataFrame:
    print(f"Downloading {label} from GitHub Natural Earth...")
    req = urllib.request.Request(
        url, headers={"User-Agent": "panhandle-detector/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    print(f"  {len(data)/1024/1024:.1f} MB — parsing...")
    return gpd.read_file(io.BytesIO(data))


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


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_col(gdf: gpd.GeoDataFrame, candidates: list) -> str:
    for c in candidates:
        if c in gdf.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(gdf.columns)}")


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Binarize, crop to content, pad to square, resize to IMG_SIZE."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)
    coords = cv2.findNonZero(binary)
    if coords is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    binary = binary[y:y + h, x:x + w]
    s   = max(w, h)
    pad = np.zeros((s, s), dtype=np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h,
        (s - w) // 2:(s - w) // 2 + w] = binary
    return cv2.resize(pad, (IMG_SIZE, IMG_SIZE))


def _geom_to_gray(geom) -> np.ndarray:
    """Render a shapely geometry to a grayscale numpy array."""
    fig, ax = plt.subplots(figsize=(2.56, 2.56), dpi=100)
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
    for p in polys:
        if not isinstance(p, ShapelyPolygon) or p.is_empty:
            continue
        xs, ys = p.exterior.xy
        ax.fill(xs, ys, color="white", linewidth=0)
        for interior in p.interiors:
            hx, hy = interior.xy
            ax.fill(hx, hy, color="black", linewidth=0)

    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black",
                bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    arr = np.frombuffer(buf.read(), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


def render_name_to_gray(name: str) -> np.ndarray:
    """
    Look up a region by name in Natural Earth data and render it to grayscale.
    Searches 110m countries first (fast), then 10m admin-1 (states/provinces).
    """
    # 1. Try countries (~400 KB download)
    print(f"Searching countries for '{name}'...")
    world    = _get_countries()
    name_col = _get_col(world, ["NAME", "name", "ADMIN", "admin", "NAME_LONG"])
    hit      = world[world[name_col].str.lower() == name.lower()]
    if not hit.empty:
        print(f"  Found: '{hit.iloc[0][name_col]}'")
        return _geom_to_gray(hit.iloc[0].geometry)

    # 2. Try admin-1 states/provinces (~25 MB download, cached after first use)
    print(f"  Not in countries. Searching states/provinces...")
    adm1         = _get_adm1()
    name_col_adm = _get_col(adm1, ["name", "NAME", "gn_name"])
    hit2         = adm1[adm1[name_col_adm].str.lower() == name.lower()]
    if not hit2.empty:
        print(f"  Found: '{hit2.iloc[0][name_col_adm]}'")
        return _geom_to_gray(hit2.iloc[0].geometry)

    raise ValueError(
        f"Region '{name}' not found in Natural Earth countries or admin-1.\n"
        f"Use the English name as it appears on naturalearthdata.com\n"
        f"e.g. 'Namibia', 'Oklahoma', 'British Columbia', 'Chile', 'China'"
    )


# ── Grad-CAM ─────────────────────────────────────────────────────────────────

def grad_cam(model: PanhandleDetector,
             img_t: torch.Tensor,
             geo_t: torch.Tensor) -> np.ndarray | None:
    activations, gradients = [], []
    target_layer = model.cnn[-3]  # last Conv2d before AdaptiveAvgPool2d

    fh = target_layer.register_forward_hook(
        lambda m, i, o: activations.append(o))
    bh = target_layer.register_full_backward_hook(
        lambda m, gi, go: gradients.append(go[0]))

    model.eval()
    logit = model(img_t, geo_t)
    model.zero_grad()
    logit.backward()
    fh.remove()
    bh.remove()

    if not activations or not gradients:
        return None

    w   = gradients[0].mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((w * activations[0]).sum(dim=1, keepdim=True))
    cam = cam / (cam.max() + 1e-8)
    return cam.squeeze().detach().cpu().numpy()


# ── Main inference ────────────────────────────────────────────────────────────

def infer(image_path: str = None, region_name: str = None,
          threshold: float = 0.5, show_cam: bool = False) -> dict:

    if not os.path.exists(CHECKPOINT):
        print(f"ERROR: No checkpoint at '{CHECKPOINT}'. Run 'python train.py' first.")
        sys.exit(1)

    model = PanhandleDetector().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()

    # Get grayscale image array
    if region_name:
        gray = render_name_to_gray(region_name)
    else:
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            try:
                import cairosvg
                png_bytes = cairosvg.svg2png(
                    url=image_path, output_width=512, output_height=512)
                arr  = np.frombuffer(png_bytes, dtype=np.uint8)
                gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            except Exception as e:
                print(f"Cannot load image '{image_path}': {e}")
                sys.exit(1)

    if gray is None:
        print("Failed to produce a valid image array.")
        sys.exit(1)

    # Preprocess
    binary = _binarize(gray)
    img_t  = (torch.tensor(binary, dtype=torch.float32)
               .unsqueeze(0).unsqueeze(0).to(DEVICE) / 255.0)
    geo_t  = (torch.tensor(extract_geo_features(binary), dtype=torch.float32)
               .unsqueeze(0).to(DEVICE))

    # Predict
    result = model.predict(img_t, geo_t, threshold)
    icon   = "PANHANDLE DETECTED" if result["has_panhandle"] else "No panhandle"
    print(f"\n{icon}  (confidence: {result['confidence']:.1%})")

    # Optional Grad-CAM
    if show_cam:
        cam = grad_cam(model, img_t, geo_t)
        if cam is not None:
            cam_r = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(binary, cmap="gray")
            axes[0].set_title("Input shape")
            axes[1].imshow(binary, cmap="gray")
            axes[1].imshow(cam_r, cmap="jet", alpha=0.5)
            axes[1].set_title("Panhandle location (Grad-CAM)")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(region_name or os.path.basename(image_path), fontsize=12)
            plt.tight_layout()
            out_path = "panhandle_cam.png"
            plt.savefig(out_path, dpi=120)
            plt.close(fig)
            print(f"Grad-CAM saved → {out_path}")
        else:
            print("Grad-CAM could not be computed.")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Detect panhandle shapes in map images.")
    parser.add_argument("image", nargs="?",
                        help="Path to a PNG/JPG/SVG map image")
    parser.add_argument("--name", metavar="REGION",
                        help="Region name to auto-render from Natural Earth "
                             "(e.g. 'Namibia', 'Oklahoma', 'Chile', 'China')")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Classification threshold (default: 0.5)")
    parser.add_argument("--cam", action="store_true",
                        help="Save a Grad-CAM heatmap → panhandle_cam.png")
    args = parser.parse_args()

    if not args.image and not args.name:
        parser.print_help()
        sys.exit(1)

    infer(image_path=args.image,
          region_name=args.name,
          threshold=args.threshold,
          show_cam=args.cam)