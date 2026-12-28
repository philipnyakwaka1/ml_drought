# %cd /content/ml_drought
# !python -m src.preprocessor.whittaker_baseline \
#   --raw-dir /content/drive/MyDrive/GEE_MODIS_1km_8Day_Whittaker_2002_2025_latest \
#   --output-root /content/drive/MyDrive/ml_drought/data_whittaker_1km \
#   --counties-path /content/drive/MyDrive/ml_drought/data_nowhittaker_sorted/boundaries/kenya_counties.gpkg \
#   --calibrate-lambda

# %cd /content/ml_drought
# !python -m src.preprocessor.whittaker_nrt \
#   --mode hindcast \
#   --raw-dir /content/drive/MyDrive/GEE_MODIS_1km_8Day_Whittaker_2002_2025_latest \
#   --output-root /content/drive/MyDrive/ml_drought/data_whittaker_1km \
#   --counties-path /content/drive/MyDrive/ml_drought/data_nowhittaker_sorted/boundaries/kenya_counties.gpkg

# ------------------------------------------------------------------------------
# Authentic Mean MODIS NDVI Across Kenya — Training Period (2002–2019)
# Uses custom reddish-brown to deep-green colormap & downloads PNG in Colab
# ------------------------------------------------------------------------------
from pathlib import Path
import warnings

from google.colab import files, drive
drive.mount('/content/drive')
import geopandas as gpd
from IPython.display import Image, display
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import shapely
import xarray as xr

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & FILE PATHS
# ==============================================================================
DATA_DIR = Path("/content/drive/MyDrive/ml_drought/data")
NDVI_NC_PATH = DATA_DIR / "interim/modis_ndvi_preprocessed/data_modis_ndvi_kenya.nc"
COUNTIES_PATH = DATA_DIR / "boundaries/kenya_counties.gpkg"
COUNTY_NAME_COL = "adm1_name"

TRAIN_START = "2002-01-01"
TRAIN_END = "2019-12-31"

LOCAL_OUT_PNG = Path("/content/mean_modis_ndvi_kenya_2002_2019_ecological.png")
DRIVE_OUT_PNG = (
    DATA_DIR
    / "models/unsmoothed_one_month_forecast_NDVI/ealstm/analysis/mean_modis_ndvi_kenya_2002_2019_ecological.png"
)

HIGHLIGHT_COUNTIES = ["TURKANA", "MARSABIT", "WAJIR", "MANDERA"]

# ==============================================================================
# 2. COMPUTE EXACT 2002–2019 TRAINING-PERIOD MEAN NDVI
# ==============================================================================
with xr.open_dataset(NDVI_NC_PATH) as ds:
    ndvi_var = "ndvi" if "ndvi" in ds.data_vars else [
        v for v in ds.data_vars if v != "spatial_ref"
    ][0]
    ndvi_train = ds[ndvi_var].sel(time=slice(TRAIN_START, TRAIN_END))
    mean_ndvi_da = ndvi_train.mean(dim="time", skipna=True)

    lats = mean_ndvi_da.lat.values
    lons = mean_ndvi_da.lon.values
    mean_ndvi = mean_ndvi_da.values.astype(np.float32)

print(
    f"Computed {TRAIN_START[:4]}–{TRAIN_END[:4]} Mean NDVI from {ndvi_train.sizes['time']} months "
    f"(valid pixel range: {np.nanmin(mean_ndvi):.3f} to {np.nanmax(mean_ndvi):.3f})."
)

# ==============================================================================
# 3. LOAD KENYA BOUNDARIES & MASK PIXELS OUTSIDE KENYA
# ==============================================================================
gdf = gpd.read_file(COUNTIES_PATH)
if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)

gdf[COUNTY_NAME_COL] = gdf[COUNTY_NAME_COL].astype(str).str.strip()
gdf["_name_upper"] = gdf[COUNTY_NAME_COL].str.upper()

kenya_boundary = (
    gdf.geometry.union_all()
    if hasattr(gdf.geometry, "union_all")
    else gdf.geometry.unary_union
)

lon_grid, lat_grid = np.meshgrid(lons, lats)
if hasattr(shapely, "contains_xy"):
    in_kenya = shapely.contains_xy(kenya_boundary, lon_grid, lat_grid)
else:
    pts = gpd.GeoSeries(
        gpd.points_from_xy(lon_grid.flatten(), lat_grid.flatten()), crs="EPSG:4326"
    )
    in_kenya = pts.within(kenya_boundary).to_numpy().reshape(lat_grid.shape)

mean_ndvi_cropped = np.where(in_kenya, mean_ndvi, np.nan)

# ==============================================================================
# 4. BUILD ECOLOGICAL COLORMAP (REDDISH-BROWN -> WARM SAND -> DEEP GREEN)
# ==============================================================================
ndvi_cmap = mcolors.LinearSegmentedColormap.from_list(
    "ndvi_brown_green",
    [
        (0.00, "#8C2D19"),  # Deep reddish-brown near 0.0 (barren / hyper-arid)
        (0.22, "#C86D51"),  # Terracotta / arid brown (~0.18)
        (0.42, "#E5D3B3"),  # Warm sand / semi-arid transition (~0.35)
        (0.65, "#74C476"),  # Vibrant mid-green (~0.55)
        (1.00, "#005A32"),  # Deep forest green (~0.85)
    ],
)
ndvi_cmap.set_bad(color="white", alpha=0.0)

# ==============================================================================
# 5. RENDER DATA-AUTHENTIC MAP & DOWNLOAD
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.2, 9.2), dpi=300)

im = ax.pcolormesh(
    lons,
    lats,
    mean_ndvi_cropped,
    cmap=ndvi_cmap,
    vmin=0.0,
    vmax=0.85,
    shading="auto",
)

# Subtle county borders
gdf.boundary.plot(ax=ax, color="#1F2937", linewidth=0.45, alpha=0.65, zorder=3)

# Highlighted dashed white borders & dark rounded badges for the 4 ASAL counties
asal_gdf = gdf[gdf["_name_upper"].isin(HIGHLIGHT_COUNTIES)].copy()
asal_gdf.boundary.plot(
    ax=ax, color="#FFFFFF", linewidth=1.35, linestyle="--", alpha=0.95, zorder=4
)

# Crisp national Kenya outline
gpd.GeoSeries([kenya_boundary], crs="EPSG:4326").boundary.plot(
    ax=ax, color="#111827", linewidth=1.35, zorder=5
)

label_offsets = {
    "TURKANA": (-0.15, 0.05),
    "MARSABIT": (0.00, -0.05),
    "WAJIR": (0.05, 0.00),
    "MANDERA": (0.05, -0.05),
}
for _, row in asal_gdf.iterrows():
    cname = row["_name_upper"]
    pt = row.geometry.representative_point()
    dx, dy = label_offsets.get(cname, (0.0, 0.0))
    ax.text(
        pt.x + dx,
        pt.y + dy,
        cname,
        ha="center",
        va="center",
        color="white",
        fontsize=8.0,
        fontweight="bold",
        zorder=6,
        bbox=dict(
            boxstyle="round,pad=0.26",
            facecolor="#1E293B",
            edgecolor="none",
            alpha=0.88,
        ),
    )

cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03, shrink=0.76)
cbar.set_ticks(np.arange(0.0, 0.85, 0.1))
cbar.ax.tick_params(labelsize=9.5)
cbar.set_label("Mean NDVI (MOD13Q1, 0.1° Grid)", fontsize=10, fontweight="bold")

ax.set_xlim(33.65, 42.25)
ax.set_ylim(-4.85, 5.75)
ax.set_title(
    "Mean MODIS NDVI Across Kenya — Training Period (2002–2019)",
    fontsize=11.5,
    fontweight="bold",
    pad=10,
)
ax.set_xlabel("Longitude (°E)", fontsize=10, fontweight="bold")
ax.set_ylabel("Latitude (°N)", fontsize=10, fontweight="bold")
ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.45, color="#CBD5E1")

plt.tight_layout()
plt.savefig(LOCAL_OUT_PNG, dpi=300, bbox_inches="tight")

if DRIVE_OUT_PNG.parent.exists():
    plt.savefig(DRIVE_OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved copy to Google Drive: {DRIVE_OUT_PNG}")

plt.close(fig)

display(Image(filename=str(LOCAL_OUT_PNG)))
files.download(str(LOCAL_OUT_PNG))




##===============================================================================

# ------------------------------------------------------------------------------
# MODIS NDVI & VCI Post-Reference Diagnostic Audit (2002–2019 Reference Period)
# Cache-free reload + direct read of ConditionIndex modis_VCI / modis_VCI3M
# ------------------------------------------------------------------------------
import datetime
from pathlib import Path
import shutil
import warnings
from google.colab import drive

drive.mount("/content/drive", force_remount=True)

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & CACHE-FREE FILE STAGING
# ==============================================================================
DATA_DIR = Path("/content/drive/MyDrive/ml_drought/data_v3")
DRIVE_NDVI_NC_PATH = DATA_DIR / "interim/modis_ndvi_preprocessed/data_modis_ndvi_kenya.nc"
COUNTIES_PATH = DATA_DIR / "boundaries/kenya_counties.gpkg"
COUNTY_NAME_COL = "adm1_name"
ASAL_COUNTIES = ["MARSABIT", "MANDERA", "TURKANA", "WAJIR"]

REF_START, REF_END = "2002-01-01", "2019-12-31"
VAL_START, VAL_END = "2020-01-01", "2022-12-31"
TEST_START, TEST_END = "2023-01-01", "2025-12-31"
MIN_DENOM = 0.05  # Must match ConditionIndex threshold

# Copy fresh to /tmp to bypass Drive FUSE and xarray LRU file caching
LOCAL_NC_PATH = Path("/tmp/audit_data_modis_ndvi_kenya.nc")
if LOCAL_NC_PATH.exists():
    LOCAL_NC_PATH.unlink()
shutil.copy2(DRIVE_NDVI_NC_PATH, LOCAL_NC_PATH)

mtime = datetime.datetime.fromtimestamp(DRIVE_NDVI_NC_PATH.stat().st_mtime)
print(f"NDVI source : {DRIVE_NDVI_NC_PATH}")
print(f"Last updated: {mtime}")

# ==============================================================================
# 2. LOAD KENYA & ASAL SPATIAL MASKS
# ==============================================================================
gdf = gpd.read_file(COUNTIES_PATH)
if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)
gdf["_upper"] = gdf[COUNTY_NAME_COL].astype(str).str.strip().str.upper()

kenya_geom = (
    gdf.geometry.union_all()
    if hasattr(gdf.geometry, "union_all")
    else gdf.geometry.unary_union
)
asal_gdf = gdf[gdf["_upper"].isin(ASAL_COUNTIES)]
asal_geom = (
    asal_gdf.geometry.union_all()
    if hasattr(asal_gdf.geometry, "union_all")
    else asal_gdf.geometry.unary_union
)

# ==============================================================================
# 3. LOAD NDVI & PRECOMPUTED VCI1M / VCI3M (WITH cache=False)
# ==============================================================================
with xr.open_dataset(LOCAL_NC_PATH, cache=False) as ndvi_ds:
    ndvi_ds.load()
    print(f"Dataset vars : {list(ndvi_ds.data_vars)} | attrs: {ndvi_ds.attrs}")
    ndvi_var = "ndvi" if "ndvi" in ndvi_ds.data_vars else [
        v for v in ndvi_ds.data_vars if v != "spatial_ref"
    ][0]
    times = pd.DatetimeIndex(ndvi_ds.time.values)
    lats = ndvi_ds.lat.values
    lons = ndvi_ds.lon.values
    ndvi = ndvi_ds[ndvi_var].values.astype(np.float64)

    has_precomputed_vci1m = "modis_VCI" in ndvi_ds.data_vars
    has_precomputed_vci3m = "modis_VCI3M" in ndvi_ds.data_vars
    vci1m_pre = ndvi_ds["modis_VCI"].values.astype(np.float64) if has_precomputed_vci1m else None
    vci3m_pre = ndvi_ds["modis_VCI3M"].values.astype(np.float64) if has_precomputed_vci3m else None

lon_grid, lat_grid = np.meshgrid(lons, lats)
if hasattr(shapely, "contains_xy"):
    in_kenya = shapely.contains_xy(kenya_geom, lon_grid, lat_grid)
    in_asal = shapely.contains_xy(asal_geom, lon_grid, lat_grid)
else:
    pts = gpd.GeoSeries(
        gpd.points_from_xy(lon_grid.flatten(), lat_grid.flatten()), crs="EPSG:4326"
    )
    in_kenya = pts.within(kenya_geom).to_numpy().reshape(lat_grid.shape)
    in_asal = pts.within(asal_geom).to_numpy().reshape(lat_grid.shape)

# Compute strict 2002–2019 per-calendar-month min/max climatology for Table 2 diagnostics
train_mask = (times >= REF_START) & (times <= REF_END)
ref_min = np.full((12, len(lats), len(lons)), np.nan, dtype=np.float64)
ref_max = np.full((12, len(lats), len(lons)), np.nan, dtype=np.float64)

for mo in range(1, 13):
    m_idx = train_mask & (times.month == mo)
    slice_m = ndvi[m_idx]
    has_val = np.isfinite(slice_m).any(axis=0)
    ref_min[mo - 1] = np.where(
        has_val, np.nanmin(np.where(has_val, slice_m, np.inf), axis=0), np.nan
    )
    ref_max[mo - 1] = np.where(
        has_val, np.nanmax(np.where(has_val, slice_m, -np.inf), axis=0), np.nan
    )

ref_denom = ref_max - ref_min

# Use precomputed ConditionIndex outputs directly when present; enforce MIN_DENOM otherwise
if has_precomputed_vci1m:
    vci1m = vci1m_pre
    print("Using precomputed `modis_VCI` directly from dataset.")
else:
    vci1m = np.full_like(ndvi, np.nan)
    for t, dt in enumerate(times):
        m0 = dt.month - 1
        rmin = ref_min[m0]
        rden = ref_denom[m0]
        valid = np.isfinite(ndvi[t]) & np.isfinite(rmin) & (rden >= MIN_DENOM)
        vci1m[t, valid] = 100.0 * (ndvi[t, valid] - rmin[valid]) / rden[valid]

if has_precomputed_vci3m:
    vci3m = vci3m_pre
    print("Using precomputed `modis_VCI3M` directly from dataset.")
else:
    vci3m = np.full_like(ndvi, np.nan)
    for t in range(2, len(times)):
        win = vci1m[t - 2 : t + 1]
        all_ok = np.isfinite(win).all(axis=0)
        vci3m[t, all_ok] = np.mean(win[:, all_ok], axis=0)

# ==============================================================================
# 4. METRIC BLOCK A: NaN COMPARISON (NDVI vs. VCI1M vs. VCI3M ON KENYA LAND)
# ==============================================================================
print("\n" + "=" * 88)
print("A. KENYA TERRESTRIAL PIXEL COMPLETENESS & NaN COMPARISON (NDVI vs. VCI1M vs. VCI3M)")
print("=" * 88)
periods = {
    "Train (2002–2019)": (times >= REF_START) & (times <= REF_END),
    "Val   (2020–2022)": (times >= VAL_START) & (times <= VAL_END),
    "Test  (2023–2025)": (times >= TEST_START) & (times <= TEST_END),
    "Post-Ref (2020–2025)": (times >= VAL_START) & (times <= TEST_END),
    "Full  (2002–2025)": np.ones(len(times), dtype=bool),
}
for label, tmask in periods.items():
    sub_ndvi = ndvi[tmask][:, in_kenya]
    sub_v1 = vci1m[tmask][:, in_kenya]
    sub_v3 = vci3m[tmask][:, in_kenya]
    print(
        f"{label:22s} | Months: {tmask.sum():3d} | "
        f"NDVI NaN: {np.isnan(sub_ndvi).mean() * 100:5.2f}% | "
        f"VCI1M NaN: {np.isnan(sub_v1).mean() * 100:5.2f}% | "
        f"VCI3M NaN: {np.isnan(sub_v3).mean() * 100:5.2f}%"
    )

# ==============================================================================
# 5. METRIC BLOCK B: OUT-OF-BOUNDS [0, 100] & DENOMINATOR COLLAPSE AUDIT
# ==============================================================================
print("\n" + "=" * 88)
print("B. OUT-OF-BOUNDS [0, 100] & DENOMINATOR COLLAPSE BREAKDOWN")
print("=" * 88)

tr_v1 = vci1m[train_mask][:, in_kenya]
tr_v3 = vci3m[train_mask][:, in_kenya]
print(
    f"Train (2002–2019) VCI1M Min/Max: {np.nanmin(tr_v1):.2f} / {np.nanmax(tr_v1):.2f} | "
    f"VCI3M Min/Max: {np.nanmin(tr_v3):.2f} / {np.nanmax(tr_v3):.2f}"
)

def summarize_oob(arr_3d: np.ndarray, tmask: np.ndarray, region_mask: np.ndarray, tag: str):
    t_indices = np.where(tmask)[0]
    vals_list, denoms_list = [], []
    for t in t_indices:
        m0 = times[t].month - 1
        v_slice = arr_3d[t][region_mask]
        d_slice = ref_denom[m0][region_mask]
        ok = np.isfinite(v_slice) & np.isfinite(d_slice)
        vals_list.append(v_slice[ok])
        denoms_list.append(d_slice[ok])
    vals = np.concatenate(vals_list)
    denoms = np.concatenate(denoms_list)

    oob = (vals < 0.0) | (vals > 100.0)
    high = vals > 100.0
    low = vals < 0.0
    mod_oob = ((vals > 100.0) & (vals <= 200.0)) | ((vals < 0.0) & (vals >= -100.0))
    severe = (vals > 200.0) | (vals < -100.0)
    extreme_500 = (vals > 500.0) | (vals < -500.0)

    mod_share = (mod_oob.sum() / max(1, oob.sum())) * 100.0
    mod_med_denom = float(np.median(denoms[mod_oob])) if mod_oob.any() else float("nan")
    sev_pct_total = (severe.sum() / max(1, len(vals))) * 100.0
    ext_pct_total = (extreme_500.sum() / max(1, len(vals))) * 100.0

    print(
        f"[{tag}]\n"
        f"  Valid Pixel-Months : {len(vals):,}\n"
        f"  Break [0, 100]     : {oob.mean() * 100:.2f}% "
        f"(>100: {high.mean() * 100:.2f}% | <0: {low.mean() * 100:.2f}%)\n"
        f"  Moderate Overshoot : {mod_share:.2f}% of OOB pixels in [-100,0) U (100,200] "
        f"(Median Denom: {mod_med_denom:.4f})\n"
        f"  Severe Collapse    : {sev_pct_total:.4f}% of all pixels (|VCI|>200 or <-100); "
        f"{ext_pct_total:.4f}% extreme (>500 or <-500)\n"
        f"  Min / Max VCI      : {vals.min():.2f} / {vals.max():.2f}"
    )

post_mask = (times >= VAL_START) & (times <= TEST_END)
test_mask = (times >= TEST_START) & (times <= TEST_END)

summarize_oob(vci1m, post_mask, in_kenya, "VCI1M | Kenya | Post-Ref 2020–2025")
summarize_oob(vci1m, post_mask, in_asal,  "VCI1M | ASAL  | Post-Ref 2020–2025")
summarize_oob(vci1m, test_mask, in_kenya, "VCI1M | Kenya | Holdout Test 2023–2025")
summarize_oob(vci1m, test_mask, in_asal,  "VCI1M | ASAL  | Holdout Test 2023–2025")
summarize_oob(vci3m, test_mask, in_kenya, "VCI3M | Kenya | Holdout Test 2023–2025")
summarize_oob(vci3m, test_mask, in_asal,  "VCI3M | ASAL  | Holdout Test 2023–2025")

# ==============================================================================
# 6. METRIC BLOCK C: TABLE 2 SNAPSHOT (TOP 6 EXTREME HIGH & TOP 6 EXTREME LOW)
# ==============================================================================
print("\n" + "=" * 88)
print("C. TABLE 2 SNAPSHOT: EXTREME TEST-PERIOD VCI PIXELS (2023–2025) vs. 2002–2019 BOUNDS")
print("=" * 88)

records = []
for t in np.where(test_mask)[0]:
    m0 = times[t].month - 1
    dt_str = times[t].strftime("%Y-%m")
    v1_slice = vci1m[t]
    v3_slice = vci3m[t]
    cand = in_kenya & np.isfinite(v1_slice) & ((v1_slice > 200.0) | (v1_slice < -100.0))
    ii, jj = np.where(cand)
    for r_idx, c_idx in zip(ii, jj):
        records.append({
            "Date": dt_str,
            "Lat": round(float(lats[r_idx]), 2),
            "Lon": round(float(lons[c_idx]), 2),
            "Obs_NDVI": round(float(ndvi[t, r_idx, c_idx]), 4),
            "Ref_Min": round(float(ref_min[m0, r_idx, c_idx]), 4),
            "Ref_Max": round(float(ref_max[m0, r_idx, c_idx]), 4),
            "Denom": round(float(ref_denom[m0, r_idx, c_idx]), 4),
            "Train_Bounds": "0.0 / 100.0",
            "Test_VCI1M": round(float(v1_slice[r_idx, c_idx]), 2),
            "Test_VCI3M": (
                round(float(v3_slice[r_idx, c_idx]), 2)
                if np.isfinite(v3_slice[r_idx, c_idx])
                else np.nan
            ),
        })

if records:
    ext_df = pd.DataFrame(records)
    top_high = ext_df.sort_values("Test_VCI1M", ascending=False).head(6).copy()
    top_high.insert(0, "Type", "EXTREME HIGH")

    top_low = ext_df.sort_values("Test_VCI1M", ascending=True).head(6).copy()
    top_low.insert(0, "Type", "EXTREME LOW")

    table2_df = pd.concat([top_high, top_low], ignore_index=True)
    print(table2_df.to_string(index=False))
else:
    print("Zero pixels exceeded |VCI1M| > 200 or < -100 in Holdout Test (2023–2025).")


#================================================================================

results = evaluator.evaluate_test_set(model)
shap_df = evaluator.compute_shap_ranking(model, num_samples=250)

# Display the full per-county RMSE & R2 table saved by evaluate_counties()
import pandas as pd
metrics_csv = evaluator.analysis_dir / "county_metrics.csv"
print(pd.read_csv(metrics_csv).to_string(index=False))


#================================================================================

# ------------------------------------------------------------------------------
# STEP 6: Full Evaluation (ASAL + Wet/Coastal Counties), Cropped Static Clusters,
#         and Dynamic-Only SHAP Interpretability (Lees et al., 2022)
# ------------------------------------------------------------------------------
import importlib
from pathlib import Path
import shutil
import warnings

from IPython.display import Image, display
import torch

import src.analysis.evaluation_vci as eval_mod
from src.models.dataloader import EALSTMDataLoader
from src.models.ealstm import EALSTMNetwork

warnings.filterwarnings("ignore", message="Pandas requires version.*bottleneck.*")
importlib.reload(eval_mod)
ModelEvaluator = eval_mod.ModelEvaluator

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
DATA_DIR = Path("/content/drive/MyDrive/ml_drought/data_v3")
EXPERIMENT = "one_month_forecast_VCI3M"

COUNTIES_PATH = DATA_DIR / "boundaries/kenya_counties.gpkg"
COUNTY_NAME_COL = "adm1_name"
TARGET_COUNTIES = [
    "Marsabit",
    "Mandera",
    "Turkana",
    "Wajir",
    "Homa Bay",
    "Kiambu",
    "Kilifi",
]

LOCAL_MODEL_DIR = DATA_DIR / "models" / EXPERIMENT / "ealstm"
DRIVE_OUTPUT_DIR = Path(
    f"/content/drive/MyDrive/ml_drought/data/models/{EXPERIMENT}/ealstm"
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================================================================
# 2. REUSE MODEL IN MEMORY OR LOAD BEST CHECKPOINT STANDALONE
# ==============================================================================
if "trainer" in globals() and getattr(trainer, "model", None) is not None:
    model = trainer.model
    model.to(DEVICE).eval()
    print(f"Using trainer.model currently in memory (experiment: {EXPERIMENT}).")
else:
    ckpt_path = LOCAL_MODEL_DIR / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    probe_loader = EALSTMDataLoader(
        data_path=DATA_DIR,
        mode="test",
        experiment=EXPERIMENT,
        batch_size=16,
        shuffle=False,
        device=DEVICE,
    )
    x_d_sample, x_s_sample, _, _ = next(probe_loader.get_batches())

    model = EALSTMNetwork(
        dynamic_size=x_d_sample.shape[-1],
        static_size=x_s_sample.shape[-1],
        hidden_size=64,
        rnn_dropout=0.25,
    ).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    print(f"Loaded best checkpoint from: {ckpt_path}")

# ==============================================================================
# 3. RUN HOLDOUT TEST EVALUATION, CROPPED CLUSTERING & DYNAMIC-ONLY SHAP
# ==============================================================================
evaluator = ModelEvaluator(
    data_path=DATA_DIR,
    target_variable="modis_VCI3M",
    device=DEVICE,
    counties_path=COUNTIES_PATH,
    county_name_col=COUNTY_NAME_COL,
    target_counties=TARGET_COUNTIES,
    experiment=EXPERIMENT,
)
results = evaluator.evaluate_test_set(model)

shap_ranking = evaluator.compute_shap_ranking(
    model=model,
    feature_names=None,
    num_samples=200,
    include_month_onehot=False,
)

# ==============================================================================
# 4. PREVIEW GENERATED DIAGNOSTIC FIGURES INLINE IN COLAB
# ==============================================================================
for plot_name in [
    "confusion_matrix.png",
    "scatter_obs_pred.png",
    "county_timeseries.png",
    "static_clusters_map.png",
    "shap_importance_ranking.png",
]:
    plot_path = evaluator.analysis_dir / plot_name
    if plot_path.exists():
        print(f"\n--- {plot_name} ---")
        display(Image(filename=str(plot_path)))
    else:
        print(f"[Skipped] Plot not found: {plot_path}")

# ==============================================================================
# 5. SYNC ARTIFACTS TO GOOGLE DRIVE (WHEN RUNNING ON LOCAL COLAB STORAGE)
# ==============================================================================
if (
    DRIVE_OUTPUT_DIR.parent.exists()
    and LOCAL_MODEL_DIR.resolve() != DRIVE_OUTPUT_DIR.resolve()
):
    shutil.copytree(LOCAL_MODEL_DIR, DRIVE_OUTPUT_DIR, dirs_exist_ok=True)
    print(f"\nSynced checkpoints and analysis artifacts to: {DRIVE_OUTPUT_DIR}")

#==============================================================================

# ==============================================================================
# Colab Script: Online Server-Side Export of Missing 1 km MODIS Scenes
# - Exports ONLY the missing scenes (414 baseline 2010-2019 + 276 val/test
#   2020-2025 = 690 total) directly into your existing unique Drive folder,
#   keeping the 403 already-exported files untouched (final total: 1,093).
# - Optional toggle to also include available 2026 composites for NRT.
# - After the submission loop finishes (~3-5 min), ALL exports run on Google's
#   Earth Engine servers — you can safely close Colab and your browser.
# ==============================================================================
import json
from pathlib import Path
import re
import time

import ee

# 1. Authenticate & initialize Earth Engine (replace with your EE Cloud project ID)
GCP_PROJECT = "philnygma"  # Find at top-right of code.earthengine.google.com
ee.Authenticate()
ee.Initialize(project=GCP_PROJECT)

# 2. Match your existing 1 km Whittaker export settings
ROI = ee.Geometry.Rectangle([33.501, -5.202, 42.283, 6.002])
DRIVE_FOLDER = "GEE_MODIS_1km_8Day_Whittaker_2002_2025_latest"  # Now unique in Drive
FILE_PREFIX = "ndvi_modis_kenya_"
EXPORT_SCALE = 1000
EXPORT_MAX_PIXELS = 1e9
CRS = "EPSG:4326"
NODATA_VAL = -9999

# 3. Export Scope
EXPORT_MISSING_BASELINE_2010_2019 = True   # 414 missing files
EXPORT_VAL_TEST_2020_2025 = True           # 276 missing files ("the other ones")
INCLUDE_2026 = True                       # Set True to also grab available 2026 scenes

FILE_PAT = re.compile(r"(\d{8}_(?:MOD|MYD))\.tif$", re.IGNORECASE)

# 4. Double-check files currently in Drive (skips the 403 already-exported files)
drive_dir = Path("/content/drive/MyDrive") / DRIVE_FOLDER
drive_present = set()
if drive_dir.exists():
    drive_present = {
        m.group(1).upper()
        for p in drive_dir.glob("*.tif")
        if (m := FILE_PAT.search(p.name))
    }
    print(f"Found {len(drive_present)} existing GeoTIFF(s) in {drive_dir} (will skip).")
else:
    print(f"[Info] Drive not mounted at {drive_dir}; relying on missing_modis_ids_2002_2025.txt.")

# 5. Load missing 2002-2025 IDs from the audit file
missing_txt_path = Path("/content/drive/MyDrive/missing_modis_ids_2002_2025.txt")
missing_txt = missing_txt_path.read_text()
match = re.search(r"(\[.*\])", missing_txt, flags=re.S)
if not match:
    raise ValueError(f"Could not parse targetIds list in {missing_txt_path}")

all_missing_ids = [fid.upper() for fid in json.loads(match.group(1))]
target_ids = []
for fid in all_missing_ids:
    yr = int(fid[:4])
    if fid in drive_present:
        continue
    if yr <= 2019 and EXPORT_MISSING_BASELINE_2010_2019:
        target_ids.append(fid)
    elif 2020 <= yr <= 2025 and EXPORT_VAL_TEST_2020_2025:
        target_ids.append(fid)

target_ids = sorted(set(target_ids))
print(f"Queued from 2002-2025 missing list: {len(target_ids)}")


def prepare_modis13(image, sensor_tag):
    ndvi = image.select("NDVI").toInt32()
    doy = image.select("DayOfYear").toInt32()
    qa = image.select("DetailedQA").toInt32()
    vi_usefulness = qa.rightShift(2).bitwiseAnd(15).toInt32().rename("VI_Usefulness")

    stacked = ee.Image.cat([ndvi, doy, vi_usefulness, qa]).clip(ROI).unmask(NODATA_VAL)

    acq_date = ee.Date(image.get("system:time_start"))
    date_str = acq_date.format("yyyyMMdd", "UTC")
    file_id = date_str.cat("_").cat(sensor_tag)

    return stacked.set({
        "system:time_start": acq_date.millis(),
        "file_id": file_id,
        "date_str": date_str,
        "sensor": sensor_tag,
    })


# 6. Build combined Terra + Aqua 1 km collection
min_year = min((int(fid[:4]) for fid in target_ids), default=2026)
max_year = 2026 if INCLUDE_2026 else max((int(fid[:4]) for fid in target_ids), default=2025)

terra = (
    ee.ImageCollection("MODIS/061/MOD13A2")
    .filterBounds(ROI)
    .filterDate(f"{min_year}-01-01", f"{max_year + 1}-01-01")
    .map(lambda img: prepare_modis13(img, "MOD"))
)
aqua = (
    ee.ImageCollection("MODIS/061/MYD13A2")
    .filterBounds(ROI)
    .filterDate(f"{min_year}-01-01", f"{max_year + 1}-01-01")
    .map(lambda img: prepare_modis13(img, "MYD"))
)
full_col = terra.merge(aqua)

if INCLUDE_2026:
    ids_2026 = (
        full_col.filterDate("2026-01-01", "2027-01-01")
        .aggregate_array("file_id")
        .getInfo()
    )
    new_2026 = sorted(fid for fid in ids_2026 if fid not in drive_present)
    print(f"Adding {len(new_2026)} available 2026 composite(s).")
    target_ids = sorted(set(target_ids) | set(new_2026))

if not target_ids:
    raise SystemExit("Nothing to export — all requested scenes are already in Drive!")

batch_col = full_col.filter(ee.Filter.inList("file_id", ee.List(target_ids))).sort("file_id")
found_ids = batch_col.aggregate_array("file_id").getInfo()
not_found = sorted(set(target_ids) - set(found_ids))

print(f"Found in GEE: {len(found_ids)} / {len(target_ids)} ({found_ids[0]} -> {found_ids[-1]})")
if not_found:
    print("NOT found in GEE archive:", not_found)

# 7. Skip anything already READY/RUNNING (safe to re-run if interrupted)
active_states = {"READY", "RUNNING"}
active_descs = {
    t.config.get("description")
    for t in ee.batch.Task.list()
    if t.state in active_states
}

# 8. Submit tasks directly to Earth Engine servers with retry
submitted = 0
skipped_active = 0
failed_submit = []

for fid in found_ids:
    filename = f"{FILE_PREFIX}{fid}"
    if filename in active_descs:
        skipped_active += 1
        continue

    img = ee.Image(batch_col.filter(ee.Filter.eq("file_id", fid)).first())
    for attempt in range(1, 4):
        try:
            task = ee.batch.Export.image.toDrive(
                image=img,
                description=filename,
                folder=DRIVE_FOLDER,
                fileNamePrefix=filename,
                region=ROI,
                scale=EXPORT_SCALE,
                crs=CRS,
                maxPixels=EXPORT_MAX_PIXELS,
                fileFormat="GeoTIFF",
                formatOptions={"noData": NODATA_VAL},
            )
            task.start()
            submitted += 1
            break
        except Exception as exc:
            if attempt == 3:
                failed_submit.append((fid, str(exc)))
                print(f"  [FAILED after 3 tries] {filename}: {exc}")
            else:
                time.sleep(2.0 * attempt)

    if submitted > 0 and (submitted % 50 == 0):
        print(f"  Submitted {submitted}/{len(found_ids) - skipped_active} tasks (latest: {filename})")
        time.sleep(0.5)
    else:
        time.sleep(0.1)

print(
    f"\nSubmission finished! Submitted: {submitted} | Already active: {skipped_active} | "
    f"Failed to submit: {len(failed_submit)}"
)
if failed_submit:
    print("Re-run this cell once to retry failed submissions:", [f[0] for f in failed_submit])
else:
    print("All tasks are now queued on Earth Engine servers — you can safely close Colab and your browser.")

#==============================================================================
# ==============================================================================
# Colab Script: Online Server-Side Export of Missing 1 km MODIS Scenes
# - Exports ONLY the missing scenes (414 baseline 2010-2019 + 276 val/test
#   2020-2025 = 690 total) directly into your existing unique Drive folder,
#   keeping the 403 already-exported files untouched (final total: 1,093).
# - Optional toggle to also include available 2026 composites for NRT.
# - After the submission loop finishes (~3-5 min), ALL exports run on Google's
#   Earth Engine servers — you can safely close Colab and your browser.
# ==============================================================================
import json
from pathlib import Path
import re
import time

import ee

# 1. Authenticate & initialize Earth Engine (replace with your EE Cloud project ID)
GCP_PROJECT = "philnygma"  # Find at top-right of code.earthengine.google.com
ee.Authenticate()
ee.Initialize(project=GCP_PROJECT)

# 2. Match your existing 1 km Whittaker export settings
ROI = ee.Geometry.Rectangle([33.501, -5.202, 42.283, 6.002])
DRIVE_FOLDER = "GEE_MODIS_1km_8Day_Whittaker_2002_2025_latest"  # Now unique in Drive
FILE_PREFIX = "ndvi_modis_kenya_"
EXPORT_SCALE = 1000
EXPORT_MAX_PIXELS = 1e9
CRS = "EPSG:4326"
NODATA_VAL = -9999

# 3. Export Scope
EXPORT_MISSING_BASELINE_2010_2019 = True   # 414 missing files
EXPORT_VAL_TEST_2020_2025 = True           # 276 missing files ("the other ones")
INCLUDE_2026 = True                       # Set True to also grab available 2026 scenes

FILE_PAT = re.compile(r"(\d{8}_(?:MOD|MYD))\.tif$", re.IGNORECASE)

# 4. Double-check files currently in Drive (skips the 403 already-exported files)
drive_dir = Path("/content/drive/MyDrive") / DRIVE_FOLDER
drive_present = set()
if drive_dir.exists():
    drive_present = {
        m.group(1).upper()
        for p in drive_dir.glob("*.tif")
        if (m := FILE_PAT.search(p.name))
    }
    print(f"Found {len(drive_present)} existing GeoTIFF(s) in {drive_dir} (will skip).")
else:
    print(f"[Info] Drive not mounted at {drive_dir}; relying on missing_modis_ids_2002_2025.txt.")

# 5. Load missing 2002-2025 IDs from the audit file
missing_txt_path = Path("/content/drive/MyDrive/missing_modis_ids_2002_2025.txt")
missing_txt = missing_txt_path.read_text()
match = re.search(r"(\[.*\])", missing_txt, flags=re.S)
if not match:
    raise ValueError(f"Could not parse targetIds list in {missing_txt_path}")

all_missing_ids = [fid.upper() for fid in json.loads(match.group(1))]
target_ids = []
for fid in all_missing_ids:
    yr = int(fid[:4])
    if fid in drive_present:
        continue
    if yr <= 2019 and EXPORT_MISSING_BASELINE_2010_2019:
        target_ids.append(fid)
    elif 2020 <= yr <= 2025 and EXPORT_VAL_TEST_2020_2025:
        target_ids.append(fid)

target_ids = sorted(set(target_ids))
print(f"Queued from 2002-2025 missing list: {len(target_ids)}")


def prepare_modis13(image, sensor_tag):
    ndvi = image.select("NDVI").toInt32()
    doy = image.select("DayOfYear").toInt32()
    qa = image.select("DetailedQA").toInt32()
    vi_usefulness = qa.rightShift(2).bitwiseAnd(15).toInt32().rename("VI_Usefulness")

    stacked = ee.Image.cat([ndvi, doy, vi_usefulness, qa]).clip(ROI).unmask(NODATA_VAL)

    acq_date = ee.Date(image.get("system:time_start"))
    date_str = acq_date.format("yyyyMMdd", "UTC")
    file_id = date_str.cat("_").cat(sensor_tag)

    return stacked.set({
        "system:time_start": acq_date.millis(),
        "file_id": file_id,
        "date_str": date_str,
        "sensor": sensor_tag,
    })


# 6. Build combined Terra + Aqua 1 km collection
min_year = min((int(fid[:4]) for fid in target_ids), default=2026)
max_year = 2026 if INCLUDE_2026 else max((int(fid[:4]) for fid in target_ids), default=2025)

terra = (
    ee.ImageCollection("MODIS/061/MOD13A2")
    .filterBounds(ROI)
    .filterDate(f"{min_year}-01-01", f"{max_year + 1}-01-01")
    .map(lambda img: prepare_modis13(img, "MOD"))
)
aqua = (
    ee.ImageCollection("MODIS/061/MYD13A2")
    .filterBounds(ROI)
    .filterDate(f"{min_year}-01-01", f"{max_year + 1}-01-01")
    .map(lambda img: prepare_modis13(img, "MYD"))
)
full_col = terra.merge(aqua)

if INCLUDE_2026:
    ids_2026 = (
        full_col.filterDate("2026-01-01", "2027-01-01")
        .aggregate_array("file_id")
        .getInfo()
    )
    new_2026 = sorted(fid for fid in ids_2026 if fid not in drive_present)
    print(f"Adding {len(new_2026)} available 2026 composite(s).")
    target_ids = sorted(set(target_ids) | set(new_2026))

if not target_ids:
    raise SystemExit("Nothing to export — all requested scenes are already in Drive!")

batch_col = full_col.filter(ee.Filter.inList("file_id", ee.List(target_ids))).sort("file_id")
found_ids = batch_col.aggregate_array("file_id").getInfo()
not_found = sorted(set(target_ids) - set(found_ids))

print(f"Found in GEE: {len(found_ids)} / {len(target_ids)} ({found_ids[0]} -> {found_ids[-1]})")
if not_found:
    print("NOT found in GEE archive:", not_found)

# 7. Skip anything already READY/RUNNING (safe to re-run if interrupted)
active_states = {"READY", "RUNNING"}
active_descs = {
    t.config.get("description")
    for t in ee.batch.Task.list()
    if t.state in active_states
}

# 8. Submit tasks directly to Earth Engine servers with retry
submitted = 0
skipped_active = 0
failed_submit = []

for fid in found_ids:
    filename = f"{FILE_PREFIX}{fid}"
    if filename in active_descs:
        skipped_active += 1
        continue

    img = ee.Image(batch_col.filter(ee.Filter.eq("file_id", fid)).first())
    for attempt in range(1, 4):
        try:
            task = ee.batch.Export.image.toDrive(
                image=img,
                description=filename,
                folder=DRIVE_FOLDER,
                fileNamePrefix=filename,
                region=ROI,
                scale=EXPORT_SCALE,
                crs=CRS,
                maxPixels=EXPORT_MAX_PIXELS,
                fileFormat="GeoTIFF",
                formatOptions={"noData": NODATA_VAL},
            )
            task.start()
            submitted += 1
            break
        except Exception as exc:
            if attempt == 3:
                failed_submit.append((fid, str(exc)))
                print(f"  [FAILED after 3 tries] {filename}: {exc}")
            else:
                time.sleep(2.0 * attempt)

    if submitted > 0 and (submitted % 50 == 0):
        print(f"  Submitted {submitted}/{len(found_ids) - skipped_active} tasks (latest: {filename})")
        time.sleep(0.5)
    else:
        time.sleep(0.1)

print(
    f"\nSubmission finished! Submitted: {submitted} | Already active: {skipped_active} | "
    f"Failed to submit: {len(failed_submit)}"
)
if failed_submit:
    print("Re-run this cell once to retry failed submissions:", [f[0] for f in failed_submit])
else:
    print("All tasks are now queued on Earth Engine servers — you can safely close Colab and your browser.")

#=============================================================================

from collections import Counter
import ee

ee.Authenticate()
ee.Initialize(project="philnygma")

tasks = [t for t in ee.batch.Task.list() if (t.config.get("description") or "").startswith("ndvi_modis_kenya_")]
print("Task states:", dict(Counter(t.state for t in tasks)))
failed = [(t.config.get("description"), t.status().get("error_message")) for t in tasks if t.state == "FAILED"]
if failed:
    print("Failed tasks (first 10):", failed[:10])

#=============================================================================

