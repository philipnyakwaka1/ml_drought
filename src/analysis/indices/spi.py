# ==============================================================================
# Standalone Colab Evaluator: Arid-4 Counties Only
# Evaluates trained models strictly across:
#   ["Turkana", "Marsabit", "Mandera", "Wajir"]
#
# Supports both VCI (`modis_VCI3M`, `modis_VCI`, `ndvi`) and SPI (`chirps_SPI3M`,
# `chirps_SPI`) models across `EVAL_SPLIT = "test"` (2023-2025) or `"val"` (2020-2022).
# ==============================================================================
import importlib
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Optional, Tuple
import warnings

import geopandas as gpd
from IPython.display import Image, display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import torch
import xarray as xr

warnings.filterwarnings("ignore")

REPO_ROOT = Path("/content/ml_drought")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

for cache_dir in REPO_ROOT.rglob("__pycache__"):
    shutil.rmtree(cache_dir, ignore_errors=True)

for mod_name in list(sys.modules.keys()):
    if mod_name == "src" or mod_name.startswith("src."):
        del sys.modules[mod_name]

importlib.invalidate_caches()

from src.engineer.engineer import KENYA_COUNTY_SPLIT, _normalize_county_name
from src.models.dataloader import EALSTMDataLoader
from src.models.ealstm import EALSTMNetwork
from src.models.lstm import BiLSTMNetwork, VanillaLSTMNetwork

DATA_DIR = Path("/content/drive/MyDrive/ml_drought/data_v4")
COUNTIES_PATH = DATA_DIR / "boundaries/kenya_counties.gpkg"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARID_TARGET_COUNTIES = ["Turkana", "Marsabit", "Mandera", "Wajir"]
EVAL_SPLIT = "test"          # "test" (2023-2025) or "val" (2020-2022)
SHOW_PLOTS_INLINE = True

# Add any VCI3M, VCI, SPI3M, or SPI checkpoints you want to evaluate on the 4 arid counties:
ARID_EVAL_MODELS = [
    {
        "label": "BiLSTM VCI3M (9m, h=1m, +DMI)",
        "model_type": "bilstm",
        "experiment": "spatiotemporal_bilstm_lb9_VCI3M_nostat_dmi",
    },
    # {
    #     "label": "BiLSTM VCI3M (9m, h=3m, +DMI)",
    #     "model_type": "bilstm",
    #     "experiment": "spatiotemporal_bilstm_lb9_h3_VCI3M_nostat_dmi",
    # },
    # {
    #     "label": "BiLSTM SPI3M (9m, h=1m, +DMI)",
    #     "model_type": "bilstm",
    #     "experiment": "spatiotemporal_bilstm_lb9_SPI3M_nostat_dmi",
    # },
    # {
    #     "label": "BiLSTM SPI1M (9m, h=1m, +DMI)",
    #     "model_type": "bilstm",
    #     "experiment": "spatiotemporal_bilstm_lb9_SPI_nostat_dmi",
    # },
]


def load_model_from_config(
    data_dir: Path, experiment: str, model_type: str, device: torch.device
):
    model_dir = data_dir / "models" / experiment / model_type
    ckpt = torch.load(model_dir / "best_model.pt", map_location=device)
    state_dict = (
        ckpt["model_state_dict"]
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
        else ckpt
    )
    with (model_dir / "model_config.json").open("r") as f:
        cfg = json.load(f)

    if model_type == "ealstm":
        net = EALSTMNetwork(
            dynamic_size=cfg["dynamic_size"],
            static_size=cfg["static_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg.get("num_layers", 1),
            rnn_dropout=cfg.get("rnn_dropout", 0.25),
            dense_features=cfg.get("dense_features", [64]),
        ).to(device)
    else:
        net_cls = BiLSTMNetwork if model_type == "bilstm" else VanillaLSTMNetwork
        net = net_cls(
            dynamic_size=cfg["dynamic_size"],
            static_size=cfg["static_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg.get("num_layers", 1),
            rnn_dropout=cfg.get("rnn_dropout", 0.25),
            use_static=cfg.get("use_static", True),
            dense_features=cfg.get("dense_features", [64]),
        ).to(device)

    net.load_state_dict(state_dict)
    net.eval()
    return net, cfg


def classify_drought_tiers(
    values: np.ndarray, target_variable: str
) -> Tuple[np.ndarray, List[str]]:
    """
    Classify physical target values into 5 ordered severity classes (0..4):
      - For VCI / VCI3M (NDMA thresholds):
          0: Extreme (<10), 1: Severe (10-20), 2: Moderate (20-35), 3: Normal (35-50), 4: Wet (>=50)
      - For SPI / SPI3M (McKee et al., 1993 WMO thresholds):
          0: Extreme (<=-2.0), 1: Severe (-2.0 to -1.5), 2: Moderate (-1.5 to -1.0),
          3: Normal (-1.0 to 1.0), 4: Wet (>=1.0)
    """
    t_low = target_variable.lower()
    cls = np.full(values.shape, 4, dtype=np.int64)
    if "spi" in t_low:
        labels = [
            "Extreme (<=-2.0)",
            "Severe (-2.0..-1.5)",
            "Moderate (-1.5..-1.0)",
            "Normal (-1.0..1.0)",
            "Wet (>=1.0)",
        ]
        cls[values < 1.0] = 3
        cls[values <= -1.0] = 2
        cls[values <= -1.5] = 1
        cls[values <= -2.0] = 0
    else:
        labels = [
            "Extreme (<10)",
            "Severe (10-20)",
            "Moderate (20-35)",
            "Normal (35-50)",
            "Wet (>=50)",
        ]
        cls[values < 50.0] = 3
        cls[values < 35.0] = 2
        cls[values < 20.0] = 1
        cls[values < 10.0] = 0
    return cls, labels


def build_county_masks(
    lats: np.ndarray,
    lons: np.ndarray,
    counties_path: Path,
    target_counties: List[str],
    county_col: str = "adm1_name",
) -> Dict[str, np.ndarray]:
    gdf = gpd.read_file(counties_path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    gdf["_norm"] = gdf[county_col].apply(_normalize_county_name)

    lon_grid, lat_grid = np.meshgrid(lons, lats)
    masks: Dict[str, np.ndarray] = {}
    for cname in target_counties:
        norm_c = _normalize_county_name(cname)
        sub = gdf[gdf["_norm"] == norm_c]
        if sub.empty:
            raise ValueError(f"County '{cname}' not found in {counties_path}")
        geom = (
            sub.geometry.union_all()
            if hasattr(sub.geometry, "union_all")
            else sub.geometry.unary_union
        )
        if hasattr(shapely, "contains_xy"):
            m2d = shapely.contains_xy(geom, lon_grid, lat_grid)
        else:
            pts = gpd.GeoSeries(
                gpd.points_from_xy(lon_grid.flatten(), lat_grid.flatten()),
                crs="EPSG:4326",
            )
            m2d = pts.within(geom).to_numpy().reshape(lat_grid.shape)
        masks[cname] = m2d
    return masks


def open_unmasked_target_series(
    data_dir: Path, target_variable: str
) -> Optional[xr.DataArray]:
    """
    Locate the preprocessed NetCDF containing `target_variable` in `interim/*_preprocessed/`
    so holdout ground truth is available across all 4 arid counties regardless of spatial split.
    """
    interim_dir = data_dir / "interim"
    if not interim_dir.exists():
        return None
    for folder in sorted(interim_dir.iterdir()):
        if folder.is_dir() and folder.name.endswith("_preprocessed"):
            for nc_path in sorted(folder.glob("*.nc")):
                with xr.open_dataset(nc_path) as ds:
                    if target_variable in ds.data_vars:
                        return ds[target_variable].load()
    return None


def compute_regression_metrics(obs: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    r = (
        float(np.corrcoef(obs, pred)[0, 1])
        if obs.size > 1 and np.std(obs) > 0 and np.std(pred) > 0
        else float("nan")
    )
    return {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2, "r": r}


def evaluate_arid4_model(
    model: torch.nn.Module,
    cfg: dict,
    spec: dict,
    data_dir: Path,
    counties_path: Path,
    target_counties: List[str],
    split: str,
    device: torch.device,
):
    experiment = spec["experiment"]
    feat_exp = spec.get("feature_experiment") or cfg.get("feature_experiment")
    target_var = cfg.get("target_variable", "modis_VCI3M")

    loader = EALSTMDataLoader(
        data_path=data_dir,
        mode=split,
        experiment=feat_exp,
        batch_size=2048,
        shuffle=False,
        normalize=True,
        monthly_aggs=cfg.get("monthly_aggs", True),
        include_dynamic_vars=cfg.get("include_dynamic_vars"),
        exclude_dynamic_vars=cfg.get("exclude_dynamic_vars"),
        use_static=cfg.get("use_static", True),
        include_static_vars=cfg.get("include_static_vars"),
        exclude_static_vars=cfg.get("exclude_static_vars"),
        use_teleconnections=cfg.get("use_teleconnections", False),
        teleconnection_vars=cfg.get("teleconnection_vars"),
        device=str(device),
    )

    with xr.open_dataset(loader.data_folders[0] / "x.nc") as sample_x:
        lats = sample_x.lat.values
        lons = sample_x.lon.values
        n_lat, n_lon = len(lats), len(lons)

    county_masks = build_county_masks(lats, lons, counties_path, target_counties)
    arid4_mask_2d = np.zeros((n_lat, n_lon), dtype=bool)
    for m2d in county_masks.values():
        arid4_mask_2d |= m2d

    unmasked_target_da = open_unmasked_target_series(data_dir, target_var)
    t_mean = float(loader.dynamic_norm.get(target_var, {}).get("mean", 0.0))
    t_std = float(loader.dynamic_norm.get(target_var, {}).get("std", 1.0))

    all_obs, all_pred, all_county = [], [], []
    county_ts_records = []

    train_norm_set = {_normalize_county_name(c) for c in KENYA_COUNTY_SPLIT.get("train", [])}
    val_norm_set = {_normalize_county_name(c) for c in KENYA_COUNTY_SPLIT.get("val", [])}

    for folder in loader.data_folders:
        yr_str, mo_str = folder.name.split("_")
        ts = pd.Timestamp(year=int(yr_str), month=int(mo_str), day=1)

        with xr.open_dataset(folder / "x.nc") as x_ds, xr.open_dataset(folder / "y.nc") as y_ds:
            dyn_list = []
            for v in loader.active_dynamic_vars:
                da = x_ds[v].values
                if loader.normalize and v in loader.dynamic_norm:
                    da = (da - loader.dynamic_norm[v]["mean"]) / loader.dynamic_norm[v]["std"]
                dyn_list.append(da)
                if loader.monthly_aggs:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        sp_mean = np.nanmean(da, axis=(1, 2), keepdims=True)
                    dyn_list.append(np.broadcast_to(sp_mean, da.shape))

            dyn_arr = np.stack(dyn_list, axis=-1)

            if loader.use_teleconnections:
                seq_periods = pd.DatetimeIndex(x_ds.time.values).to_period("M")
                tele_cols = [
                    loader.teleconn_series[k].reindex(seq_periods).to_numpy(dtype=np.float32)
                    for k in loader.teleconnection_vars
                ]
                tele_vec = np.stack(tele_cols, axis=-1)
                tele_grid = np.broadcast_to(
                    tele_vec[:, np.newaxis, np.newaxis, :],
                    (len(seq_periods), n_lat, n_lon, tele_vec.shape[-1]),
                )
                dyn_arr = np.concatenate([dyn_arr, tele_grid], axis=-1)

            months = x_ds.time.dt.month.values
            month_oh = np.eye(12, dtype=np.float32)[months - 1][:, :11]
            month_oh_grid = np.broadcast_to(
                month_oh[:, np.newaxis, np.newaxis, :],
                (len(months), n_lat, n_lon, month_oh.shape[-1]),
            )
            dyn_arr = np.concatenate([dyn_arr, month_oh_grid], axis=-1)

            time_len, _, _, n_feats = dyn_arr.shape
            dyn_flat = dyn_arr.transpose(1, 2, 0, 3).reshape(n_lat * n_lon, time_len, n_feats)

            if loader.use_static and loader.static_ds is not None and loader.active_static_vars:
                static_aligned = loader.static_ds.sel(lat=x_ds.lat, lon=x_ds.lon)
                static_list = []
                for v in loader.active_static_vars:
                    s_da = static_aligned[v].values
                    if loader.normalize and v in loader.static_norm:
                        s_da = (s_da - loader.static_norm[v]["mean"]) / loader.static_norm[v]["std"]
                    static_list.append(s_da)
                static_flat = np.stack(static_list, axis=-1).reshape(n_lat * n_lon, -1)
            else:
                static_flat = np.zeros((n_lat * n_lon, 0), dtype=np.float32)

            y_target_time = y_ds.time.values[0]
            if unmasked_target_da is not None and y_target_time in unmasked_target_da.time.values:
                obs_2d = (
                    unmasked_target_da.sel(time=y_target_time, lat=x_ds.lat, lon=x_ds.lon)
                    .values.astype(np.float32)
                )
            else:
                obs_2d = y_ds[target_var].values.squeeze().astype(np.float32)

        arid4_flat = arid4_mask_2d.flatten()
        obs_flat = obs_2d.flatten()
        valid = (
            arid4_flat
            & np.isfinite(obs_flat)
            & np.isfinite(dyn_flat).all(axis=(1, 2))
        )
        if static_flat.shape[-1] > 0:
            valid &= np.isfinite(static_flat).all(axis=1)

        if not np.any(valid):
            continue

        x_d_t = torch.from_numpy(dyn_flat[valid]).float().to(device)
        x_s_t = torch.from_numpy(static_flat[valid]).float().to(device)

        preds_norm = []
        with torch.no_grad():
            for start in range(0, x_d_t.shape[0], 4096):
                end = min(start + 4096, x_d_t.shape[0])
                p_b = model(x_d_t[start:end], x_s_t[start:end] if x_s_t.shape[-1] > 0 else None)
                preds_norm.append(p_b.squeeze(-1).cpu().numpy())

        pred_phys_valid = np.concatenate(preds_norm, axis=0) * t_std + t_mean
        pred_flat = np.full(n_lat * n_lon, np.nan, dtype=np.float32)
        pred_flat[valid] = pred_phys_valid

        for cname, c_mask_2d in county_masks.items():
            c_valid = valid & c_mask_2d.flatten()
            if not np.any(c_valid):
                continue
            c_obs = obs_flat[c_valid]
            c_pred = pred_flat[c_valid]
            all_obs.append(c_obs)
            all_pred.append(c_pred)
            all_county.append(np.full(c_obs.shape, cname, dtype=object))
            county_ts_records.append({
                "date": ts,
                "county": cname,
                "obs_mean": float(np.mean(c_obs)),
                "pred_mean": float(np.mean(c_pred)),
            })

    obs_all = np.concatenate(all_obs, axis=0)
    pred_all = np.concatenate(all_pred, axis=0)
    county_all = np.concatenate(all_county, axis=0)

    reg = compute_regression_metrics(obs_all, pred_all)
    obs_cls, cls_labels = classify_drought_tiers(obs_all, target_var)
    pred_cls, _ = classify_drought_tiers(pred_all, target_var)

    exact_acc = float(np.mean(obs_cls == pred_cls) * 100.0)
    within1_acc = float(np.mean(np.abs(obs_cls - pred_cls) <= 1) * 100.0)

    class_rows = []
    for cid, clabel in enumerate(cls_labels):
        tp = int(np.sum((obs_cls == cid) & (pred_cls == cid)))
        fp = int(np.sum((obs_cls != cid) & (pred_cls == cid)))
        fn = int(np.sum((obs_cls == cid) & (pred_cls != cid)))
        supp = int(np.sum(obs_cls == cid))
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        class_rows.append({
            "Drought_Class": clabel,
            "Support": supp,
            "Precision%": round(prec, 1),
            "Recall%": round(rec, 1),
            "F1_Score%": round(f1, 1),
        })
    class_df = pd.DataFrame(class_rows)

    county_rows = []
    for cname in target_counties:
        cmask = county_all == cname
        if not np.any(cmask):
            continue
        creg = compute_regression_metrics(obs_all[cmask], pred_all[cmask])
        c_ex = float(np.mean(obs_cls[cmask] == pred_cls[cmask]) * 100.0)
        c_w1 = float(np.mean(np.abs(obs_cls[cmask] - pred_cls[cmask]) <= 1) * 100.0)
        nc = _normalize_county_name(cname)
        origin = (
            "Train-County (Unseen Years)"
            if nc in train_norm_set
            else ("Val-County (Unseen Years)" if nc in val_norm_set else "Test-County (Unseen Spatial+Years)")
        )
        county_rows.append({
            "County": cname,
            "Split_Origin": origin,
            "Samples": int(np.sum(cmask)),
            "RMSE": round(creg["rmse"], 3),
            "MAE": round(creg["mae"], 3),
            "Bias": round(creg["bias"], 3),
            "R2": round(creg["r2"], 3),
            "Pearson_r": round(creg["r"], 3),
            "Exact%": round(c_ex, 1),
            "±1_Class%": round(c_w1, 1),
        })
    county_df = pd.DataFrame(county_rows)

    out_dir = data_dir / "analysis" / f"{experiment}_arid4" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    county_df.to_csv(out_dir / "arid4_county_metrics.csv", index=False)
    class_df.to_csv(out_dir / "arid4_class_metrics.csv", index=False)

    # 1. Scatter plot
    fig, ax = plt.subplots(figsize=(6.5, 6.0), dpi=140)
    idx_sub = (
        np.random.default_rng(42).choice(len(obs_all), size=min(25000, len(obs_all)), replace=False)
    )
    ax.scatter(obs_all[idx_sub], pred_all[idx_sub], s=4, alpha=0.22, color="#1f77b4")
    vmin, vmax = float(np.min(obs_all)), float(np.max(obs_all))
    ax.plot([vmin, vmax], [vmin, vmax], "r--", lw=1.5, label="1:1 Line")
    ax.set_title(
        f"{spec['label']} — Arid-4 ({split.upper()})\n"
        f"RMSE={reg['rmse']:.2f}, MAE={reg['mae']:.2f}, R²={reg['r2']:.3f}, r={reg['r']:.3f}"
    )
    ax.set_xlabel(f"Observed {target_var}")
    ax.set_ylabel(f"Predicted {target_var}")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "arid4_scatter_obs_pred.png")
    plt.close(fig)

    # 2. Confusion matrix
    cm = np.zeros((5, 5), dtype=np.int64)
    for t_c, p_c in zip(obs_cls, pred_cls):
        cm[t_c, p_c] += 1
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    short_names = [lbl.split(" ")[0] for lbl in cls_labels]

    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=140)
    im = ax.imshow(cm_norm, cmap="YlOrBr", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            ax.text(
                j, i, f"{cm_norm[i, j]:.1f}%\n({cm[i, j]:,})",
                ha="center", va="center", fontsize=8,
                color="white" if cm_norm[i, j] > 55 else "black",
            )
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(short_names, rotation=20)
    ax.set_yticklabels(short_names)
    ax.set_xlabel("Predicted Severity")
    ax.set_ylabel("Observed Severity")
    ax.set_title(f"{spec['label']} — Arid-4 Confusion Matrix (Exact={exact_acc:.1f}%)")
    fig.colorbar(im, ax=ax, label="Row %")
    fig.tight_layout()
    fig.savefig(out_dir / "arid4_confusion_matrix.png")
    plt.close(fig)

    # 3. County monthly time series
    ts_df = pd.DataFrame(county_ts_records)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=140, sharex=True)
    for ax, cname in zip(axes.flat, target_counties):
        sub_ts = ts_df[ts_df["county"] == cname].sort_values("date")
        ax.plot(sub_ts["date"], sub_ts["obs_mean"], "k-", lw=1.6, label="Observed")
        ax.plot(sub_ts["date"], sub_ts["pred_mean"], "--", color="#d95f02", lw=1.6, label="Predicted")
        ax.set_title(cname)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"{spec['label']} — Arid-4 County Mean {target_var} ({split.upper()})")
    fig.tight_layout()
    fig.savefig(out_dir / "arid4_county_timeseries.png")
    plt.close(fig)

    return {
        "summary": {
            "Model": spec["label"],
            "Target": target_var,
            "Horizon": f"{cfg.get('forecast_horizon', 1)}m",
            "Samples": int(len(obs_all)),
            "Arid4_RMSE": round(reg["rmse"], 3),
            "Arid4_MAE": round(reg["mae"], 3),
            "Arid4_Bias": round(reg["bias"], 3),
            "Arid4_R2": round(reg["r2"], 3),
            "Pearson_r": round(reg["r"], 3),
            "Exact%": round(exact_acc, 1),
            "±1_Class%": round(within1_acc, 1),
        },
        "county_df": county_df,
        "class_df": class_df,
        "out_dir": out_dir,
    }


global_rows = []
for spec in ARID_EVAL_MODELS:
    ckpt_path = DATA_DIR / "models" / spec["experiment"] / spec["model_type"] / "best_model.pt"
    if not ckpt_path.exists():
        print(f"[Skipping] Missing checkpoint: {ckpt_path}")
        continue

    print("\n" + "=" * 95)
    print(f"ARID-4 EVALUATION ({', '.join(ARID_TARGET_COUNTIES)}): {spec['label']}")
    print("=" * 95)

    model, cfg = load_model_from_config(DATA_DIR, spec["experiment"], spec["model_type"], DEVICE)
    res = evaluate_arid4_model(
        model=model,
        cfg=cfg,
        spec=spec,
        data_dir=DATA_DIR,
        counties_path=COUNTIES_PATH,
        target_counties=ARID_TARGET_COUNTIES,
        split=EVAL_SPLIT,
        device=DEVICE,
    )
    global_rows.append(res["summary"])

    print("\n--- Per-County Metrics (Turkana, Marsabit, Mandera, Wajir) ---")
    print(res["county_df"].to_string(index=False))

    print("\n--- Per-Class Drought Detection Metrics (Arid-4 Combined) ---")
    print(res["class_df"].to_string(index=False))

    if SHOW_PLOTS_INLINE:
        for fname in (
            "arid4_scatter_obs_pred.png",
            "arid4_confusion_matrix.png",
            "arid4_county_timeseries.png",
        ):
            fig_p = res["out_dir"] / fname
            if fig_p.exists():
                display(Image(filename=str(fig_p)))

if global_rows:
    print("\n" + "#" * 95)
    print(f"COMBINED ARID-4 GLOBAL SUMMARY ({EVAL_SPLIT.upper()}: {', '.join(ARID_TARGET_COUNTIES)})")
    print("#" * 95)
    print(pd.DataFrame(global_rows).to_string(index=False))