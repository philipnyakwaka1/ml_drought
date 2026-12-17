# ==============================================================================
# Colab Evaluation Script: VCI & VCI3M (Vanilla LSTM & BiLSTM)
# Direct Google Drive I/O — reads checkpoints & features from Drive and writes
# evaluation CSVs, NetCDFs, plots, and multi-run comparison table back to Drive.
# ==============================================================================
import importlib
import json
from pathlib import Path
import sys
import warnings

import pandas as pd
import torch

warnings.filterwarnings("ignore")

REPO_ROOT = Path("/content/ml_drought")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

for mod_name in list(sys.modules):
    if mod_name == "src" or mod_name.startswith("src."):
        del sys.modules[mod_name]
importlib.invalidate_caches()

from src.analysis.evaluation import ModelEvaluator
from src.models.lstm import BiLSTMNetwork, VanillaLSTMNetwork

DATA_DIR = Path("/content/drive/MyDrive/ml_drought/data_v4")
COUNTIES_PATH = DATA_DIR / "boundaries/kenya_counties.gpkg"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Shared Evaluation Controls ---
EVAL_SPLIT = "test"          # "test" or "val" (val outputs go under analysis/val/)
TARGET_COUNTIES = None       # None -> auto-selects KENYA_COUNTY_SPLIT[split]
SAVE_PREDICTIONS_NC = True   # Save aligned (obs, pred) 3D NetCDF
RUN_SHAP = True              # Requires `shap` installed (`!pip install -q shap`)
SHAP_NUM_SAMPLES = 200
SHAP_INCLUDE_MONTH_OH = False
NINO_PATH = DATA_DIR / "raw/nino/nino34.long.anom.csv"
DMI_PATH = DATA_DIR / "raw/dmi/dmi.had.long.csv"

# List every saved model run under `DATA_DIR/models/<experiment>/<model_type>/`
EVAL_RUNS = [
    {
        "experiment": "spatiotemporal_bilstm_lb9_nostat_dmi_VCI3M",
        "model_type": "bilstm",
        # Optional per-run overrides:
        # "split": "val",
        # "feature_experiment": "spatiotemporal_bilstm_lb9_VCI3M",
        # "target_counties": ["Turkana", "Tana River", "Kitui"],
    },
    # {
    #     "experiment": "spatiotemporal_bilstm_lb9_h3_nostat_dmi_VCI3M",
    #     "model_type": "bilstm",
    # },
    # {
    #     "experiment": "spatiotemporal_bilstm_lb9_nostat_dmi_w_3_2_1_1_1_VCI",
    #     "model_type": "bilstm",
    # },
]

comparison_rows = []

for run in EVAL_RUNS:
    exp_name = run["experiment"]
    mtype = run["model_type"].lower().strip()
    split = run.get("split", EVAL_SPLIT)
    model_dir = DATA_DIR / "models" / exp_name / mtype
    cfg_path = model_dir / "model_config.json"
    ckpt_path = model_dir / "best_model.pt"

    if not cfg_path.exists() or not ckpt_path.exists():
        print(f"[Skipping] Missing config or checkpoint in {model_dir}")
        continue

    with cfg_path.open("r") as f:
        model_cfg = json.load(f)

    # Reconstruct exact architecture saved during training (with fixed BiLSTM state extraction)
    net_cls = BiLSTMNetwork if mtype == "bilstm" else VanillaLSTMNetwork
    model = net_cls(
        dynamic_size=int(model_cfg["dynamic_size"]),
        static_size=int(model_cfg.get("static_size", 0)),
        hidden_size=int(model_cfg["hidden_size"]),
        num_layers=int(model_cfg["num_layers"]),
        rnn_dropout=float(model_cfg.get("rnn_dropout", 0.25)),
        use_static=bool(model_cfg.get("use_static", False)),
        dense_features=model_cfg.get("dense_features", [64]),
    ).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    evaluator = ModelEvaluator(
        data_path=DATA_DIR,
        device=DEVICE,
        counties_path=COUNTIES_PATH,
        target_counties=run.get("target_counties", TARGET_COUNTIES),
        experiment=exp_name,
        feature_experiment=run.get("feature_experiment"),
        model_type=mtype,
        nino_path=NINO_PATH,
        dmi_path=DMI_PATH,
        model_config=model_cfg,
    )

    print(f"\n{'=' * 95}")
    print(
        f"EVALUATING: {exp_name} ({mtype.upper()}) | Split: {split.upper()} | "
        f"Target: {evaluator.target_variable} | Lookback: {model_cfg.get('pred_months')}m | "
        f"Horizon: {evaluator.forecast_horizon}m"
    )
    print(f"{'=' * 95}")

    res = evaluator.evaluate_test_set(
        model=model,
        split=split,
        save_predictions=SAVE_PREDICTIONS_NC,
    )

    if RUN_SHAP:
        try:
            evaluator.compute_shap_ranking(
                model=model,
                num_samples=SHAP_NUM_SAMPLES,
                include_month_onehot=SHAP_INCLUDE_MONTH_OH,
                split=split,
            )
        except ImportError as exc:
            print(f"[SHAP Skipped] {exc}")

    comparison_rows.append({
        "Experiment": exp_name,
        "Model": mtype.upper(),
        "Split": split,
        "Target": res["target_variable"],
        "Lookback_m": model_cfg.get("pred_months"),
        "Horizon_m": res["forecast_horizon"],
        "Weighted": res["use_class_weights"],
        "RMSE_Pooled": round(res["rmse_pooled"], 3),
        "RMSE_Pixel_Mean": round(res["rmse_pixel_mean"], 3),
        "RMSE_Pixel_Median": round(res["rmse_pixel_median"], 3),
        "RMSE_Time_Mean": round(res["rmse_time_mean"], 3),
        "RMSE_Spatial_Mean_TS": round(res["rmse_spatial_mean_ts"], 3),
        "MAE_Pooled": round(res["mae"], 3),
        "MAE_Pixel_Mean": round(res["mae_pixel_mean"], 3),
        "Bias_Pooled": round(res["bias"], 3),
        "NSE_Pooled": round(res["nse"], 3),
        "NSE_Pixel_Mean": round(res["nse_pixel_mean"], 3),
        "EVS_Pooled": round(res["evs"], 3),
        "EVS_Pixel_Mean": round(res["evs_pixel_mean"], 3),
        "r_Pooled": round(res["r"], 3),
        "r_Pixel_Mean": round(res["r_pixel_mean"], 3),
        "Class_Acc%": round(res["class_acc"], 1),
        "Within1_Acc%": round(res["within_one_acc"], 1),
    })

if comparison_rows:
    comp_df = pd.DataFrame(comparison_rows)
    splits_seen = sorted(comp_df["Split"].unique())
    tag = splits_seen[0] if len(splits_seen) == 1 else "mixed"
    out_csv = DATA_DIR / "models" / f"evaluation_comparison_{tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(out_csv, index=False)
    print(f"\n{'=' * 95}")
    print(f"MULTI-RUN COMPARISON SUMMARY (saved -> {out_csv})")
    print(f"{'=' * 95}")
    print(comp_df.to_string(index=False))