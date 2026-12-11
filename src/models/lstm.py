"""
src/models/lstm.py

Modular PyTorch implementations of Vanilla LSTM and Bidirectional LSTM (BiLSTM)
with a default 64-unit ReLU dense readout head, L2 regularization, full static
feature inclusion/exclusion/omission, dynamic predictor subsetting, configurable
teleconnection inputs, multi-horizon lead-time support, optional validation set
omission (`val_years=None` or `[]` -> checkpoint/early-stop on Train RMSE;
non-empty `val_years` -> checkpoint/early-stop on Val RMSE), dynamic experiment
naming, optional NDMA drought-stratified sampling, and optional NDMA drought
class weighting (Lees et al., 2022).
"""

import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.engineer.engineer import build_experiment_name
from .dataloader import EALSTMDataLoader, normalize_teleconnection_vars


# Default NDMA 5-tier drought class weights:
# [Extreme (<10), Severe (10-20), Moderate (21-34), Normal (35-50), Wet (>=50)]
DEFAULT_DROUGHT_CLASS_WEIGHTS: List[float] = [3.0, 2.0, 1.0, 1.0, 1.0]


def resolve_drought_class_weights(
    use_class_weights: bool = False,
    drought_class_weights: Optional[Union[Sequence[float], Dict[str, float]]] = None,
) -> List[float]:
    """
    Normalize `drought_class_weights` into a 5-element list ordered by NDMA tier:
    [Extreme (<10), Severe (10-20), Moderate (21-34), Normal (35-50), Wet (>=50)].
    """
    if not use_class_weights:
        return [1.0, 1.0, 1.0, 1.0, 1.0]

    if drought_class_weights is None:
        return list(DEFAULT_DROUGHT_CLASS_WEIGHTS)

    if isinstance(drought_class_weights, dict):
        key_map = {
            "extreme": 0,
            "severe": 1,
            "moderate": 2,
            "normal": 3,
            "wet": 4,
        }
        weights = [1.0, 1.0, 1.0, 1.0, 1.0]
        for k, val in drought_class_weights.items():
            k_low = str(k).strip().lower()
            matched_idx = next(
                (idx for prefix, idx in key_map.items() if k_low.startswith(prefix)),
                None,
            )
            if matched_idx is None:
                raise ValueError(
                    f"Unknown NDMA drought class key '{k}'. "
                    f"Expected keys starting with: {list(key_map.keys())}"
                )
            weights[matched_idx] = float(val)
    else:
        weights = [float(w) for w in drought_class_weights]
        if len(weights) != 5:
            raise ValueError(
                f"drought_class_weights must have 5 elements "
                f"[Extreme, Severe, Moderate, Normal, Wet], got {len(weights)}."
            )

    if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError(f"drought_class_weights must be non-negative with positive sum: {weights}")

    return weights


def _infer_horizon_from_name(name: str, default: int = 1) -> int:
    m = re.search(r"(?:^|_)h(\d+)(?:_|$)", str(name).lower())
    return int(m.group(1)) if m else default


def _infer_lookback_from_name(name: str, default: int = 3) -> int:
    m = re.search(r"(?:^|_)lb(\d+)(?:_|$)", str(name).lower())
    return int(m.group(1)) if m else default


def _infer_target_from_name(name: str, default: str = "modis_VCI3M") -> str:
    low = str(name).lower()
    if low.endswith("vci3m"):
        return "modis_VCI3M"
    if low.endswith("vci"):
        return "modis_VCI"
    if low.endswith("ndvi"):
        return "ndvi"
    return default


class StandardLSTMNetwork(nn.Module):
    """
    Standard recurrent network supporting unidirectional (Vanilla LSTM)
    and bidirectional (BiLSTM) modes.

    Supports full static fusion (`use_static=True, static_size > 0`), subsetted
    static features (e.g., SRTM-only), or complete static omission
    (`use_static=False` or `static_size=0`).
    """

    def __init__(
        self,
        dynamic_size: int,
        static_size: int = 0,
        hidden_size: int = 64,
        num_layers: int = 1,
        rnn_dropout: float = 0.25,
        bidirectional: bool = False,
        use_static: bool = True,
        dense_features: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.dynamic_size = dynamic_size
        self.static_size = int(static_size)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_dropout = rnn_dropout
        self.bidirectional = bidirectional
        self.use_static = bool(use_static and self.static_size > 0)

        self.dense_features: List[int] = (
            [64] if dense_features is None else list(dense_features)
        )

        input_dim = dynamic_size + (self.static_size if self.use_static else 0)

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        self.dropout = nn.Dropout(rnn_dropout)

        layers: List[nn.Module] = []
        in_dim = hidden_size * (2 if bidirectional else 1)
        for d in self.dense_features:
            layers.append(nn.Linear(in_dim, d))
            layers.append(nn.ReLU())
            in_dim = d

        layers.append(nn.Linear(in_dim, 1))
        self.head = nn.Sequential(*layers)

    def forward(
        self, x_d: torch.Tensor, x_s: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.use_static:
            if x_s is None or x_s.shape[-1] == 0:
                raise ValueError(
                    "Non-empty static tensor `x_s` is required when use_static=True."
                )
            seq_len = x_d.size(1)
            x_s_seq = x_s.unsqueeze(1).expand(-1, seq_len, -1)
            x_in = torch.cat([x_d, x_s_seq], dim=-1)
        else:
            x_in = x_d

        out, _ = self.lstm(x_in)
        last_hidden = self.dropout(out[:, -1, :])
        return self.head(last_hidden)


class VanillaLSTMNetwork(StandardLSTMNetwork):
    """Unidirectional (Vanilla) LSTM network with default [64] + ReLU dense head."""

    def __init__(
        self,
        dynamic_size: int,
        static_size: int = 0,
        hidden_size: int = 64,
        num_layers: int = 1,
        rnn_dropout: float = 0.25,
        use_static: bool = True,
        dense_features: Optional[List[int]] = None,
    ) -> None:
        super().__init__(
            dynamic_size=dynamic_size,
            static_size=static_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_dropout=rnn_dropout,
            bidirectional=False,
            use_static=use_static,
            dense_features=dense_features,
        )


class BiLSTMNetwork(StandardLSTMNetwork):
    """Bidirectional LSTM network with default [64] + ReLU dense head."""

    def __init__(
        self,
        dynamic_size: int,
        static_size: int = 0,
        hidden_size: int = 64,
        num_layers: int = 1,
        rnn_dropout: float = 0.25,
        use_static: bool = True,
        dense_features: Optional[List[int]] = None,
    ) -> None:
        super().__init__(
            dynamic_size=dynamic_size,
            static_size=static_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_dropout=rnn_dropout,
            bidirectional=True,
            use_static=use_static,
            dense_features=dense_features,
        )


class StandardRecurrentModel:
    """
    Modular trainer for Vanilla LSTM (`model_type="lstm"`) and Bidirectional LSTM
    (`model_type="bilstm"`), supporting:
      - Optional validation set control (`val_years` / `use_validation`)
      - Multi-horizon lead times (`forecast_horizon=1, 3, 6`)
      - Dynamic experiment naming when `experiment=None`
      - Full static feature subsetting/omission (`use_static`, `include_static_vars`, `exclude_static_vars`)
      - Dynamic variable filtering (`include_dynamic_vars`, `exclude_dynamic_vars`)
      - Flexible teleconnection indices (`teleconnection_vars=["dmi"]`, etc.)
      - Stratified NDMA drought sampling (`sampling_strategy="none" | "stratified_oversample" | "stratified_undersample"`)
      - Optional NDMA severe/extreme drought class weighting (`use_class_weights`, `drought_class_weights`)
    """

    VALID_MODELS = ("lstm", "bilstm")

    def __init__(
        self,
        data_path: Union[str, Path] = Path("data"),
        model_type: str = "lstm",
        hidden_size: int = 64,
        num_layers: int = 1,
        dense_features: Optional[List[int]] = None,
        weight_decay: float = 1e-4,
        l2_head_only: bool = True,
        rnn_dropout: float = 0.25,
        learning_rate: float = 1e-3,
        monthly_aggs: bool = True,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        use_static: bool = True,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
        use_teleconnections: bool = False,
        teleconnection_vars: Optional[Sequence[str]] = None,
        val_years: Optional[Sequence[int]] = None,
        use_validation: Optional[bool] = None,
        forecast_horizon: Optional[int] = None,
        pred_months: Optional[int] = None,
        target_variable: Optional[str] = None,
        use_class_weights: bool = False,
        drought_class_weights: Optional[Union[Sequence[float], Dict[str, float]]] = None,
        sampling_strategy: str = "none",
        sampling_power: float = 0.5,
        majority_cap_ratio: float = 1.2,
        feature_experiment: Optional[str] = None,
        nino_path: Optional[Union[str, Path]] = None,
        dmi_path: Optional[Union[str, Path]] = None,
        teleconnection_paths: Optional[Dict[str, Union[str, Path]]] = None,
        teleconn_ref_period: Tuple[str, str] = ("2002-01", "2019-12"),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        experiment: Optional[str] = None,
    ) -> None:
        model_type = model_type.lower().strip()
        if model_type not in self.VALID_MODELS:
            raise ValueError(
                f"Invalid model_type '{model_type}'. Choose from {self.VALID_MODELS}."
            )

        self.data_path = Path(data_path)
        self.model_type = model_type
        self.bidirectional = model_type == "bilstm"
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dense_features: List[int] = (
            [64] if dense_features is None else list(dense_features)
        )
        self.weight_decay = weight_decay
        self.l2_head_only = l2_head_only
        self.rnn_dropout = rnn_dropout
        self.learning_rate = learning_rate
        self.monthly_aggs = monthly_aggs

        self.include_dynamic_vars = (
            list(include_dynamic_vars) if include_dynamic_vars is not None else None
        )
        self.exclude_dynamic_vars = (
            list(exclude_dynamic_vars) if exclude_dynamic_vars is not None else None
        )
        self.use_static = use_static
        self.include_static_vars = (
            list(include_static_vars) if include_static_vars is not None else None
        )
        self.exclude_static_vars = (
            list(exclude_static_vars) if exclude_static_vars is not None else None
        )

        if use_validation is not None:
            self.use_validation = bool(use_validation)
            self.val_years: List[int] = [int(y) for y in val_years] if val_years is not None else []
        elif val_years is not None:
            self.val_years = [int(y) for y in val_years]
            self.use_validation = len(self.val_years) > 0
        else:
            self.val_years = []
            self.use_validation = False

        self.teleconnection_vars: List[str] = normalize_teleconnection_vars(
            use_teleconnections=use_teleconnections,
            teleconnection_vars=teleconnection_vars,
        )
        self.use_teleconnections: bool = len(self.teleconnection_vars) > 0

        self.use_class_weights = bool(use_class_weights)
        self.drought_class_weights: List[float] = resolve_drought_class_weights(
            use_class_weights=self.use_class_weights,
            drought_class_weights=drought_class_weights,
        )

        self.sampling_strategy = str(sampling_strategy or "none").strip().lower()
        self.sampling_power = float(sampling_power)
        self.majority_cap_ratio = float(majority_cap_ratio)

        inferred_lb = (
            int(pred_months)
            if pred_months is not None
            else (
                _infer_lookback_from_name(feature_experiment, 3)
                if feature_experiment
                else 3
            )
        )
        inferred_h = (
            int(forecast_horizon)
            if forecast_horizon is not None
            else (
                _infer_horizon_from_name(feature_experiment, 1)
                if feature_experiment
                else 1
            )
        )
        inferred_target = (
            target_variable
            if target_variable is not None
            else (
                _infer_target_from_name(feature_experiment, "modis_VCI3M")
                if feature_experiment
                else "modis_VCI3M"
            )
        )

        self.pred_months = inferred_lb
        self.forecast_horizon = inferred_h
        self.target_variable = inferred_target

        self.feature_experiment = (
            feature_experiment
            if feature_experiment is not None
            else build_experiment_name(
                base_name=None,
                model_type=self.model_type,
                target_variable=self.target_variable,
                pred_months=self.pred_months,
                forecast_horizon=self.forecast_horizon,
                use_validation=self.use_validation,
            )
        )

        if experiment is not None:
            self.experiment = experiment
        else:
            auto_name = build_experiment_name(
                base_name=self.feature_experiment,
                model_type=self.model_type,
                target_variable=self.target_variable,
                pred_months=self.pred_months,
                forecast_horizon=self.forecast_horizon,
                include_dynamic_vars=self.include_dynamic_vars,
                exclude_dynamic_vars=self.exclude_dynamic_vars,
                monthly_aggs=self.monthly_aggs,
                use_static=self.use_static,
                include_static_vars=self.include_static_vars,
                exclude_static_vars=self.exclude_static_vars,
                teleconnection_vars=self.teleconnection_vars,
                use_class_weights=self.use_class_weights,
                drought_class_weights=self.drought_class_weights,
                use_validation=self.use_validation,
            )
            if self.sampling_strategy == "stratified_oversample":
                auto_name = f"{auto_name}_osamp"
            elif self.sampling_strategy == "stratified_undersample":
                auto_name = f"{auto_name}_usamp"
            self.experiment = auto_name

        self.nino_path = nino_path
        self.dmi_path = dmi_path
        self.teleconnection_paths = teleconnection_paths
        self.teleconn_ref_period = tuple(teleconn_ref_period)
        self.device = torch.device(device)

        self.model_dir = (
            self.data_path / "models" / self.experiment / self.model_type
        )
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model: Optional[StandardLSTMNetwork] = None
        self.best_rmse: float = float("inf")

    def _build_loader(self, mode: str, batch_size: int, shuffle: bool) -> EALSTMDataLoader:
        return EALSTMDataLoader(
            data_path=self.data_path,
            mode=mode,
            batch_size=batch_size,
            shuffle=shuffle,
            monthly_aggs=self.monthly_aggs,
            include_dynamic_vars=self.include_dynamic_vars,
            exclude_dynamic_vars=self.exclude_dynamic_vars,
            use_static=self.use_static,
            include_static_vars=self.include_static_vars,
            exclude_static_vars=self.exclude_static_vars,
            dummy_static_ones=False,
            use_teleconnections=self.use_teleconnections,
            teleconnection_vars=self.teleconnection_vars,
            nino_path=self.nino_path,
            dmi_path=self.dmi_path,
            teleconnection_paths=self.teleconnection_paths,
            teleconn_ref_period=self.teleconn_ref_period,
            sampling_strategy=(self.sampling_strategy if mode == "train" else "none"),
            sampling_power=self.sampling_power,
            majority_cap_ratio=self.majority_cap_ratio,
            device=str(self.device),
            experiment=self.feature_experiment,
        )

    def _init_model(
        self,
        sample_dyn: torch.Tensor,
        sample_stat: torch.Tensor,
        loader: EALSTMDataLoader,
    ) -> None:
        dyn_dim = int(sample_dyn.shape[-1])
        seq_len = int(sample_dyn.shape[1])
        self.pred_months = seq_len

        effective_use_static = bool(
            self.use_static and len(loader.active_static_vars) > 0 and sample_stat.shape[-1] > 0
        )
        self.use_static = effective_use_static
        stat_dim = int(sample_stat.shape[-1]) if effective_use_static else 0

        net_cls = BiLSTMNetwork if self.bidirectional else VanillaLSTMNetwork
        self.model = net_cls(
            dynamic_size=dyn_dim,
            static_size=stat_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            rnn_dropout=self.rnn_dropout,
            use_static=effective_use_static,
            dense_features=self.dense_features,
        ).to(self.device)

        config = {
            "model_type": self.model_type,
            "target_variable": self.target_variable,
            "pred_months": seq_len,
            "forecast_horizon": self.forecast_horizon,
            "use_validation": self.use_validation,
            "val_years": self.val_years,
            "checkpoint_metric": "val_rmse" if self.use_validation else "train_rmse",
            "sampling_strategy": self.sampling_strategy,
            "sampling_power": self.sampling_power,
            "majority_cap_ratio": self.majority_cap_ratio,
            "dynamic_size": dyn_dim,
            "static_size": stat_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dense_features": self.dense_features,
            "weight_decay": self.weight_decay,
            "l2_head_only": self.l2_head_only,
            "rnn_dropout": self.rnn_dropout,
            "bidirectional": self.bidirectional,
            "monthly_aggs": self.monthly_aggs,
            "include_dynamic_vars": self.include_dynamic_vars,
            "exclude_dynamic_vars": self.exclude_dynamic_vars,
            "active_dynamic_vars": loader.active_dynamic_vars,
            "use_static": effective_use_static,
            "include_static_vars": self.include_static_vars,
            "exclude_static_vars": self.exclude_static_vars,
            "active_static_vars": loader.active_static_vars,
            "use_teleconnections": self.use_teleconnections,
            "teleconnection_vars": self.teleconnection_vars,
            "teleconn_ref_period": list(self.teleconn_ref_period),
            "use_class_weights": self.use_class_weights,
            "drought_class_weights": self.drought_class_weights,
            "feature_experiment": self.feature_experiment,
            "experiment": self.experiment,
        }
        with (self.model_dir / "model_config.json").open("w") as f:
            json.dump(config, f, indent=2)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        if self.weight_decay > 0.0 and self.l2_head_only:
            return torch.optim.Adam(
                [
                    {"params": self.model.lstm.parameters(), "weight_decay": 0.0},
                    {
                        "params": self.model.head.parameters(),
                        "weight_decay": self.weight_decay,
                    },
                ],
                lr=self.learning_rate,
            )
        return torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    def _compute_loss(
        self,
        pred: torch.Tensor,
        y: torch.Tensor,
        weight_tensor: Optional[torch.Tensor],
        target_mean: float,
        target_std: float,
    ) -> torch.Tensor:
        """
        Compute Smooth L1 loss, optionally weighted by NDMA 5-tier drought severity
        following Lees et al. (2022):
          Class 0: Extreme (<10)
          Class 1: Severe (10-20)
          Class 2: Moderate (21-34)
          Class 3: Normal (35-50)
          Class 4: Wet (>=50)
        """
        if weight_tensor is None:
            return F.smooth_l1_loss(pred, y)

        y_vci = y * target_std + target_mean
        cls_idx = torch.full(y_vci.shape, 4, dtype=torch.long, device=y.device)
        cls_idx[y_vci < 50.0] = 3
        cls_idx[y_vci < 35.0] = 2
        cls_idx[y_vci < 20.0] = 1
        cls_idx[y_vci < 10.0] = 0

        sample_weights = weight_tensor[cls_idx]
        elem_loss = F.smooth_l1_loss(pred, y, reduction="none")
        return (elem_loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)

    def train(
        self,
        num_epochs: int = 100,
        patience: int = 10,
        batch_size: int = 256,
        val_years: Optional[Sequence[int]] = None,
        use_validation: Optional[bool] = None,
    ) -> StandardLSTMNetwork:
        if use_validation is not None:
            self.use_validation = bool(use_validation)
            if val_years is not None:
                self.val_years = [int(y) for y in val_years]
        elif val_years is not None:
            self.val_years = [int(y) for y in val_years]
            self.use_validation = len(self.val_years) > 0

        train_loader = self._build_loader("train", batch_size=batch_size, shuffle=True)
        val_loader: Optional[EALSTMDataLoader] = None
        if self.use_validation:
            val_dir = self.data_path / "features" / self.feature_experiment / "val"
            if not val_dir.exists():
                raise FileNotFoundError(
                    f"Validation enabled (`val_years={self.val_years}`), but directory does not exist: {val_dir}. "
                    "Pass `val_years=None` or `val_years=[]` to train and checkpoint on the training set."
                )
            val_loader = self._build_loader("val", batch_size=batch_size, shuffle=False)

        first_batch = next(train_loader.get_batches())
        if self.model is None:
            self._init_model(first_batch[0], first_batch[1], train_loader)

        weight_tensor: Optional[torch.Tensor] = None
        target_mean = 0.0
        target_std = 1.0
        if self.use_class_weights:
            if "vci" not in self.target_variable.lower():
                raise ValueError(
                    f"use_class_weights=True is only supported for VCI targets, "
                    f"got target_variable='{self.target_variable}'."
                )
            if self.target_variable in train_loader.dynamic_norm:
                target_mean = float(train_loader.dynamic_norm[self.target_variable]["mean"])
                target_std = float(train_loader.dynamic_norm[self.target_variable]["std"])
            weight_tensor = torch.tensor(
                self.drought_class_weights, dtype=torch.float32, device=self.device
            )

        optimizer = self._build_optimizer()

        best_rmse = float("inf")
        epochs_no_improve = 0
        label = "BiLSTM" if self.bidirectional else "Vanilla LSTM"
        dense_desc = (
            f"{' -> '.join(str(d) for d in self.dense_features)} -> ReLU -> 1"
            if self.dense_features
            else "Linear -> 1"
        )
        weight_desc = (
            f"ON {self.drought_class_weights}" if self.use_class_weights else "OFF"
        )
        val_desc = (
            f"ON (years={self.val_years if self.val_years else 'from features/val'} | Checkpoint=Val RMSE)"
            if self.use_validation
            else "OFF (omitted | Checkpoint=Train RMSE)"
        )

        print(
            f"Training {label} ({self.experiment}) on {self.device}\n"
            f"  Features: {self.feature_experiment} | Lookback: {self.pred_months}m | Lead Horizon: {self.forecast_horizon}m\n"
            f"  Validation: {val_desc}\n"
            f"  Sampling Strategy: {self.sampling_strategy} "
            f"(power={self.sampling_power}, cap_ratio={self.majority_cap_ratio})\n"
            f"  Active Dynamic Vars: {train_loader.active_dynamic_vars} | Teleconn: {self.teleconnection_vars}\n"
            f"  UseStatic={self.use_static} | Active Static Vars: {train_loader.active_static_vars}\n"
            f"  Drought Class Weighting: {weight_desc}\n"
            f"  Architecture: Hidden={self.hidden_size}, Layers={self.num_layers}, "
            f"Head=[{dense_desc}], L2={self.weight_decay} (head_only={self.l2_head_only})"
        )

        for epoch in range(1, num_epochs + 1):
            self.model.train()
            train_losses = []
            train_sq_err = 0.0
            train_count = 0

            for x_d, x_s, _, y in train_loader.get_batches():
                optimizer.zero_grad()
                pred = self.model(x_d, x_s)
                loss = self._compute_loss(
                    pred, y, weight_tensor, target_mean, target_std
                )
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())
                with torch.no_grad():
                    train_sq_err += F.mse_loss(pred, y, reduction="sum").item()
                    train_count += int(y.numel())

            avg_train_loss = float(np.mean(train_losses))
            avg_train_rmse = (
                math.sqrt(train_sq_err / train_count)
                if train_count > 0
                else float("nan")
            )

            if self.use_validation and val_loader is not None:
                self.model.eval()
                val_losses = []
                val_sq_err = 0.0
                val_count = 0
                with torch.no_grad():
                    for x_d, x_s, _, y in val_loader.get_batches():
                        pred = self.model(x_d, x_s)
                        v_loss = self._compute_loss(
                            pred, y, weight_tensor, target_mean, target_std
                        )
                        val_losses.append(v_loss.item())
                        val_sq_err += F.mse_loss(pred, y, reduction="sum").item()
                        val_count += int(y.numel())

                avg_val_loss = (
                    float(np.mean(val_losses)) if val_losses else float("nan")
                )
                avg_val_rmse = (
                    math.sqrt(val_sq_err / val_count)
                    if val_count > 0
                    else float("nan")
                )
                monitor_rmse = avg_val_rmse
                monitor_name = "Val RMSE"

                print(
                    f"Epoch {epoch:03d} | Train Smooth L1: {avg_train_loss:.4f} | "
                    f"Train RMSE: {avg_train_rmse:.4f} | "
                    f"Val Smooth L1: {avg_val_loss:.4f} | Val RMSE: {avg_val_rmse:.4f}"
                )
            else:
                monitor_rmse = avg_train_rmse
                monitor_name = "Train RMSE"
                print(
                    f"Epoch {epoch:03d} | Train Smooth L1: {avg_train_loss:.4f} | "
                    f"Train RMSE: {avg_train_rmse:.4f}"
                )

            if monitor_rmse < best_rmse:
                best_rmse = monitor_rmse
                self.best_rmse = best_rmse
                epochs_no_improve = 0
                torch.save(
                    self.model.state_dict(), self.model_dir / "best_model.pt"
                )
                print(
                    f"--> Saved best {label} weights ({monitor_name}: {best_rmse:.4f})"
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(no improvement in {monitor_name} for {patience} epochs)."
                    )
                    break

        self.model.load_state_dict(
            torch.load(self.model_dir / "best_model.pt", map_location=self.device)
        )
        return self.model