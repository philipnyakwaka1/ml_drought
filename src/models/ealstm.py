"""
src/models/ealstm.py

PyTorch implementation of the Entity-Aware LSTM (EA-LSTM) with multi-layer
stacking, a default 64-unit ReLU dense readout head, L2 regularization,
unweighted Smooth L1 loss, optional validation set omission (`val_years=None`
or `[]` -> checkpoint/early-stop on Train RMSE; non-empty `val_years` ->
checkpoint/early-stop on Val RMSE), and full predictor/teleconnection/static
ablation support.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataloader import EALSTMDataLoader, normalize_teleconnection_vars


class OrgEALSTMCell(nn.Module):
    def __init__(
        self,
        input_size_dyn: int,
        input_size_stat: int,
        hidden_size: int,
        batch_first: bool = True,
        initial_forget_bias: float = 0.0,
    ):
        super().__init__()
        self.input_size_dyn = input_size_dyn
        self.input_size_stat = input_size_stat
        self.hidden_size = hidden_size
        self.batch_first = batch_first

        self.weight_ih = nn.Parameter(
            torch.FloatTensor(input_size_dyn, 3 * hidden_size)
        )
        self.weight_hh = nn.Parameter(
            torch.FloatTensor(hidden_size, 3 * hidden_size)
        )
        self.bias = nn.Parameter(torch.FloatTensor(3 * hidden_size))

        self.weight_sh = nn.Parameter(
            torch.FloatTensor(input_size_stat, hidden_size)
        )
        self.bias_s = nn.Parameter(torch.FloatTensor(hidden_size))

        self.reset_parameters(initial_forget_bias)

    def reset_parameters(self, initial_forget_bias: float):
        nn.init.orthogonal_(self.weight_ih.data)
        nn.init.orthogonal_(self.weight_sh.data)

        weight_hh_data = torch.eye(self.hidden_size).repeat(1, 3)
        self.weight_hh.data = weight_hh_data

        nn.init.constant_(self.bias.data, 0.0)
        nn.init.constant_(self.bias_s.data, 0.0)

        if initial_forget_bias != 0:
            self.bias.data[: self.hidden_size] = initial_forget_bias

    def forward(
        self, x_d: torch.Tensor, x_s: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.batch_first:
            x_d = x_d.transpose(0, 1)

        seq_len, batch_size, _ = x_d.size()

        h_t = x_d.data.new(batch_size, self.hidden_size).zero_()
        c_t = x_d.data.new(batch_size, self.hidden_size).zero_()

        bias_s_batch = self.bias_s.unsqueeze(0).expand(
            batch_size, *self.bias_s.size()
        )
        i = torch.sigmoid(torch.addmm(bias_s_batch, x_s, self.weight_sh))

        bias_batch = self.bias.unsqueeze(0).expand(
            batch_size, *self.bias.size()
        )

        h_n = []
        for t in range(seq_len):
            gates = torch.addmm(bias_batch, h_t, self.weight_hh) + torch.mm(
                x_d[t], self.weight_ih
            )
            f, o, g = gates.chunk(3, dim=1)

            c_t = torch.sigmoid(f) * c_t + i * torch.tanh(g)
            h_t = torch.sigmoid(o) * torch.tanh(c_t)
            h_n.append(h_t)

        h_n = torch.stack(h_n, dim=0)
        if self.batch_first:
            h_n = h_n.transpose(0, 1)

        return h_n, (h_t, c_t)


class EALSTMNetwork(nn.Module):
    """
    Configurable Entity-Aware LSTM supporting stacked recurrent layers (`num_layers`)
    and a default 64-unit ReLU dense readout head (`dense_features=[64]`), matching
    StandardLSTMNetwork in src/models/lstm.py.
    """

    def __init__(
        self,
        dynamic_size: int,
        static_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        rnn_dropout: float = 0.25,
        dense_features: Optional[List[int]] = None,
    ):
        super().__init__()
        self.dynamic_size = dynamic_size
        self.static_size = max(1, int(static_size))
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_dropout = rnn_dropout

        self.dense_features: List[int] = (
            [64] if dense_features is None else list(dense_features)
        )

        cells: List[OrgEALSTMCell] = []
        for layer_idx in range(num_layers):
            in_dyn = dynamic_size if layer_idx == 0 else hidden_size
            cells.append(
                OrgEALSTMCell(
                    input_size_dyn=in_dyn,
                    input_size_stat=self.static_size,
                    hidden_size=hidden_size,
                    batch_first=True,
                )
            )
        self.cells = nn.ModuleList(cells)

        self.dropout = nn.Dropout(rnn_dropout)

        layers: List[nn.Module] = []
        in_dim = hidden_size
        for d in self.dense_features:
            layers.append(nn.Linear(in_dim, d))
            layers.append(nn.ReLU())
            in_dim = d

        layers.append(nn.Linear(in_dim, 1))
        self.head = nn.Sequential(*layers)

    @property
    def cell(self) -> OrgEALSTMCell:
        """Backward-compatible reference to the first EA-LSTM recurrent cell."""
        return self.cells[0]

    def forward(
        self, x_d: torch.Tensor, x_s: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if x_s is None or x_s.shape[-1] == 0:
            x_s = torch.ones(
                (x_d.shape[0], self.static_size),
                dtype=x_d.dtype,
                device=x_d.device,
            )
        out = x_d
        for layer_idx, cell in enumerate(self.cells):
            out, _ = cell(out, x_s)
            if layer_idx < self.num_layers - 1:
                out = self.dropout(out)

        last_hidden = self.dropout(out[:, -1, :])
        return self.head(last_hidden)

    def get_static_embeddings(self, x_s: torch.Tensor) -> torch.Tensor:
        first_cell = self.cells[0]
        batch_size = x_s.shape[0]
        bias_s_batch = first_cell.bias_s.unsqueeze(0).expand(
            batch_size, *first_cell.bias_s.size()
        )
        return torch.sigmoid(
            torch.addmm(bias_s_batch, x_s, first_cell.weight_sh)
        )


class EARecurrentModel:
    """
    Modular trainer for Entity-Aware LSTM (`model_type="ealstm"`), supporting
    optional validation set omission (`val_years=None` or `[]` -> checkpoint on
    Training RMSE; non-empty `val_years` -> checkpoint on Validation RMSE) and
    full ablation control over dynamic predictors, static features, and
    teleconnection indices (`teleconnection_vars=["dmi"]`, `["nino34", "dmi"]`, etc.).
    """

    def __init__(
        self,
        data_path: Union[str, Path] = Path("data"),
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
        feature_experiment: Optional[str] = None,
        nino_path: Optional[Union[str, Path]] = None,
        dmi_path: Optional[Union[str, Path]] = None,
        teleconnection_paths: Optional[Dict[str, Union[str, Path]]] = None,
        teleconn_ref_period: Tuple[str, str] = ("2002-01", "2019-12"),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        experiment: str = "spatiotemporal_ealstm_VCI3M",
    ):
        self.data_path = Path(data_path)
        self.model_type = "ealstm"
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
        self.feature_experiment = feature_experiment or experiment
        self.nino_path = nino_path
        self.dmi_path = dmi_path
        self.teleconnection_paths = teleconnection_paths
        self.teleconn_ref_period = tuple(teleconn_ref_period)
        self.device = torch.device(device)
        self.experiment = experiment

        self.model_dir = (
            self.data_path / "models" / self.experiment / "ealstm"
        )
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model: Optional[EALSTMNetwork] = None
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
            dummy_static_ones=True,
            use_teleconnections=self.use_teleconnections,
            teleconnection_vars=self.teleconnection_vars,
            nino_path=self.nino_path,
            dmi_path=self.dmi_path,
            teleconnection_paths=self.teleconnection_paths,
            teleconn_ref_period=self.teleconn_ref_period,
            device=str(self.device),
            experiment=self.feature_experiment,
        )

    def _init_model(
        self,
        sample_dyn: torch.Tensor,
        sample_stat: torch.Tensor,
        loader: EALSTMDataLoader,
    ):
        dyn_dim = int(sample_dyn.shape[-1])
        stat_dim = int(sample_stat.shape[-1])
        self.model = EALSTMNetwork(
            dynamic_size=dyn_dim,
            static_size=stat_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            rnn_dropout=self.rnn_dropout,
            dense_features=self.dense_features,
        ).to(self.device)

        has_real_static = len(loader.active_static_vars) > 0
        config = {
            "model_type": self.model_type,
            "use_validation": self.use_validation,
            "val_years": self.val_years,
            "checkpoint_metric": "val_rmse" if self.use_validation else "train_rmse",
            "dynamic_size": dyn_dim,
            "static_size": stat_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dense_features": self.dense_features,
            "weight_decay": self.weight_decay,
            "l2_head_only": self.l2_head_only,
            "rnn_dropout": self.rnn_dropout,
            "monthly_aggs": self.monthly_aggs,
            "include_dynamic_vars": self.include_dynamic_vars,
            "exclude_dynamic_vars": self.exclude_dynamic_vars,
            "active_dynamic_vars": loader.active_dynamic_vars,
            "use_static": has_real_static,
            "include_static_vars": self.include_static_vars,
            "exclude_static_vars": self.exclude_static_vars,
            "active_static_vars": loader.active_static_vars,
            "use_teleconnections": self.use_teleconnections,
            "teleconnection_vars": self.teleconnection_vars,
            "teleconn_ref_period": list(self.teleconn_ref_period),
            "feature_experiment": self.feature_experiment,
            "experiment": self.experiment,
        }
        with (self.model_dir / "model_config.json").open("w") as f:
            json.dump(config, f, indent=2)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        if self.weight_decay > 0.0 and self.l2_head_only:
            return torch.optim.Adam(
                [
                    {"params": self.model.cells.parameters(), "weight_decay": 0.0},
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

    def train(
        self,
        num_epochs: int = 100,
        patience: int = 10,
        batch_size: int = 256,
        val_years: Optional[Sequence[int]] = None,
        use_validation: Optional[bool] = None,
    ) -> EALSTMNetwork:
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

        optimizer = self._build_optimizer()
        criterion = nn.SmoothL1Loss()

        best_rmse = float("inf")
        epochs_no_improve = 0
        dense_desc = (
            f"{' -> '.join(str(d) for d in self.dense_features)} -> ReLU -> 1"
            if self.dense_features
            else "Linear -> 1"
        )
        val_desc = (
            f"ON (years={self.val_years if self.val_years else 'from features/val'} | Checkpoint=Val RMSE)"
            if self.use_validation
            else "OFF (omitted | Checkpoint=Train RMSE)"
        )

        print(
            f"Training EA-LSTM ({self.experiment}) on {self.device}\n"
            f"  Features: {self.feature_experiment} | Validation: {val_desc}\n"
            f"  Active Dynamic Vars: {train_loader.active_dynamic_vars} | Teleconn: {self.teleconnection_vars}\n"
            f"  Active Static Vars : {train_loader.active_static_vars if train_loader.active_static_vars else 'None (global bias gate)'}\n"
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
                loss = criterion(pred, y)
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
                        v_loss = criterion(pred, y)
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
                    f"--> Saved best EA-LSTM weights ({monitor_name}: {best_rmse:.4f})"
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