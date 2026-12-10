"""
src/models/lstm.py

Modular PyTorch implementations of Vanilla LSTM and Bidirectional LSTM (BiLSTM)
with a default 64-unit ReLU dense readout head, L2 regularization, toggleable
static-feature fusion, and optional Niño 3.4 & DMI teleconnection inputs.
"""

import json
import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataloader import EALSTMDataLoader


class StandardLSTMNetwork(nn.Module):
    """
    Standard recurrent network supporting unidirectional (Vanilla LSTM)
    and bidirectional (BiLSTM) modes.

    Defaults to a 64-unit hidden dense layer with ReLU activation
    (`dense_features=[64]`) before the final scalar output projection.
    Pass `dense_features=[]` for a direct linear readout, or pass a list
    such as `[128, 64]` for deeper dense heads.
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
        self.static_size = static_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_dropout = rnn_dropout
        self.bidirectional = bidirectional
        self.use_static = use_static

        # Default to a 64-unit ReLU dense layer when dense_features is None
        self.dense_features: List[int] = (
            [64] if dense_features is None else list(dense_features)
        )

        input_dim = dynamic_size + (static_size if use_static else 0)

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
            if x_s is None:
                raise ValueError("Static tensor `x_s` is required when use_static=True.")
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
    (`model_type="bilstm"`), featuring a default 64-unit ReLU dense readout head,
    L2 regularization (`weight_decay=1e-4`), Smooth L1 objective, early stopping,
    and optional Niño 3.4 & DMI teleconnection broadcasting.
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
        use_static: bool = True,
        use_teleconnections: bool = False,
        feature_experiment: Optional[str] = None,
        nino_path: Optional[Union[str, Path]] = None,
        dmi_path: Optional[Union[str, Path]] = None,
        teleconn_ref_period: Tuple[str, str] = ("2002-01", "2019-12"),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        experiment: str = "spatiotemporal_lstm_NDVI",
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
        self.use_static = use_static
        self.use_teleconnections = use_teleconnections
        self.feature_experiment = feature_experiment or experiment
        self.nino_path = nino_path
        self.dmi_path = dmi_path
        self.teleconn_ref_period = tuple(teleconn_ref_period)
        self.device = torch.device(device)
        self.experiment = experiment

        self.model_dir = (
            self.data_path / "models" / self.experiment / self.model_type
        )
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model: Optional[StandardLSTMNetwork] = None

    def _init_model(
        self, sample_dyn: torch.Tensor, sample_stat: torch.Tensor
    ) -> None:
        dyn_dim = int(sample_dyn.shape[-1])
        stat_dim = int(sample_stat.shape[-1]) if self.use_static else 0

        net_cls = BiLSTMNetwork if self.bidirectional else VanillaLSTMNetwork
        self.model = net_cls(
            dynamic_size=dyn_dim,
            static_size=stat_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            rnn_dropout=self.rnn_dropout,
            use_static=self.use_static,
            dense_features=self.dense_features,
        ).to(self.device)

        config = {
            "model_type": self.model_type,
            "dynamic_size": dyn_dim,
            "static_size": stat_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dense_features": self.dense_features,
            "weight_decay": self.weight_decay,
            "l2_head_only": self.l2_head_only,
            "rnn_dropout": self.rnn_dropout,
            "bidirectional": self.bidirectional,
            "use_static": self.use_static,
            "use_teleconnections": self.use_teleconnections,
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

    def train(
        self,
        num_epochs: int = 100,
        patience: int = 10,
        batch_size: int = 256,
    ) -> StandardLSTMNetwork:
        train_loader = EALSTMDataLoader(
            data_path=self.data_path,
            mode="train",
            batch_size=batch_size,
            shuffle=True,
            use_teleconnections=self.use_teleconnections,
            nino_path=self.nino_path,
            dmi_path=self.dmi_path,
            teleconn_ref_period=self.teleconn_ref_period,
            device=str(self.device),
            experiment=self.feature_experiment,
        )

        val_loader = EALSTMDataLoader(
            data_path=self.data_path,
            mode="val",
            batch_size=batch_size,
            shuffle=False,
            use_teleconnections=self.use_teleconnections,
            nino_path=self.nino_path,
            dmi_path=self.dmi_path,
            teleconn_ref_period=self.teleconn_ref_period,
            device=str(self.device),
            experiment=self.feature_experiment,
        )

        first_batch = next(train_loader.get_batches())
        if self.model is None:
            self._init_model(first_batch[0], first_batch[1])

        optimizer = self._build_optimizer()
        criterion = nn.SmoothL1Loss()

        best_val_loss = float("inf")
        epochs_no_improve = 0
        label = "BiLSTM" if self.bidirectional else "Vanilla LSTM"
        dense_desc = (
            f"{' -> '.join(str(d) for d in self.dense_features)} -> ReLU -> 1"
            if self.dense_features
            else "Linear -> 1"
        )

        print(
            f"Training {label} ({self.experiment}) on {self.device}\n"
            f"  Features: {self.feature_experiment} | UseStatic={self.use_static} | "
            f"UseTeleconn={self.use_teleconnections}\n"
            f"  Architecture: Hidden={self.hidden_size}, Layers={self.num_layers}, "
            f"Head=[{dense_desc}], L2={self.weight_decay} (head_only={self.l2_head_only})"
        )

        for epoch in range(1, num_epochs + 1):
            self.model.train()
            train_losses = []
            for x_d, x_s, _, y in train_loader.get_batches():
                optimizer.zero_grad()
                pred = self.model(x_d, x_s)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            self.model.eval()
            val_losses = []
            val_mses = []
            with torch.no_grad():
                for x_d, x_s, _, y in val_loader.get_batches():
                    pred = self.model(x_d, x_s)
                    v_loss = criterion(pred, y)
                    v_mse = F.mse_loss(pred, y)
                    val_losses.append(v_loss.item())
                    val_mses.append(v_mse.item())

            avg_train_loss = float(np.mean(train_losses))
            avg_val_loss = (
                float(np.mean(val_losses)) if val_losses else float("nan")
            )
            avg_val_rmse = (
                math.sqrt(float(np.mean(val_mses)))
                if val_mses
                else float("nan")
            )

            print(
                f"Epoch {epoch:03d} | Train Smooth L1: {avg_train_loss:.4f} | "
                f"Val Smooth L1: {avg_val_loss:.4f} | Val RMSE: {avg_val_rmse:.4f}"
            )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
                torch.save(
                    self.model.state_dict(), self.model_dir / "best_model.pt"
                )
                print(
                    f"--> Saved best {label} weights "
                    f"(Val Smooth L1: {best_val_loss:.4f} | Val RMSE: {avg_val_rmse:.4f})"
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    break

        self.model.load_state_dict(
            torch.load(self.model_dir / "best_model.pt", map_location=self.device)
        )
        return self.model


# """
# src/models/lstm.py

# Modular PyTorch implementations of Vanilla LSTM and Bidirectional LSTM (BiLSTM)
# with a default 64-unit ReLU dense readout head, L2 regularization, and toggleable
# static-feature fusion for fair spatiotemporal benchmarking against EA-LSTM.
# """

# import json
# import math
# from pathlib import Path
# from typing import List, Optional, Union

# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from .dataloader import EALSTMDataLoader


# class StandardLSTMNetwork(nn.Module):
#     """
#     Standard recurrent network supporting unidirectional (Vanilla LSTM)
#     and bidirectional (BiLSTM) modes.

#     Defaults to a 64-unit hidden dense layer with ReLU activation
#     (`dense_features=[64]`) before the final scalar output projection.
#     Pass `dense_features=[]` for a direct linear readout, or pass a list
#     such as `[128, 64]` for deeper dense heads.
#     """

#     def __init__(
#         self,
#         dynamic_size: int,
#         static_size: int = 0,
#         hidden_size: int = 64,
#         num_layers: int = 1,
#         rnn_dropout: float = 0.25,
#         bidirectional: bool = False,
#         use_static: bool = True,
#         dense_features: Optional[List[int]] = None,
#     ) -> None:
#         super().__init__()
#         self.dynamic_size = dynamic_size
#         self.static_size = static_size
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.rnn_dropout = rnn_dropout
#         self.bidirectional = bidirectional
#         self.use_static = use_static

#         # Default to a 64-unit ReLU dense layer when dense_features is None
#         self.dense_features: List[int] = (
#             [64] if dense_features is None else list(dense_features)
#         )

#         input_dim = dynamic_size + (static_size if use_static else 0)

#         self.lstm = nn.LSTM(
#             input_size=input_dim,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=rnn_dropout if num_layers > 1 else 0.0,
#             bidirectional=bidirectional,
#         )

#         self.dropout = nn.Dropout(rnn_dropout)

#         layers: List[nn.Module] = []
#         in_dim = hidden_size * (2 if bidirectional else 1)
#         for d in self.dense_features:
#             layers.append(nn.Linear(in_dim, d))
#             layers.append(nn.ReLU())
#             in_dim = d

#         layers.append(nn.Linear(in_dim, 1))
#         self.head = nn.Sequential(*layers)

#     def forward(
#         self, x_d: torch.Tensor, x_s: Optional[torch.Tensor] = None
#     ) -> torch.Tensor:
#         if self.use_static:
#             if x_s is None:
#                 raise ValueError("Static tensor `x_s` is required when use_static=True.")
#             seq_len = x_d.size(1)
#             x_s_seq = x_s.unsqueeze(1).expand(-1, seq_len, -1)
#             x_in = torch.cat([x_d, x_s_seq], dim=-1)
#         else:
#             x_in = x_d

#         out, _ = self.lstm(x_in)
#         last_hidden = self.dropout(out[:, -1, :])
#         return self.head(last_hidden)


# class VanillaLSTMNetwork(StandardLSTMNetwork):
#     """Unidirectional (Vanilla) LSTM network with default [64] + ReLU dense head."""

#     def __init__(
#         self,
#         dynamic_size: int,
#         static_size: int = 0,
#         hidden_size: int = 64,
#         num_layers: int = 1,
#         rnn_dropout: float = 0.25,
#         use_static: bool = True,
#         dense_features: Optional[List[int]] = None,
#     ) -> None:
#         super().__init__(
#             dynamic_size=dynamic_size,
#             static_size=static_size,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             rnn_dropout=rnn_dropout,
#             bidirectional=False,
#             use_static=use_static,
#             dense_features=dense_features,
#         )


# class BiLSTMNetwork(StandardLSTMNetwork):
#     """Bidirectional LSTM network with default [64] + ReLU dense head."""

#     def __init__(
#         self,
#         dynamic_size: int,
#         static_size: int = 0,
#         hidden_size: int = 64,
#         num_layers: int = 1,
#         rnn_dropout: float = 0.25,
#         use_static: bool = True,
#         dense_features: Optional[List[int]] = None,
#     ) -> None:
#         super().__init__(
#             dynamic_size=dynamic_size,
#             static_size=static_size,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             rnn_dropout=rnn_dropout,
#             bidirectional=True,
#             use_static=use_static,
#             dense_features=dense_features,
#         )


# class StandardRecurrentModel:
#     """
#     Modular trainer for Vanilla LSTM (`model_type="lstm"`) and Bidirectional LSTM
#     (`model_type="bilstm"`), featuring a default 64-unit ReLU dense readout head,
#     L2 regularization (`weight_decay=1e-4`), Smooth L1 objective, and early stopping.
#     """

#     VALID_MODELS = ("lstm", "bilstm")

#     def __init__(
#         self,
#         data_path: Union[str, Path] = Path("data"),
#         model_type: str = "lstm",
#         hidden_size: int = 64,
#         num_layers: int = 1,
#         dense_features: Optional[List[int]] = None,
#         weight_decay: float = 1e-4,
#         l2_head_only: bool = True,
#         rnn_dropout: float = 0.25,
#         learning_rate: float = 1e-3,
#         use_static: bool = True,
#         device: str = "cuda" if torch.cuda.is_available() else "cpu",
#         experiment: str = "spatiotemporal_lstm_NDVI",
#     ) -> None:
#         model_type = model_type.lower().strip()
#         if model_type not in self.VALID_MODELS:
#             raise ValueError(
#                 f"Invalid model_type '{model_type}'. Choose from {self.VALID_MODELS}."
#             )

#         self.data_path = Path(data_path)
#         self.model_type = model_type
#         self.bidirectional = model_type == "bilstm"
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.dense_features: List[int] = (
#             [64] if dense_features is None else list(dense_features)
#         )
#         self.weight_decay = weight_decay
#         self.l2_head_only = l2_head_only
#         self.rnn_dropout = rnn_dropout
#         self.learning_rate = learning_rate
#         self.use_static = use_static
#         self.device = torch.device(device)
#         self.experiment = experiment

#         self.model_dir = (
#             self.data_path / "models" / self.experiment / self.model_type
#         )
#         self.model_dir.mkdir(parents=True, exist_ok=True)
#         self.model: Optional[StandardLSTMNetwork] = None

#     def _init_model(
#         self, sample_dyn: torch.Tensor, sample_stat: torch.Tensor
#     ) -> None:
#         dyn_dim = int(sample_dyn.shape[-1])
#         stat_dim = int(sample_stat.shape[-1]) if self.use_static else 0

#         net_cls = BiLSTMNetwork if self.bidirectional else VanillaLSTMNetwork
#         self.model = net_cls(
#             dynamic_size=dyn_dim,
#             static_size=stat_dim,
#             hidden_size=self.hidden_size,
#             num_layers=self.num_layers,
#             rnn_dropout=self.rnn_dropout,
#             use_static=self.use_static,
#             dense_features=self.dense_features,
#         ).to(self.device)

#         config = {
#             "model_type": self.model_type,
#             "dynamic_size": dyn_dim,
#             "static_size": stat_dim,
#             "hidden_size": self.hidden_size,
#             "num_layers": self.num_layers,
#             "dense_features": self.dense_features,
#             "weight_decay": self.weight_decay,
#             "l2_head_only": self.l2_head_only,
#             "rnn_dropout": self.rnn_dropout,
#             "bidirectional": self.bidirectional,
#             "use_static": self.use_static,
#             "experiment": self.experiment,
#         }
#         with (self.model_dir / "model_config.json").open("w") as f:
#             json.dump(config, f, indent=2)

#     def _build_optimizer(self) -> torch.optim.Optimizer:
#         if self.weight_decay > 0.0 and self.l2_head_only:
#             return torch.optim.Adam(
#                 [
#                     {"params": self.model.lstm.parameters(), "weight_decay": 0.0},
#                     {
#                         "params": self.model.head.parameters(),
#                         "weight_decay": self.weight_decay,
#                     },
#                 ],
#                 lr=self.learning_rate,
#             )
#         return torch.optim.Adam(
#             self.model.parameters(),
#             lr=self.learning_rate,
#             weight_decay=self.weight_decay,
#         )

#     def train(
#         self,
#         num_epochs: int = 100,
#         patience: int = 10,
#         batch_size: int = 256,
#     ) -> StandardLSTMNetwork:
#         train_loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode="train",
#             batch_size=batch_size,
#             shuffle=True,
#             device=str(self.device),
#             experiment=self.experiment,
#         )

#         val_loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode="val",
#             batch_size=batch_size,
#             shuffle=False,
#             device=str(self.device),
#             experiment=self.experiment,
#         )

#         first_batch = next(train_loader.get_batches())
#         if self.model is None:
#             self._init_model(first_batch[0], first_batch[1])

#         optimizer = self._build_optimizer()
#         criterion = nn.SmoothL1Loss()

#         best_val_loss = float("inf")
#         epochs_no_improve = 0
#         label = "BiLSTM" if self.bidirectional else "Vanilla LSTM"
#         dense_desc = (
#             f"{' -> '.join(str(d) for d in self.dense_features)} -> ReLU -> 1"
#             if self.dense_features
#             else "Linear -> 1"
#         )

#         print(
#             f"Training {label} ({self.experiment}) on {self.device}\n"
#             f"  Architecture: Hidden={self.hidden_size}, Layers={self.num_layers}, "
#             f"Head=[{dense_desc}], L2={self.weight_decay} (head_only={self.l2_head_only}), "
#             f"UseStatic={self.use_static}"
#         )

#         for epoch in range(1, num_epochs + 1):
#             self.model.train()
#             train_losses = []
#             for x_d, x_s, _, y in train_loader.get_batches():
#                 optimizer.zero_grad()
#                 pred = self.model(x_d, x_s)
#                 loss = criterion(pred, y)
#                 loss.backward()
#                 optimizer.step()
#                 train_losses.append(loss.item())

#             self.model.eval()
#             val_losses = []
#             val_mses = []
#             with torch.no_grad():
#                 for x_d, x_s, _, y in val_loader.get_batches():
#                     pred = self.model(x_d, x_s)
#                     v_loss = criterion(pred, y)
#                     v_mse = F.mse_loss(pred, y)
#                     val_losses.append(v_loss.item())
#                     val_mses.append(v_mse.item())

#             avg_train_loss = float(np.mean(train_losses))
#             avg_val_loss = (
#                 float(np.mean(val_losses)) if val_losses else float("nan")
#             )
#             avg_val_rmse = (
#                 math.sqrt(float(np.mean(val_mses)))
#                 if val_mses
#                 else float("nan")
#             )

#             print(
#                 f"Epoch {epoch:03d} | Train Smooth L1: {avg_train_loss:.4f} | "
#                 f"Val Smooth L1: {avg_val_loss:.4f} | Val RMSE: {avg_val_rmse:.4f}"
#             )

#             if avg_val_loss < best_val_loss:
#                 best_val_loss = avg_val_loss
#                 epochs_no_improve = 0
#                 torch.save(
#                     self.model.state_dict(), self.model_dir / "best_model.pt"
#                 )
#                 print(
#                     f"--> Saved best {label} weights "
#                     f"(Val Smooth L1: {best_val_loss:.4f} | Val RMSE: {avg_val_rmse:.4f})"
#                 )
#             else:
#                 epochs_no_improve += 1
#                 if epochs_no_improve >= patience:
#                     print(f"Early stopping triggered at epoch {epoch}.")
#                     break

#         self.model.load_state_dict(
#             torch.load(self.model_dir / "best_model.pt", map_location=self.device)
#         )
#         return self.model