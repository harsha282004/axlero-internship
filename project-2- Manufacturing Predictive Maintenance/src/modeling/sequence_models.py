"""GRU and LSTM binary classifiers over fixed-length hourly feature windows (PyTorch, CPU).

Architecture: a recurrent layer stack (nn.GRU or nn.LSTM, batch_first) reads the window of
seq_len feature vectors; the hidden state of the LAST step goes through dropout and a linear
layer to a single logit. Probability = sigmoid(logit).

Training (all choices are deliberate and logged):
- Loss: BCEWithLogitsLoss with pos_weight = n_negative / n_positive of the TRAINING windows.
- Preprocessing: per-feature mean/std fitted on the TRAINING rows only.
- An "epoch" is a fresh seeded random sample of samples_per_epoch training windows (adjacent
  hourly windows are nearly identical, so full passes are wasteful); every window can be drawn.
- Early stopping on VALIDATION PR-AUC with patience; the best weights are checkpointed to disk
  and restored. The test split is never passed to this class.
- Determinism: seeds for torch and numpy, deterministic algorithms, fixed thread count, CPU.
  Validation labels do influence the stopping epoch (that is what early stopping means);
  threshold choice and model ranking also use validation only.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from .data import SplitData, check_features
from .sequences import gather_windows, make_windows

KINDS = ("gru", "lstm")


class RecurrentNet(nn.Module):
    def __init__(self, kind: str, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (batch, seq_len, n_features) -> logits (batch,)
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class SequenceClassifier:
    outputs_probability = True
    tunable_threshold = True

    def __init__(self, kind: str, features, seq_len: int = 24, hidden: int = 64, layers: int = 1, dropout: float = 0.2,
                 lr: float = 1e-3, weight_decay: float = 1e-5, batch_size: int = 512, samples_per_epoch: int = 100_000,
                 max_epochs: int = 25, patience: int = 5, grad_clip: float = 1.0, seed: int = 42, threads: int = 8):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind, self.name = kind, kind
        self.features = list(features)
        self.hp = dict(seq_len=seq_len, hidden=hidden, layers=layers, dropout=dropout, lr=lr, weight_decay=weight_decay,
                       batch_size=batch_size, samples_per_epoch=samples_per_epoch, max_epochs=max_epochs,
                       patience=patience, grad_clip=grad_clip, seed=seed, threads=threads)
        self.seq_len = seq_len
        self.feature_names_ = list(self.features)
        self.threshold_ = 0.5

    # ------------------------------------------------------------------ data helpers
    def _matrix(self, split: SplitData) -> np.ndarray:
        """Scaled float32 feature matrix of a split (scaler must be fitted on train)."""
        X = check_features(split.X, self.feature_names_, f"{self.kind} input").to_numpy("float64")
        return ((X - self.mean_) / self.std_).astype("float32")

    def _scores(self, net, M: np.ndarray, end_idx: np.ndarray, batch: int = 4096) -> np.ndarray:
        net.eval()
        out = np.empty(len(end_idx), dtype="float64")
        with torch.no_grad():
            for a in range(0, len(end_idx), batch):
                xb = torch.from_numpy(gather_windows(M, end_idx[a:a + batch], self.seq_len))
                out[a:a + batch] = torch.sigmoid(net(xb)).numpy()
        return out

    # ------------------------------------------------------------------ training
    def fit(self, train: SplitData, val: SplitData, checkpoint_dir: Path | str | None = None) -> "SequenceClassifier":
        hp = self.hp
        torch.manual_seed(hp["seed"])
        torch.set_num_threads(hp["threads"])
        torch.use_deterministic_algorithms(True)
        rng = np.random.default_rng(hp["seed"])

        Xtr = check_features(train.X, self.feature_names_, f"{self.kind} training input").to_numpy("float64")
        self.mean_ = Xtr.mean(axis=0)                              # training rows only
        self.std_ = np.where(Xtr.std(axis=0) > 0, Xtr.std(axis=0), 1.0)
        Mtr, Mva = self._matrix(train), self._matrix(val)
        wtr, wva = make_windows(train.meta, train.y, self.seq_len), make_windows(val.meta, val.y, self.seq_len)
        n_pos, n_neg = int(wtr.y.sum()), int((1 - wtr.y).sum())
        if n_pos == 0 or n_neg == 0 or wva.y.sum() == 0:
            raise ValueError("training and validation windows need positive and negative examples")
        self.pos_weight_ = n_neg / n_pos

        self.net_ = RecurrentNet(self.kind, len(self.feature_names_), hp["hidden"], hp["layers"], hp["dropout"])
        opt = torch.optim.Adam(self.net_.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight_, dtype=torch.float32))
        ytr = torch.from_numpy(wtr.y.astype("float32"))
        per_epoch = min(hp["samples_per_epoch"], len(wtr))
        ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if ckpt is not None:
            ckpt.mkdir(parents=True, exist_ok=True)

        self.history_, best_ap, best_state, wait = [], -1.0, None, 0
        t_fit = time.perf_counter()
        for epoch in range(1, hp["max_epochs"] + 1):
            t0 = time.perf_counter()
            self.net_.train()
            order = rng.permutation(len(wtr))[:per_epoch]
            total = 0.0
            for a in range(0, per_epoch, hp["batch_size"]):
                sel = order[a:a + hp["batch_size"]]
                xb = torch.from_numpy(gather_windows(Mtr, wtr.end_idx[sel], self.seq_len))
                loss = loss_fn(self.net_(xb), ytr[sel])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), hp["grad_clip"])
                opt.step()
                total += float(loss.detach()) * len(sel)
            val_ap = float(average_precision_score(wva.y, self._scores(self.net_, Mva, wva.end_idx)))
            self.history_.append({"epoch": epoch, "train_loss": total / per_epoch, "val_pr_auc": val_ap,
                                  "seconds": time.perf_counter() - t0})
            if val_ap > best_ap + 1e-6:
                best_ap, wait, self.best_epoch_ = val_ap, 0, epoch
                best_state = copy.deepcopy(self.net_.state_dict())
                if ckpt is not None:
                    torch.save({"state_dict": best_state, "epoch": epoch, "val_pr_auc": val_ap}, ckpt / "checkpoint_best.pt")
            else:
                wait += 1
                if wait >= hp["patience"]:
                    break
        self.net_.load_state_dict(best_state)
        self.best_val_pr_auc_ = best_ap
        self.stopped_early_ = len(self.history_) < hp["max_epochs"]
        self.train_seconds_ = time.perf_counter() - t_fit
        return self

    # ------------------------------------------------------------------ prediction
    def predict_scores(self, split: SplitData) -> tuple[np.ndarray, np.ndarray]:
        """(probabilities for the scoreable rows, boolean mask over the split's rows marking them)."""
        if not hasattr(self, "net_"):
            raise RuntimeError(f"{self.kind} is not fitted")
        torch.set_num_threads(self.hp["threads"])
        windows = make_windows(split.meta, split.y, self.seq_len)
        mask = np.zeros(len(split), dtype=bool)
        mask[windows.end_idx] = True
        return self._scores(self.net_, self._matrix(split), windows.end_idx), mask

    def predict_proba(self, split: SplitData) -> np.ndarray:
        p, _ = self.predict_scores(split)
        return np.column_stack([1.0 - p, p])

    def predict(self, split: SplitData, threshold: float | None = None) -> np.ndarray:
        p, _ = self.predict_scores(split)
        return (p >= (self.threshold_ if threshold is None else threshold)).astype("int8")

    def set_threshold(self, threshold: float) -> None:
        self.threshold_ = float(threshold)

    # ------------------------------------------------------------------ description and persistence
    def describe(self) -> str:
        hp = self.hp
        return (f"{self.kind.upper()}, {hp['layers']} layer(s) x {hp['hidden']} units, dropout {hp['dropout']}, "
                f"window {hp['seq_len']} h x {len(self.feature_names_)} features, pos_weight {self.pos_weight_:.1f}")

    def get_config(self) -> dict:
        return {"model": self.kind, **self.hp, "n_features": len(self.feature_names_), "pos_weight": self.pos_weight_,
                "best_epoch": self.best_epoch_, "epochs_run": len(self.history_), "stopped_early": self.stopped_early_,
                "best_val_pr_auc": self.best_val_pr_auc_}

    def save(self, directory: Path | str, extra_config: dict | None = None) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net_.state_dict(), "mean": self.mean_, "std": self.std_,
                    "features": self.feature_names_, "hp": self.hp, "kind": self.kind, "threshold": self.threshold_,
                    "pos_weight": self.pos_weight_, "history": self.history_, "best_epoch": self.best_epoch_,
                    "best_val_pr_auc": self.best_val_pr_auc_, "stopped_early": self.stopped_early_,
                    "train_seconds": self.train_seconds_}, directory / "model.pt")
        config = {**self.get_config(), "description": self.describe(), "threshold": self.threshold_,
                  "features": self.feature_names_, "history": self.history_, **(extra_config or {})}
        (directory / "model_config.json").write_text(json.dumps(config, indent=2, default=str))
        return directory

    @classmethod
    def load(cls, directory: Path | str) -> "SequenceClassifier":
        path = Path(directory) / "model.pt"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found")
        blob = torch.load(path, weights_only=False)
        m = cls(blob["kind"], blob["features"], **blob["hp"])
        m.mean_, m.std_, m.pos_weight_ = blob["mean"], blob["std"], blob["pos_weight"]
        m.net_ = RecurrentNet(m.kind, len(m.feature_names_), m.hp["hidden"], m.hp["layers"], m.hp["dropout"])
        m.net_.load_state_dict(blob["state_dict"])
        m.net_.eval()
        m.threshold_, m.history_, m.best_epoch_ = blob["threshold"], blob["history"], blob["best_epoch"]
        m.best_val_pr_auc_, m.stopped_early_, m.train_seconds_ = blob["best_val_pr_auc"], blob["stopped_early"], blob["train_seconds"]
        return m
