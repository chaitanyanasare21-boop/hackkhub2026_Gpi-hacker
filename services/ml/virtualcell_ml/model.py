"""Headline model: deep ensemble of pairwise residual MLPs with MSE + InfoNCE + sign losses.

Each member predicts a residual over a structural prior (perturbation-agnostic training
mean delta with a training-fitted self-knockdown column ``c / control_sd[target]``).
The prior uses only training labels and the control expression profile, so unseen targets
are represented by network/annotation features and control expression alone.

The contrastive term is mandatory: without it the model collapses to the mean
perturbation effect on small perturbation counts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PipelineConfig
from .features import structural_prior


class PerturbationMLP(nn.Module):
    """Legacy pair-wise MLP kept so checkpoints written before the residual upgrade load."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N_genes, input_dim) -> (B, N_genes)."""
        return self.net(x).squeeze(-1)


class ResidualPerturbationMLP(nn.Module):
    """Linear skip path plus a nonlinear MLP correction (zero-initialised output layer).

    The skip path captures additive per-gene feature effects; the MLP captures saturating /
    interaction structure. Zero-initialising the MLP head makes every member start from the
    ridge-like skip solution and only deviate when the labels justify it.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, depth: int = 2):
        super().__init__()
        self.skip = nn.Linear(input_dim, 1)
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(max(1, depth) - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers += [nn.Linear(hidden_dim, 1)]
        self.mlp = nn.Sequential(*layers)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.skip(x) + self.mlp(x)).squeeze(-1)


def info_nce_loss(pred: torch.Tensor, obs: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE: each predicted delta must retrieve its own observed delta.

    pred, obs: (B, G) standardized deltas. Returns scalar loss (lower is better).
    """
    p = F.normalize(pred, dim=1)
    o = F.normalize(obs, dim=1)
    logits = (p @ o.T) / temperature
    labels = torch.arange(pred.shape[0], device=pred.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def sign_agreement_loss(pred: torch.Tensor, obs: torch.Tensor, top_k: int = 30) -> torch.Tensor:
    """Penalize predicted signs that disagree with observed signs on top-|obs| DEGs."""
    b, g = obs.shape
    k = min(top_k, g)
    idx = torch.topk(obs.abs(), k=k, dim=1).indices  # (B, k)
    obs_top = torch.gather(obs, 1, idx)
    pred_top = torch.gather(pred, 1, idx)
    obs_sign = torch.sign(obs_top)
    violation = F.relu(-obs_sign * pred_top)
    return violation.mean()


def ensemble_loss(
    pred: torch.Tensor,
    obs: torch.Tensor,
    cfg: PipelineConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    mse = F.mse_loss(pred, obs)
    nce = info_nce_loss(pred, obs, cfg.nce_temperature)
    sign = sign_agreement_loss(pred, obs, cfg.sign_top_k)
    total = cfg.lambda_mse * mse + cfg.lambda_nce * nce + cfg.lambda_sign * sign
    return total, {"mse": float(mse.detach()), "nce": float(nce.detach()), "sign": float(sign.detach())}


def _bootstrap_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap resample over perturbations unioned with a random half-subset.

    The union keeps >= half the perturbations visible to every member (variance reduction
    on small perturbation counts) while members still differ by which perturbations were
    drawn in the bootstrap and by their initialisation seed.
    """
    idx = rng.integers(0, n, size=n)
    uniq = np.unique(idx)
    keep = rng.permutation(n)[: max(2, n // 2)]
    return np.unique(np.concatenate([uniq, keep]))


@dataclass
class TrainedMember:
    seed: int
    n_train_perturbations: int
    state_dict: dict[str, torch.Tensor]
    final_losses: dict[str, float]


class DeepEnsemble:
    """List of pairwise MLP members with shared feature spec; predict returns mean and SD.

    Two modes:
      - ``mlp``: legacy direct prediction of standardized deltas.
      - ``residual_mlp``: predict a residual over the stored structural prior
        (training mean delta + self-knockdown column ``c / control_sd[t]``). In this mode
        ``predict(inputs, target_gene_ids)`` returns prior + residual mean and the ensemble
        SD of the residual.
    """

    def __init__(self, cfg: PipelineConfig, input_dim: int):
        self.cfg = cfg
        self.input_dim = input_dim
        self.model_type = "residual_mlp" if bool(getattr(cfg, "residual_prior", False)) else "mlp"
        self.members: list[nn.Module] = []
        self.member_meta: list[dict[str, Any]] = []
        self.calibration_scale: float = 1.0
        self.calibration_info: dict[str, Any] = {}
        self.input_mean: np.ndarray = np.zeros(input_dim, dtype=np.float64)
        self.input_std: np.ndarray = np.ones(input_dim, dtype=np.float64)
        self.prior_enabled: bool = False
        self.prior_mu: np.ndarray | None = None
        self.prior_c: float = 0.0
        self.control_sd: np.ndarray | None = None

    # ------------------------------------------------------------- training
    def _new_model(self) -> nn.Module:
        if self.model_type == "residual_mlp":
            depth = int(getattr(self.cfg, "model_depth", 2))
            return ResidualPerturbationMLP(self.input_dim, self.cfg.hidden_dim, depth)
        return PerturbationMLP(self.input_dim, self.cfg.hidden_dim)

    def fit(
        self,
        inputs: np.ndarray,  # (M_train, N, D)
        targets: np.ndarray,  # (M_train, N) — standardized deltas or residuals over the prior
        train_perturbation_ids: Sequence[str],
        prior_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fit ensemble members on bootstrap resamples over the training perturbations.

        ``inputs`` are raw (unstandardized) model inputs; per-channel standardization is
        computed from training perturbations only and stored in the checkpoint state.
        When ``prior_params`` is given, ``prior_params['mu']`` must be the prior target
        matrix for the same rows (or a dict with mu/c/control_sd plus a separate prior);
        see ``structural_prior`` and ``train.py``.
        """
        cfg = self.cfg
        m = inputs.shape[0]
        if m < 4:
            raise ValueError("need at least 4 training perturbations to fit ensemble")
        flat = np.asarray(inputs, dtype=np.float64).reshape(-1, self.input_dim)
        self.input_mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        self.input_std = np.where(std < 1e-6, 1.0, std)
        inputs_norm = ((np.asarray(inputs, dtype=np.float64) - self.input_mean) / self.input_std).astype(np.float32)

        if prior_params is not None:
            if "prior_matrix" not in prior_params:
                raise ValueError("prior_params must include the training 'prior_matrix'")
            self.prior_enabled = True
            self.prior_mu = np.asarray(prior_params["mu"], dtype=np.float64)
            self.prior_c = float(prior_params["c"])
            self.control_sd = np.asarray(prior_params["control_sd"], dtype=np.float64)
            residual = np.asarray(targets, dtype=np.float64) - np.asarray(prior_params["prior_matrix"], dtype=np.float64)
            y_all = residual.astype(np.float32)
        else:
            self.prior_enabled = False
            y_all = np.asarray(targets, dtype=np.float32)

        # Single-threaded CPU training is strictly deterministic (multi-threaded matmul
        # reductions can differ in the last bits across runs, changing the content hash).
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        history: list[dict[str, Any]] = []
        try:
            self._fit_members(cfg, inputs_norm, y_all, history)
        finally:
            torch.set_num_threads(prev_threads)
        return {"members": history, "model_type": self.model_type, "prior_enabled": self.prior_enabled}

    def _fit_members(
        self,
        cfg: PipelineConfig,
        inputs_norm: np.ndarray,
        y_all: np.ndarray,
        history: list[dict[str, Any]],
    ) -> None:
        m = inputs_norm.shape[0]
        for member_idx in range(cfg.ensemble_size):
            member_seed = int(cfg.seed) * 1000 + member_idx * 97 + 11
            rng = np.random.default_rng(member_seed)
            torch.manual_seed(member_seed)
            boot = _bootstrap_indices(m, rng)
            x_tr = torch.from_numpy(inputs_norm[boot]).float()
            y_tr = torch.from_numpy(y_all[boot]).float()

            model = self._new_model()
            opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
            gen = torch.Generator().manual_seed(member_seed + 1)
            last = {"loss": 0.0, "mse": 0.0, "nce": 0.0, "sign": 0.0}

            model.train()
            for epoch in range(cfg.epochs):
                perm = torch.randperm(len(boot), generator=gen)
                epoch_loss = 0.0
                n_batches = 0
                for start in range(0, len(boot), cfg.batch_size):
                    sel = perm[start : start + cfg.batch_size]
                    if sel.numel() < 2:
                        continue  # InfoNCE needs at least 2 samples
                    pred = model(x_tr[sel])
                    loss, parts = ensemble_loss(pred, y_tr[sel], cfg)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    epoch_loss += float(loss.detach())
                    n_batches += 1
                    last = {"loss": float(loss.detach()), **parts}
                sched.step()
                last["epoch_mean_loss"] = epoch_loss / max(1, n_batches)

            model.eval()
            self.members.append(model)
            meta = {
                "member_index": member_idx,
                "seed": member_seed,
                "n_bootstrap_perturbations": int(len(boot)),
                "n_train_perturbations": int(m),
                "final_losses": last,
            }
            self.member_meta.append(meta)
            history.append(meta)

    # ----------------------------------------------------------- calibration
    def set_calibration(self, scale: float, info: dict[str, Any]) -> None:
        self.calibration_scale = float(scale)
        self.calibration_info = dict(info)

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def _predict_norm(self, inputs_norm: np.ndarray) -> np.ndarray:
        if not self.members:
            raise RuntimeError("ensemble is not fitted")
        x = torch.from_numpy(np.ascontiguousarray(inputs_norm, dtype=np.float32))
        preds = []
        for model in self.members:
            model.eval()
            preds.append(model(x).cpu().numpy().astype(np.float64))
        return np.stack(preds, axis=0)

    def _normalize(self, inputs: np.ndarray) -> np.ndarray:
        arr = np.asarray(inputs, dtype=np.float64)
        return ((arr - self.input_mean) / self.input_std).astype(np.float32)

    def prior_for(self, target_gene_ids: np.ndarray | list[int], n_genes: int | None = None) -> np.ndarray:
        if not self.prior_enabled or self.prior_mu is None or self.control_sd is None:
            raise RuntimeError("ensemble has no structural prior stored")
        n = n_genes if n_genes is not None else int(self.prior_mu.shape[0])
        t = np.asarray(target_gene_ids, dtype=int)
        prior = structural_prior(self.prior_mu, self.prior_c, self.control_sd, t)
        if prior.shape[1] != n:
            raise ValueError("prior gene count does not match input gene count")
        return prior

    def predict_members(self, inputs: np.ndarray, target_gene_ids: np.ndarray | list[int] | None = None) -> np.ndarray:
        """Return member predictions (K, B, N_genes), including the prior when enabled."""
        member_preds = self._predict_norm(self._normalize(inputs))
        if self.prior_enabled:
            if target_gene_ids is None:
                raise ValueError("target_gene_ids are required to apply the stored structural prior")
            member_preds = member_preds + self.prior_for(target_gene_ids, member_preds.shape[-1])[None, :, :]
        return member_preds

    def predict(
        self,
        inputs: np.ndarray,
        target_gene_ids: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, sd) each (B, N_genes); sd has a floor to avoid degenerate intervals."""
        member_preds = self.predict_members(inputs, target_gene_ids)
        mean = member_preds.mean(axis=0)
        if member_preds.shape[0] > 1:
            sd = member_preds.std(axis=0, ddof=1)
        else:
            sd = np.full_like(mean, self.cfg.sd_floor * 10.0)
        sd = np.maximum(sd, self.cfg.sd_floor)
        return mean, sd

    # ------------------------------------------------------------ persistence
    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "model_type": self.model_type,
            "input_dim": self.input_dim,
            "member_meta": self.member_meta,
            "calibration_scale": self.calibration_scale,
            "calibration_info": self.calibration_info,
            "input_mean": self.input_mean.tolist(),
            "input_std": self.input_std.tolist(),
            "prior_enabled": bool(self.prior_enabled),
            "state_dicts": [
                {k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.members
            ],
        }
        if self.prior_enabled and self.prior_mu is not None and self.control_sd is not None:
            state["prior"] = {
                "mu": self.prior_mu.tolist(),
                "c": float(self.prior_c),
                "control_sd": self.control_sd.tolist(),
            }
        return state

    def save(self, path: Any) -> str:
        """Save weights; returns content hash (sha256) of the saved payload."""
        torch.save(self.state(), path)
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return "sha256:" + h.hexdigest()

    def load_state(self, state: dict[str, Any]) -> None:
        self.input_dim = int(state["input_dim"])
        self.model_type = str(state.get("model_type", "mlp"))
        self.member_meta = list(state["member_meta"])
        self.calibration_scale = float(state.get("calibration_scale", 1.0))
        self.calibration_info = dict(state.get("calibration_info", {}))
        self.input_mean = np.asarray(state.get("input_mean", np.zeros(self.input_dim)), dtype=np.float64)
        self.input_std = np.asarray(state.get("input_std", np.ones(self.input_dim)), dtype=np.float64)
        self.input_std = np.where(self.input_std < 1e-6, 1.0, self.input_std)
        self.prior_enabled = bool(state.get("prior_enabled", False))
        prior = state.get("prior")
        if self.prior_enabled and prior:
            self.prior_mu = np.asarray(prior["mu"], dtype=np.float64)
            self.prior_c = float(prior["c"])
            self.control_sd = np.asarray(prior["control_sd"], dtype=np.float64)
        self.members = []
        for sd in state["state_dicts"]:
            model = self._new_model()
            model.load_state_dict(sd)
            model.eval()
            self.members.append(model)

    @classmethod
    def from_file(cls, path: Any, cfg: PipelineConfig) -> "DeepEnsemble":
        state = torch.load(path, map_location="cpu", weights_only=False)
        ens = cls(cfg, int(state["input_dim"]))
        ens.load_state(state)
        return ens

    def config_fingerprint(self) -> str:
        payload = {
            "model_type": self.model_type,
            "ensemble_size": self.cfg.ensemble_size,
            "hidden_dim": self.cfg.hidden_dim,
            "model_depth": int(getattr(self.cfg, "model_depth", 2)),
            "epochs": self.cfg.epochs,
            "lr": self.cfg.lr,
            "weight_decay": self.cfg.weight_decay,
            "lambda_nce": self.cfg.lambda_nce,
            "lambda_sign": self.cfg.lambda_sign,
            "seed": self.cfg.seed,
            "input_dim": self.input_dim,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
