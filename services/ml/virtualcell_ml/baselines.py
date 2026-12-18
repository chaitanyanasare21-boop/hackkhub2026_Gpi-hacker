"""Mandatory baselines, fitted and evaluated on identical splits as the headline model.

  (a) perturbation-agnostic mean delta
  (b) ridge regression on gene-network embeddings
  (c) nearest-neighbor transfer over the gene network
  (d) GEARS, if available (availability checked at runtime via importlib)

Baselines have no native predictive intervals; for the interval-coverage column we
give each baseline a per-gene sigma equal to its RMS residual on the TRAINING split
(no held-out data). This is documented in METHODS.md.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from .features import FeatureBundle, similarity_signature


@dataclass
class FittedBaseline:
    model_id: str
    label: str
    mean_all: np.ndarray  # (N_genes,) predicted delta for every gene 0..N-1
    sigma: np.ndarray  # (N_genes,) constant per-gene sigma for coverage


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between rows of a (B, D) and rows of b (T, D)."""
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return an @ bn.T


def _baseline_sigma(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    resid = obs - pred
    return np.sqrt(np.mean(resid**2, axis=0))


class MeanBaseline:
    model_id = "baseline_mean"
    label = "Perturbation-agnostic mean delta"

    def fit_predict(
        self,
        train_targets: np.ndarray,  # (M,)
        train_deltas: np.ndarray,  # (M, N)
        predict_targets: np.ndarray,  # (B,)
    ) -> FittedBaseline:
        mean_vec = train_deltas.mean(axis=0)  # (N,)
        pred_train = np.broadcast_to(mean_vec[None, :], train_deltas.shape)
        sigma = _baseline_sigma(pred_train, train_deltas)
        return FittedBaseline(self.model_id, self.label, mean_vec.astype(np.float64), sigma)


class RidgeBaseline:
    model_id = "baseline_ridge"
    label = "Ridge regression on gene-network embeddings"

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def _embed(self, bundle: FeatureBundle, targets: np.ndarray) -> np.ndarray:
        sig = similarity_signature(bundle)  # (N, 3N)
        tf = bundle.target_features  # (N, Ft)
        x = np.concatenate([sig, tf], axis=1)
        return x[targets].astype(np.float64)

    def fit_predict(
        self,
        bundle: FeatureBundle,
        train_targets: np.ndarray,
        train_deltas: np.ndarray,
        predict_targets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, FittedBaseline]:
        x_tr = self._embed(bundle, train_targets)
        x_te = self._embed(bundle, predict_targets)
        reg = Ridge(alpha=self.alpha, fit_intercept=True)
        reg.fit(x_tr, train_deltas)
        pred_train = reg.predict(x_tr)
        pred_te = reg.predict(x_te)
        sigma = _baseline_sigma(pred_train, train_deltas)
        return (
            pred_te,
            sigma,
            FittedBaseline(self.model_id, self.label, np.zeros(bundle.spec.n_genes), sigma),
        )


class KNNBaseline:
    model_id = "baseline_knn"
    label = "Nearest-neighbor transfer over the gene network"

    def __init__(self, k: int = 5, temperature: float = 0.1):
        self.k = k
        self.temperature = temperature

    def fit_predict(
        self,
        bundle: FeatureBundle,
        train_targets: np.ndarray,
        train_deltas: np.ndarray,
        predict_targets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        sig_all = similarity_signature(bundle)
        sig_tr = sig_all[train_targets]
        sig_te = sig_all[predict_targets]
        sims = _cosine_rows(sig_te, sig_tr)  # (B, M)
        # Never let a target be its own neighbor (relevant for in-sample predictions).
        train_index = {int(t): i for i, t in enumerate(train_targets)}
        for row, t in enumerate(predict_targets):
            if int(t) in train_index:
                sims[row, train_index[int(t)]] = -np.inf
        preds = np.zeros((len(predict_targets), bundle.spec.n_genes), dtype=np.float64)
        k_eff = min(self.k, train_deltas.shape[0])
        for row in range(len(predict_targets)):
            order = np.argsort(-sims[row], kind="stable")[:k_eff]
            top_sims = sims[row, order]
            logits = (top_sims - top_sims.max()) / max(self.temperature, 1e-6)
            w = np.exp(logits)
            w = w / max(w.sum(), 1e-12)
            preds[row] = w @ train_deltas[order]
        # in-sample residuals for sigma
        pred_in = self._predict(bundle, train_targets, train_targets, train_deltas, sig_tr, sig_tr)
        sigma = _baseline_sigma(pred_in, train_deltas)
        return preds, sigma

    def _predict(
        self,
        bundle: FeatureBundle,
        train_targets: np.ndarray,
        query_targets: np.ndarray,
        train_deltas: np.ndarray,
        sig_tr: np.ndarray,
        sig_q: np.ndarray,
    ) -> np.ndarray:
        sims = _cosine_rows(sig_q, sig_tr)
        train_index = {int(t): i for i, t in enumerate(train_targets)}
        for row, t in enumerate(query_targets):
            if int(t) in train_index:
                sims[row, train_index[int(t)]] = -np.inf
        preds = np.zeros((len(query_targets), bundle.spec.n_genes), dtype=np.float64)
        k_eff = min(self.k, train_deltas.shape[0])
        for row in range(len(query_targets)):
            order = np.argsort(-sims[row], kind="stable")[:k_eff]
            top_sims = sims[row, order]
            logits = (top_sims - top_sims.max()) / max(self.temperature, 1e-6)
            w = np.exp(logits)
            w = w / max(w.sum(), 1e-12)
            preds[row] = w @ train_deltas[order]
        return preds


def gears_available() -> bool:
    try:
        return importlib.util.find_spec("gears") is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


class GearsUnavailable(RuntimeError):
    pass


class GearsBaseline:
    """Adapter stub for GEARS (https://github.com/snap-stanford/GEARS).

    Installed GEARS requires its own pretrained gene embeddings and a separate
    environment; this adapter keeps the evaluation slot reserved and reports
    availability honestly instead of fabricating numbers.
    """

    model_id = "gears"
    label = "GEARS (if available)"

    def fit_predict(self, *args, **kwargs):
        if not gears_available():
            raise GearsUnavailable("GEARS is not installed in this environment")
        raise NotImplementedError(
            "GEARS integration requires the dedicated gears environment; see METHODS.md"
        )
