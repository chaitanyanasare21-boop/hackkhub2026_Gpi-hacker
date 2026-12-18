"""Interval calibration: empirical 90% coverage + conformal scaling on the calibration split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CalibrationResult:
    scale: float
    z_value: float
    level: float
    raw_coverage_calib: float
    calibrated_coverage_calib: float
    n_pairs: int
    quantile_residual: float
    method: str = "conformal-multiplicative"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "z_value": self.z_value,
            "level": self.level,
            "raw_coverage_calib": self.raw_coverage_calib,
            "calibrated_coverage_calib": self.calibrated_coverage_calib,
            "n_pairs": self.n_pairs,
            "quantile_residual": self.quantile_residual,
            "method": self.method,
        }

    def status_string(self) -> str:
        return (
            f"conformal x{self.scale:.3f} @ {int(self.level * 100)}% "
            f"(calib coverage {self.calibrated_coverage_calib:.3f})"
        )


def interval_coverage(obs: np.ndarray, pred: np.ndarray, sd: np.ndarray, z_value: float) -> np.ndarray:
    """Per-perturbation coverage of nominal two-sided intervals pred ± z*sd."""
    inside = np.abs(obs - pred) <= z_value * sd
    return inside.mean(axis=-1)


def fit_conformal_scale(
    obs: np.ndarray,
    pred: np.ndarray,
    sd_raw: np.ndarray,
    level: float = 0.90,
    z_value: float = 1.6448536269514722,
) -> CalibrationResult:
    """Fit a multiplicative scale so that ``z * scale * sd_raw`` covers ``level`` of residuals.

    Uses only calibration-split perturbations. scale = quantile_level(|obs-pred|/sd) / z.
    """
    obs = np.asarray(obs, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    sd = np.maximum(np.asarray(sd_raw, dtype=np.float64), 1e-8)
    residuals = (np.abs(obs - pred) / sd).reshape(-1)
    if residuals.size == 0:
        raise ValueError("calibration split is empty")
    # finite-sample conformal quantile: ceil((n+1)*level)/n
    n = residuals.size
    q_level = min(1.0, np.ceil((n + 1) * level) / n)
    q = float(np.quantile(residuals, q_level, method="higher"))
    scale = max(q / z_value, 1e-6)
    raw_cov = float(interval_coverage(obs, pred, sd, z_value).mean())
    cal_cov = float(interval_coverage(obs, pred, sd * scale, z_value).mean())
    return CalibrationResult(
        scale=scale,
        z_value=z_value,
        level=level,
        raw_coverage_calib=raw_cov,
        calibrated_coverage_calib=cal_cov,
        n_pairs=int(n),
        quantile_residual=q,
    )
