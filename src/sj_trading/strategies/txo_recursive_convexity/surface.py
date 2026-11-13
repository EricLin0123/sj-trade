"""Causal robust local smile used exclusively for risk, never execution."""
from dataclasses import dataclass
from math import log

import numpy as np
import pandas as pd

from .data import past
from .model import implied_vol


def year_fraction(expiry: pd.Timestamp, timestamp: pd.Timestamp) -> float:
    return max((expiry - timestamp).total_seconds() / (365 * 86400), 0.0)


@dataclass
class Smile:
    timestamp: pd.Timestamp
    forward: float
    coefficients: np.ndarray
    x_min: float
    x_max: float
    observations: int
    oldest_observation: pd.Timestamp
    rejected: int

    def iv(self, strike: float, forward: float) -> float:
        # Sticky log-moneyness; constant edge extrapolation, explicitly recorded.
        x = np.clip(log(strike / forward), self.x_min, self.x_max)
        return float(np.clip(np.polynomial.polynomial.polyval(x, self.coefficients), .01, 4.0))


def fit_surface(options: pd.DataFrame, forwards: pd.DataFrame, signal: pd.Timestamp,
                expiry: pd.Timestamp, config: dict) -> Smile | None:
    lookback = config['surface_lookback_minutes']
    recent = options[(options.timestamp <= signal) &
                     (options.timestamp >= signal - pd.Timedelta(minutes=lookback))]
    if recent.empty:
        return None
    # Latest known trade per strike/right only; no future liquidity information.
    recent = recent.sort_values('timestamp').groupby(['strike', 'right'], sort=True).tail(1)
    current = past(forwards, signal, config['forward_max_age_seconds'])
    if current is None:
        return None
    points, rejected = [], 0
    for row in recent.itertuples():
        forward = past(forwards, row.timestamp, config['forward_max_age_seconds'])
        if forward is None:
            rejected += 1
            continue
        x = log(row.strike / forward.price)
        if abs(x) > config['surface_max_log_moneyness']:
            continue
        # OTM observations reduce intrinsic-value noise; ATM both rights allowed.
        if (row.right == 'call' and row.strike < forward.price * .995) or (
                row.right == 'put' and row.strike > forward.price * 1.005):
            continue
        iv = implied_vol(row.price, forward.price, row.strike,
                         year_fraction(expiry, row.timestamp), row.right, config['rate'])
        if iv is None or not .01 <= iv <= 4:
            rejected += 1
            continue
        age = (signal - row.timestamp).total_seconds()
        points.append((x, iv, np.exp(-age / 300), row.timestamp))
    if len(points) < config['surface_min_observations']:
        return None
    x, y, w = (np.array([p[i] for p in points]) for i in range(3))
    if len(np.unique(x.round(6))) < 3 or x.min() >= 0 or x.max() <= 0:
        return None
    matrix = np.polynomial.polynomial.polyvander(x, 2)
    # Iterative Huber weighting, recency only; no unverified volume weights.
    weights = w.copy()
    for _ in range(4):
        coefficients = np.linalg.lstsq(matrix * np.sqrt(weights[:, None]),
                                       y * np.sqrt(weights), rcond=None)[0]
        residual = y - matrix @ coefficients
        scale = max(float(np.median(np.abs(residual))) * 1.4826, .005)
        weights = w * np.minimum(1, 1.5 * scale / np.maximum(np.abs(residual), 1e-9))
    fitted = matrix @ coefficients
    if not np.isfinite(coefficients).all() or np.median(abs(fitted - y)) > .15:
        return None
    return Smile(signal, float(current.price), coefficients, float(x.min()), float(x.max()),
                 len(points), min(p[3] for p in points), rejected)
