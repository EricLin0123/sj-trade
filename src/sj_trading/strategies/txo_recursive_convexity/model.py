"""Black-76 futures Greeks; annual theta is dV/d calendar time."""
from dataclasses import dataclass
from math import exp, log, sqrt, erf, pi, isfinite


def payoff(forward: float, strike: float, right: str) -> float:
    if right not in ('call', 'put'):
        raise ValueError('right must be call or put')
    return max((forward - strike) * (1 if right == 'call' else -1), 0.0)


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float


def black76(forward: float, strike: float, t: float, sigma: float,
            right: str, rate: float = 0.0) -> Greeks:
    if right not in ('call', 'put') or min(forward, strike, sigma) <= 0 or t < 0:
        raise ValueError('invalid Black-76 input')
    if not all(isfinite(x) for x in (forward, strike, t, sigma, rate)):
        raise ValueError('nonfinite Black-76 input')
    sign = 1 if right == 'call' else -1
    if t == 0:
        delta = sign * (1.0 if sign * (forward - strike) > 0 else
                        0.5 if forward == strike else 0.0)
        return Greeks(payoff(forward, strike, right), delta, 0, 0, 0)
    discount = exp(-rate * t)
    root = sqrt(t)
    d1 = log(forward / strike) / (sigma * root) + sigma * root / 2
    d2 = d1 - sigma * root
    cdf = lambda x: (1 + erf(x / sqrt(2))) / 2
    pdf = exp(-d1 * d1 / 2) / sqrt(2 * pi)
    price = discount * sign * (forward * cdf(sign * d1) - strike * cdf(sign * d2))
    return Greeks(price, discount * sign * cdf(sign * d1),
                  discount * pdf / (forward * sigma * root),
                  discount * forward * pdf * root,
                  rate * price - discount * forward * pdf * sigma / (2 * root))


def implied_vol(price: float, forward: float, strike: float, t: float,
                right: str, rate: float = 0.0) -> float | None:
    """Strict bounds and bracket expansion; no arbitrary fallback volatility."""
    if min(price, forward, strike, t) <= 0 or not all(
            isfinite(x) for x in (price, forward, strike, t, rate)):
        return None
    lower = exp(-rate * t) * payoff(forward, strike, right)
    upper = exp(-rate * t) * (forward if right == 'call' else strike)
    if not lower + 1e-8 < price < upper - 1e-8:
        return None
    lo, hi = 1e-6, 0.5
    while hi < 16 and black76(forward, strike, t, hi, right, rate).price < price:
        hi *= 2
    if black76(forward, strike, t, hi, right, rate).price < price:
        return None
    mid = (lo + hi) / 2
    for _ in range(80):
        greek = black76(forward, strike, t, mid, right, rate)
        value = greek.price
        if abs(value - price) < 1e-7:
            return mid
        if value < price:
            lo = mid
        else:
            hi = mid
        newton = mid - (value - price) / greek.vega if greek.vega > 1e-10 else float('nan')
        mid = newton if lo < newton < hi else (lo + hi) / 2
    return (lo + hi) / 2


def hedge_target(delta_points: float, option_multiplier: float,
                 hedge_multiplier: float, fractional: bool = False) -> float:
    target = -delta_points * option_multiplier / hedge_multiplier
    # Python ties-to-even, deterministic and documented.
    return target if fractional else int(round(target))
