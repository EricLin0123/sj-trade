"""Deterministic ex-ante book construction and bounded recycling arithmetic."""
from itertools import product
from math import log, sqrt

import numpy as np
import pandas as pd

from .model import black76, implied_vol, payoff
from .surface import Smile, year_fraction


def choose_book(chain: pd.DataFrame, forward: float, expiry: pd.Timestamp,
                signal: pd.Timestamp, smile: Smile, config: dict) -> tuple[list[dict], pd.DataFrame]:
    t = year_fraction(expiry, signal)
    atm_iv = smile.iv(forward, forward)
    # Available means recent past trades, not next-trade liquidity or full-day volume.
    common = sorted(set(chain[chain.right == 'call'].strike) & set(chain[chain.right == 'put'].strike))
    if not common:
        raise ValueError('no common ATM call/put')
    atm = min(common, key=lambda k: (abs(k - forward), k))
    selected = {}
    for right, sign in [('put', -1), ('call', 1)]:
        choices = chain[(chain.right == right) & ((chain.strike - forward) * sign > 0)].copy()
        if choices.empty:
            raise ValueError(f'no causal {right} wing')
        if config['wing_selector'] == 'z':
            choices['distance'] = abs(np.log(choices.strike / forward) / (atm_iv * sqrt(t)) - sign * config['wing_z'])
        else:
            choices['distance'] = [abs(abs(black76(forward, k, t, smile.iv(k, forward), right,
                                                   config['rate']).delta) - config['wing_delta']) for k in choices.strike]
        selected[right] = float(choices.sort_values(['distance', 'strike']).iloc[0].strike)
    def observed(k: float, right: str) -> float:
        return float(chain[(chain.strike == k) & (chain.right == right)].iloc[-1].price)
    credit = observed(atm, 'call') + observed(atm, 'put')
    put_price, call_price = observed(selected['put'], 'put'), observed(selected['call'], 'call')
    stress = config['stress_sigma'] * atm_iv * sqrt(t)
    left, right_f = forward * np.exp(-stress), forward * np.exp(stress)
    rows = []
    for qp, qc in product(range(config['wing_quantity_min'], config['wing_quantity_max'] + 1), repeat=2):
        spend = qp * put_price + qc * call_price
        def terminal(f: float) -> float:
            return credit - spend - payoff(f, atm, 'call') - payoff(f, atm, 'put') + qp * payoff(f, selected['put'], 'put') + qc * payoff(f, selected['call'], 'call')
        left_pnl, right_pnl = terminal(left), terminal(right_f)
        objective = (abs(spend / credit - config['wing_budget']) +
                     config['symmetry_weight'] * abs(left_pnl - right_pnl) / max(forward * stress, 1) +
                     config['quantity_penalty'] * (qp + qc) +
                     config['debit_penalty'] * max(spend / credit - 1, 0))
        rows.append(dict(put_quantity=qp, call_quantity=qc, wing_spend=spend,
                         body_credit=credit, left_stress_pnl=left_pnl, right_stress_pnl=right_pnl,
                         objective=objective))
    candidates = pd.DataFrame(rows).sort_values(['objective', 'put_quantity', 'call_quantity'])
    best = candidates.iloc[0]
    legs = [dict(strike=atm, right=r, quantity=-1, component=f'body_{r}', generation=0) for r in ('call', 'put')]
    for r in ('put', 'call'):
        legs.append(dict(strike=selected[r], right=r, quantity=int(best[f'{r}_quantity']),
                         component=f'original_{r}', generation=0))
    for leg in legs:
        iv = smile.iv(leg['strike'], forward)
        observed_iv = implied_vol(observed(leg['strike'], leg['right']), forward,
                                  leg['strike'], t, leg['right'], config['rate'])
        if observed_iv is None:
            raise ValueError('selected_signal_observation_failed_IV_or_price_bounds')
        leg.update(entry_iv=iv, entry_delta=black76(forward, leg['strike'], t, iv, leg['right'], config['rate']).delta,
                   observed_signal_iv=observed_iv,
                   entry_z=log(leg['strike'] / forward) / (atm_iv * sqrt(t)), entry_dte=t * 365,
                   observed_signal_premium=observed(leg['strike'], leg['right']),
                   wing_cost_body_ratio=best.wing_spend / credit)
    return legs, candidates


def recycle_budget(realized_profit: float, fraction: float) -> float:
    if not 0 <= fraction <= 1:
        raise ValueError('invalid recycle fraction')
    return max(realized_profit, 0) * fraction


def expiration_geometry(legs: list[dict], forward: float, net_credit: float,
                        multiplier: float) -> tuple[pd.DataFrame, dict]:
    # Include every kink to measure exact piecewise-linear shoulder minima.
    grid = sorted(set(np.linspace(forward * .5, forward * 1.5, 401)) | {l['strike'] for l in legs})
    values = np.array([net_credit + sum(l['quantity'] * payoff(f, l['strike'], l['right']) for l in legs) for f in grid])
    frame = pd.DataFrame({'forward': grid, 'pnl': values * multiplier})
    center = min(range(len(grid)), key=lambda i: abs(grid[i] - forward))
    roots = []
    for i in range(len(grid) - 1):
        if values[i] * values[i + 1] < 0:
            roots.append(grid[i] - values[i] * (grid[i + 1] - grid[i]) / (values[i + 1] - values[i]))
    summary = dict(central_carry=float(values[center] * multiplier),
                   left_shoulder_min=float(values[:center + 1].min() * multiplier),
                   right_shoulder_min=float(values[center:].min() * multiplier),
                   left_tail_crossover=min(roots) if roots else None,
                   right_tail_crossover=max(roots) if roots else None,
                   far_left_slope=-sum(l['quantity'] for l in legs if l['right'] == 'put') * multiplier,
                   far_right_slope=sum(l['quantity'] for l in legs if l['right'] == 'call') * multiplier)
    return frame, summary
