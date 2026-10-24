"""Scale the original condor's four strike ratios to each entry futures price."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
from itertools import product
from pathlib import Path
import re

import numpy as np
import pandas as pd

from sj_trading.condor_backtest import expiry_payoff, report

LEG_NAMES = ('long_put', 'short_put', 'short_call', 'long_call')
RIGHTS = ('Put', 'Put', 'Call', 'Call')


@dataclass(frozen=True)
class NormalizedParameters:
    year: int = 2025
    days_before: int = 40
    reference_futures: float = 46380.0
    reference_strikes: tuple[float, ...] = (44000.0, 46000.0, 49500.0, 51500.0)
    reference_credit_points: float = 979.0
    multiplier: float = 50.0
    risk_budget_ntd: float = 51050.0  # Original (2,000 - 979) × NT$50 maximum loss.
    holiday_lookback_days: int = 7
    max_strike_error_pct: float = 0.75  # Percentage points of the entry reference.
    slippage_bps_per_leg: float = 0.0
    commission_per_leg_ntd: float = 0.0

    def validate(self) -> None:
        if len(self.reference_strikes) != 4 or not all(a < b for a, b in zip(self.reference_strikes, self.reference_strikes[1:])):
            raise ValueError('Four increasing reference strikes are required.')
        if min(self.days_before, self.reference_futures, self.multiplier, self.risk_budget_ntd, self.max_strike_error_pct) <= 0:
            raise ValueError('Dates, reference, multiplier, risk budget, and rounding tolerance must be positive.')
        if min(self.holiday_lookback_days, self.slippage_bps_per_leg, self.commission_per_leg_ntd) < 0:
            raise ValueError('Lookback and costs cannot be negative.')


def strike_targets(anchor: float, params: NormalizedParameters) -> np.ndarray:
    return anchor * np.asarray(params.reference_strikes) / params.reference_futures


def cache_file(path: str, query: dict, cache: Path) -> Path:
    key = path.split('/')[-1] + '_' + '_'.join(str(v).replace('/', '-') for v in query.values())
    return cache / f'{key}.html.gz'


def report_date(path: Path) -> pd.Timestamp | None:
    html = gzip.decompress(path.read_bytes()).decode()
    printable = html.split('id="printhere"')[-1]
    text = re.sub('<[^>]+>', ' ', printable)
    match = re.search(r'Date\s*[：:]\s*(\d{4}/\d{2}/\d{2})', text)
    return pd.Timestamp(match[1]) if match else None


def option_quotes(rows: list[list[str]], contract: str) -> dict[tuple[float, str], float]:
    headers = next((r for r in rows if r[:2] == ['Contract', 'Contract Month(Week)']), None)
    if headers is None:
        return {}
    indices = [headers.index(name) for name in ('Strike Price', 'Call/Put', 'Settlement Price')]
    quotes = {}
    for row in rows:
        if len(row) <= max(indices) or row[:2] != ['TXO', contract]:
            continue
        try:
            strike, premium = (float(row[i].replace(',', '')) for i in (indices[0], indices[2]))
        except ValueError:
            continue
        if np.isfinite(strike) and np.isfinite(premium) and strike > 0 and premium >= 0:
            quotes[strike, row[indices[1]]] = premium
    return quotes


def select_strikes(quotes: dict, anchor: float, params: NormalizedParameters) -> list[float] | None:
    """Nearest valid ordered four-leg geometry, independent of premium size."""
    targets = strike_targets(anchor, params)
    # Two nearest strikes per leg allow resolving a rare rounded-strike collision.
    choices = [sorted((k for k, r in quotes if r == right), key=lambda k: (abs(k-target), k))[:2]
               for target, right in zip(targets, RIGHTS)]
    candidates = [ks for ks in product(*choices) if all(a < b for a, b in zip(ks, ks[1:]))
                  and max(abs(np.asarray(ks)-targets))/anchor*100 <= params.max_strike_error_pct]
    if not candidates:
        return None
    return list(min(candidates, key=lambda ks: (sum((np.asarray(ks)-targets)**2), ks)))


def run_normalized(params: NormalizedParameters, cache: Path, offline: bool = True) -> pd.DataFrame:
    p = params
    p.validate()
    settlements = report('eng5/optIndxFSP', {'start_year': p.year, 'start_month': '01', 'end_year': p.year,
                         'end_month': '12', 'commodityIds': '2'}, cache, offline)
    expiries = [(pd.Timestamp(r[0]), r[1], float(r[2].replace(',', ''))) for r in settlements
                if len(r) >= 3 and r[0].startswith(str(p.year)) and len(r[1]) == 6 and r[1].isdigit()]
    if len(expiries) != 12:
        raise ValueError(f'Expected 12 completed monthly expiries, found {len(expiries)}.')
    results = []
    for expiry, contract, final in sorted(expiries):
        target_entry = expiry - pd.Timedelta(days=p.days_before)
        row = dict(expiry=expiry, contract=contract, target_entry=target_entry, settlement=final,
                   status='skipped', reason='No regular session within entry lookback')
        for offset in range(p.holiday_lookback_days+1):
            entry = target_entry-pd.Timedelta(days=offset)
            if entry.dayofweek >= 5:
                continue
            query = dict(queryDate=entry.strftime('%Y/%m/%d'), queryType='2', marketCode='0', commodity_id='TX')
            futures = report('eng3/futDailyMarketReport', query, cache, offline)
            if report_date(cache_file('eng3/futDailyMarketReport', query, cache)) != entry:
                continue
            fut = [r for r in futures if len(r) > 11 and r[:2] == ['TX', contract]]
            if not fut:
                # A trading-day report with no matching contract is a data gap, not a holiday.
                row['reason'] = 'Matching-expiry futures unavailable on entry date'
                break
            future_headers = next(r for r in futures if r[:1] == ['Contract'])
            anchor = float(fut[0][future_headers.index('Settlement Price')].replace(',', ''))
            oq = {**query, 'commodity_id': 'TXO', 'settleMonth': contract}
            options = report('eng3/optDailyMarketReport', oq, cache, offline)
            row.update(entry=entry, actual_days=(expiry-entry).days, holiday_shift_days=offset, anchor=anchor)
            if report_date(cache_file('eng3/optDailyMarketReport', oq, cache)) != entry:
                row['reason'] = 'Option report missing for futures trading date'
                break
            quotes = option_quotes(options, contract)
            strikes = select_strikes(quotes, anchor, p)
            if strikes is None:
                row['reason'] = 'No complete ordered strikes within rounding tolerance'
                break
            premiums = [quotes[k, r] for k, r in zip(strikes, RIGHTS)]
            credit = -premiums[0]+premiums[1]+premiums[2]-premiums[3]
            put_width, call_width = strikes[1]-strikes[0], strikes[3]-strikes[2]
            # Stronger no-arbitrage bound also protects against a guaranteed profitable tail.
            if not 0 < credit < min(put_width, call_width):
                row['reason'] = 'Settlement marks violate positive credit / vertical width bound'
                break
            payoff = float(expiry_payoff(final, strikes))
            costs = 4*(anchor*p.slippage_bps_per_leg/10000*p.multiplier+p.commission_per_leg_ntd)
            max_loss = (max(put_width, call_width)-credit)*p.multiplier+costs
            pnl = (credit+payoff)*p.multiplier-costs
            lots = int(p.risk_budget_ntd//max_loss)
            row.update(status='included', reason='', credit_points=credit, expiry_payoff_points=payoff,
                       gross_pnl_ntd=(credit+payoff)*p.multiplier, costs_ntd=costs, net_pnl_ntd=pnl,
                       max_profit_ntd=credit*p.multiplier-costs, max_loss_ntd=max_loss,
                       return_on_max_loss=pnl/max_loss, risk_equivalent_lots=p.risk_budget_ntd/max_loss,
                       risk_equivalent_pnl_ntd=pnl/max_loss*p.risk_budget_ntd,
                       executable_lots=lots, executable_pnl_ntd=lots*pnl,
                       executable_max_loss_ntd=lots*max_loss,
                       lower_breakeven=strikes[1]-credit+costs/p.multiplier,
                       upper_breakeven=strikes[2]+credit-costs/p.multiplier,
                       in_max_profit_range=strikes[1] <= final <= strikes[2],
                       gap_pct=(strikes[2]-strikes[1])/anchor*100,
                       credit_pct=credit/anchor*100, put_wing_pct=put_width/anchor*100,
                       call_wing_pct=call_width/anchor*100)
            for name, strike, target, premium in zip(LEG_NAMES, strikes, strike_targets(anchor, p), premiums):
                row[name] = strike
                row[name+'_target'] = target
                row[name+'_error_pct'] = (strike-target)/anchor*100
                row[name+'_premium'] = premium
            break
        results.append(row)
    return pd.DataFrame(results)
