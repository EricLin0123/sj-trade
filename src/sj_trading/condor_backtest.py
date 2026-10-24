"""Monthly TXO expiry backtest using public TAIFEX regular-session reports."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from html.parser import HTMLParser
import json
import gzip
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

BASE = 'https://www.taifex.com.tw/enl/'


class ReportRows(HTMLParser):
    """Extract cells without requiring an optional HTML parsing dependency."""
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.row: list[str] = []
        self.cell: str | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == 'tr':
            self.row = []
        if tag in ('td', 'th'):
            self.cell = ''

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag: str) -> None:
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(' '.join(self.cell.split()))
            self.cell = None
        if tag == 'tr' and self.row:
            self.rows.append(self.row)


def report(path: str, params: dict, cache: Path, offline: bool = True) -> list[list[str]]:
    cache.mkdir(parents=True, exist_ok=True)
    key = path.split('/')[-1] + '_' + '_'.join(str(v).replace('/', '-') for v in params.values())
    target = cache / f'{key}.html.gz'
    if not target.exists():
        if offline:
            raise FileNotFoundError(f'Missing source cache: {target}; run with offline=False to fetch.')
        with urlopen(BASE + path + '?' + urlencode(params), timeout=60) as response:
            target.write_bytes(gzip.compress(response.read()))
        (cache / f'{key}.source.json').write_text(json.dumps({'url': BASE + path + '?' + urlencode(params)}, indent=2))
    parser = ReportRows()
    parser.feed(gzip.decompress(target.read_bytes()).decode())
    return parser.rows


@dataclass(frozen=True)
class Parameters:
    year: int = 2025
    days_before: int = 30
    short_gap: int = 3500
    wing_width: int = 2000
    multiplier: float = 50.0
    lots: int = 1
    slippage_per_leg: float = 0.0
    commission_per_leg_ntd: float = 0.0
    entry_tax_rate: float = 0.0
    settlement_tax_rate: float = 0.0


def expiry_payoff(index: float | np.ndarray, strikes: list[float]) -> float | np.ndarray:
    lp, sp, sc, lc = strikes
    return np.maximum(lp-index, 0) - np.maximum(sp-index, 0) - np.maximum(index-sc, 0) + np.maximum(index-lc, 0)


def run_backtest(params: Parameters, cache: Path, offline: bool = True) -> pd.DataFrame:
    p = params
    if p.short_gap <= 0 or p.wing_width <= 0 or p.lots < 1 or p.days_before < 1:
        raise ValueError('Widths, lots, and days_before must be positive.')
    if min(p.slippage_per_leg, p.commission_per_leg_ntd, p.entry_tax_rate, p.settlement_tax_rate) < 0:
        raise ValueError('Costs cannot be negative.')
    settlements = report('eng5/optIndxFSP', {'start_year': p.year, 'start_month': '01', 'end_year': p.year, 'end_month': '12', 'commodityIds': '2'}, cache, offline)
    expiries = [(pd.Timestamp(r[0]), r[1], float(r[2].replace(',', ''))) for r in settlements
                if len(r) >= 3 and len(r[1]) == 6 and r[1].isdigit() and r[0].startswith(str(p.year))]
    if len(expiries) != 12:
        raise ValueError(f'Expected 12 official monthly expiries, found {len(expiries)}.')
    results = []
    for expiry, contract, final in sorted(expiries):
        entry = expiry - pd.Timedelta(days=p.days_before)
        row = {'expiry': expiry, 'contract': contract, 'entry': entry, 'settlement': final, 'status': 'skipped', 'reason': ''}
        query = dict(queryDate=entry.strftime('%Y/%m/%d'), queryType='2', marketCode='0')
        options = report('eng3/optDailyMarketReport', {**query, 'commodity_id': 'TXO', 'settleMonth': contract}, cache, offline)
        futures = report('eng3/futDailyMarketReport', {**query, 'commodity_id': 'TX'}, cache, offline)
        # Endpoints can return a neighbouring day's report. Require the requested date.
        option_cache = cache / ('optDailyMarketReport_' + '_'.join(str(v).replace('/', '-') for v in {**query, 'commodity_id': 'TXO', 'settleMonth': contract}.values()) + '.html.gz')
        future_cache = cache / ('futDailyMarketReport_' + '_'.join(str(v).replace('/', '-') for v in {**query, 'commodity_id': 'TX'}.values()) + '.html.gz')
        valid_date = all(entry.strftime('%Y/%m/%d') in gzip.decompress(f.read_bytes()).decode().split('id="printhere"')[-1].split('<script')[0] for f in (option_cache, future_cache))
        fut = [r for r in futures if len(r) > 11 and r[:2] == ['TX', contract]]
        quotes = {}
        for r in options:
            if len(r) > 8 and r[:2] == ['TXO', contract]:
                offset = 1 if len(r[2]) == 8 and r[2].isdigit() else 0
                try:
                    quotes[(float(r[2+offset]), r[3+offset])] = float(r[8+offset].replace(',', ''))
                except ValueError:
                    pass
        if not valid_date or not fut:
            row['reason'] = 'No regular-session report on exact entry date'
            results.append(row)
            continue
        anchor = float(fut[0][11].replace(',', ''))
        candidates = []
        for strike, right in quotes:
            strikes = [strike-p.wing_width, strike, strike+p.short_gap, strike+p.short_gap+p.wing_width]
            keys = list(zip(strikes, ['Put', 'Put', 'Call', 'Call']))
            if right == 'Put' and all(k in quotes for k in keys):
                candidates.append((abs(strike+p.short_gap/2-anchor), strike, strikes, keys))
        if not candidates:
            row['reason'] = 'Four exact-width strikes lack valid settlement marks'
            results.append(row)
            continue
        _, _, strikes, keys = min(candidates)
        premiums = [quotes[k] for k in keys]
        credit = -premiums[0]+premiums[1]+premiums[2]-premiums[3]
        if not 0 < credit < p.wing_width:
            row['reason'] = 'Entry marks fail positive credit / wing bound check'
            results.append(row)
            continue
        intrinsic = float(expiry_payoff(final, strikes))
        gross = (credit+intrinsic)*p.multiplier*p.lots
        entry_tax = sum(premiums)*p.multiplier*p.lots*p.entry_tax_rate
        settlement_tax = abs(intrinsic)*p.multiplier*p.lots*p.settlement_tax_rate
        costs = (4*p.slippage_per_leg*p.multiplier+4*p.commission_per_leg_ntd)*p.lots+entry_tax+settlement_tax
        row.update(status='included', anchor=anchor, centering_error_points=(strikes[1]+strikes[2])/2-anchor, long_put=strikes[0], short_put=strikes[1], short_call=strikes[2], long_call=strikes[3],
                   **dict(zip(['long_put_premium', 'short_put_premium', 'short_call_premium', 'long_call_premium'], premiums)),
                   credit_points=credit, expiry_payoff_points=intrinsic, gross_pnl_ntd=gross, costs_ntd=costs, net_pnl_ntd=gross-costs,
                   max_profit_ntd=credit*p.multiplier*p.lots-costs, max_loss_ntd=(p.wing_width-credit)*p.multiplier*p.lots+costs,
                   lower_breakeven=strikes[1]-credit, upper_breakeven=strikes[2]+credit,
                   in_max_profit_range=strikes[1] <= final <= strikes[2])
        results.append(row)
    return pd.DataFrame(results)
