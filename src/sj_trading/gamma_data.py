"""Read-only adapters and coverage audits for TXO/TMF gamma research.

No credentials, login, orders, inferred expiry dates, or synthetic observations.
Normalized daily records use Taiwan-local dates. Source files remain untouched.
"""
from __future__ import annotations

from pathlib import Path
import gzip
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sj_trading.condor_backtest import ReportRows, report
from sj_trading.normalized_condor import report_date

COMMON = ['date', 'instrument', 'contract', 'expiry', 'open', 'high', 'low',
          'close', 'settlement', 'volume', 'open_interest', 'bid', 'ask', 'source']
OPTION = COMMON + ['strike', 'right']


def empty_market() -> pd.DataFrame:
    return pd.DataFrame(columns=OPTION)


def number(value: object) -> float:
    try:
        return float(str(value).replace(',', '').replace('▲', '').replace('▼', '-'))
    except (ValueError, TypeError):
        return np.nan


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate canonical daily data; leave absent observations/fields missing."""
    if frame.empty:
        return empty_market()
    required = {'date', 'instrument', 'contract', 'expiry', 'source'}
    if missing := required - set(frame):
        raise ValueError(f'Missing identity/provenance columns: {sorted(missing)}')
    out = frame.copy()
    for field in OPTION:
        if field not in out:
            out[field] = np.nan
    for field in ['date', 'expiry']:
        out[field] = pd.to_datetime(out[field], errors='raise').dt.normalize()
    if out[list(required)].isna().any().any():
        raise ValueError('Missing identity, expiry, or source; do not infer contract metadata.')
    out['contract'] = out.contract.astype(str)
    if not out.instrument.isin(['TXO', 'TX', 'TMF']).all():
        raise ValueError('Only exact TXO, TX and TMF contracts are supported.')
    for field in ['open', 'high', 'low', 'close', 'settlement', 'volume', 'open_interest', 'bid', 'ask', 'strike']:
        out[field] = out[field].map(number)
        if np.isinf(out[field]).any() or (out[field].dropna() < 0).any():
            raise ValueError(f'Negative or infinite {field}')
    opt = out.instrument.eq('TXO')
    if not out.loc[opt, 'right'].isin(['C', 'P']).all() or not (out.loc[opt, 'strike'] > 0).all():
        raise ValueError('TXO rows require positive strike and C/P right.')
    if out.duplicated(['date', 'instrument', 'contract', 'strike', 'right']).any():
        raise ValueError('Duplicate daily contract observations; select one source/session explicitly.')
    if (out.date > out.expiry).any():
        raise ValueError('Observation after contract expiry')
    meta = out.groupby(['instrument', 'contract'], dropna=False)
    for field in ['expiry', 'strike', 'right']:
        if (meta[field].nunique() > 1).any():
            raise ValueError(f'Contract metadata changed: {field}')
    both = out.bid.notna() & out.ask.notna()
    if (out.loc[both, 'bid'] > out.loc[both, 'ask']).any():
        raise ValueError('Crossed bid/ask')
    valid = out[['open', 'high', 'low', 'close']].notna().all(axis=1)
    if ((out.loc[valid, 'low'] > out.loc[valid, ['open', 'close']].min(axis=1)) |
        (out.loc[valid, 'high'] < out.loc[valid, ['open', 'close']].max(axis=1))).any():
        raise ValueError('Invalid OHLC ordering')
    if (out.loc[out.instrument.eq('TMF'), 'date'] < pd.Timestamp('2024-07-29')).any():
        raise ValueError('TMF observations precede launch on 2024-07-29')
    return out.sort_values(['date', 'instrument', 'contract']).reset_index(drop=True)


def load_normalized(folder: Path) -> pd.DataFrame:
    """Prefer Parquet to CSV of the same stem; schemas documented in the notebook."""
    if not folder.exists():
        return empty_market()
    files = sorted(folder.glob('*.parquet'))
    stems = {p.stem for p in files}
    files += [p for p in sorted(folder.glob('*.csv')) if p.stem not in stems and p.stem != 'calendar']
    frames = [pq.read_table(p).to_pandas() if p.suffix == '.parquet' else pd.read_csv(p) for p in files]
    return normalize(pd.concat(frames, ignore_index=True)) if frames else empty_market()


def shioaji_bars(bars: pd.DataFrame, metadata: dict, source: str) -> pd.DataFrame:
    """Aggregate genuine regular-session minute trades, with staleness metadata.

    Daily first trades are NOT synchronized executable opens. This adapter cannot
    enable next-open mode; supply synchronized execution prices separately.
    No after-hours/date reassignment and no forward fill.
    """
    if bars.empty:
        return empty_market()
    out = bars.copy()
    out['timestamp'] = pd.to_datetime(out.ts, unit='ns')
    out = out.loc[(out.timestamp.dt.strftime('%H:%M') >= '08:45') &
                  (out.timestamp.dt.strftime('%H:%M') <= '13:45') & (out.Volume > 0)].copy()
    if out.empty:
        return empty_market()
    if out.timestamp.duplicated().any():
        raise ValueError('Duplicate K-bar timestamps')
    out['date'] = out.timestamp.dt.normalize()
    out = out.sort_values('timestamp')
    daily = out.groupby('date').agg(open=('Open', 'first'), high=('High', 'max'),
                                   low=('Low', 'min'), close=('Close', 'last'),
                                   volume=('Volume', 'sum'), mark_timestamp=('timestamp', 'last')).reset_index()
    daily['mark_age_minutes'] = ((daily.date + pd.Timedelta(hours=13, minutes=45) - daily.mark_timestamp)
                                 .dt.total_seconds() / 60)
    for key, value in metadata.items():
        daily[key] = value
    daily['source'] = source
    daily['execution_synchronized'] = False
    return normalize(daily)


def load_shioaji_cache(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse exact-contract Parquet and broker metadata. Exclude continuous series."""
    root = cache / 'data/kbars/TAIFEX'
    inventory, frames = [], []
    catalog = cache / 'contracts-v2-1.7/TW-OPT-info-TXO.parquet'
    options = pq.read_table(catalog).to_pandas().set_index('code') if catalog.exists() else pd.DataFrame()
    fut_file = cache / 'contracts-v2-1.7/TW-FUT-info-TMF.parquet'
    if not fut_file.exists():
        fut_file = cache / 'contracts-v2-1.7/TW-FUT-info.parquet'
    futures = pq.read_table(fut_file).to_pandas().set_index('code') if fut_file.exists() else pd.DataFrame()
    if not futures.empty:
        futures = futures.loc[futures.root.eq('TMF')]  # combined catalog includes other products
    if not root.exists():
        return empty_market(), pd.DataFrame()
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(folder.glob('1m/*.parquet'))
        if not files:
            continue
        item = {'contract': folder.name, 'files': len(files), 'first_file': files[0].stem,
                'last_file': files[-1].stem, 'resolution': '1 minute', 'loaded': False}
        inventory.append(item)
        table = options if folder.name in options.index else futures
        if folder.name not in table.index:
            item['reason'] = 'No exact TXO/TMF metadata; continuous and other products excluded'
            continue
        meta = table.loc[folder.name]
        metadata = {'instrument': 'TXO' if table is options else 'TMF', 'contract': folder.name,
                    'expiry': meta.delivery_date}
        if table is options:
            metadata.update(strike=float(meta.strike_price), right=meta.option_right)
        pieces = [pq.read_table(path).to_pandas() for path in files]
        daily = shioaji_bars(pd.concat(pieces, ignore_index=True), metadata, 'shioaji_cached_trade_bars')
        frames.append(daily)
        item.update(loaded=True, observations=len(daily), first_observation=str(daily.date.min()),
                    last_observation=str(daily.date.max()), reason='Trade marks; no settlement/OI/Greeks')
    return (normalize(pd.concat(frames, ignore_index=True)) if frames else empty_market(), pd.DataFrame(inventory))


def taifex_rows(rows: list[list[str]], date: pd.Timestamp, expiries: dict[str, pd.Timestamp],
                 source: str) -> pd.DataFrame:
    """Parse actual English TAIFEX report headers, rather than positional guesses.

    Exact expiry mapping must come from settlement reports or a dated catalog;
    weekly/monthly codes without verified expiry are not imported.
    """
    header = next((r for r in rows if r[:1] == ['Contract']), None)
    if not header:
        return empty_market()
    fields = {'Open': 'open', 'High': 'high', 'Low': 'low', 'LastTraded Price': 'close',
              'Last': 'close', 'Settlement Price': 'settlement', '*Volume-Regular': 'volume',
              'Open Interest': 'open_interest', '*Open Interest': 'open_interest',
              'Best Bid': 'bid', 'Best Ask': 'ask', 'Strike Price': 'strike'}
    output = []
    for row in rows:
        if len(row) != len(header) or row[0] not in ['TXO', 'TX', 'TMF'] or row[1] not in expiries:
            continue
        record = {'date': date, 'instrument': row[0], 'contract': row[1],
                  'expiry': expiries[row[1]], 'source': source}
        # TAIFEX identifies an option by month + strike + right, unlike broker codes.
        for label, field in fields.items():
            if label in header:
                record[field] = number(row[header.index(label)])
        if row[0] == 'TXO':
            record['right'] = {'Call': 'C', 'Put': 'P'}.get(row[header.index('Call/Put')])
            record['contract'] = f"TXO:{row[1]}:{record['strike']:g}:{record['right']}"
        else:
            record['contract'] = f'{row[0]}:{row[1]}'
        record['execution_synchronized'] = False
        output.append(record)
    return normalize(pd.DataFrame(output)) if output else empty_market()


def load_taifex_cache(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    expiries, inventory, frames = {}, [], []
    for path in sorted(cache.glob('optIndxFSP*.html.gz')):
        parser = ReportRows()
        parser.feed(gzip.decompress(path.read_bytes()).decode())
        for row in parser.rows:
            if len(row) >= 3 and len(row[1]) == 6 and row[1].isdigit():
                try:
                    expiries[row[1]] = pd.Timestamp(row[0])
                except ValueError:
                    continue
    for path in sorted(cache.glob('*DailyMarketReport*.html.gz')):
        date = report_date(path)
        parser = ReportRows()
        parser.feed(gzip.decompress(path.read_bytes()).decode())
        frame = taifex_rows(parser.rows, date, expiries, 'taifex_regular_report') if date is not None else empty_market()
        inventory.append({'file': path.name, 'actual_report_date': str(date), 'rows': len(frame),
                          'resolution': 'daily regular-session report'})
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return empty_market(), pd.DataFrame(inventory)
    # Identical reports may be cached under a holiday request and prior date.
    out = pd.concat(frames, ignore_index=True)
    keys = ['date', 'instrument', 'contract']
    duplicated = out[out.duplicated(keys, keep=False)]
    if not duplicated.empty:
        for _, group in duplicated.groupby(keys):
            if len(group.drop_duplicates()) != 1:
                raise ValueError('Conflicting cached TAIFEX reports for same contract/date')
    return normalize(out.drop_duplicates(keys)), pd.DataFrame(inventory)


def fetch_taifex_day(date: str, product: str, cache: Path, expiries: dict) -> pd.DataFrame:
    """Small opt-in download through the repository's existing report cache utility.

    Does not download a range or assume an empty response means a holiday.
    """
    stamp = pd.Timestamp(date)
    if product not in ['TXO', 'TX', 'TMF']:
        raise ValueError('Unsupported product')
    endpoint = 'optDailyMarketReport' if product == 'TXO' else 'futDailyMarketReport'
    query = {'queryDate': stamp.strftime('%Y/%m/%d'), 'queryType': '2', 'marketCode': '0', 'commodity_id': product}
    rows = report(f'eng3/{endpoint}', query, cache, offline=False)
    filename = endpoint + '_' + '_'.join(str(v).replace('/', '-') for v in query.values()) + '.html.gz'
    if report_date(cache / filename) != stamp:
        raise ValueError('TAIFEX returned a different date; observation rejected')
    return taifex_rows(rows, stamp, expiries, 'taifex_regular_report')


def coverage(frame: pd.DataFrame, calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    rows = []
    for instrument in ['TXO', 'TX', 'TMF']:
        part = frame[frame.instrument.eq(instrument)]
        dates = pd.DatetimeIndex(part.date.unique()).sort_values()
        record = {'instrument': instrument, 'observations': len(part), 'trading_dates': len(dates),
                  'start': str(dates.min()) if len(dates) else None,
                  'end': str(dates.max()) if len(dates) else None,
                  'expiries': ', '.join(str(x.date()) for x in sorted(part.expiry.unique())),
                  'missing_fields': ', '.join(c for c in OPTION if c not in ['strike', 'right'] and part[c].isna().all()),
                  'partially_missing_fields': ', '.join(c for c in OPTION if 0 < part[c].isna().sum() < len(part)),
                  'missing_sessions': 'Unverified: authoritative dated calendar required'}
        if calendar is not None and len(dates):
            expected = calendar[(calendar >= dates.min()) & (calendar <= dates.max())]
            record['missing_sessions'] = ', '.join(str(x.date()) for x in expected.difference(dates))
        rows.append(record)
    return pd.DataFrame(rows)


def save_audit(path: Path, **tables: pd.DataFrame) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(path / f'{name}.csv', index=False)
    (path / 'audit_metadata.json').write_text(json.dumps({
        'note': 'Coverage audit only. No missing prices generated; no credentials read.',
        'tables': list(tables)}, indent=2))


def fetch_shioaji_bars(api: object, code: str, start: str, end: str,
                       historical_identity: dict | None = None) -> pd.DataFrame:
    """Opt-in data-only query using an ALREADY authenticated caller-owned client.

    Mirrors iron_condor_pnl.fetch_from_shioaji's contracts.get / kbars workflow,
    without its hardcoded condor legs/date range or a second login. Caller owns
    logout. Empty responses are reported, not interpreted as zero-price days.
    Expired contracts may be absent from the current catalog. A caller can supply
    verified historical_identity (contract, instrument, expiry, source) to query
    an exact BaseContract directly. Missing catalog entries alone are not proof
    that historical prices are unavailable. No continuous-series substitution.
    """
    contract = api.contracts.get(code)
    if contract is None:
        if historical_identity is None:
            raise LookupError(f'Current catalog lacks {code}; supply verified historical_identity to probe history')
        identity = historical_identity
        if (identity.get('contract') != code or identity.get('instrument') not in ['TXO', 'TMF', 'TX']
                or not identity.get('source') or not identity.get('expiry') or code.endswith(('R1', 'R2'))):
            raise ValueError('Verified exact historical identity and provenance required')
        if pd.Timestamp(end).normalize() > pd.Timestamp(identity['expiry']).normalize():
            raise ValueError('Query extends past verified contract expiry')
        import shioaji as sj
        contract = sj.BaseContract(security_type='OPT' if identity['instrument'] == 'TXO' else 'FUT',
                                   exchange='TAIFEX', code=code)
    bars = pd.DataFrame({**api.kbars(contract, start=start, end=end)})
    if bars.empty:
        raise ValueError('No historical bars returned; check availability, date, session and quota')
    return bars
