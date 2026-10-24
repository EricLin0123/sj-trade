"""Small, explicit, read-only historical sample acquisition.

Run from this repository. Credentials and broker authentication output are never
written to market-data artifacts. Current-catalog absence is not a history test.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

from sj_trading.gamma_data import fetch_shioaji_bars, fetch_taifex_day, normalize


@contextmanager
def quiet_broker_output() -> Iterator[None]:
    """Discard native broker/account stdout/stderr during authentication/query."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for target, original in zip([1, 2], saved):
            os.dup2(original, target)
            os.close(original)
        os.close(null)


def acquire_broker_sample(env_file: Path, identities: list[dict], start: str,
                          end: str, output: Path) -> pd.DataFrame:
    """One simulation login, cached exact-contract price queries, no order API.

    The caller supplies explicit identities with contract, instrument, expiry and
    provenance; no ticker suffix is treated as sufficient expiry evidence.
    Reuse the repository's existing credential parser. Run this CLI from the repo.
    """
    # The existing parser lives in the repository script, outside the package.
    repository = next((p for p in [Path.cwd(), Path(__file__).resolve().parents[2]]
                       if (p / 'iron_condor_pnl.py').exists()), None)
    if repository is None:
        raise RuntimeError('Run acquisition inside the existing sj-trading repository')
    sys.path.insert(0, str(repository))
    try:
        from iron_condor_pnl import _read_env
    finally:
        sys.path.pop(0)
    output.mkdir(parents=True, exist_ok=True)
    # A fully cached sample must not consume a brokerage login/session.
    cached = []
    for identity in identities:
        code = identity['contract']
        if any(x in code for x in ['/', '\\', '..']):
            raise ValueError('Invalid contract identity')
        target = output / f'{code}_{start}_{end}.parquet'
        if not target.exists():
            break
        cached.append(dict(**identity, start=start, end=end, rows=len(pd.read_parquet(target)),
                           fetched=False, file=target.name,
                           sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    if len(cached) == len(identities):
        manifest = pd.DataFrame(cached)
        manifest.to_json(output / 'broker_manifest.json', orient='records', indent=2)
        return manifest
    secrets = _read_env(env_file)
    missing = {'SJ_API_KEY', 'SJ_SEC_KEY'} - secrets.keys()
    if missing:
        raise ValueError('Required local API credential configuration is incomplete')
    rows = []
    with quiet_broker_output():
        import shioaji as sj
        api = sj.Shioaji(simulation=True)
        try:
            api.login(secrets['SJ_API_KEY'], secrets['SJ_SEC_KEY'], subscribe_trade=False)
            for identity in identities:
                code = identity['contract']
                if any(x in code for x in ['/', '\\', '..']):
                    raise ValueError('Invalid contract identity')
                target = output / f'{code}_{start}_{end}.parquet'
                if target.exists():
                    frame = pd.read_parquet(target)
                    fetched = False
                else:
                    frame = fetch_shioaji_bars(api, code, start, end, historical_identity=identity)
                    frame.to_parquet(target, index=False)
                    fetched = True
                rows.append(dict(**identity, start=start, end=end, rows=len(frame),
                                 fetched=fetched, retrieved_utc=datetime.now(timezone.utc).isoformat(), file=target.name,
                                 sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        except Exception as exc:
            # Error text from broker exceptions can include sensitive context.
            raise RuntimeError(f'Read-only acquisition failed ({type(exc).__name__}); credentials/account output suppressed') from None
        finally:
            api.logout()
    manifest = pd.DataFrame(rows)
    manifest.to_json(output / 'broker_manifest.json', orient='records', indent=2)
    return manifest


def acquire_official_sample(dates: pd.DatetimeIndex, expiries: dict[str, pd.Timestamp],
                            cache: Path, calendar_source: str) -> pd.DataFrame:
    """Official daily marks for an explicitly verified session calendar.

    Public report cache validates requested against actual returned report dates.
    Settlement preference preserves original OHLC; it does not rename settlements
    as trade closes. This is a non-executable accounting approximation.
    """
    if not calendar_source.strip() or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError('Verified sorted session calendar and provenance required')
    frames = []
    for date in dates:
        for product in ['TXO', 'TMF']:
            frame = fetch_taifex_day(str(date.date()), product, cache, expiries)
            if frame.empty:
                raise ValueError(f'No exact-date {product} report on {date.date()}')
            frames.append(frame)
    data = normalize(pd.concat(frames, ignore_index=True))
    data['mark_field'] = 'settlement'
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identities', type=Path, required=True, help='JSON list of verified exact contract metadata')
    parser.add_argument('--calendar', type=Path, required=True, help='Verified dates CSV; column date')
    parser.add_argument('--calendar-source', required=True)
    parser.add_argument('--env-file', type=Path, default=Path('.env'))
    parser.add_argument('--output', type=Path, default=Path('data/gamma_scalping_raw'))
    parser.add_argument('--official-settlements', action='store_true')
    parser.add_argument('--normalized-output', type=Path, help='Optional notebook input directory')
    args = parser.parse_args()
    identities = json.loads(args.identities.read_text())
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(args.calendar)['date'])).normalize()
    manifest = acquire_broker_sample(args.env_file, identities, str(dates.min().date()),
                                     str(dates.max().date()), args.output)
    print(manifest[['contract', 'rows', 'fetched']].to_string(index=False))
    if args.official_settlements:
        expiries = {item['report_month']: pd.Timestamp(item['expiry']) for item in identities}
        frame = acquire_official_sample(dates, expiries, args.output / 'taifex', args.calendar_source)
        frame.to_parquet(args.output / 'official_sample.parquet', index=False)
        (args.output / 'official_sample_provenance.json').write_text(json.dumps({
            'calendar_source': args.calendar_source, 'dates': [str(d.date()) for d in dates],
            'expiry_sources': identities, 'execution': 'next_settlement_approximation',
            'note': 'Official calculated marks are not demonstrated executable fills'}, indent=2))
        if args.normalized_output is not None:
            args.normalized_output.mkdir(parents=True, exist_ok=True)
            frame[frame.instrument.eq('TXO')].to_parquet(args.normalized_output / 'options.parquet', index=False)
            frame[frame.instrument.eq('TMF')].to_parquet(args.normalized_output / 'futures.parquet', index=False)
            pd.DataFrame({'date': dates}).to_csv(args.normalized_output / 'calendar.csv', index=False)
        print(f'Official settlement approximation sample: {len(frame)} rows')


if __name__ == '__main__':
    main()
