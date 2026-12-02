"""Explicit public US-data acquisition, separate from offline research execution.

No account creation, paid download, brokerage session or orders. Public SQL
responses are bounded and cached with their URL, retrieval time and SHA256.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from sj_trading.paths import StrategyPaths, project_root

BASE_URL = 'https://www.dolthub.com/api/v1alpha1/post-no-preference/options/'


class PublicSQL:
    def __init__(self, root: Path, max_requests: int = 100, max_bytes: int = 30_000_000):
        self.cache = root / 'data/cache/spx_recursive_convexity/dolthub'
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_requests, self.max_bytes = max_requests, max_bytes
        self.requests, self.bytes = 0, 0
        self.sources: list[dict] = []

    def query(self, sql: str, ref: str = 'master') -> dict:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', ref):
            raise ValueError('invalid public repository ref')
        if not sql.lstrip().upper().startswith(('SELECT ', 'SHOW ', 'DESCRIBE ')) or ';' in sql:
            raise ValueError('acquisition permits one read-only SQL statement')
        url = BASE_URL + ref + '?' + urlencode({'q': sql})
        token = sha256(url.encode()).hexdigest()
        target = self.cache / f'{token}.json'
        metadata = self.cache / f'{token}.metadata.json'
        if target.exists() and metadata.exists():
            payload = target.read_bytes()
            info = json.loads(metadata.read_text())
            if sha256(payload).hexdigest() != info['sha256']:
                raise ValueError('public response cache checksum mismatch')
        else:
            if self.requests >= self.max_requests or self.bytes >= self.max_bytes:
                raise RuntimeError('public acquisition budget exhausted')
            if self.requests:
                time.sleep(.25)
            request = Request(url, headers={'User-Agent': 'sj-trading-research/0.1', 'Accept': 'application/json'})
            with urlopen(request, timeout=60) as response:
                payload = response.read(min(5_000_001, self.max_bytes - self.bytes + 1))
            self.requests += 1
            self.bytes += len(payload)
            if len(payload) > 5_000_000 or self.bytes > self.max_bytes:
                raise RuntimeError('public response exceeds acquisition byte budget')
            info = dict(url=url, sql=sql, ref=ref, retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                        bytes=len(payload), sha256=sha256(payload).hexdigest(), path=str(target),
                        provider='DoltHub/post-no-preference/options', access='public_read_only')
            # Do not cache provider error bodies as observations.
            parsed = json.loads(payload)
            if parsed.get('query_execution_status') != 'Success':
                raise RuntimeError('public SQL execution failed')
            target.write_bytes(payload)
            metadata.write_text(json.dumps(info, indent=2))
        parsed = json.loads(payload)
        if parsed.get('query_execution_status') != 'Success':
            raise RuntimeError('cached response is not a successful public query')
        self.sources.append(info)
        return parsed


def probe(root: Path) -> dict:
    client = PublicSQL(root, max_requests=8)
    commit = client.query("SELECT HASHOF('HEAD') AS commit_hash")['rows'][0]['commit_hash']
    schemas = {table: client.query(f'DESCRIBE {table}')['rows']
               for table in ('option_chain', 'volatility_history')}
    sample = client.query(f"SELECT * FROM option_chain AS OF '{commit}' WHERE date = '2020-02-18' AND act_symbol = 'SPY' LIMIT 3")['rows']
    result = dict(commit=commit, schemas=schemas, sample=sample, sources=client.sources,
                  http_requests=client.requests, downloaded_bytes=client.bytes)
    directory = StrategyPaths(root, 'spx_recursive_convexity').derived
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'public_probe.json').write_text(json.dumps(result, indent=2))
    return result


def collect_free(root: Path) -> dict:
    """Acquire small, predeclared SPY windows; preserve dated-snapshot limits."""
    paths = StrategyPaths(root, 'spx_recursive_convexity')
    config = json.loads(paths.config.read_text())
    client = PublicSQL(root, max_requests=50, max_bytes=20_000_000)
    version = config['historical_pilot']['public_archive_commit']
    if not re.fullmatch(r'[a-z0-9]{32}', version):
        raise ValueError('invalid pinned public database version')
    frames, coverage = [], []
    for cohort in config['historical_pilot']['cohorts']:
        start, end = str(pd.Timestamp(cohort['start']).date()), str(pd.Timestamp(cohort['end']).date())
        where = f"date >= '{start}' AND date <= '{end}' AND act_symbol = 'SPY'"
        counts = client.query(f"SELECT date, COUNT(*) AS quotes FROM option_chain AS OF '{version}' WHERE {where} GROUP BY date ORDER BY date")['rows']
        expected = sum(int(r['quotes']) for r in counts)
        if expected > 10_000:
            raise RuntimeError('predeclared free sample exceeds row budget')
        retrieved = 0
        for offset in range(0, expected, 500):
            sql = f"SELECT * FROM option_chain AS OF '{version}' WHERE {where} ORDER BY date, expiration, strike, call_put LIMIT 500 OFFSET {offset}"
            # The public service can return a transient execution failure.
            for attempt in range(3):
                try:
                    result = client.query(sql)
                    break
                except RuntimeError as error:
                    if str(error) != 'public SQL execution failed' or attempt == 2:
                        raise
            frame = pd.DataFrame(result['rows'])
            if len(frame):
                source = client.sources[-1]
                frame['_source_response'] = source['path']
                frame['_source_sha256'] = source['sha256']
                frame['_provider_row'] = range(len(frame))
                frame['cohort'] = cohort['label']
                frames.append(frame)
                retrieved += len(frame)
        if retrieved != expected:
            raise RuntimeError('public API response count differs from pinned coverage query')
        coverage.append(dict(**cohort, rows=retrieved, available_dates=counts,
                             market_calendar_verified=False))
    directory = paths.derived / 'us_eod'
    directory.mkdir(parents=True, exist_ok=True)
    if frames:
        data = pd.concat(frames, ignore_index=True)
        # Preserve source dates without inventing an intraday timestamp.
        data = data.rename(columns={'date':'quote_date','call_put':'provider_call_put','vol':'provider_vol'})
        data['right'] = data.provider_call_put.map({'Call':'call','Put':'put'})
        if data.right.isna().any():
            raise ValueError('unknown public option-right value')
        for field in ['strike','bid','ask','provider_vol','delta','gamma','theta','vega','rho']:
            data[field] = pd.to_numeric(data[field], errors='coerce')
        data['price_source'] = 'public_dated_snapshot_not_intraday'
        data.to_parquet(directory/'spy_quotes.parquet', index=False)
    result = dict(status='public_data_acquired', provider='DoltHub/post-no-preference/options',
        commit=version, coverage=coverage, sources=client.sources,
        rows=sum(r['rows'] for r in coverage), http_requests=client.requests,
        downloaded_bytes=client.bytes, exact_quote_timestamps=False,
        underlying_prices=False, quote_sizes=False,
        limitation='Dates include irregular/weekly observations and weekends. Do not treat snapshot dates as verified trading dates or invent close timestamps.',
        provenance='Third-party public archive; original market-data collection methodology and Greek calculation not independently validated.')
    (directory/'acquisition_manifest.json').write_text(json.dumps(result,indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description='Bounded, read-only US market-data acquisition')
    parser.add_argument('--from-cache', action='store_true', help='Rebuild complete or partial acquired samples offline')
    parser.add_argument('--probe', action='store_true', help='Cache public schema and three historical SPY rows')
    parser.add_argument('--free-pilot', action='store_true', help='Acquire bounded public SPY daily-style windows')
    args = parser.parse_args()
    if args.from_cache:
        from .us_data import rebuild_public_cache
        result = rebuild_public_cache(project_root())
        print(json.dumps({key:value for key,value in result.items() if key != 'sources'},indent=2))
    elif args.free_pilot:
        result = collect_free(project_root())
        print(json.dumps({key:result[key] for key in ('status','commit','rows','http_requests','downloaded_bytes')},indent=2))
    elif args.probe:
        result = probe(project_root())
        print(json.dumps({key: result[key] for key in ('commit', 'schemas', 'sample', 'http_requests', 'downloaded_bytes')}, indent=2))
    else:
        parser.error('Choose an explicit acquisition operation; offline notebooks never acquire data.')


if __name__ == '__main__':
    main()
