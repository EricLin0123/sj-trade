"""Read-only historical ticks for the November 6–9 TXO case study."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import pandas as pd

from sj_trading.paths import project_root

DATES = ('2026-11-06', '2026-11-09', '2026-11-10')
CODES = ('TXFK6', 'TXFL6', 'TMFK6', 'TXO40000K6', 'TXO40000W6',
         'TXO39000W6', 'TXO41000K6', 'TXO38000W6', 'TXO42000K6',
         'TXO37000W6', 'TXO43000K6', 'TXO40000L6', 'TXO40000X6')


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


def acquire(cache: Path, env_file: Path) -> pd.DataFrame:
    """Cache exact-contract tick records; never query accounts or submit orders."""
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / 'manifest.json'
    records = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    existing = {(r['code'], r['date']): r for r in records}
    missing = [(c, d) for c in CODES for d in DATES
               if not (cache / f'{c}_{d}.parquet').exists()]
    if missing:
        values = {}
        for line in env_file.read_text().splitlines():
            if '=' in line and not line.lstrip().startswith('#'):
                key, value = line.split('=', 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
        with quiet_broker_output():
            import shioaji as sj
            api = sj.Shioaji(simulation=True)
            stage = 'login'
            try:
                api.login(api_key=values['SJ_API_KEY'], secret_key=values['SJ_SEC_KEY'],
                          subscribe_trade=False)
                for code, date in missing:
                    stage = f'ticks {code} {date}'
                    contract = api.contracts.get(code)
                    # Exact identities are dated monthly contracts, not continuous aliases.
                    if contract is None:
                        contract = sj.BaseContract(security_type='OPT' if code.startswith('TXO') else 'FUT',
                                                   exchange='TAIFEX', code=code)
                    ticks = pd.DataFrame({**api.ticks(contract, date=date)})
                    target = cache / f'{code}_{date}.parquet'
                    ticks.to_parquet(target, index=False)
                    existing[code, date] = dict(code=code, date=date, rows=len(ticks),
                        source='Shioaji api.ticks exact dated contract',
                        retrieved_utc=datetime.now(timezone.utc).isoformat())
                    manifest_path.write_text(json.dumps(list(existing.values()), indent=2))
            except Exception as exc:
                raise RuntimeError(f'Read-only acquisition failed at {stage}: {type(exc).__name__}') from None
            finally:
                try:
                    api.logout()
                except Exception:
                    pass
    rows = []
    for code in CODES:
        for date in DATES:
            target = cache / f'{code}_{date}.parquet'
            frame = pd.read_parquet(target)
            row = existing.get((code, date), dict(code=code, date=date,
                source='Shioaji api.ticks; initial availability probe',
                retrieved_utc=datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat()))
            rows.append(dict(**{k:v for k,v in row.items() if k not in ['rows','sha256','file']},
                             rows=len(frame), file=target.name,
                             sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    manifest_path.write_text(json.dumps(rows, indent=2))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    root = project_root()
    result = acquire(root / 'data/cache/txo_iv_crush', root / '.env')
    print(result[['code', 'date', 'rows']].to_string(index=False))
