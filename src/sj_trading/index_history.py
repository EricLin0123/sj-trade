"""Cached official TWSE daily TAIEX OHLC, for visualization only."""
from __future__ import annotations

import json
from pathlib import Path
import ssl
from urllib.request import Request, urlopen

import pandas as pd


def load_taiex(start: pd.Timestamp, end: pd.Timestamp, cache: Path, offline: bool = True) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for month in pd.period_range(start, end, freq='M'):
        date = month.start_time.strftime('%Y%m%d')
        path = cache / f'taiex_{date}.json'
        url = f'https://www.twse.com.tw/indicesReport/MI_5MINS_HIST?response=json&date={date}'
        if not path.exists():
            if offline:
                raise FileNotFoundError(f'Missing index cache: {path}; set offline=False to download.')
            context = ssl.create_default_context()
            # The TWSE certificate chain lacks the strict X.509 subject-key extension.
            # Keep CA verification and hostname checks; relax only strict extension checks.
            context.verify_flags &= ~ssl.VERIFY_X509_STRICT
            with urlopen(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), context=context, timeout=45) as response:
                payload = json.load(response)
            if payload.get('stat') != 'OK' or not payload.get('data'):
                raise ValueError(f'TWSE did not return index history for {date}.')
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
            path.with_suffix('.source.json').write_text(json.dumps({'url': url}, indent=2))
        payload = json.loads(path.read_text())
        if payload.get('stat') != 'OK' or len(payload.get('fields', [])) != 5:
            raise ValueError(f'Unexpected TWSE index report: {path}')
        for row in payload['data']:
            year, month_no, day = map(int, row[0].split('/'))
            stamp = pd.Timestamp(year=year+1911, month=month_no, day=day)
            values = [float(value.replace(',', '')) for value in row[1:5]]
            frames.append([stamp, *values])
    data = pd.DataFrame(frames, columns=['date', 'open', 'high', 'low', 'close']).sort_values('date')
    if data.date.duplicated().any() or data[['open', 'high', 'low', 'close']].isna().any().any():
        raise ValueError('Duplicate or missing index observations.')
    if not ((data.low <= data[['open', 'close']].min(axis=1)) &
            (data.high >= data[['open', 'close']].max(axis=1))).all():
        raise ValueError('Invalid index OHLC ordering.')
    return data.loc[data.date.between(start, end)].reset_index(drop=True)
