"""Bounded, projected raw reads and reproducible day/series caches. No network."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

TZ = 'Asia/Taipei'
CACHE_VERSION = 'v2'


def taiwan_time(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).tz_localize(TZ)


def read_nonempty(path: Path, columns: list[str] | None = None,
                  filters: list | None = None) -> pd.DataFrame:
    if not path.exists() or pq.read_metadata(path).num_rows == 0:
        return pd.DataFrame()
    frame = pq.read_table(path, columns=columns, filters=filters).to_pandas()
    frame['_source_file'] = str(path)
    return frame


class LocalData:
    def __init__(self, root: Path):
        self.root = root
        self.raw = root / 'data/raw'
        self.cache = root / 'data/derived/txo_recursive_convexity' / CACHE_VERSION
        self.cache.mkdir(parents=True, exist_ok=True)
        self.sources: dict[str, dict] = {}
        self._daily: dict[str, pd.DataFrame] = {}

    def record(self, path: Path) -> dict:
        stat = path.stat()
        item = {'file': str(path.relative_to(self.root)), 'bytes': stat.st_size,
                'mtime_ns': stat.st_mtime_ns, 'rows': pq.read_metadata(path).num_rows}
        self.sources[item['file']] = item
        return item

    def daily(self, dataset: str, product: str) -> pd.DataFrame:
        key = f'{dataset}/{product}'
        if key not in self._daily:
            frames = []
            for path in sorted((self.raw / key).glob('*.parquet')):
                self.record(path)
                frame = read_nonempty(path)
                if not frame.empty:
                    frames.append(frame)
            self._daily[key] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return self._daily[key]

    def expiry(self, product: str = 'TXO') -> pd.DataFrame:
        dataset = ('TaiwanOption' if product == 'TXO' else 'TaiwanFutures') + 'FinalSettlementPrice'
        frame = self.daily(dataset, product).copy()
        if frame.empty:
            return pd.DataFrame(columns=['contract_month', 'date', 'settlement_price', 'expiry']).set_index('contract_month', drop=False).rename_axis('series_index')
        frame['expiry'] = pd.to_datetime(frame.date).dt.tz_localize(TZ) + pd.Timedelta(hours=13, minutes=30)
        if frame.contract_month.duplicated().any():
            raise ValueError('ambiguous full-series expiry mapping')
        result = frame.set_index('contract_month', drop=False)
        result.index.name = 'series_index'
        return result

    def futures_expiry(self) -> pd.DataFrame:
        """Validated monthly TXO proxy only where TX final records are absent.

        The archive has entire missing TX-final years. Monthly TXO and TX
        share the final underlying calculation; validate every overlap before
        borrowing a date/value. Never infer weekly futures from option labels.
        """
        tx, options = self.expiry('TX'), self.expiry('TXO')
        monthly = options[options.contract_month.str.fullmatch(r'\d{6}')]
        overlap = tx.merge(monthly, on='contract_month', suffixes=('_tx', '_txo'))
        if len(overlap) and not ((overlap.date_tx == overlap.date_txo) &
                                ((overlap.settlement_price_tx - overlap.settlement_price_txo).abs() < .011)).all():
            raise ValueError('monthly TX/TXO final-settlement proxy validation failed')
        tx = tx.copy()
        tx['expiry_source'] = 'TX_final'
        missing = monthly[~monthly.contract_month.isin(tx.contract_month)].copy()
        missing['expiry_source'] = 'TXO_monthly_proxy_validated_against_TX_overlap'
        return pd.concat([tx, missing])

    def futures_contract(self, day: str, expiry: pd.Timestamp, product: str = 'TX') -> str | None:
        """Fix for book life: highest PREVIOUS-session volume, expiry >= option expiry.

        No continuous series or in-book roll. TX settlement maps MTX/TMF series
        explicitly; no own-product final records exist locally.
        """
        daily = self.daily('TaiwanFuturesDaily', product)
        previous = daily[(daily.date < day) & (daily.trading_session == 'position')]
        if previous.empty:
            return None
        previous = previous[previous.date == previous.date.max()]
        expiries = self.futures_expiry()
        valid = previous[~previous.contract_date.str.contains('/', regex=False)].copy()
        valid['expiry'] = valid.contract_date.map(expiries.expiry)
        valid = valid[(valid.expiry >= expiry) & (valid.volume > 0) & (valid.close > 0)]
        valid = valid.sort_values(['volume', 'contract_date'], ascending=[False, True])
        return None if valid.empty else str(valid.iloc[0].contract_date)

    def ticks(self, day: str, product: str, series: str) -> pd.DataFrame:
        option = product == 'TXO'
        dataset = 'TaiwanOptionTick' if option else 'TaiwanFuturesTick'
        path = self.raw / dataset / product / f'{day}_{day}.parquet'
        if not path.exists():
            return pd.DataFrame()
        source = self.record(path)
        token = sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
        cached = self.cache / f'{product}_{day}_{series}_{token}.parquet'
        if cached.exists():
            return pd.read_parquet(cached)
        if source['rows'] == 0:
            return pd.DataFrame()
        columns = ['date', 'contract_date', 'price', 'volume', '_finmind_source_row']
        if option:
            columns += ['ExercisePrice', 'PutCall']
        # Row-group filtering plus bounded batch filtering avoids whole-day pandas.
        frames = []
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=columns, batch_size=131072):
            table = pa.Table.from_batches([batch])
            labels = [series, series + '.0'] if len(series) == 6 and series.isdigit() else [series]
            mask = pc.and_(pc.is_in(table['contract_date'], value_set=pa.array(labels)),
                           pc.and_(pc.greater_equal(table['date'], f'{day} 08:45:00'),
                                   pc.less_equal(table['date'], f'{day} 13:45:00')))
            table = table.filter(mask)
            if table.num_rows:
                frames.append(table.to_pandas())
        if not frames:
            return pd.DataFrame()
        frame = pd.concat(frames, ignore_index=True)
        frame = frame[(frame.price > 0) & (frame.volume > 0)].copy()
        frame['timestamp'] = pd.to_datetime(frame.date).dt.tz_localize(TZ)
        frame['_source_file'] = str(path.relative_to(self.root))
        frame['raw_contract_date'] = frame.contract_date
        frame['contract_date'] = frame.contract_date.str.replace(r'^(\d{6})\.0$', r'\1', regex=True)
        if option:
            frame['right'] = frame.PutCall.map({'C': 'call', 'P': 'put'})
            if frame.right.isna().any():
                raise ValueError('unknown option C/P code')
            frame = frame.rename(columns={'ExercisePrice': 'strike'})
        else:
            if '/' in series:
                raise ValueError('spread cannot be an outright')
        frame = frame.sort_values(['timestamp', '_finmind_source_row'], kind='stable')
        frame.to_parquet(cached, index=False)
        return frame

    def seconds(self, day: str, product: str, series: str) -> pd.DataFrame:
        dataset = 'TaiwanOptionTick' if product == 'TXO' else 'TaiwanFuturesTick'
        source = self.raw / dataset / product / f'{day}_{day}.parquet'
        if not source.exists():
            return pd.DataFrame()
        identity = self.record(source)
        token = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        target = self.cache / f'seconds_{product}_{day}_{series}_{token}.parquet'
        if target.exists():
            return pd.read_parquet(target)
        frame = group_seconds(self.ticks(day, product, series))
        frame.to_parquet(target, index=False)
        return frame


def group_seconds(frame: pd.DataFrame) -> pd.DataFrame:
    """Deterministic same-second volume-weighted price, not exchange sequencing.

    Volume is a provider weight only, not verified executable liquidity.
    """
    if frame.empty:
        return frame
    keys = ['timestamp'] + (['strike', 'right'] if 'strike' in frame else [])
    work = frame.copy()
    work['weighted'] = work.price * work.volume
    if 'raw_contract_date' not in work:
        work['raw_contract_date'] = work.contract_date
    grouped = work.groupby(keys, sort=True).agg(
        weighted=('weighted', 'sum'), volume=('volume', 'sum'),
        trade_count=('price', 'size'), _source_file=('_source_file', 'first'),
        _finmind_source_row=('_finmind_source_row', lambda s: ','.join(map(str, s))),
        contract_date=('contract_date', 'first'), raw_contract_date=('raw_contract_date', 'first')).reset_index()
    grouped['price'] = grouped.weighted / grouped.volume
    return grouped.drop(columns='weighted')


def past(frame: pd.DataFrame, signal: pd.Timestamp, max_age_seconds: float) -> pd.Series | None:
    if frame.empty:
        return None
    idx = frame.timestamp.searchsorted(signal, side='right') - 1
    if idx < 0:
        return None
    row = frame.iloc[idx]
    return row if (signal - row.timestamp).total_seconds() <= max_age_seconds else None


def next_trade(frame: pd.DataFrame, signal: pd.Timestamp, delay_seconds: float,
               quantity: float, strict_one_lot: bool = False,
               max_participation: float = 1.0) -> dict | None:
    if frame.empty or (strict_one_lot and abs(quantity) > 1):
        return None
    idx = frame.timestamp.searchsorted(signal, side='right')
    if idx == len(frame):
        return None
    row = frame.iloc[idx]
    latency = (row.timestamp - signal).total_seconds()
    if latency > delay_seconds:
        return None
    window = frame[(frame.timestamp > signal) &
                   (frame.timestamp <= signal + pd.Timedelta(minutes=5))]
    minute = window[window.timestamp <= signal + pd.Timedelta(minutes=1)]
    ratio = abs(quantity) / row.volume
    # This bound is a conservative reported-volume proxy, not capacity proof.
    if ratio > max_participation:
        return None
    return {**row.to_dict(), 'signal_timestamp': signal, 'latency_seconds': latency,
            'trades_next_1m': int(minute.trade_count.sum()),
            'trades_next_5m': int(window.trade_count.sum()),
            'observed_volume_5m': float(window.volume.sum()),
            'participation_proxy': ratio, 'quantity': quantity}
