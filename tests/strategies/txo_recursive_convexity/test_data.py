import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sj_trading.strategies.txo_recursive_convexity.data import LocalData, group_seconds, next_trade, past, read_nonempty, taiwan_time


def trades():
    return pd.DataFrame(dict(timestamp=[taiwan_time(f'2020-01-02 09:15:0{i}') for i in [0, 0, 1, 1, 3]],
        price=[100, 110, 120, 130, 150], volume=[1, 3, 1, 3, 1],
        _source_file=['file']*5, _finmind_source_row=list(range(5)), contract_date=['202001W3']*5))


def test_no_future_signal_no_same_second_fill():
    seconds = group_seconds(trades())
    signal = taiwan_time('2020-01-02 09:15:00')
    assert past(seconds, signal, 1).price == 107.5
    fill = next_trade(seconds, signal, 2, 1)
    assert fill['timestamp'] > signal
    assert fill['price'] == 127.5
    assert fill['_finmind_source_row'] == '2,3'
    assert fill['trades_next_1m'] == 3
    assert next_trade(seconds, signal, .5, 1) is None
    assert next_trade(seconds, signal, 2, 2, True) is None
    assert past(seconds, signal - pd.Timedelta(seconds=1), 60) is None
    assert signal.hour == 9 and str(signal.tz) == 'Asia/Taipei'


def test_empty_schema_skip_and_full_expiry_labels(tmp_path):
    empty = tmp_path/'empty.parquet'
    pq.write_table(pa.table({'_finmind_source_row': pa.array([], type=pa.int64())}), empty)
    assert read_nonempty(empty, ['date', 'price']).empty
    directory = tmp_path/'data/raw/TaiwanOptionFinalSettlementPrice/TXO'
    directory.mkdir(parents=True)
    pd.DataFrame(dict(contract_month=['202001', '202001W3', '202001F3'],
                      date=['2020-01-15', '2020-01-16', '2020-01-17'],
                      settlement_price=[12000, 12100, 12200])).to_parquet(directory/'dates.parquet')
    expiries = LocalData(tmp_path).expiry()
    assert len(expiries) == 3
    assert str(expiries.loc['202001W3'].expiry.date()) == '2020-01-16'
    assert expiries.loc['202001F3'].settlement_price == 12200


def test_tick_cp_mapping_and_spread_exclusion(tmp_path):
    path = tmp_path/'data/raw/TaiwanOptionTick/TXO'
    path.mkdir(parents=True)
    pd.DataFrame(dict(ExercisePrice=[12000, 12000], PutCall=['C', 'P'],
        contract_date=['202001W3']*2, date=['2020-01-02 09:15:01']*2,
        price=[100., 90.], volume=[2, 2], _finmind_source_row=[3, 4])).to_parquet(path/'2020-01-02_2020-01-02.parquet')
    data = LocalData(tmp_path)
    ticks = data.ticks('2020-01-02', 'TXO', '202001W3')
    assert set(ticks.right) == {'call', 'put'}
    assert set(ticks.contract_date) == {'202001W3'}
    assert list(ticks._finmind_source_row) == [3, 4]
    future = tmp_path/'data/raw/TaiwanFuturesDaily/TX'
    future.mkdir(parents=True)
    pd.DataFrame(dict(date=['2020-01-01']*3, contract_date=['202001/202002', '202001', '202002'],
        trading_session=['position']*3, volume=[999999, 500, 200], close=[10, 12000, 12010])).to_parquet(future/'daily.parquet')
    final = tmp_path/'data/raw/TaiwanFuturesFinalSettlementPrice/TX'
    final.mkdir(parents=True)
    pd.DataFrame(dict(date=['2020-01-15', '2020-02-19'], contract_month=['202001', '202002'],
                      settlement_price=[12000, 12010])).to_parquet(final/'final.parquet')
    assert data.futures_contract('2020-01-02', taiwan_time('2020-01-16')) == '202002'


def test_numeric_month_float_artifact_is_normalized_without_truncating_series(tmp_path):
    directory = tmp_path/'data/raw/TaiwanOptionTick/TXO'
    directory.mkdir(parents=True)
    pd.DataFrame(dict(ExercisePrice=[12000]*3, PutCall=['C']*3,
        contract_date=['202002.0', '202002W3', '202002F3'], date=['2020-02-14 09:15:01']*3,
        price=[100., 90., 80.], volume=[2]*3, _finmind_source_row=[0, 1, 2])).to_parquet(directory/'2020-02-14_2020-02-14.parquet')
    data = LocalData(tmp_path)
    monthly = data.ticks('2020-02-14', 'TXO', '202002')
    assert list(monthly.contract_date) == ['202002']
    assert list(monthly.raw_contract_date) == ['202002.0']
    assert list(data.ticks('2020-02-14', 'TXO', '202002W3').contract_date) == ['202002W3']
    assert list(data.ticks('2020-02-14', 'TXO', '202002F3').contract_date) == ['202002F3']
