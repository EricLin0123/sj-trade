"""Complete event engine on a tiny synthetic observed-trade archive."""
import json
from pathlib import Path

import pandas as pd
import pytest

from sj_trading.strategies.txo_recursive_convexity.data import LocalData, taiwan_time
from sj_trading.strategies.txo_recursive_convexity.engine import run_book
from sj_trading.strategies.txo_recursive_convexity.model import black76
from sj_trading.strategies.txo_recursive_convexity.surface import year_fraction


@pytest.mark.parametrize('deferred', [False, True, 'settlement', 'hedge_feedback'])
def test_complete_book_uses_trade_fills_and_settlement_marks(tmp_path, deferred, monkeypatch):
    config=json.loads(Path('strategies/txo_recursive_convexity/config.json').read_text())
    config.update(exit_dte=24, surface_min_observations=6)
    expiry=taiwan_time('2020-02-19 13:30:00')
    days=['2020-01-25','2020-02-19' if deferred == 'settlement' else '2020-01-26']
    if deferred == 'settlement':
        config['exit_dte'] = -1
    if deferred == 'hedge_feedback':
        from dataclasses import replace
        from sj_trading.strategies.txo_recursive_convexity import engine
        original = engine.black76
        def boundary_delta(forward, *args, **kwargs):
            # Controlled risk signal crosses integer rounding immediately after
            # a fill; this tests the clock, independently of the pricing tests.
            return replace(original(forward, *args, **kwargs), delta=.3 if forward >= 100 else .245)
        monkeypatch.setattr(engine, 'black76', boundary_delta)
        config.update(wing_quantity_min=2, wing_quantity_max=2)
    daily=[]
    for i, day in enumerate(days):
        rows=[]
        timestamps=[f'{day} 09:14:55',f'{day} 09:15:01',f'{day} 09:15:02'] if i==0 else [f'{day} 08:59:55',f'{day} 09:00:01',f'{day} 09:00:02']
        if i == 0 and deferred is True:
            timestamps=[f'{day} 09:14:55',f'{day} 09:20:01',f'{day} 09:20:02']
        for k in [85,90,95,100,105,110,115]:
            for right, code in [('call','C'),('put','P')]:
                premium=black76(100,k,year_fraction(expiry,taiwan_time(timestamps[0])),.3,right).price
                for ts in timestamps:
                    trade_price = premium if ts == timestamps[0] else premium * (1.2 if i == 0 else .8)
                    rows.append(dict(date=ts,contract_date='202002',price=trade_price,volume=100,
                                     ExercisePrice=float(k),PutCall=code,_finmind_source_row=len(rows)))
                daily.append(dict(date=day,contract_date='202002',strike_price=float(k),call_put=right,
                                  settlement_price=premium,trading_session='position'))
        directory=tmp_path/'data/raw/TaiwanOptionTick/TXO';directory.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_parquet(directory/f'{day}_{day}.parquet')
        for product in ['TX','MTX']:
            directory=tmp_path/f'data/raw/TaiwanFuturesTick/{product}';directory.mkdir(parents=True,exist_ok=True)
            future_times=timestamps+[f'{day} 09:19:55'] if i==0 and deferred is True else timestamps
            if i == 0 and deferred == 'hedge_feedback':
                future_times += [f'{day} 09:20:0{s}' for s in range(4)] + [f'{day} 13:44:59']
            future_prices=[99.9 if product == 'TX' and stamp.endswith(('09:20:01', '09:20:03')) else 100.
                           for stamp in future_times]
            pd.DataFrame(dict(date=future_times,contract_date=['202002']*len(future_times),
                price=future_prices,volume=[100]*len(future_times),
                _finmind_source_row=list(range(len(future_times))))).to_parquet(directory/f'{day}_{day}.parquet')
    directory=tmp_path/'data/raw/TaiwanOptionDaily/TXO';directory.mkdir(parents=True)
    pd.DataFrame(daily).to_parquet(directory/'2020-01-01_2020-01-31.parquet')
    plan=dict(book_id='fixture',entry_date=days[0],series='202002',expiry=expiry,
              forward_contract='202002',hedge_contract='202002',final_underlying=100.,days=days)
    tables=run_book(LocalData(tmp_path),plan,config)
    summary=tables['book_summary']
    assert summary.entered.all() and summary.complete.all()
    expected=taiwan_time(f'{days[0]} 09:20:00' if deferred is True else f'{days[0]} 09:15:00')
    assert (summary.entry_timestamp == expected).all()
    if deferred is True:
        attempts=tables['entry_attempts'].signal_timestamp.drop_duplicates()
        assert list(attempts)==[taiwan_time(f'{days[0]} 09:15:00'),expected]
    fills=tables['trade_ledger']
    actual = fills.price_source == 'subsequent_actual_trade'
    assert (fills.loc[actual, 'timestamp'] > fills.loc[actual, 'signal_timestamp']).all()
    for row in fills[actual].itertuples():
        signal_mark = next(d['settlement_price'] for d in daily if d['date'] == str(row.timestamp.date())
                           and d['strike_price'] == row.strike and d['call_put'] == row.right)
        # Future trade deliberately differs from the signal/model premium.
        expected_price = signal_mark * (1.2 if row.reason == 'entry' else .8)
        assert row.execution_price == pytest.approx(expected_price, abs=1e-10, rel=0)
    if deferred == 'settlement':
        expired=fills[fills.reason=='expiration']
        assert len(expired)==12
        assert (expired.timestamp==expiry).all()
        assert set(expired.price_source)=={'final_underlying_payoff'}
    else:
        assert set(fills.price_source)=={'subsequent_actual_trade'}
    assert all(q==int(q) for q in fills.quantity)
    assert tables['daily_nav'].reconciliation_residual.abs().max() < 1e-7
    assert tables['daily_nav'].missing_marks.sum()==0
    assert (summary.option_cash_pnl+summary.hedge_cash_pnl-summary.net_pnl).abs().max()<1e-7
    assert fills.groupby(['variant','lot_id']).quantity.sum().eq(0).all()
    if deferred == 'hedge_feedback':
        hedges=tables['hedge_ledger']
        first_day=hedges[(hedges.variant=='B') & (hedges.timestamp.dt.date==pd.Timestamp(days[0]).date())]
        assert len(first_day)==1
        assert first_day.iloc[0].signal_timestamp==taiwan_time(f'{days[0]} 09:20:00')
        assert first_day.iloc[0].quantity==-1


def test_strategy_has_no_runtime_network_or_credential_dependencies():
    import ast
    directory=Path('src/sj_trading/strategies/txo_recursive_convexity')
    forbidden={'shioaji','requests','httpx','urllib','socket','FinMind'}
    for source in directory.glob('*.py'):
        tree=ast.parse(source.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not {alias.name.split('.')[0] for alias in node.names} & forbidden
            if isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] not in forbidden
