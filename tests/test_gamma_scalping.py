"""Synthetic mathematical fixtures ONLY; never historical research results."""
from dataclasses import replace
from math import exp

import numpy as np
import pandas as pd
import pytest

from sj_trading.gamma_data import normalize, shioaji_bars, taifex_rows
from sj_trading.gamma_scalping import (
    COST_SCENARIOS, Config, Costs, DataUnavailable, Policy, black76,
    construct_schedule, futures_pnl, hedge_target, implied_volatility,
    run_backtest, straddle_payoff,
)


def fixture_market(periods: int = 6) -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.DataFrame]:
    dates = pd.bdate_range('2025-01-02', periods=periods)
    expiry = pd.Timestamp('2025-02-05')
    values = [20000, 20500, 20700, 20100, 21000, 20900] + [20900] * max(0, periods-6)
    rows = []
    for j, (date, value) in enumerate(zip(dates, values)):
        opening = values[max(j-1, 0)] + (20 if j else 0)
        for instrument, contract, right in [('TXO', 'C', 'C'), ('TXO', 'P', 'P'), ('TMF', 'F', None)]:
            years = (expiry-date).days/365
            close = black76(value, 20000, years, 0.2, right)['price'] if right else value
            start = black76(opening, 20000, years, 0.2, right)['price'] if right else opening
            rows.append(dict(date=date, instrument=instrument, contract=contract, expiry=expiry,
                             strike=20000 if right else np.nan, right=right, source='synthetic_unit_test',
                             close=close, open=start, high=max(close, start), low=min(close, start),
                             settlement=close, volume=100, execution_synchronized=True))
    data = normalize(pd.DataFrame(rows))
    schedule = pd.DataFrame([dict(trade_id=0, signal=dates[0], entry=dates[1],
                                 exit_signal=dates[-2], exit=dates[-1], expiry=expiry,
                                 strike=20000, call='C', put='P', future='F')])
    return data, dates, schedule


def test_black76_put_call_parity_and_finite_difference_greeks():
    f, k, t, v, r = 20000., 20200., 30/365, .24, .015
    call, put = (black76(f, k, t, v, right, r) for right in ['C', 'P'])
    assert call['price']-put['price'] == pytest.approx(exp(-r*t)*(f-k))
    step = 0.1
    for right in ['C', 'P']:
        center = black76(f, k, t, v, right, r)
        up, down = (black76(f+x, k, t, v, right, r)['price'] for x in [step, -step])
        assert center['delta'] == pytest.approx((up-down)/(2*step), rel=1e-6)
        assert center['gamma'] == pytest.approx((up+down-2*center['price'])/step**2, rel=1e-4)
        dv, dt = 1e-5, 1e-6
        assert center['vega'] == pytest.approx((black76(f,k,t,v+dv,right,r)['price']-black76(f,k,t,v-dv,right,r)['price'])/(2*dv), rel=1e-6)
        assert center['theta'] == pytest.approx((black76(f,k,t-dt,v,right,r)['price']-black76(f,k,t+dt,v,right,r)['price'])/(2*dt), rel=1e-6)


@pytest.mark.parametrize('right', ['C', 'P'])
@pytest.mark.parametrize('strike', [18000, 20000, 22000])
def test_iv_inversion(right, strike):
    price = black76(20000, strike, .1, .25, right)['price']
    assert implied_volatility(price, 20000, strike, .1, right) == pytest.approx(.25)


def test_iv_arbitrage_and_expiry():
    for price in [-1, 0, 20000, np.nan]:
        with pytest.raises(ValueError):
            implied_volatility(price, 20000, 20000, .1, 'C')
    with pytest.raises(ValueError):
        black76(20000, 20000, 0, .2, 'C')


def test_delta_multiplier_rounding():
    assert hedge_target(50*.5) == -3
    assert hedge_target(25, 'toward_zero') == -2
    assert hedge_target(-25) == 3
    assert hedge_target(0) == 0
    assert abs(23 + hedge_target(23)*10) <= 5


def test_payoff_and_held_hedge():
    assert straddle_payoff(20100, 20000) == 5000
    assert straddle_payoff(19900, 20000) == 5000
    assert straddle_payoff(20000, 20000) == 0
    assert futures_pnl(-3, 20000, 20100) == -3000


def test_costs_sides_and_no_double_spread():
    costs = Costs(20, 10, .001, .00002, 1, .5, .5, .5)
    entry = costs.charge('TXO', 1, 100)
    assert entry['fill'] == 101.5
    assert entry['total'] == pytest.approx(20+101.5*50*.001+1.5*50)
    quoted = costs.charge('TXO', 1, 100, 98, 102)
    assert quoted['fill'] == 102.5  # quote spread replaces the modeled one
    assert costs.charge('TMF', -2, 20000)['total'] == pytest.approx(20+2*19999*10*.00002+20)
    assert COST_SCENARIOS['zero'].charge('TXO', 1, 100)['total'] == 0


def test_rebalance_policies():
    assert Policy('daily').due(1, 0)
    assert not Policy('2', every=2).due(1, 100)
    assert Policy('2', every=2).due(2, 0)
    assert not Policy('threshold', threshold_tmf=2).due(1, 20)
    assert Policy('threshold', threshold_tmf=2).due(1, 21)
    assert not Policy('none', unhedged=True).due(0, 100)


def test_cash_identity_unhedged():
    data, dates, schedule = fixture_market()
    result = run_backtest(data, dates, schedule, Config(), Policy('unhedged', unhedged=True), Costs())
    trade = result.trades.iloc[0]
    assert trade.net_pnl == pytest.approx(trade.closing_proceeds_ntd-trade.premium_ntd-trade.costs)
    assert result.daily.equity.iloc[-1]-200000 == pytest.approx(trade.net_pnl)
    assert result.daily.futures_pnl.sum() == 0
    assert len(result.orders) == 4


def test_hedge_execution_timeline_and_accounting():
    data, dates, schedule = fixture_market()
    config = Config(initial_margin=1000, maintenance_margin=750)
    result = run_backtest(data, dates, schedule, config, Policy('daily'), COST_SCENARIOS['zero'])
    assert (result.orders.signal_timestamp < result.orders.execution_timestamp).all()
    fut = data[data.instrument.eq('TMF')].set_index('date')
    held, expected = 0, 0.
    executions = result.orders[(result.orders.instrument == 'TMF') & result.orders.accepted]
    for date in dates[1:]:
        day = result.daily.set_index('date').loc[date]
        previous_date = dates[dates.get_loc(date)-1]
        expected += held*10*(fut.loc[date, 'open']-fut.loc[previous_date, 'close'])
        qty = executions.loc[executions.execution_timestamp.dt.normalize().eq(date), 'quantity'].sum()
        held += qty
        expected += held*10*(fut.loc[date, 'close']-fut.loc[date, 'open'])
        assert day.hedge == held
    assert result.daily.futures_pnl.sum() == pytest.approx(expected)
    assert result.daily.net_pnl.sum() == pytest.approx(result.trades.net_pnl.sum())
    assert np.allclose(result.daily.option_pnl, result.daily[['delta_contribution','gamma_contribution','theta_contribution','vega_contribution','greek_residual']].sum(axis=1))


def test_rejected_hedges_leave_position_unchanged():
    data, dates, schedule = fixture_market()
    result = run_backtest(data, dates, schedule, Config(initial_margin=1e8, maintenance_margin=1e7), Policy('daily'), Costs())
    assert result.daily.rejected_hedges.sum() > 0
    assert result.daily.hedge.eq(0).all()


def test_missing_data_and_unsynchronized_open_block_results():
    data, dates, schedule = fixture_market()
    broken = data.drop(data[(data.date == dates[3]) & data.contract.eq('P')].index)
    with pytest.raises(DataUnavailable):
        run_backtest(broken, dates, schedule, Config(), Policy('daily'), Costs())
    data.execution_synchronized = False
    with pytest.raises(DataUnavailable, match='Synchronized'):
        run_backtest(data, dates, schedule, Config(), Policy('daily'), Costs())
    approx = run_backtest(data, dates, schedule, Config(execution='next_settlement_approximation'), Policy('daily'), Costs())
    assert not approx.trades.empty


def test_schedule_is_past_only_and_no_overlap():
    data, dates, _ = fixture_market()
    # First eligible date followed by an exit trigger; extend enough to close.
    cfg = Config(entry_dte=30, min_dte=20, max_dte=40, exit_dte=19)
    with pytest.raises(DataUnavailable, match='Final selected'):
        construct_schedule(data, dates, cfg)
    data = data[data.instrument != 'TMF']
    assert construct_schedule(data, dates, cfg).empty


def test_normalization_duplicates_and_expiry():
    data, _, _ = fixture_market()
    with pytest.raises(ValueError, match='Duplicate'):
        normalize(pd.concat([data, data.iloc[:1]]))
    broken = data.copy()
    broken.loc[0, 'expiry'] = pd.Timestamp('2024-01-01')
    with pytest.raises(ValueError, match='after contract expiry'):
        normalize(broken)


def test_taifex_header_mapping_preserves_missing():
    header = ['Contract', 'Contract Month(Week)', 'Strike Price', 'Call/Put', 'Open', 'Settlement Price', '*Volume-Regular']
    rows = [header, ['TXO', '202502', '20000', 'Call', '-', '100', '2']]
    frame = taifex_rows(rows, pd.Timestamp('2025-01-02'), {'202502':pd.Timestamp('2025-02-19')}, 'test')
    assert frame.settlement.iloc[0] == 100
    assert pd.isna(frame.open.iloc[0])
    assert frame.volume.iloc[0] == 2
    assert frame.right.iloc[0] == 'C'


def test_kbars_no_forward_fill_or_overnight_assignment():
    stamp = pd.to_datetime(['2025-01-02 08:45', '2025-01-02 13:40', '2025-01-02 23:00', '2025-01-06 08:46'])
    bars = pd.DataFrame(dict(ts=stamp.as_unit('ns').asi8, Open=100, High=101, Low=99, Close=100, Volume=1))
    frame = shioaji_bars(bars, dict(instrument='TXO', contract='C', right='C', strike=20000, expiry='2025-02-19'), 'test')
    assert len(frame) == 2
    assert frame.mark_age_minutes.iloc[0] == 5
    assert frame.volume.iloc[0] == 2
    assert frame.settlement.isna().all()


def test_online_schedule_does_not_screen_on_future_data_completeness():
    data, dates, _ = fixture_market(periods=24)
    schedule = construct_schedule(data, dates, Config())
    assert len(schedule) == 1
    trade = schedule.iloc[0]
    assert trade.signal == dates[0]
    assert trade.entry == dates[1]
    assert (trade.expiry-trade.exit_signal).days <= 5
    assert trade.exit_signal < trade.exit < trade.expiry
    broken = data.drop(data[(data.date == dates[4]) & data.contract.eq('P')].index)
    pd.testing.assert_frame_equal(construct_schedule(broken, dates, Config()), schedule)
    with pytest.raises(DataUnavailable):
        run_backtest(broken, dates, schedule, Config(), Policy('daily'), Costs())
    assert construct_schedule(data, dates, Config(last_entry_signal='2025-01-01')).empty


def test_maintenance_breach_liquidates_next_observation():
    data, dates, schedule = fixture_market()
    for date, f in zip(dates, [20000, 20500, 20700, 22000, 21900, 21900]):
        for ix, row in data.loc[data.date.eq(date)].iterrows():
            price = (black76(f, 20000, (row.expiry-date).days/365, .2, row.right)['price']
                     if row.instrument == 'TXO' else f)
            data.loc[ix, 'close'] = price
    result = run_backtest(data, dates, schedule, Config(maintenance_margin=19_800), Policy('daily'), Costs())
    breach = result.daily.index[result.daily.maintenance_breach][0]
    assert result.daily.loc[breach+1, 'forced_exit']
    assert result.daily.loc[breach+1, 'hedge'] == 0
    forced = result.orders[result.orders.reason.eq('forced_exit')]
    assert len(forced) == 3
    assert (forced.signal_timestamp.dt.normalize() == result.daily.loc[breach, 'date']).all()
    assert (forced.execution_timestamp.dt.normalize() == result.daily.loc[breach+1, 'date']).all()
    assert result.trades.forced.all()


def test_all_policies_and_reports_consume_actual_result_objects():
    from sj_trading.gamma_scalping import POLICIES, performance
    data, dates, schedule = fixture_market()
    for policy in POLICIES:
        result = run_backtest(data, dates, schedule, Config(), policy, Costs())
        assert len(result.trades) == 1
        assert performance(result, 200000).net_pnl == pytest.approx(result.trades.net_pnl.sum())
        assert result.daily.equity.iloc[-1] == pytest.approx(200000+result.daily.net_pnl.sum())


def test_twelve_figures_and_regime_tables_on_unit_fixtures(tmp_path, monkeypatch):
    monkeypatch.setenv('MPLCONFIGDIR', str(tmp_path))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sj_trading.gamma_reporting import research_figures, regime_tables
    data, dates, schedule = fixture_market()
    result = run_backtest(data, dates, schedule, Config(), Policy('daily'), Costs())
    assert research_figures({}, pd.DataFrame()) == []
    figures = research_figures({'daily': result}, pd.DataFrame())
    assert len(figures) == 12
    for figure in figures:
        figure.canvas.draw()
        plt.close(figure)
    assert len(regime_tables({'daily': result}, data)) == 1


def test_sensitivity_reports_unexecutable_cases_without_fake_results():
    from sj_trading.gamma_scalping import sensitivity
    data, dates, _ = fixture_market(periods=24)
    table = sensitivity(data, dates, Config(), Costs())
    assert set(['capital', 'costs', 'entry_dte', 'exit_dte', 'rounding', 'slippage', 'strike_offset', 'benefit_filter']) <= set(table.parameter)
    assert 'exploratory' in set(table.status)
    assert table.loc[(table.parameter == 'strike_offset') & table.value.eq('1'), 'status'].eq('not executable').all()


def test_expired_api_identity_queries_history_when_current_catalog_is_empty():
    from types import SimpleNamespace
    from sj_trading.gamma_data import fetch_shioaji_bars
    calls = []
    def kbars(contract, **kwargs):
        calls.append((contract, kwargs))
        return {'ts': [1], 'Open': [100], 'High': [100], 'Low': [100], 'Close': [100], 'Volume': [1]}
    api = SimpleNamespace(contracts=SimpleNamespace(get=lambda code: None), kbars=kbars)
    identity = dict(contract='TMFJ6', instrument='TMF', expiry='2026-10-21', source='verified historical catalog')
    frame = fetch_shioaji_bars(api, 'TMFJ6', '2026-09-21', '2026-10-19', identity)
    assert len(frame) == 1
    assert calls[0][0].code == 'TMFJ6'
    assert calls[0][1] == dict(start='2026-09-21', end='2026-10-19')
    with pytest.raises(LookupError, match='supply verified'):
        fetch_shioaji_bars(api, 'TMFJ6', '2026-09-21', '2026-10-19')
    with pytest.raises(ValueError, match='past verified'):
        fetch_shioaji_bars(api, 'TMFJ6', '2026-09-21', '2026-10-22', identity)


def test_official_settlement_preference_preserves_observed_trade_close():
    from sj_trading.gamma_scalping import mark
    row = pd.Series(dict(close=100., settlement=105., mark_field='settlement'))
    assert mark(row) == 105
    assert row.close == 100
    row['mark_field'] = 'close'
    assert mark(row) == 100


def test_combined_futures_catalog_supplies_tmf_metadata(tmp_path):
    from sj_trading.gamma_data import load_shioaji_cache
    catalog = tmp_path / 'contracts-v2-1.7'
    catalog.mkdir()
    pd.DataFrame([dict(code='TMFJ6', root='TMF', delivery_date='2026-10-21')]).to_parquet(catalog/'TW-FUT-info.parquet')
    folder = tmp_path/'data/kbars/TAIFEX/TMFJ6/1m'
    folder.mkdir(parents=True)
    stamp = pd.Timestamp('2026-09-21 13:45').as_unit('ns').value
    pd.DataFrame([dict(ts=stamp, Open=48000, High=48000, Low=48000, Close=48000, Volume=1)]).to_parquet(folder/'2026-09-21.parquet')
    data, inventory = load_shioaji_cache(tmp_path)
    assert data.instrument.tolist() == ['TMF']
    assert inventory.loaded.all()


def test_read_only_acquisition_suppresses_auth_output_and_reuses_cache(tmp_path, monkeypatch, capfd):
    import os
    import shioaji as sj
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import iron_condor_pnl
    from sj_trading.gamma_acquisition import acquire_broker_sample
    from types import SimpleNamespace
    events = []
    class FakeAPI:
        contracts = SimpleNamespace(get=lambda code: None)
        def __init__(self, simulation):
            assert simulation
        def login(self, key, secret, subscribe_trade):
            assert not subscribe_trade
            events.append('login')
            os.write(1, b'PRIVATE_ACCOUNT_OUTPUT\n')
        def kbars(self, contract, start, end):
            events.append(contract.code)
            return {'ts':[1], 'Open':[100], 'High':[100], 'Low':[100], 'Close':[100], 'Volume':[1]}
        def logout(self):
            events.append('logout')
    monkeypatch.setattr(sj, 'Shioaji', FakeAPI)
    monkeypatch.setattr(iron_condor_pnl, '_read_env', lambda p: {'SJ_API_KEY':'unit_test', 'SJ_SEC_KEY':'unit_test'})
    identities=[dict(contract='TMFJ6',instrument='TMF',expiry='2026-10-21',source='test catalog')]
    frame = acquire_broker_sample(tmp_path/'unused.env', identities, '2026-09-21', '2026-10-19', tmp_path)
    assert events == ['login', 'TMFJ6', 'logout']
    assert frame.fetched.all()
    assert 'PRIVATE_ACCOUNT_OUTPUT' not in capfd.readouterr().out
    events.clear()
    cached = acquire_broker_sample(tmp_path/'unused.env', identities, '2026-09-21', '2026-10-19', tmp_path)
    assert not cached.fetched.any()
    assert events == []
