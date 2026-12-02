import json
from pathlib import Path

import pandas as pd
import pytest

from sj_trading.strategies.txo_recursive_convexity.book import expiration_geometry, recycle_budget
from sj_trading.strategies.txo_recursive_convexity.data import group_seconds, taiwan_time
from sj_trading.strategies.txo_recursive_convexity.engine import FuturesAccount, State, daily_nav, execution_price, harvest, start_entry
from sj_trading.strategies.txo_recursive_convexity.surface import Smile
import numpy as np


@pytest.fixture
def config():
    return json.loads(Path('strategies/txo_recursive_convexity/config.json').read_text())


def test_futures_reversal_realizes_path_variation():
    # A positive gamma option's delta goes negative on down move: buy low,
    # then sell on reversal. Inventory, never future target, owns each move.
    account = FuturesAccount()
    assert account.trade(1, 90, 50) == 0
    assert account.unrealized(100, 50) == 500
    assert account.trade(-1, 100, 50) == 500
    assert account.quantity == 0 and account.realized == 500
    account.trade(-2, 100, 50)
    assert account.trade(3, 90, 50) == 1000
    assert account.quantity == 1 and account.basis == 90


def test_geometry(config):
    legs = [dict(strike=100, right=r, quantity=-1) for r in ('call', 'put')]
    legs += [dict(strike=80, right='put', quantity=3), dict(strike=120, right='call', quantity=4)]
    frame, geometry = expiration_geometry(legs, 100, 10, 50)
    assert geometry['central_carry'] == 500
    assert geometry['left_shoulder_min'] == -500
    assert geometry['right_shoulder_min'] == -500
    assert geometry['far_left_slope'] == -100
    assert geometry['far_right_slope'] == 150
    assert frame.iloc[0].pnl > 0 and frame.iloc[-1].pnl > 0


def test_cash_reconciliation_and_slippage(config):
    config['adverse_ticks'] = 2
    config['cost_per_contract']['TXO'] = 3
    state = State('B', 'book', config)
    time = taiwan_time('2020-01-02 09:15:01')
    lot = dict(lot_id='long', quantity=0, strike=100, right='call', entry_iv=.2, component='original_call', generation=0)
    state.lots.append(lot)
    state.option_fill(lot, 2, dict(timestamp=time, price=10), 'entry')
    state.option_fill(lot, -1, dict(timestamp=time+pd.Timedelta(minutes=1), price=20), 'exit')
    state.hedge_fill(-1, dict(timestamp=time, price=100), 'delta_hedge')
    state.hedge_fill(1, dict(timestamp=time, price=90), 'close')
    daily_nav(state, '2020-01-02', time, 100, 90, time+pd.Timedelta(days=20), None, {(100., 'call'):15})
    assert state.nav[-1]['reconciliation_residual'] == pytest.approx(0)
    state.option_fill(lot, -1, dict(timestamp=time, price=30), 'exit')
    daily_nav(state, '2020-01-02', time, 100, 90, time+pd.Timedelta(days=20), None, {})
    assert state.nav[-1]['nav'] == state.cash
    assert all(t['price_source'] == 'subsequent_actual_trade' for t in state.trades)
    assert state.slippage < 0
    config['premium_slippage'] = .05
    assert execution_price(100, 1, 'TXO', config)[0] == 105


def test_pending_event_not_inventory(config):
    state = State('A', 'book', config)
    t = taiwan_time('2020-01-02 09:15:00')
    state.schedule(t+pd.Timedelta(seconds=3), lambda: setattr(state, 'cash', 123))
    state.advance(t+pd.Timedelta(seconds=2))
    assert state.cash == 0
    state.advance(t+pd.Timedelta(seconds=3))
    assert state.cash == 123


def seconds(t, strike, right, prices):
    return group_seconds(pd.DataFrame(dict(timestamp=[t+pd.Timedelta(seconds=i+1) for i in range(len(prices))],
        strike=[strike]*len(prices), right=[right]*len(prices), price=prices, volume=[20]*len(prices),
        contract_date=['202002']*len(prices), _source_file=['fixture']*len(prices), _finmind_source_row=list(range(len(prices))))))


def test_partial_package_and_unwind(config):
    t = taiwan_time('2020-01-02 09:15:00')
    legs = [dict(strike=100, right='call', quantity=-1, component='body_call', generation=0, entry_iv=.2),
            dict(strike=100, right='put', quantity=-1, component='body_put', generation=0, entry_iv=.2)]
    chain = {(100, 'call'): seconds(t, 100, 'call', [10, 11])}
    state = State('A', 'book', config)
    assert start_entry(state, legs, chain, t)[0] is False
    assert not state.lots
    config['execution_mode'] = 'sequential_with_unwind'
    state = State('A', 'book', config)
    assert start_entry(state, legs, chain, t)[0] is True
    state.advance(t+pd.Timedelta(seconds=1))
    assert state.lots[0]['quantity'] == -1
    state.advance(t+pd.Timedelta(seconds=300))
    assert state.failed_entry


def test_recursive_genealogy_budget_and_no_borrow(config):
    t = taiwan_time('2020-01-02 09:15:00')
    expiry = t+pd.Timedelta(days=20)
    state = State('C', 'book', config)
    parent = dict(lot_id='parent', quantity=0, strike=100, right='call', entry_iv=.3,
                  component='original_call', generation=0, pending=False, activated=False, contract_date='202002')
    state.lots.append(parent)
    state.option_fill(parent, 4, dict(timestamp=t-pd.Timedelta(days=1), price=2), 'entry')
    chain = {(100, 'call'): seconds(t, 100, 'call', [20, 21, 22]),
             (120, 'call'): seconds(t, 120, 'call', [1, 1, 1])}
    options = pd.concat(list(chain.values()), ignore_index=True)
    # Already observed child price at activation, not a future signal input.
    options = pd.concat([options, seconds(t-pd.Timedelta(seconds=2),120,'call',[1])], ignore_index=True)
    forward = group_seconds(pd.DataFrame(dict(timestamp=[t], price=[110], volume=[20], contract_date=['202002'],
            _source_file=['fixture'], _finmind_source_row=[0])))
    smile = Smile(t, 110, np.array([.3, 0, 0]), -.3, .3, 10, t, 0)
    harvest(state, parent, t, .7, chain, options, forward, expiry, smile)
    state.advance(t+pd.Timedelta(seconds=4))
    record = state.recycling[0]
    assert record['parent_id'] == 'parent'
    assert record['realized_pnl'] > 0
    assert record['child_spend'] <= record['recycling_budget'] == pytest.approx(record['realized_pnl']*.5)
    assert record['child_quantity'] >= 1
    assert state.lots[-1]['parent_id'] == 'parent'
    assert state.lots[-1]['generation'] == 1
    assert state.trades[-1]['timestamp'] > state.trades[-1]['signal_timestamp']
    assert recycle_budget(-10, .5) == 0
    assert recycle_budget(100, .5) == 50


def test_event_clock_inserts_child_event_before_next_grid(config):
    from sj_trading.strategies.txo_recursive_convexity.engine import event_clock
    t = taiwan_time('2020-01-02 09:15:00')
    state = State('C', 'book', config)
    seen = []
    state.schedule(t+pd.Timedelta(seconds=2), lambda: state.schedule(
        t+pd.Timedelta(seconds=3), lambda: seen.append('child')))
    clock = []
    for timestamp in event_clock({t, t+pd.Timedelta(minutes=5)}, [state], t+pd.Timedelta(minutes=5)):
        clock.append(timestamp)
        state.advance(timestamp)
    assert [int((x-t).total_seconds()) for x in clock] == [0, 2, 3, 300]
    assert seen == ['child']


def test_missing_daily_marks_remain_missing(config):
    state=State('A','missing',config)
    t=taiwan_time('2020-01-02 09:15:00')
    lot=dict(lot_id='call',quantity=0,strike=100.,right='call',entry_iv=.3,component='original_call',generation=0)
    state.lots.append(lot)
    state.option_fill(lot,1,dict(timestamp=t,price=10.),'entry')
    daily_nav(state,'2020-01-02',t,None,None,t+pd.Timedelta(days=25),None,{})
    assert pd.isna(state.nav[-1]['nav'])
    assert pd.isna(state.nav[-1]['option_value'])
    assert state.nav[-1]['missing_marks']==1
    assert state.cash==-500 and lot['quantity']==1


def test_harvest_control_keeps_cash_even_when_child_is_affordable(config):
    t=taiwan_time('2020-01-02 09:15:00')
    state=State('H','control',config)
    parent=dict(lot_id='original',quantity=0,strike=100,right='call',entry_iv=.3,
                component='original_call',generation=0,pending=False,activated=False,contract_date='202002')
    state.lots.append(parent)
    state.option_fill(parent,4,dict(timestamp=t-pd.Timedelta(days=1),price=2),'entry')
    chain={(100,'call'):seconds(t,100,'call',[20,20]),(120,'call'):seconds(t,120,'call',[1,1])}
    options=pd.concat(list(chain.values()),ignore_index=True)
    forwards=group_seconds(pd.DataFrame(dict(timestamp=[t],price=[110],volume=[100],contract_date=['202002'],
                 _source_file=['fixture'],_finmind_source_row=[0])))
    smile=Smile(t,110,np.array([.3,0,0]),-.3,.3,10,t,0)
    harvest(state,parent,t,.7,chain,options,forwards,t+pd.Timedelta(days=20),smile)
    state.advance(t+pd.Timedelta(seconds=4))
    assert len(state.lots)==1 and parent['quantity']==2
    record=state.recycling[0]
    assert record['realized_pnl']>0 and record['recycling_budget']==0 and record['child_spend']==0
    assert record['status']=='harvest_keep_cash'
    assert all(row['reason']!='recycle_child' for row in state.trades)
