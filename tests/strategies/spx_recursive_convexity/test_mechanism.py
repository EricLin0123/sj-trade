import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sj_trading.strategies.spx_recursive_convexity.mechanism import deterministic_paths, simulate_path, SIMULATION_LABEL


@pytest.fixture
def config():
    config=json.loads(Path('strategies/spx_recursive_convexity/config.json').read_text())['simulation']
    return {**config,'steps':156,'paths_per_regime':2}


def test_three_generations_are_funded_from_realized_profit_and_reconcile(config):
    forwards,ivs=deterministic_paths(config)['persistent_crash']
    result=simulate_path(forwards,ivs,config)
    r=result['recycling_ledger'];c=r[r.variant=='C']
    assert c.child_generation.max()==3
    assert (c.child_spend<=c.recycling_budget+1e-8).all()
    assert (c.recycling_budget<=c.realized_parent_profit.clip(lower=0)*config['recycle_fraction']+1e-8).all()
    trades=result['trade_ledger']
    assert (trades.step>trades.signal_step).all()
    assert set(trades.price_source)=={SIMULATION_LABEL}
    assert trades[trades['product']=='option'].groupby(['variant','lot_id']).quantity.sum().eq(0).all()
    assert result['risk'].reconciliation_residual.abs().max()<1e-6
    for variant,g in trades.groupby('variant'):
        expected=result['summary'].set_index('variant').loc[variant,'net_pnl']
        assert g.cash_flow.sum()==pytest.approx(expected,abs=1e-6)


def test_harvest_cash_control_has_same_original_harvests_and_no_children(config):
    result=simulate_path(*deterministic_paths(config)['crash_reversal'],config)
    r=result['recycling_ledger']
    h=r[r.variant=='H']
    assert len(h)>0 and h.child_spend.eq(0).all() and h.child_quantity.eq(0).all()
    assert set(h.status)=={'harvest_keep_cash'}
    original=r[(r.variant=='C') & r.parent_id.str.startswith('original')]
    fields=['parent_id','activation_step','harvest_step','harvest_quantity','realized_parent_profit']
    pd.testing.assert_frame_equal(h[fields].reset_index(drop=True),original[fields].reset_index(drop=True))
    p=result['paired_comparisons'].iloc[0]
    assert p.C_minus_B==pytest.approx(p.H_minus_B+p.C_minus_H)


def test_future_path_cannot_change_prior_signals_or_fills(config):
    x,iv=deterministic_paths(config)['persistent_crash']
    changed=x.copy();changed[51:]*=1.3
    first=simulate_path(x,iv,config)['trade_ledger']
    second=simulate_path(changed,iv,config)['trade_ledger']
    columns=['variant','step','signal_step','product','quantity','execution_price','cash_flow','reason']
    pd.testing.assert_frame_equal(first[first.step<=50][columns].reset_index(drop=True),
                                  second[second.step<=50][columns].reset_index(drop=True))


def test_turning_off_activation_collapses_controls_to_b(config):
    config['activation_delta']=1.1
    result=simulate_path(*deterministic_paths(config)['persistent_rally'],config)
    values=result['summary'].set_index('variant').net_pnl
    assert values.B==pytest.approx(values.H)
    assert values.B==pytest.approx(values.C)
    assert result['recycling_ledger'].empty


def test_outward_gamma_is_measured_net_of_harvest(config):
    result=simulate_path(*deterministic_paths(config)['persistent_crash'],config)
    g=result['gamma_profiles'];c=g[g.variant=='C']
    before=c[c.label=='matched_pre_roll'];after=c[c.label=='post_roll']
    net=after.merge(before,on=['event_id','step','shock'],suffixes=('_after','_before'))
    change=net.cash_gamma_after-net.cash_gamma_before
    assert change.max()>0 and change.min()<0
    assert np.isfinite(net.option_value_after).all()


def test_child_limit_rejects_future_expense_without_resizing_budget(config):
    x,iv=deterministic_paths(config)['persistent_crash']
    baseline=simulate_path(x,iv,config)['recycling_ledger']
    first=baseline[(baseline.variant=='C') & (baseline.status=='child_filled')].iloc[0]
    # Preserve all observations through sizing, then make its next fill expensive.
    iv=iv.copy();iv[int(first.harvest_step)+1]=2.0
    result=simulate_path(x,iv,config)
    row=result['recycling_ledger'].query("variant == 'C'").iloc[0]
    assert row.child_quantity==first.child_quantity
    assert row.status=='child_limit_or_budget_rejected'
    assert row.child_spend==0
    assert row.recycling_budget==pytest.approx(first.recycling_budget)
