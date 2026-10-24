from pathlib import Path

import numpy as np
import pytest

from sj_trading.condor_backtest import expiry_payoff
from sj_trading.normalized_condor import NormalizedParameters, option_quotes, select_strikes, strike_targets


def test_original_geometry_scales_with_index():
    p = NormalizedParameters()
    np.testing.assert_allclose(strike_targets(46380, p), p.reference_strikes)
    np.testing.assert_allclose(strike_targets(23190, p), np.array(p.reference_strikes)/2)


def test_strike_selection_preserves_asymmetry_and_bounds_rounding():
    p = NormalizedParameters()
    q = {(k, r): 1.0 for k, r in zip(p.reference_strikes, ('Put', 'Put', 'Call', 'Call'))}
    assert select_strikes(q, 46380, p) == list(p.reference_strikes)
    assert select_strikes(q, 23000, p) is None


def test_parse_settlement_not_last_trade_or_bid():
    header = ['Contract', 'Contract Month(Week)', 'Strike Price', 'Call/Put', 'Settlement Price', 'LastTraded Price']
    rows = [header, ['TXO', '202501', '22000', 'Put', '100', '300'], ['TXO', '202501', '23000', 'Put', '-', '200']]
    assert option_quotes(rows, '202501') == {(22000, 'Put'): 100}
    # Report schema with the additional contract-date column.
    rows = [header[:2]+['Contract Date']+header[2:], ['TXO', '202501', '20250115', '22000', 'Put', '100', '300']]
    assert option_quotes(rows, '202501') == {(22000, 'Put'): 100}


def test_unequal_wing_tail_losses():
    np.testing.assert_allclose(expiry_payoff(np.array([0, 21500, 100000]), [20000, 21000, 23000, 24500]), [-1000, 0, -1500])


def test_bad_reference_rejected():
    with pytest.raises(ValueError):
        NormalizedParameters(reference_strikes=(20000, 19000, 23000, 24000)).validate()


def test_normalized_cached_accounting_and_risk_sizing():
    from sj_trading.normalized_condor import run_normalized
    p = NormalizedParameters()
    d = run_normalized(p, Path('data/iron_condor_backtest'))
    assert len(d) == 12 and d.status.eq('included').all()
    assert d.actual_days.between(40, 47).all()
    assert (d.actual_days == 40).sum() == 11
    assert d.net_pnl_ntd.sum() == pytest.approx(-49945)
    assert d.net_pnl_ntd.gt(0).sum() == 5
    put_liability = np.minimum(np.maximum(d.short_put-d.settlement, 0), d.short_put-d.long_put)
    call_liability = np.minimum(np.maximum(d.settlement-d.short_call, 0), d.long_call-d.short_call)
    np.testing.assert_allclose(d.gross_pnl_ntd, (d.credit_points-put_liability-call_liability)*50)
    assert d.net_pnl_ntd.between(-d.max_loss_ntd, d.max_profit_ntd).all()
    np.testing.assert_allclose(d.risk_equivalent_lots*d.max_loss_ntd, p.risk_budget_ntd)
    assert (d.executable_max_loss_ntd <= p.risk_budget_ntd).all()
    assert ((d.executable_lots+1)*d.max_loss_ntd > p.risk_budget_ntd).all()
    assert d.filter(regex='_error_pct$').abs().max().max() <= p.max_strike_error_pct


def test_normalized_missing_cache_fails_loudly(tmp_path):
    from sj_trading.normalized_condor import run_normalized
    with pytest.raises(FileNotFoundError):
        run_normalized(NormalizedParameters(), tmp_path)


def test_scaled_slippage_costs():
    from sj_trading.normalized_condor import run_normalized
    d = run_normalized(NormalizedParameters(slippage_bps_per_leg=1, commission_per_leg_ntd=20), Path('data/iron_condor_backtest'))
    np.testing.assert_allclose(d.costs_ntd, 4*(d.anchor/10000*50+20))


def test_exact_date_policy_skips_closed_session():
    from sj_trading.normalized_condor import run_normalized
    d = run_normalized(NormalizedParameters(holiday_lookback_days=0), Path('data/iron_condor_backtest'))
    assert len(d) == 12
    assert d.status.eq('included').sum() == 11
    skipped = d.loc[d.status.eq('skipped')]
    assert skipped.net_pnl_ntd.isna().all()
    assert skipped.expiry.dt.strftime('%Y-%m-%d').tolist() == ['2025-11-19']


def test_missing_option_marks_are_skipped_not_filled(monkeypatch):
    import sj_trading.normalized_condor as module
    monkeypatch.setattr(module, 'option_quotes', lambda rows, contract: {})
    d = module.run_normalized(NormalizedParameters(), Path('data/iron_condor_backtest'))
    assert len(d) == 12
    assert d.status.eq('skipped').all()
    assert d.reason.eq('No complete ordered strikes within rounding tolerance').all()
    assert 'net_pnl_ntd' not in d
