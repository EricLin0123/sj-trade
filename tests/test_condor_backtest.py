from pathlib import Path

import numpy as np
import pytest

from sj_trading.condor_backtest import Parameters, expiry_payoff, run_backtest


def test_payoff_plateau_and_bounded_wings():
    strikes = [18000, 20000, 23500, 25500]
    points = np.array([0, 18000, 19000, 20000, 21750, 23500, 24500, 25500, 100000])
    np.testing.assert_allclose(expiry_payoff(points, strikes), [-2000, -2000, -1000, 0, 0, 0, -1000, -2000, -2000])


def test_cached_backtest_dates_widths_and_accounting():
    d = run_backtest(Parameters(), Path('data/iron_condor_backtest'))
    assert len(d) == 12
    assert d.status.eq('included').all()
    assert (d.expiry-d.entry).dt.days.eq(30).all()
    assert (d.short_call-d.short_put).eq(3500).all()
    assert (d.short_put-d.long_put).eq(2000).all()
    assert (d.long_call-d.short_call).eq(2000).all()
    assert d.net_pnl_ntd.between(-d.max_loss_ntd, d.max_profit_ntd).all()
    np.testing.assert_allclose(d.gross_pnl_ntd, (d.credit_points+d.expiry_payoff_points)*50)
    assert d.gross_pnl_ntd.sum() == pytest.approx(-21440)


def test_costs_reduce_results():
    d = run_backtest(Parameters(slippage_per_leg=1, commission_per_leg_ntd=20), Path('data/iron_condor_backtest'))
    np.testing.assert_allclose(d.gross_pnl_ntd-d.net_pnl_ntd, 280)


def test_missing_cache_does_not_fabricate_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_backtest(Parameters(), tmp_path)
