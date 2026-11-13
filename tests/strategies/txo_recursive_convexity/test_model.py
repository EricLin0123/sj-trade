import math

import pytest

from sj_trading.strategies.txo_recursive_convexity.model import black76, hedge_target, implied_vol, payoff


@pytest.mark.parametrize('right', ['call', 'put'])
@pytest.mark.parametrize('forward,strike', [(100, 100), (95, 110), (120, 100)])
def test_price_iv_and_finite_differences(right, forward, strike):
    t, vol, r, h = .1, .35, .02, .005
    g = black76(forward, strike, t, vol, right, r)
    up = black76(forward + h, strike, t, vol, right, r).price
    down = black76(forward - h, strike, t, vol, right, r).price
    assert g.delta == pytest.approx((up - down) / (2 * h), abs=1e-7)
    assert g.gamma == pytest.approx((up + down - 2 * g.price) / h ** 2, abs=1e-7)
    assert implied_vol(g.price, forward, strike, t, right, r) == pytest.approx(vol, abs=1e-6)
    dt = 1e-6
    assert g.theta == pytest.approx((black76(forward, strike, t-dt, vol, right, r).price -
                                      black76(forward, strike, t+dt, vol, right, r).price)/(2*dt), rel=1e-6)


def test_parity_bounds_and_expiry():
    c = black76(100, 105, .2, .3, 'call', .02)
    p = black76(100, 105, .2, .3, 'put', .02)
    assert c.price - p.price == pytest.approx(math.exp(-.02*.2) * -5)
    assert c.delta - p.delta == pytest.approx(math.exp(-.02*.2))
    assert c.gamma == p.gamma
    assert implied_vol(100, 100, 105, .2, 'call') is None
    assert implied_vol(0, 100, 105, .2, 'call') is None
    assert implied_vol(3, 120, 100, .2, 'call') is None
    assert payoff(23000, 22000, 'call') == 1000
    assert payoff(21000, 22000, 'put') == 1000
    assert black76(21000, 22000, 0, .2, 'put').price == 1000
    with pytest.raises(ValueError):
        payoff(100, 100, 'P')


def test_integer_hedge_granularity():
    assert hedge_target(.62, 50, 50) == -1
    assert hedge_target(.62, 50, 10) == -3
    assert hedge_target(.62, 50, 10, True) == pytest.approx(-3.1)
    assert hedge_target(.2, 50, 50) == 0
