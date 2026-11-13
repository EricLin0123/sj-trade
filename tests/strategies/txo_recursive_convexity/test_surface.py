import numpy as np
import pandas as pd
import pytest

from sj_trading.strategies.txo_recursive_convexity.data import group_seconds, taiwan_time
from sj_trading.strategies.txo_recursive_convexity.model import black76
from sj_trading.strategies.txo_recursive_convexity.surface import fit_surface, year_fraction


def test_surface_causality_and_failed_observations():
    signal = taiwan_time('2020-01-02 09:15:00')
    expiry = signal + pd.Timedelta(days=25)
    t = year_fraction(expiry, signal)
    rows=[]
    for k in [85, 90, 95, 100, 105, 110, 115]:
        right='put' if k<100 else 'call'
        rows.append(dict(timestamp=signal-pd.Timedelta(seconds=10), strike=k, right=right,
                         price=black76(100,k,t,.3,right).price))
    options=pd.DataFrame(rows)
    forwards=pd.DataFrame(dict(timestamp=[signal-pd.Timedelta(seconds=10)],price=[100]))
    config=dict(surface_lookback_minutes=15, forward_max_age_seconds=60, surface_max_log_moneyness=.25,
                surface_min_observations=6,rate=0)
    first=fit_surface(options,forwards,signal,expiry,config)
    assert first is not None
    assert first.iv(105,100)==pytest.approx(.3,abs=1e-4)
    future=options.copy(); future['timestamp']=signal+pd.Timedelta(seconds=1);future['price']=99
    second=fit_surface(pd.concat([options,future]),forwards,signal,expiry,config)
    assert np.allclose(first.coefficients,second.coefficients)
    assert first.oldest_observation <= first.timestamp <= signal
    assert fit_surface(options,forwards,signal+pd.Timedelta(minutes=16),expiry,config) is None
    options['price']=200
    assert fit_surface(options,forwards,signal,expiry,config) is None
