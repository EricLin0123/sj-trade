"""Checks for fill direction, temporal leakage, and hindsight optimization."""
from math import erf, sqrt

import numpy as np
import pandas as pd

from sj_trading.strategies.txo_iv_crush.short_iv_backtest import (
    Panel, asof_book, best_pair, fit_iv, normal_cdf, option_price, pnl_for_pair,
)


def test_alignment_rejects_future_stale_and_latest_invalid_quotes():
    raw = pd.DataFrame(dict(time=pd.to_datetime(['2026-11-06 09:00:10', '2026-11-06 09:00:20']),
                            bid_price=[100,0], ask_price=[102,0], bid_volume=[1,0], ask_volume=[1,0]))
    target = pd.to_datetime(['2026-11-06 09:00:09','2026-11-06 09:00:15',
                             '2026-11-06 09:00:19','2026-11-06 09:00:21'])
    _, valid = asof_book(raw,target,5)
    assert valid.tolist() == [False,True,False,False]


def test_iv_roundtrip_and_normal_cdf_accuracy():
    x=np.array([-5.,-2.,0.,1.,4.])
    exact=np.array([(1+erf(float(z)/sqrt(2)))/2 for z in x])
    assert np.max(abs(normal_cdf(x)-exact)) < 8e-8
    f=np.array([38000.,40000.,42000.]);t=np.full(3,12/365);vol=np.array([.5,.6,.7])
    for right in ['C','P']:
        p=option_price(f,40000,t,vol,right)
        assert np.allclose(fit_iv(f,40000,t,p,right),vol,atol=1e-8)


def make_panel(day,entry,close,hedges,books):
    count=len(entry);zeros=np.zeros(count)
    return Panel(pd.date_range(day,periods=count,freq='s'),{'TMFK6':np.asarray(books,float)},
                 np.asarray(entry,float),np.asarray(close,float),zeros,zeros,zeros,zeros,
                 np.asarray(hedges,float),{},zeros,np.asarray(close,float))


def test_optimizer_matches_bruteforce_and_respects_hedge_exit_depth():
    e=make_panel('2026-11-06', [100,40,-100], [0,0,0], [0,1,-2],
                 [[10,11,5,5,0]]*3)
    x=make_panel('2026-11-09',[0,0,0],[80,90,120],[0,0,0],
                 [[20,21,1,1,0],[22,23,2,2,0],[30,31,1,1,0]])
    result=best_pair(e,x,2)
    brute=np.array([[pnl_for_pair(e,i,x,j,2) for j in range(3)] for i in range(3)])
    assert result['pnl'] == np.nanmax(brute)
    assert result['pnl'] == pnl_for_pair(e,result['entry_index'],x,result['exit_index'],2)
    assert np.isnan(brute[2,0])  # covering two short futures requires ask depth >= 2


def test_unchanged_books_lose_both_spreads_and_fees():
    # One option bought at 12 and liquidated at 10, x50 multiplier; no hedge.
    e=make_panel('2026-11-06',[600+30],[0],[0],[[100,101,1,1,0]])
    x=make_panel('2026-11-09',[0],[500],[0],[[100,101,1,1,0]])
    assert pnl_for_pair(e,0,x,0,1) == -160
