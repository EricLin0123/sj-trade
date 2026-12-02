"""Historical quote-based TXO case study, with explicit hindsight time optimization."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sj_trading.strategies.txo_iv_crush.short_iv_history import CODES, DATES

MULTIPLIER = 50.0
FUTURES_MULTIPLIER = 10.0
RATE = 0.02
FEE = 30.0
EXPIRIES = {'K': '2026-11-18 13:30', 'W': '2026-11-18 13:30',
            'L': '2026-12-16 13:30', 'X': '2026-12-16 13:30'}
STRATEGIES = {
    'Short straddle': [('TXO40000K6', -1), ('TXO40000W6', -1)],
    'Iron butterfly': [('TXO40000K6', -1), ('TXO40000W6', -1),
                       ('TXO41000K6', 1), ('TXO39000W6', 1)],
    'Iron condor': [('TXO42000K6', -1), ('TXO38000W6', -1),
                    ('TXO43000K6', 1), ('TXO37000W6', 1)],
    'Long calendar': [('TXO40000K6', -1), ('TXO40000W6', -1),
                      ('TXO40000L6', 1), ('TXO40000X6', 1)],
    'Reverse calendar': [('TXO40000K6', 1), ('TXO40000W6', 1),
                         ('TXO40000L6', -1), ('TXO40000X6', -1)],
}


def normal_cdf(x: np.ndarray) -> np.ndarray:
    """Vector normal CDF; max absolute approximation error below 7.5e-8."""
    z = np.abs(x)
    t = 1 / (1 + .2316419 * z)
    tail = np.exp(-z*z/2) / np.sqrt(2*np.pi) * t * (
        .319381530 + t*(-.356563782 + t*(1.781477937 + t*(-1.821255978 + t*1.330274429))))
    return np.where(x >= 0, 1-tail, tail)


def option_price(f: np.ndarray, k: float, t: np.ndarray,
                 iv: np.ndarray, right: str) -> np.ndarray:
    """Black-76 values used only for Greeks/attribution, never historical fills."""
    d1 = (np.log(f/k) + iv*iv*t/2) / (iv*np.sqrt(t))
    d2 = d1 - iv*np.sqrt(t)
    if right == 'C':
        return np.exp(-RATE*t) * (f*normal_cdf(d1)-k*normal_cdf(d2))
    return np.exp(-RATE*t) * (k*normal_cdf(-d2)-f*normal_cdf(-d1))


def fit_iv(f: np.ndarray, k: float, t: np.ndarray,
           mid: np.ndarray, right: str) -> np.ndarray:
    lo = np.full_like(f, .0001, dtype=float)
    hi = np.full_like(f, 3.0, dtype=float)
    valid = (t > 0) & (mid > option_price(f, k, t, lo, right)) & (mid < option_price(f, k, t, hi, right))
    for _ in range(45):
        guess = (lo+hi)/2
        higher = option_price(f, k, t, guess, right) < mid
        lo = np.where(higher, guess, lo)
        hi = np.where(higher, hi, guess)
    return np.where(valid, (lo+hi)/2, np.nan)


def identity(code: str) -> tuple[float, str, pd.Timestamp, str]:
    letter = code[-2]
    return float(code[3:-2]), 'C' if letter in ['K', 'L'] else 'P', pd.Timestamp(EXPIRIES[letter]), 'TXFL6' if letter in ['L', 'X'] else 'TXFK6'


def load_ticks(cache: Path) -> dict[str, pd.DataFrame]:
    """Keep invalid observations too: they invalidate earlier valid books."""
    result = {}
    for code in CODES:
        chunks = [pd.read_parquet(cache / f'{code}_{day}.parquet') for day in DATES]
        frame = pd.concat(chunks, ignore_index=True)
        frame['time'] = pd.to_datetime(frame.ts, unit='ns')
        frame = frame.sort_values('time', kind='stable').drop_duplicates('time', keep='last')
        # Drop repeated identical books, but NOT the latest repeated observation's
        # timestamp: freshness is defined by the most recent recorded tick.
        result[code] = frame[['time', 'bid_price', 'ask_price', 'bid_volume', 'ask_volume']].reset_index(drop=True)
    return result


def asof_book(frame: pd.DataFrame, times: pd.DatetimeIndex,
              max_age_seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """Backward-only alignment; no forward fill beyond explicit age tolerance."""
    raw_t = frame.time.to_numpy(dtype='datetime64[ns]').astype('int64')
    target = times.to_numpy(dtype='datetime64[ns]').astype('int64')
    idx = np.searchsorted(raw_t, target, side='right')-1
    if not len(frame):
        return np.full((len(times), 5), np.nan), np.zeros(len(times), dtype=bool)
    safe = np.maximum(idx, 0)
    arr = frame[['bid_price', 'ask_price', 'bid_volume', 'ask_volume']].to_numpy(dtype=float)[safe]
    ages = (target-raw_t[safe])/1e9
    valid = (idx >= 0) & (ages >= 0) & (ages <= max_age_seconds) & (arr[:,0] > 0) & (arr[:,1] >= arr[:,0]) & (arr[:,2] >= 1) & (arr[:,3] >= 1)
    return np.column_stack([arr, ages]), valid


@dataclass
class Panel:
    times: pd.DatetimeIndex
    books: dict[str, np.ndarray]
    entry: np.ndarray
    exit: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    hedge: np.ndarray
    ivs: dict[str, np.ndarray]
    option_entry: np.ndarray
    option_exit: np.ndarray


def build_panel(ticks: dict[str, pd.DataFrame], legs: list[tuple[str, int]],
                start: str, end: str, option_age: float = 60,
                future_age: float = 5, include_night: bool = True) -> Panel:
    required = list(dict.fromkeys([c for c,q in legs] + ['TMFK6', 'TXFK6'] +
                    (['TXFL6'] if any(c[-2] in ['L', 'X'] for c,q in legs) else [])))
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    events = []
    for code in required:
        ts = ticks[code].time
        events.append(ts[(ts >= begin) & (ts <= finish)].to_numpy(dtype='datetime64[ns]'))
    times = pd.DatetimeIndex(np.unique(np.concatenate(events)))
    if not include_night:
        times = times[(times.hour*60+times.minute >= 525) & (times.hour*60+times.minute <= 825)]
    books = {}; good = np.ones(len(times), dtype=bool)
    for code in required:
        # Sparse far-future trade observations use the same tolerance as options;
        # front/micro futures must be within 5 seconds.
        age = option_age if code.startswith('TXO') or code == 'TXFL6' else future_age
        books[code], ok = asof_book(ticks[code], times, age)
        good &= ok
    times = times[good]
    books = {code: b[good] for code,b in books.items()}
    size = len(times)
    entry = np.zeros(size); close = np.zeros(size)
    delta = np.zeros(size); gamma = np.zeros(size); vega = np.zeros(size); theta = np.zeros(size)
    ivs = {}
    for code,q in legs:
        k,right,expiry,forward = identity(code)
        b = books[code]; mid = (b[:,0]+b[:,1])/2
        f = books[forward][:,:2].mean(axis=1)
        t = (expiry-times).total_seconds().to_numpy()/(365*86400)
        iv = fit_iv(f,k,t,mid,right); ivs[code] = iv
        d1 = (np.log(f/k)+iv*iv*t/2)/(iv*np.sqrt(t))
        disc = np.exp(-RATE*t); density = np.exp(-d1*d1/2)/np.sqrt(2*np.pi)
        delta += q*MULTIPLIER*disc*(normal_cdf(d1) if right=='C' else normal_cdf(d1)-1)
        gamma += q*MULTIPLIER*disc*density/(f*iv*np.sqrt(t))
        vega += q*MULTIPLIER*disc*f*density*np.sqrt(t)*.01
        theta += q*MULTIPLIER*(option_price(f,k,t-1/365,iv,right)-mid)
        entry += q*b[:,1 if q>0 else 0]*MULTIPLIER
        close += q*b[:,0 if q>0 else 1]*MULTIPLIER
    hedge = np.rint(-delta/FUTURES_MULTIPLIER)
    # Fixed hedge per entry, not rebalanced after entry; exits evaluated by hedge group.
    hedge_price = np.where(hedge >= 0, books['TMFK6'][:,1], books['TMFK6'][:,0])
    all_entry = entry+hedge*FUTURES_MULTIPLIER*hedge_price+FEE*(len(legs)+abs(hedge))
    fits = np.isfinite(delta) & np.isfinite(vega)
    fits &= (books['TMFK6'][:,2] >= np.maximum(-hedge,0)) & (books['TMFK6'][:,3] >= np.maximum(hedge,0))
    all_entry = np.where(fits, all_entry, np.nan)
    return Panel(times, books, all_entry, close, delta, gamma, vega, theta, hedge, ivs, entry, close)


def best_pair(entry: Panel, exit: Panel, nlegs: int) -> dict | None:
    """Global optimum on recorded event times; all entry times precede all exits."""
    if not len(entry.times) or not len(exit.times):
        return None
    best = None
    for hedge in np.unique(entry.hedge[np.isfinite(entry.entry)]):
        entries = np.flatnonzero((entry.hedge==hedge) & np.isfinite(entry.entry))
        if not len(entries):
            continue
        b = exit.books['TMFK6']
        liquidation = exit.option_exit+hedge*FUTURES_MULTIPLIER*b[:,0 if hedge>=0 else 1]-FEE*(nlegs+abs(hedge))
        depth = b[:,2 if hedge>=0 else 3] >= abs(hedge)
        liquidation = np.where(depth, liquidation, np.nan)
        if not np.isfinite(liquidation).any():
            continue
        ei = entries[np.argmin(entry.entry[entries])]; xi = int(np.nanargmax(liquidation))
        pnl = liquidation[xi]-entry.entry[ei]
        if best is None or pnl > best['pnl']:
            best = dict(entry_index=int(ei), exit_index=xi, pnl=float(pnl), hedge=int(hedge))
    return best


def pnl_for_pair(entry: Panel, ei: int, exit: Panel, xi: int, nlegs: int) -> float:
    hedge = entry.hedge[ei]
    b = exit.books['TMFK6'][xi]
    if not np.isfinite(entry.entry[ei]) or b[2 if hedge>=0 else 3] < abs(hedge):
        return np.nan
    liquidation = exit.option_exit[xi]+hedge*FUTURES_MULTIPLIER*b[0 if hedge>=0 else 1]-FEE*(nlegs+abs(hedge))
    return float(liquidation-entry.entry[ei])


def margin_estimate(name: str, panel: Panel, idx: int,
                    legs: list[tuple[str,int]]) -> tuple[float,float]:
    """Conservative published-rule estimate, gross hedge margin, no credit deduction."""
    shorts = [(c,q) for c,q in legs if q<0]
    margins=[]; premiums=[]
    for code,q in shorts:
        k,right,expiry,forward = identity(code)
        f = panel.books[forward][idx,:2].mean()
        premium = panel.books[code][idx,1]*MULTIPLIER
        otm = max(k-f,0) if right=='C' else max(f-k,0)
        premiums.append(premium); margins.append(premium+max(187000-otm*MULTIPLIER,94000))
    if name in ['Short straddle','Reverse calendar']:
        j=int(np.argmax(margins)); options=max(margins)+premiums[1-j]+18800
    elif name in ['Iron butterfly','Iron condor']:
        options=sum(abs(identity(code)[0]-identity(next(c for c,q in legs if q>0 and identity(c)[1]==identity(code)[1]))[0])*MULTIPLIER for code,q in shorts)
    else:
        options=0
        for code,q in shorts:
            long=next(c for c,q in legs if q>0 and identity(c)[1]==identity(code)[1])
            difference=abs(panel.books[long][idx,:2].mean()-panel.books[code][idx,:2].mean())
            options += max(519000*.1,2*difference*MULTIPLIER)*1.35
    margin=options+abs(panel.hedge[idx])*35050
    capital=margin+max(panel.option_entry[idx],0)+FEE*(len(legs)+abs(panel.hedge[idx]))
    return margin,capital


def attribution(entry: Panel, ei: int, exit: Panel, xi: int,
                legs: list[tuple[str,int]]) -> tuple[dict, list[dict]]:
    """Exact sequential midpoint bridge plus execution costs; residual is not pure VIX."""
    move=0.; time=0.; vol=0.; crossing=0.; ledger=[]
    for code,q in legs:
        k,right,expiry,forward=identity(code)
        eb=entry.books[code][ei]; xb=exit.books[code][xi]
        em=eb[:2].mean(); xm=xb[:2].mean()
        ef=entry.books[forward][ei,:2].mean(); xf=exit.books[forward][xi,:2].mean()
        et=(expiry-entry.times[ei]).total_seconds()/(365*86400)
        xt=(expiry-exit.times[xi]).total_seconds()/(365*86400)
        iv=entry.ivs[code][ei]
        moved=float(option_price(np.array([xf]),k,np.array([et]),np.array([iv]),right)[0])
        aged=float(option_price(np.array([xf]),k,np.array([xt]),np.array([iv]),right)[0])
        move+=q*(moved-em)*MULTIPLIER
        time+=q*(aged-moved)*MULTIPLIER
        vol+=q*(xm-aged)*MULTIPLIER
        crossing-=abs(q)*((eb[1]-eb[0])+(xb[1]-xb[0]))/2*MULTIPLIER
        ledger.append(dict(code=code,quantity=q,entry_bid=eb[0],entry_ask=eb[1],entry_age_seconds=eb[4],exit_bid=xb[0],exit_ask=xb[1],exit_age_seconds=xb[4],entry_IV_pct=iv*100,exit_IV_pct=exit.ivs[code][xi]*100,leg_pnl=q*((xb[0] if q>0 else xb[1])-(eb[1] if q>0 else eb[0]))*MULTIPLIER-2*FEE))
    hedge=entry.hedge[ei]; eb=entry.books['TMFK6'][ei]; xb=exit.books['TMFK6'][xi]
    hedge_mid=hedge*10*(xb[:2].mean()-eb[:2].mean())
    hedge_cross=-abs(hedge)*10*((eb[1]-eb[0])+(xb[1]-xb[0]))/2
    fees=-2*FEE*(len(legs)+abs(hedge))
    bridge=dict(index_move=move,elapsed_time=time,IV_and_quote_residual=vol,
                option_spreads=crossing,hedge_midpoint=hedge_mid,hedge_spreads=hedge_cross,fees=fees)
    return bridge,ledger


def subset_panel(panel: Panel, mask: np.ndarray) -> Panel:
    """Slice all aligned arrays together without rebuilding the historical books."""
    return Panel(panel.times[mask], {c:b[mask] for c,b in panel.books.items()},
                 panel.entry[mask], panel.exit[mask], panel.delta[mask],
                 panel.gamma[mask], panel.vega[mask], panel.theta[mask],
                 panel.hedge[mask], {c:v[mask] for c,v in panel.ivs.items()},
                 panel.option_entry[mask], panel.option_exit[mask])


def first_feasible_pair(entry: Panel, exit: Panel, nlegs: int) -> dict | None:
    """Benchmark: take the first valid entry and first depth-valid exit, no P&L search."""
    entries = np.flatnonzero(np.isfinite(entry.entry))
    if not len(entries) or not len(exit.times):
        return None
    ei = int(entries[0]); h = entry.hedge[ei]
    depth = exit.books['TMFK6'][:,2 if h>=0 else 3] >= abs(h)
    exits = np.flatnonzero(depth)
    if not len(exits):
        return None
    xi = int(exits[0])
    return dict(entry_index=ei, exit_index=xi, hedge=int(h),
                pnl=pnl_for_pair(entry,ei,exit,xi,nlegs))
