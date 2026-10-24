"""Deterministic research engine. No broker connection or order API.

Signals are based on prior-session observations. Accounting uses held positions
before each movement, then execution, then the next mark. Missing required data
halts an experiment instead of silently changing its historical sample.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import erf, exp, floor, ceil, isfinite, log, pi, sqrt

import numpy as np
import pandas as pd

TXO_MULTIPLIER = 50.0
TMF_MULTIPLIER = 10.0
YEAR_DAYS = 365.0


class DataUnavailable(ValueError):
    """An experiment cannot be estimated from the supplied observations."""


def cdf(x: float) -> float:
    return (1 + erf(x / sqrt(2))) / 2


def black76(futures: float, strike: float, years: float, volatility: float,
            right: str, rate: float = 0.0) -> dict[str, float]:
    """Points; futures delta; gamma/point²; theta/calendar year; vega/unit IV.

    Theta is dV/d(calendar time) holding futures and IV fixed. Portfolio
    exposures must multiply by NTD 50. TXO is a cash index option; Black-76 is
    a futures-reference approximation and not a claim of delivery into futures.
    """
    if right not in ['C', 'P'] or not all(isfinite(x) for x in [futures, strike, years, volatility, rate]):
        raise ValueError('Invalid model inputs')
    if futures <= 0 or strike <= 0 or years <= 1e-8 or volatility <= 0:
        raise ValueError('Positive F, K, IV and non-expired maturity required')
    sign = 1 if right == 'C' else -1
    discount = exp(-rate * years)
    root = sqrt(years)
    d1 = (log(futures / strike) + 0.5 * volatility ** 2 * years) / (volatility * root)
    d2 = d1 - volatility * root
    density = exp(-0.5 * d1 ** 2) / sqrt(2 * pi)
    price = discount * sign * (futures * cdf(sign*d1) - strike * cdf(sign*d2))
    return {'price': price, 'delta': discount * sign * cdf(sign*d1),
            'gamma': discount * density / (futures * volatility * root),
            'theta': rate * price - discount * futures * density * volatility / (2 * root),
            'vega': discount * futures * density * root}


def implied_volatility(price: float, futures: float, strike: float, years: float,
                       right: str, rate: float = 0.0) -> float:
    if right not in ['C', 'P'] or min(futures, strike) <= 0 or years <= 1e-8:
        raise ValueError('Invalid IV inputs or expired option')
    if not all(isfinite(x) for x in [price, futures, strike, years, rate]):
        raise ValueError('Nonfinite IV inputs')
    discount = exp(-rate * years)
    intrinsic = discount * max((futures-strike) * (1 if right == 'C' else -1), 0)
    upper = discount * (futures if right == 'C' else strike)
    if not intrinsic + 1e-8 < price < upper - 1e-8:
        raise ValueError('Price at/outside arbitrage bounds; IV unidentified')
    low, high = 1e-6, 8.0
    if black76(futures, strike, years, high, right, rate)['price'] < price:
        raise ValueError('IV exceeds configured 800% bound')
    for _ in range(100):
        mid = (low + high) / 2
        if black76(futures, strike, years, mid, right, rate)['price'] < price:
            low = mid
        else:
            high = mid
    value = (low + high) / 2
    if abs(black76(futures, strike, years, value, right, rate)['price'] - price) > 1e-6:
        raise ValueError('IV solver failed repricing check')
    return value


def straddle_payoff(index: float, strike: float) -> float:
    """Terminal payoff in NTD for one call plus one put; excludes premium/costs."""
    return abs(index - strike) * TXO_MULTIPLIER


def hedge_target(delta_ntd: float, rounding: str = 'nearest') -> int:
    target = -delta_ntd / TMF_MULTIPLIER
    if rounding == 'nearest':
        return int(np.sign(target) * floor(abs(target) + 0.5))  # half away from zero
    if rounding == 'toward_zero':
        return int(target)
    if rounding == 'away_zero':
        return int(np.sign(target) * ceil(abs(target)))
    raise ValueError('rounding must be nearest, toward_zero or away_zero')


def futures_pnl(position: int, before: float, after: float) -> float:
    return position * TMF_MULTIPLIER * (after - before)


@dataclass(frozen=True)
class Costs:
    """Illustrative scenarios, not verified historical broker fee schedules.

    Tax rates are decimal fractions of premium/notional on EACH side.
    Explicit spread is half spread in points, used only absent executable quotes.
    """
    option_commission: float = 20.0
    futures_commission: float = 10.0
    option_tax: float = 0.001
    futures_tax: float = 0.00002
    option_half_spread: float = 1.0
    futures_half_spread: float = 0.5
    option_slippage: float = 0.5
    futures_slippage: float = 0.5

    def __post_init__(self) -> None:
        if any(not isfinite(v) or v < 0 for v in self.__dict__.values()):
            raise ValueError('Costs must be nonnegative and finite')

    def charge(self, instrument: str, quantity: int, price: float,
               bid: float = np.nan, ask: float = np.nan) -> dict[str, float]:
        """Cost versus mark; quotes replace modeled spread, never added twice."""
        if instrument not in ['TXO', 'TMF'] or not isfinite(price) or price < 0:
            raise ValueError('Invalid cost inputs')
        option = instrument == 'TXO'
        multiplier = TXO_MULTIPLIER if option else TMF_MULTIPLIER
        commission = self.option_commission if option else self.futures_commission
        tax = self.option_tax if option else self.futures_tax
        spread = self.option_half_spread if option else self.futures_half_spread
        slip = self.option_slippage if option else self.futures_slippage
        quoted = isfinite(bid) and isfinite(ask) and 0 <= bid <= ask
        fill = ((ask if quantity > 0 else bid) if quoted else price + np.sign(quantity) * spread)
        fill += np.sign(quantity) * slip
        if fill < 0:
            raise DataUnavailable('Modeled sale price below zero; use executable quotes or revise cost scenario')
        size = abs(quantity)
        return {'commission': size * commission, 'tax': size * fill * multiplier * tax,
                'spread_slippage': quantity * (fill-price) * multiplier,
                'fill': fill,
                'total': size * (commission + fill * multiplier * tax) + quantity * (fill-price) * multiplier}


COST_SCENARIOS = {
    'zero': Costs(**{key: 0.0 for key in Costs.__dataclass_fields__}),
    'low': Costs(10, 5, 0.001, 0.00002, 0.5, 0.5, 0, 0),
    'medium': Costs(),
    'high': Costs(40, 20, 0.001, 0.00002, 3, 1, 2, 1),
}


@dataclass(frozen=True)
class Config:
    capital: float = 200_000.0
    entry_dte: int = 30
    min_dte: int = 20
    max_dte: int = 40
    exit_dte: int = 5
    min_volume: int = 1
    rate: float = 0.0
    rounding: str = 'nearest'
    initial_margin: float = 20_000.0
    maintenance_margin: float = 15_000.0
    liquidity_buffer: float = 10_000.0
    execution: str = 'next_open'
    max_mark_age_minutes: float = 5.0
    strike_offset: int = 0
    last_entry_signal: str | None = None
    min_expected_benefit: bool = False
    expected_daily_vol: float = 0.01

    def __post_init__(self) -> None:
        if not (0 < self.exit_dte < self.min_dte <= self.entry_dte <= self.max_dte):
            raise ValueError('Require exit DTE < min <= target <= max entry DTE')
        if not 0 < self.maintenance_margin <= self.initial_margin or self.capital <= 0:
            raise ValueError('Invalid capital or simplified margin assumptions')
        if min(self.liquidity_buffer, self.min_volume, self.max_mark_age_minutes, self.expected_daily_vol) < 0:
            raise ValueError('Negative configuration value')
        if self.execution not in ['next_open', 'next_settlement_approximation']:
            raise ValueError('Unknown execution mode')
        hedge_target(0, self.rounding)


@dataclass(frozen=True)
class Policy:
    name: str
    every: int = 1
    threshold_tmf: float | None = None
    unhedged: bool = False

    def __post_init__(self) -> None:
        if self.every < 1 or (self.threshold_tmf is not None and self.threshold_tmf <= 0):
            raise ValueError('Invalid hedge policy')

    def due(self, age: int, residual_delta: float) -> bool:
        if self.unhedged:
            return False
        if self.threshold_tmf is not None:
            return abs(residual_delta) > self.threshold_tmf * TMF_MULTIPLIER
        return age % self.every == 0


POLICIES = [Policy('unhedged', unhedged=True), Policy('daily'), Policy('every_2', every=2),
            Policy('every_5', every=5)] + [Policy(f'threshold_{n}', threshold_tmf=n) for n in [1, 2, 3]]


def mark(row: pd.Series) -> float:
    """Use a genuine close; official settlement is an explicitly labeled fallback."""
    if row.get('mark_field') == 'settlement':
        value = row.settlement
    else:
        value = row.close if pd.notna(row.close) else row.settlement
    if not isfinite(value) or value < 0:
        raise DataUnavailable('No genuine market close or official settlement')
    return float(value)


def execution_mark(row: pd.Series, config: Config) -> float:
    if config.execution == 'next_open':
        synced = row.get('execution_synchronized', False)
        if not isinstance(synced, (bool, np.bool_)) or not synced or pd.isna(row.open):
            raise DataUnavailable('Synchronized next-open prices unavailable; opt into settlement approximation explicitly')
        return float(row.open)
    if pd.isna(row.settlement):
        raise DataUnavailable('Official next-session settlement is missing; cannot substitute a model price')
    return float(row.settlement)


def quote_cost(row: pd.Series, quantity: int, config: Config, costs: Costs) -> dict:
    price = execution_mark(row, config)
    # End-of-day bid/ask cannot be used as opening quotes. Only dedicated open
    # bid/ask fields are executable in next_open mode. Settlement is not a fill.
    prefix = 'open_' if config.execution == 'next_open' else 'settlement_'
    return costs.charge(row.instrument, quantity, price,
                        number_or_nan(row.get(prefix+'bid')), number_or_nan(row.get(prefix+'ask')))


def number_or_nan(value: object) -> float:
    return float(value) if value is not None and pd.notna(value) else np.nan


def _row(data: pd.DataFrame, date: pd.Timestamp, contract: str) -> pd.Series:
    out = data.loc[(data.date == date) & (data.contract == contract)]
    if len(out) != 1:
        raise DataUnavailable(f'{date.date()} {contract}: expected one observation, found {len(out)}')
    return out.iloc[0]


def require_liquid(row: pd.Series, config: Config) -> None:
    if pd.isna(row.volume) or row.volume < config.min_volume:
        raise DataUnavailable('Missing or insufficient observed trading volume')
    if pd.notna(row.get('mark_age_minutes')) and row.mark_age_minutes > config.max_mark_age_minutes:
        raise DataUnavailable('Stale option/futures mark')


def portfolio_greeks(call: pd.Series, put: pd.Series, future: pd.Series,
                     config: Config) -> dict[str, float]:
    f = mark(future)
    years = (call.expiry - call.date).days / YEAR_DAYS
    values, ivs = [], []
    for leg in [call, put]:
        require_liquid(leg, config)
        iv = implied_volatility(mark(leg), f, float(leg.strike), years, leg.right, config.rate)
        ivs.append(iv)
        values.append(black76(f, float(leg.strike), years, iv, leg.right, config.rate))
    return {**{key: TXO_MULTIPLIER * sum(v[key] for v in values)
               for key in ['delta', 'gamma', 'theta', 'vega']},
            'iv': float(np.mean(ivs)), 'call_iv': ivs[0], 'put_iv': ivs[1],
            'call_vega': values[0]['vega'] * TXO_MULTIPLIER,
            'put_vega': values[1]['vega'] * TXO_MULTIPLIER}


def calendar_check(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    out = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    if len(out) < 3 or out.has_duplicates or not out.is_monotonic_increasing or out.hasnans:
        raise DataUnavailable('Supply >=3 unique sorted actual TAIFEX trading dates, not inferred weekdays')
    return out


def construct_schedule(data: pd.DataFrame, calendar: pd.DatetimeIndex, config: Config) -> pd.DataFrame:
    """Online, non-overlapping selection. Never screen entry by future completeness.

    Entry t+1 from t signal; exit t+1 when t DTE <= exit_dte. Same-expiry TMF
    required, so contract rolls are unnecessary. Incomplete final trades remain
    unresolved and block performance reporting rather than disappear silently.
    """
    dates = calendar_check(calendar)
    trades = []
    active = None
    for index, date in enumerate(dates[:-1]):
        next_date = dates[index+1]
        if active is not None:
            if (active['expiry'] - date).days <= config.exit_dte:
                if next_date >= active['expiry']:
                    raise DataUnavailable('No executable pre-expiry exit; official settlement handling required')
                active.update(exit_signal=date, exit=next_date)
                trades.append(active)
                active = None
            continue
        if config.last_entry_signal is not None and date > pd.Timestamp(config.last_entry_signal):
            continue
        chain = data.loc[(data.date == date) & data.instrument.eq('TXO')].copy()
        chain = chain[(chain.expiry-date).dt.days.between(config.min_dte, config.max_dte)]
        candidates = []
        for expiry, group in chain.groupby('expiry'):
            futures = data[(data.date == date) & data.instrument.eq('TMF') & data.expiry.eq(expiry)]
            if len(futures) != 1:
                continue
            future = futures.iloc[0]
            try:
                require_liquid(future, config)
                anchor = mark(future)
            except DataUnavailable:
                continue
            pairs = []
            for strike, legs in group.groupby('strike'):
                if len(legs) != 2 or set(legs.right) != {'C', 'P'}:
                    continue
                call, put = legs[legs.right.eq('C')].iloc[0], legs[legs.right.eq('P')].iloc[0]
                try:
                    portfolio_greeks(call, put, future, config)
                except (ValueError, DataUnavailable):
                    continue
                pairs.append((float(strike), call.contract, put.contract))
            if not pairs:
                continue
            ordered = sorted(pairs)
            atm = min(range(len(ordered)), key=lambda j: (abs(ordered[j][0]-anchor), ordered[j][0]))
            chosen = atm + config.strike_offset
            if not 0 <= chosen < len(ordered):
                continue
            strike, call_id, put_id = ordered[chosen]
            candidates.append((abs((expiry-date).days-config.entry_dte), expiry, strike, call_id, put_id, future.contract))
        if candidates:
            _, expiry, strike, call_id, put_id, future_id = min(candidates)
            active = dict(trade_id=len(trades), signal=date, entry=next_date, expiry=expiry,
                          strike=strike, call=call_id, put=put_id, future=future_id)
    if active is not None:
        raise DataUnavailable('Final selected trade has no rule-based exit in supplied calendar; extend data/end boundary')
    return pd.DataFrame(trades)


@dataclass
class Result:
    daily: pd.DataFrame
    trades: pd.DataFrame
    orders: pd.DataFrame


def run_backtest(data: pd.DataFrame, calendar: pd.DatetimeIndex, schedule: pd.DataFrame,
                 config: Config, policy: Policy, costs: Costs) -> Result:
    """Cash-settled futures variation and premium-paid long options.

    Simplified cash margin: option market value is NOT collateral. A maintenance
    breach detected at close queues full liquidation at next observation. Opening
    gaps can exceed capital. No intraday margin/path or price-limit fills modeled.
    Rejected hedge leaves prior position unchanged. No automatic capital top-up.
    """
    dates = calendar_check(calendar)
    if schedule.empty:
        raise DataUnavailable('No eligible same-strike TXO straddle with matching TMF')
    cash = config.capital
    records, trades, orders = [], [], []
    by_date = {}
    for trade in schedule.to_dict('records'):
        if not (trade['signal'] < trade['entry'] <= trade['exit_signal'] < trade['exit'] < trade['expiry']):
            raise ValueError('Look-ahead or expiration violation in schedule')
        by_date[trade['entry']] = trade
    active, hedge, pending, previous, start_equity = None, 0, None, None, None
    exit_pending = False
    peak = config.capital
    for date in dates:
        option_pnl = future_profit = fees = commission = tax = spread = 0.0
        delta_part = gamma_part = theta_part = vega_part = greek_residual = 0.0
        hedge_transactions = rejected = 0
        exposure = dict(delta=0., gamma=0., theta=0., vega=0., iv=np.nan,
                        call_iv=np.nan, put_iv=np.nan, call_vega=0., put_vega=0.)
        trade_id = None
        forced = False
        entry_premium = 0.0
        signal_time = pd.NaT
        execution_time = date + (pd.Timedelta(hours=8, minutes=45) if config.execution == 'next_open' else pd.Timedelta(hours=13, minutes=45))

        def charge(row: pd.Series, quantity: int, reason: str, signal_date: pd.Timestamp) -> float:
            nonlocal commission, tax, spread, fees, hedge_transactions
            detail = quote_cost(row, quantity, config, costs)
            commission += detail['commission']
            tax += detail['tax']
            spread += detail['spread_slippage']
            fees += detail['total']
            hedge_transactions += int(row.instrument == 'TMF' and quantity != 0)
            orders.append(dict(trade_id=trade_id, instrument=row.instrument, contract=row.contract,
                               quantity=quantity, signal_timestamp=signal_date+pd.Timedelta(hours=13, minutes=45),
                               execution_timestamp=execution_time, reason=reason, accepted=True, **detail))
            return detail['total']

        if active is None and date in by_date:
            active = by_date[date]
            trade_id = active['trade_id']
            call = _row(data, date, active['call'])
            put = _row(data, date, active['put'])
            future = _row(data, date, active['future'])
            for row in [call, put, future]:
                require_liquid(row, config)
            entry_premium = sum(execution_mark(row, config) for row in [call, put]) * TXO_MULTIPLIER
            entry_costs = sum(quote_cost(row, 1, config, costs)['total'] for row in [call, put])
            if cash < entry_premium + entry_costs + config.liquidity_buffer:
                raise DataUnavailable(f'Capital cannot fund shared option entry {date.date()}; comparison not executable')
            start_equity = cash
            cash -= entry_premium
            for row in [call, put]:
                cash -= charge(row, 1, 'entry', active['signal'])
            signal_time = active['signal']
            signal_rows = [_row(data, active['signal'], active[key]) for key in ['call', 'put', 'future']]
            entry_greeks = portfolio_greeks(*signal_rows, config)
            entry_execution_iv = float(np.mean([implied_volatility(
                execution_mark(row, config), execution_mark(future, config), row.strike,
                (row.expiry-date).days/YEAR_DAYS, row.right, config.rate) for row in [call, put]]))
            pending = hedge_target(entry_greeks['delta'], config.rounding) if policy.due(0, entry_greeks['delta']) else 0
            pending_signal = active['signal']
            age = 0
            previous = None
            exit_pending = False
            option_pnl = (mark(call)+mark(put)) * TXO_MULTIPLIER-entry_premium
            entry_reference = execution_mark(future, config)
            trade_start_index = len(records)
            entry_date = date

        if active is not None:
            trade_id = active['trade_id']
            call, put, future = [_row(data, date, active[key]) for key in ['call', 'put', 'future']]
            for row in [call, put, future]:
                require_liquid(row, config)
            close_f = mark(future)
            option_value = (mark(call)+mark(put)) * TXO_MULTIPLIER
            execution_f = execution_mark(future, config) if pending is not None or exit_pending or date == active['exit'] else close_f
            closing = exit_pending or date == active['exit']
            if previous is not None:
                option_pnl = option_value - previous['option_value']
                future_profit = futures_pnl(hedge, previous['future'], execution_f)
                cash += future_profit
                d_f = close_f - previous['future']
                elapsed = (date-previous['date']).days / YEAR_DAYS
                g = previous['greeks']
                delta_part, gamma_part = g['delta']*d_f, 0.5*g['gamma']*d_f**2
                theta_part = g['theta']*elapsed
            if closing:
                # Options MTM ends at execution, not at the subsequent close.
                proceeds = sum(execution_mark(row, config) for row in [call, put])*TXO_MULTIPLIER
                option_pnl = proceeds - (previous['option_value'] if previous else entry_premium)
                cash += proceeds
                exit_signal = previous['date'] if exit_pending else active['exit_signal']
                for row in [call, put]:
                    cash -= charge(row, -1, 'forced_exit' if exit_pending else 'exit', exit_signal)
                if hedge:
                    cash -= charge(future, -hedge, 'forced_exit' if exit_pending else 'exit', exit_signal)
                hedge = 0
                forced = exit_pending
                trades.append(dict(trade_id=trade_id, policy=policy.name, entry=entry_date, exit=date,
                                   expiry=active['expiry'], strike=active['strike'], entry_iv=entry_execution_iv, signal_iv=entry_greeks['iv'],
                                   premium_ntd=entry_premium_saved, closing_proceeds_ntd=proceeds,
                                   net_pnl=cash-start_equity, forced=forced,
                                   entry_reference=entry_reference, start_index=trade_start_index,
                                   end_index=len(records)))
                # Closing interval Greeks use execution futures/IV below when invertible.
                if previous is not None:
                    d_f = execution_f-previous['future']
                    delta_part, gamma_part = g['delta']*d_f, 0.5*g['gamma']*d_f**2
                    try:
                        exit_ivs = [implied_volatility(execution_mark(row, config), execution_f, row.strike,
                                    (row.expiry-date).days/YEAR_DAYS, row.right, config.rate) for row in [call, put]]
                        vega_part = g['call_vega']*(exit_ivs[0]-g['call_iv']) + g['put_vega']*(exit_ivs[1]-g['put_iv'])
                    except ValueError:
                        vega_part = np.nan
                option_value = 0.0
                active = previous = pending = None
                exit_pending = False
            else:
                if pending is not None:
                    change = pending - hedge
                    detail = quote_cost(future, change, config, costs) if change else {'total': 0}
                    # Test cash after variation + proposed costs, before same-day close movement.
                    affordable = cash-detail['total'] >= abs(pending)*config.initial_margin+config.liquidity_buffer
                    if change and affordable:
                        cash -= charge(future, change, 'rebalance', pending_signal)
                        hedge = pending
                    elif change:
                        rejected = 1
                        orders.append(dict(trade_id=trade_id, instrument='TMF', contract=future.contract,
                                           quantity=change, signal_timestamp=pending_signal+pd.Timedelta(hours=13, minutes=45),
                                           execution_timestamp=execution_time, reason='insufficient_margin', accepted=False))
                    signal_time = pending_signal
                intraday = futures_pnl(hedge, execution_f, close_f)
                cash += intraday
                future_profit += intraday
                exposure = portfolio_greeks(call, put, future, config)
                if previous is not None:
                    vega_part = (g['call_vega']*(exposure['call_iv']-g['call_iv']) +
                                 g['put_vega']*(exposure['put_iv']-g['put_iv']))
                residual = exposure['delta'] + hedge*TMF_MULTIPLIER
                pending = None
                age += 1
                if policy.due(age, residual):
                    target = hedge_target(exposure['delta'], config.rounding)
                    benefit = 0.5 * exposure['gamma'] * (close_f * config.expected_daily_vol)**2
                    estimate = costs.charge('TMF', target-hedge, close_f)['total'] if target != hedge else 0
                    if not config.min_expected_benefit or benefit > estimate:
                        pending, pending_signal = target, date
                exit_pending = cash < abs(hedge) * config.maintenance_margin
                previous = dict(date=date, option_value=option_value, future=close_f, greeks=exposure)
                if date == entry_date:
                    entry_premium_saved = entry_premium
        else:
            option_value = 0.0
        greek_residual = option_pnl - delta_part - gamma_part - theta_part - vega_part
        equity = cash + option_value
        peak = max(peak, equity)
        records.append(dict(date=date, policy=policy.name, trade_id=trade_id,
                            option_pnl=option_pnl, futures_pnl=future_profit, costs=fees,
                            commission=commission, tax=tax, spread_slippage=spread,
                            net_pnl=option_pnl+future_profit-fees, cash=cash, option_value=option_value,
                            equity=equity, drawdown=equity-peak, hedge=hedge,
                            margin=abs(hedge)*config.initial_margin,
                            margin_utilization=abs(hedge)*config.initial_margin/equity if equity > 0 else np.nan,
                            available_cash=cash-abs(hedge)*config.initial_margin,
                            liquidity_buffer=cash-abs(hedge)*config.initial_margin-config.liquidity_buffer,
                            delta=exposure['delta'], residual_delta=exposure['delta']+hedge*TMF_MULTIPLIER,
                            gamma=exposure['gamma'], theta=exposure['theta'], vega=exposure['vega'],
                            iv=exposure['iv'], delta_contribution=delta_part, gamma_contribution=gamma_part,
                            theta_contribution=theta_part, vega_contribution=vega_part,
                            greek_residual=greek_residual, hedge_transactions=hedge_transactions,
                            rejected_hedges=rejected, maintenance_breach=exit_pending, forced_exit=forced))
    if active is not None:
        raise DataUnavailable('Unclosed position at end of backtest')
    daily, trade_frame, order_frame = pd.DataFrame(records), pd.DataFrame(trades), pd.DataFrame(orders)
    if not np.allclose(daily.equity, config.capital + daily.net_pnl.cumsum(), atol=1e-6):
        raise AssertionError('Cash / P&L identity failed')
    if not order_frame.empty and not (order_frame.signal_timestamp < order_frame.execution_timestamp).all():
        raise AssertionError('Execution did not follow signal')
    for idx, trade in trade_frame.iterrows():
        period = daily.iloc[int(trade.start_index):int(trade.end_index)+1]
        future = data.loc[(data.contract == schedule.loc[schedule.trade_id.eq(trade.trade_id), 'future'].iloc[0]) &
                          data.date.between(trade.entry, trade.exit)].sort_values('date')
        # Realized variance is sum of squared log returns / ACT/365 elapsed time,
        # with actual execution endpoints; do not annualize a daily mean by 252.
        values = [trade.entry_reference]
        values.extend(mark(row) for _, row in future.loc[future.date < trade.exit].iterrows())
        values.append(execution_mark(future.loc[future.date.eq(trade.exit)].iloc[0], config))
        duration = (trade.exit-trade.entry).days / YEAR_DAYS
        rv2 = float(np.square(np.diff(np.log(values))).sum()/duration) if duration > 0 else np.nan
        trade_frame.loc[idx, 'realized_variance'] = rv2
        trade_frame.loc[idx, 'realized_vol'] = sqrt(rv2)
        trade_frame.loc[idx, 'implied_variance'] = trade.entry_iv**2
        trade_frame.loc[idx, 'variance_spread'] = rv2-trade.entry_iv**2
        for key in ['option_pnl', 'futures_pnl', 'costs', 'commission', 'tax', 'spread_slippage', 'hedge_transactions', 'rejected_hedges']:
            trade_frame.loc[idx, key] = period[key].sum()
        trade_frame.loc[idx, 'gross_pnl'] = period.option_pnl.sum()+period.futures_pnl.sum()
        trade_frame.loc[idx, 'entry_year'] = trade.entry.year
        # Ex-post IV/RV buckets describe outcomes; never used in trading signals.
        trade_frame.loc[idx, 'iv_rv_bucket'] = 'IV≈RV' if abs(rv2-trade.entry_iv**2) < 0.0025 else ('IV<RV' if rv2 > trade.entry_iv**2 else 'IV>RV')
    return Result(daily, trade_frame, order_frame)


def performance(result: Result, capital: float) -> pd.Series:
    d, t = result.daily, result.trades
    pnl, returns = t.net_pnl, d.equity.pct_change()
    returns.iloc[0] = d.equity.iloc[0]/capital-1
    std = returns.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(returns, 0)**2))
    losses = -pnl[pnl < 0].sum()
    return pd.Series(dict(net_pnl=d.net_pnl.sum(), mean_trade=pnl.mean(), median_trade=pnl.median(),
                          win_rate=(pnl > 0).mean(), profit_factor=pnl[pnl > 0].sum()/losses if losses else np.nan,
                          max_drawdown=d.drawdown.min(), trades=len(t),
                          sharpe_252=returns.mean()/std*sqrt(252) if std > 0 and (d.equity > 0).all() else np.nan,
                          sortino_252=returns.mean()/downside*sqrt(252) if downside > 0 and (d.equity > 0).all() else np.nan,
                          fees_and_taxes=d.commission.sum()+d.tax.sum(), total_costs=d.costs.sum(),
                          avg_hedge_transactions=t.hedge_transactions.mean(),
                          avg_margin_utilization=d.margin_utilization.mean(), max_margin_utilization=d.margin_utilization.max(),
                          worst_day=d.net_pnl.min(), worst_trade=pnl.min(),
                          residual_delta_rms=sqrt(np.mean(d.residual_delta**2)),
                          rejected_hedges=d.rejected_hedges.sum(), forced_exits=d.forced_exit.sum(),
                          min_cash=d.cash.min(), max_capital_committed=(capital-d.available_cash).max()))


def run_comparison(data: pd.DataFrame, calendar: pd.DatetimeIndex, config: Config,
                   costs: Costs, policies: list[Policy] | None = None) -> tuple[dict[str, Result], pd.DataFrame]:
    schedule = construct_schedule(data, calendar, config)
    results = {p.name: run_backtest(data, calendar, schedule, config, p, costs) for p in (POLICIES if policies is None else policies)}
    metrics = pd.DataFrame({name: performance(result, config.capital) for name, result in results.items()}).T
    baseline = metrics.loc['unhedged', 'net_pnl'] if 'unhedged' in metrics.index else np.nan
    metrics['incremental_vs_unhedged'] = metrics.net_pnl-baseline
    return results, metrics


def sensitivity(data: pd.DataFrame, calendar: pd.DatetimeIndex, config: Config,
                costs: Costs) -> pd.DataFrame:
    """Exploration only; no optimization or claim of unbiased parameter selection."""
    cases = [('capital', value, replace(config, capital=value), costs) for value in [100_000, 200_000, 500_000]]
    cases += [('costs', name, config, model) for name, model in COST_SCENARIOS.items()]
    cases += [('entry_dte', value, replace(config, entry_dte=value), costs) for value in [20, 30, 40]]
    cases += [('exit_dte', value, replace(config, exit_dte=value), costs) for value in [3, 5, 7]]
    cases += [('strike_offset', value, replace(config, strike_offset=value), costs) for value in [-1, 0, 1]]
    cases += [('rounding', value, replace(config, rounding=value), costs) for value in ['nearest', 'toward_zero', 'away_zero']]
    cases += [('slippage', value, config, replace(costs, option_slippage=value, futures_slippage=value)) for value in [0, 1, 3]]
    cases += [('benefit_filter', value, replace(config, min_expected_benefit=value), costs) for value in [False, True]]
    rows = []
    for axis, value, cfg, model in cases:
        try:
            _, metrics = run_comparison(data, calendar, cfg, model)
            for policy, row in metrics.iterrows():
                rows.append(dict(parameter=axis, value=str(value), policy=policy, status='exploratory', **row.to_dict()))
        except (DataUnavailable, ValueError) as exc:
            rows.append(dict(parameter=axis, value=str(value), status='not executable', reason=str(exc)))
    return pd.DataFrame(rows)
