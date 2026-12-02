"""Event-ordered option/futures cash accounting with actual subsequent trades.

Future rows are visible only to the execution scheduler. Signals, selection and
risk use backward observations. Pending fills enter inventory at fill time.
"""
from dataclasses import dataclass, field
import heapq
import json
from math import floor, log, sqrt
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .book import choose_book, expiration_geometry, recycle_budget
from .data import LocalData, group_seconds, next_trade, past, taiwan_time
from .model import black76, hedge_target, payoff
from .surface import Smile, fit_surface, year_fraction


def execution_price(raw: float, quantity: float, product: str, config: dict) -> tuple[float, float, float]:
    tick = config['tick_size'][product]
    slip = max(tick * config['adverse_ticks'], raw * config['premium_slippage'] if product == 'TXO' else 0)
    # A zero sale price is possible only as an adverse stress on a positive trade.
    price = max(0, raw + (slip if quantity > 0 else -slip))
    multiplier = config['multipliers'][product]
    cost = abs(quantity) * (config['cost_per_contract'][product] +
                            config['tax_rate'][product] * price * multiplier)
    return price, -abs(quantity) * abs(price - raw) * multiplier, cost


@dataclass
class FuturesAccount:
    quantity: float = 0
    basis: float = 0
    realized: float = 0

    def trade(self, quantity: float, price: float, multiplier: float) -> float:
        previous = self.quantity
        closed = min(abs(previous), abs(quantity)) if previous * quantity < 0 else 0
        realized = closed * (price - self.basis) * np.sign(previous) * multiplier
        new = previous + quantity
        if previous == 0 or previous * quantity > 0:
            self.basis = (abs(previous) * self.basis + abs(quantity) * price) / abs(new)
        elif previous * new < 0:
            self.basis = price
        elif new == 0:
            self.basis = 0
        self.quantity = new
        self.realized += realized
        return realized

    def unrealized(self, price: float, multiplier: float) -> float:
        return self.quantity * (price - self.basis) * multiplier


@dataclass
class State:
    variant: str
    book_id: str
    config: dict
    cash: float = 0
    realized_options: float = 0
    costs: float = 0
    slippage: float = 0
    lots: list[dict] = field(default_factory=list)
    futures: FuturesAccount = field(default_factory=FuturesAccount)
    trades: list[dict] = field(default_factory=list)
    hedges: list[dict] = field(default_factory=list)
    recycling: list[dict] = field(default_factory=list)
    risk: list[dict] = field(default_factory=list)
    nav: list[dict] = field(default_factory=list)
    profiles: list[dict] = field(default_factory=list)
    marks: list[dict] = field(default_factory=list)
    queue: list = field(default_factory=list)
    sequence: int = 0
    pending_hedge: bool = False
    failed_entry: bool = False
    entry_complete: bool = False
    option_event: bool = False
    action_event: bool = False

    def schedule(self, when: pd.Timestamp, callback: Callable) -> None:
        self.sequence += 1
        heapq.heappush(self.queue, (when, self.sequence, callback))

    def advance(self, timestamp: pd.Timestamp) -> None:
        while self.queue and self.queue[0][0] <= timestamp:
            _, _, callback = heapq.heappop(self.queue)
            callback()

    def option_fill(self, lot: dict, quantity: int, fill: dict, reason: str,
                    settlement: bool = False) -> float:
        self.option_event = True
        self.action_event = True
        config = self.config
        price, slippage, cost = ((fill['price'], 0, 0) if settlement else
                                 execution_price(fill['price'], quantity, 'TXO', config))
        old = lot.get('quantity', 0)
        if old and old * quantity > 0:
            raise ValueError('new inventory requires its own lineage lot')
        realized = 0.0
        if old:
            if abs(quantity) > abs(old):
                raise ValueError('option close exceeds inventory')
            realized = -quantity * (price - lot['basis']) * config['multipliers']['TXO'] - cost
            self.realized_options += realized
        else:
            lot['basis'] = price
            lot['entry_cost_per_contract'] = price * config['multipliers']['TXO'] + cost / abs(quantity)
            lot['entry_fee_per_contract'] = cost / abs(quantity)
            lot['entry_timestamp'] = fill['timestamp']
        lot['quantity'] = old + quantity
        lot['pending'] = False
        self.cash -= quantity * price * config['multipliers']['TXO'] + cost
        self.costs += cost
        self.slippage += slippage
        self.trades.append({**fill, 'book_id': self.book_id, 'variant': self.variant,
                            'lot_id': lot['lot_id'], 'strike': lot['strike'], 'right': lot['right'],
                            'component': lot['component'], 'generation': lot['generation'],
                            'quantity': quantity, 'execution_price': price,
                            'raw_trade_price': fill['price'] if not settlement else None,
                            'price_source': 'final_underlying_payoff' if settlement else 'subsequent_actual_trade',
                            'reason': reason, 'slippage_pnl': slippage, 'cost': cost,
                            'cash_flow': -quantity * price * config['multipliers']['TXO'] - cost,
                            'realized_pnl': realized})
        return realized

    def hedge_fill(self, quantity: float, fill: dict, reason: str) -> None:
        self.action_event = True
        product = self.config['hedge_product']
        price, slippage, cost = execution_price(fill['price'], quantity, product, self.config)
        realized = self.futures.trade(quantity, price, self.config['multipliers'][product])
        self.cash += realized - cost
        self.costs += cost
        self.slippage += slippage
        self.pending_hedge = False
        self.hedges.append({**fill, 'book_id': self.book_id, 'variant': self.variant,
                            'quantity': quantity, 'execution_price': price,
                            'raw_trade_price': fill['price'], 'price_source': 'subsequent_actual_trade',
                            'reason': reason, 'inventory_after': self.futures.quantity,
                            'realized_pnl': realized, 'cost': cost, 'slippage_pnl': slippage,
                            'cash_flow': realized - cost})


def split_chain(frame: pd.DataFrame) -> dict:
    return {(float(k), r): g.reset_index(drop=True) for (k, r), g in frame.groupby(['strike', 'right'])} if not frame.empty else {}


def event_clock(times: set, states: list[State], end: pd.Timestamp):
    """Merge regular decisions with fills; callbacks can schedule child fills."""
    regular = sorted(times)
    i = 0
    while True:
        candidates = [s.queue[0][0] for s in states if s.queue]
        if i < len(regular):
            candidates.append(regular[i])
        if not candidates:
            return
        signal = min(candidates)
        if signal > end:
            return
        while i < len(regular) and regular[i] <= signal:
            i += 1
        yield signal


def option_order(chain: dict, lot: dict, signal: pd.Timestamp, quantity: int, config: dict) -> dict | None:
    return next_trade(chain.get((lot['strike'], lot['right']), pd.DataFrame()), signal,
                      config['option_fill_seconds'], quantity, config['strict_one_lot'],
                      config['max_reported_volume_participation'])


def recent_chain(options: pd.DataFrame, signal: pd.Timestamp, config: dict) -> pd.DataFrame:
    return options[(options.timestamp <= signal) &
                   (options.timestamp >= signal - pd.Timedelta(minutes=config['surface_lookback_minutes']))].sort_values('timestamp').groupby(['strike', 'right']).tail(1)


def portfolio_profile(state: State, timestamp: pd.Timestamp, forward: float,
                      expiry: pd.Timestamp, smile: Smile, label: str) -> None:
    for shock in state.config['shock_grid']:
        shocked = forward * (1 + shock)
        value, delta, gamma = 0., 0., 0.
        for lot in state.lots:
            if lot['quantity']:
                iv = lot['entry_iv'] if state.config['iv_mode'] == 'constant_entry_iv' else smile.iv(lot['strike'], forward)
                greek = black76(shocked, lot['strike'], year_fraction(expiry, timestamp), iv,
                                lot['right'], state.config['rate'])
                value += lot['quantity'] * greek.price
                delta += lot['quantity'] * greek.delta
                gamma += lot['quantity'] * greek.gamma
        state.profiles.append(dict(book_id=state.book_id, variant=state.variant, timestamp=timestamp,
                                   label=label, shock=shock, forward=shocked, option_value=value * state.config['multipliers']['TXO'],
                                   delta=delta, gamma=gamma, smile_timestamp=smile.timestamp,
                                   surface_assumption='frozen_strike_IV_at_contemporaneous_forward'))


def start_entry(state: State, legs: list[dict], chain: dict, signal: pd.Timestamp) -> tuple[bool, str]:
    fills = [option_order(chain, leg, signal, leg['quantity'], state.config) for leg in legs]
    complete = all(fill is not None for fill in fills)
    if not complete and state.config['execution_mode'] == 'package_feasibility':
        return False, 'missing_subsequent_leg_trade_or_liquidity_bound'
    if not complete and all(fill is None for fill in fills):
        return False, 'no_entry_leg_fills'
    deadline = signal + pd.Timedelta(seconds=state.config['option_fill_seconds'])
    for i, (leg, fill) in enumerate(zip(legs, fills)):
        if fill is None:
            continue
        lot = {**leg, 'quantity': 0, 'lot_id': f'{state.book_id}_{i}', 'pending': True,
               'activated': False, 'parent_id': None}
        state.lots.append(lot)
        q = leg['quantity']
        state.schedule(fill['timestamp'], lambda lot=lot, q=q, fill=fill: state.option_fill(lot, q, fill, 'entry'))
    def finish() -> None:
        state.entry_complete = complete
        state.action_event = True
        if not complete:
            state.failed_entry = True
    state.schedule(deadline, finish)
    return True, 'complete' if complete else 'partial_entry_unwind_required'


def harvest(state: State, lot: dict, signal: pd.Timestamp, delta: float,
            chain: dict, options: pd.DataFrame, forwards: pd.DataFrame,
            expiry: pd.Timestamp, smile: Smile) -> None:
    config = state.config
    quantity = max(1, floor(lot['quantity'] * config['harvest_fraction']))
    fill = option_order(chain, lot, signal, -quantity, config)
    if fill is None:
        return
    lot['activated'] = True
    lot['pending'] = True
    def realize() -> None:
        current_before = past(forwards, fill['timestamp'], config['forward_max_age_seconds'])
        if current_before is not None:
            portfolio_profile(state, fill['timestamp'], current_before.price, expiry, smile, 'before_harvest')
        realized = state.option_fill(lot, -quantity, fill, 'harvest')
        # Deduct pro-rata original acquisition fee as well as exit costs.
        profit = realized - quantity * lot['entry_fee_per_contract']
        fraction = 0.0 if state.variant == 'H' else config['recycle_fraction']
        budget = recycle_budget(profit, fraction)
        timestamp = fill['timestamp']
        forward_row = past(forwards, timestamp, config['forward_max_age_seconds'])
        record = dict(book_id=state.book_id, variant=state.variant, parent_id=lot['lot_id'],
                      generation=lot['generation'] + 1, parent_contract=lot['contract_date'],
                      parent_strike=lot['strike'], right=lot['right'],
                      parent_entry_cost=lot['entry_cost_per_contract'], activation_timestamp=signal,
                      activation_delta=delta, quantity_harvested=quantity,
                      harvest_timestamp=timestamp, harvest_fill=state.trades[-1]['execution_price'],
                      realized_pnl=profit, recycling_fraction=fraction,
                      recycling_budget=budget, child_id=None, child_contract=None,
                      child_strike=None, child_quantity=0, child_entry_fill=None,
                      child_spend=0., status='budget_or_chain_insufficient')
        state.recycling.append(record)
        if state.variant == 'H':
            record['status'] = 'harvest_keep_cash'
            return
        if forward_row is None or budget <= 0:
            return
        if (config['iv_mode'] != 'constant_entry_iv' and
                (timestamp - smile.timestamp).total_seconds() > config['surface_max_stale_minutes'] * 60):
            record['status'] = 'child_surface_stale_at_realized_harvest'
            return
        # New decision at realized fill time, using only now-known observations.
        forward = float(forward_row.price)
        portfolio_profile(state, timestamp, forward, expiry, smile, 'before_recycling')
        causal = recent_chain(options, timestamp, config)
        side = 1 if lot['right'] == 'call' else -1
        candidates = causal[(causal.right == lot['right']) & ((causal.strike - forward) * side > 0)].copy()
        if candidates.empty:
            return
        t = year_fraction(expiry, timestamp)
        candidates['distance'] = abs(np.log(candidates.strike / forward) /
                                     (smile.iv(forward, forward) * sqrt(t)) - side * config['wing_z'])
        k = float(candidates.sort_values(['distance', 'strike']).iloc[0].strike)
        if k == lot['strike']:
            record['status'] = 'no_distinct_outward_child'
            return
        child = dict(strike=k, right=lot['right'], quantity=0,
                     generation=lot['generation'] + 1, component=f'recycled_{lot["right"]}',
                     lot_id=f'{state.book_id}_child_{len(state.lots)}', parent_id=lot['lot_id'],
                     contract_date=lot['contract_date'], entry_iv=smile.iv(k, forward),
                     pending=True, activated=False)
        one = option_order(chain, child, timestamp, 1, config)
        if one is None:
            record['status'] = 'child_missing_subsequent_trade'
            return
        # Budget sets a LIMIT using the observed signal premium. Future price
        # may reject that limit, but never changes the prior sizing decision.
        observed = float(candidates[candidates.strike == k].iloc[-1].price)
        limit = observed * (1 + config['child_limit_buffer'])
        unit_price, _, unit_cost = execution_price(limit, 1, 'TXO', config)
        units = floor(budget / (unit_price * config['multipliers']['TXO'] + unit_cost))
        units = min(units, config['max_child_contracts'])
        if units < 1:
            return
        child_fill = option_order(chain, child, timestamp, units, config)
        if child_fill is None or child_fill['price'] > limit:
            record['status'] = 'child_limit_or_liquidity_rejected'
            return
        executed, _, fees = execution_price(child_fill['price'], units, 'TXO', config)
        spend = units * executed * config['multipliers']['TXO'] + fees
        if spend > budget + 1e-8:
            raise AssertionError('child spends beyond realized-profit budget')
        state.lots.append(child)
        record.update(child_id=child['lot_id'], child_contract=child['contract_date'],
                      child_strike=k, child_quantity=units, child_spend=spend, status='child_pending')
        def buy() -> None:
            state.option_fill(child, units, child_fill, 'recycle_child')
            record.update(child_entry_fill=state.trades[-1]['execution_price'],
                          child_entry_timestamp=child_fill['timestamp'], status='child_filled')
            current = past(forwards, child_fill['timestamp'], config['forward_max_age_seconds'])
            if current is not None:
                # Matched state profiles at same F/time/smile isolate inventory effect.
                saved = child['quantity']
                child['quantity'] = 0
                portfolio_profile(state, child_fill['timestamp'], current.price, expiry, smile, 'matched_before_child')
                lot['quantity'] += quantity
                portfolio_profile(state, child_fill['timestamp'], current.price, expiry, smile, 'matched_before_harvest_inventory')
                lot['quantity'] -= quantity
                child['quantity'] = saved
                portfolio_profile(state, child_fill['timestamp'], current.price, expiry, smile, 'after_recycling')
        state.schedule(child_fill['timestamp'], buy)
    state.schedule(fill['timestamp'], realize)


def option_marks(data: LocalData, day: str, series: str) -> dict:
    directory = data.raw / 'TaiwanOptionDaily/TXO'
    frames = []
    for path in sorted(directory.glob(f'{day[:7]}*.parquet')):
        data.record(path)
        from .data import read_nonempty
        frame = read_nonempty(path, filters=[('date', '=', day), ('contract_date', '=', series),
                                            ('trading_session', '=', 'position')])
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return {}
    frame = pd.concat(frames)
    return {(float(r.strike_price), r.call_put): float(r.settlement_price)
            for r in frame.itertuples() if r.settlement_price > 0}


def daily_nav(state: State, day: str, timestamp: pd.Timestamp, forward: float | None,
              hedge_price: float | None, expiry: pd.Timestamp, smile: Smile | None,
              settlements: dict) -> None:
    config = state.config
    option_value, unrealized, missing, model_marks = 0., 0., 0, 0
    components = {name: 0. for name in ('body_call', 'body_put', 'original_put', 'original_call',
                                       'recycled_put', 'recycled_call')}
    for trade in state.trades:
        components[trade['component']] += trade['cash_flow']
    for lot in state.lots:
        q = lot['quantity']
        if not q:
            continue
        mark = settlements.get((lot['strike'], lot['right']))
        mark_source = 'daily_option_settlement' if mark is not None else 'unavailable'
        if mark is None and smile is not None and forward is not None and (
                config['iv_mode'] == 'constant_entry_iv' or
                (timestamp - smile.timestamp).total_seconds() <= config['surface_max_stale_minutes'] * 60):
            iv = lot['entry_iv'] if config['iv_mode'] == 'constant_entry_iv' else smile.iv(lot['strike'], forward)
            mark = black76(forward, lot['strike'], year_fraction(expiry, timestamp), iv, lot['right'], config['rate']).price
            model_marks += 1
            mark_source = 'causal_model_risk_mark'
        state.marks.append(dict(book_id=state.book_id, variant=state.variant, date=day,
                                lot_id=lot['lot_id'], component=lot['component'], strike=lot['strike'],
                                right=lot['right'], quantity=q, mark=mark, mark_source=mark_source))
        if mark is None:
            missing += 1
            components[lot['component']] = np.nan
            continue
        option_value += q * mark * config['multipliers']['TXO']
        components[lot['component']] += q * mark * config['multipliers']['TXO']
        unrealized += q * (mark - lot['basis']) * config['multipliers']['TXO']
    hedge_unrealized = (state.futures.unrealized(hedge_price, config['multipliers'][config['hedge_product']])
                        if hedge_price is not None else 0. if state.futures.quantity == 0 else np.nan)
    nav = state.cash + option_value + hedge_unrealized if not missing else np.nan
    # Entry fees are already in cash; realized_options is net of closing fees.
    entry_fees = sum(l.get('entry_fee_per_contract', 0) * abs(sum(
        t['quantity'] for t in state.trades if t['lot_id'] == l['lot_id'] and t['reason'] in ('entry', 'recycle_child')))
                     for l in state.lots)
    hedge_fees = sum(h['cost'] for h in state.hedges)
    pnl_identity = state.realized_options - entry_fees + unrealized + state.futures.realized - hedge_fees + hedge_unrealized
    residual = nav - pnl_identity if pd.notna(nav) else np.nan
    if pd.notna(residual) and abs(residual) > 1e-5:
        raise AssertionError(f'NAV reconciliation failed: {residual}')
    state.nav.append(dict(book_id=state.book_id, variant=state.variant, date=day,
                          cash=state.cash, option_value=option_value if not missing else np.nan,
                          unrealized_option_pnl=unrealized if not missing else np.nan,
                          realized_option_pnl=state.realized_options - entry_fees,
                          realized_hedge_pnl=state.futures.realized - hedge_fees,
                          unrealized_hedge_pnl=hedge_unrealized, nav=nav,
                          missing_marks=missing, model_marks=model_marks,
                          hedge_inventory=state.futures.quantity, costs=state.costs,
                          slippage_pnl=state.slippage, reconciliation_residual=residual,
                          option_slippage=sum(t['slippage_pnl'] for t in state.trades),
                          futures_slippage=sum(h['slippage_pnl'] for h in state.hedges),
                          **{f'pnl_{k}': v for k, v in components.items()}))


def run_book(data: LocalData, plan: dict, config: dict,
             variants: tuple[str, ...] = ('A', 'B', 'C')) -> dict[str, pd.DataFrame]:
    expiry, series = plan['expiry'], plan['series']
    states = [State(v, plan['book_id'], config) for v in variants]
    frames: dict[str, list] = {k: [] for k in ('book_summary', 'trade_ledger', 'hedge_ledger',
        'recycling_ledger', 'daily_nav', 'risk', 'gamma_profiles', 'quantity_candidates', 'payoff_geometry', 'entry_wings', 'path_metrics', 'mark_ledger', 'entry_attempts')}
    active, entry_metadata, last_smile = False, {}, None
    entry_smile = None
    next_entry_signal = taiwan_time(f'{plan["entry_date"]} {config["entry_time"]}')
    days = plan['days']
    for day in days:
        options = data.seconds(day, 'TXO', series)
        forwards = data.seconds(day, 'TX', plan['forward_contract'])
        hedge = data.seconds(day, config['hedge_product'], plan['hedge_contract'])
        chain = split_chain(options)
        start = taiwan_time(f'{day} {config["session_start"]}')
        end = min(taiwan_time(f'{day} {config["session_end"]}'), expiry)
        decision_end = min(taiwan_time(f'{day} {config["last_decision_time"]}'), end)
        if not forwards.empty:
            from .research import path_metrics
            metric = path_metrics(forwards, config['bar_minutes'])
            frames['path_metrics'].append(pd.DataFrame([{**metric, 'date': day, 'book_id': plan['book_id'],
                                                        'forward_contract': plan['forward_contract']}]))
        # Include entry minute grid even when hedge decisions are less frequent.
        times = set(pd.date_range(start, decision_end, freq=f'{config["hedge_interval_minutes"]}min'))
        if day == str(expiry.date()):
            times.add(expiry)
        if not active:
            times |= set(pd.date_range(taiwan_time(f'{day} {config["entry_time"]}'),
                                       taiwan_time(f'{day} {config["latest_entry_time"]}'), freq='1min'))
        for signal in event_clock(times, states, end):
            for state in states:
                state.option_event = False
                state.action_event = False
                state.advance(signal)
                if signal == expiry:
                    # Settlement is an event at expiry, before a post-expiry
                    # hedge signal, not a position deletion at day-end.
                    for lot in state.lots:
                        if lot['quantity']:
                            state.option_fill(lot, -lot['quantity'], dict(
                                timestamp=expiry, signal_timestamp=expiry,
                                price=payoff(float(plan['final_underlying']), lot['strike'], lot['right']),
                                contract_date=series), 'expiration', settlement=True)
            triggered_states = {id(s) for s in states if s.action_event}
            execution_event = bool(triggered_states)
            regular_decision = signal.second == 0 and signal.minute % config['hedge_interval_minutes'] == 0
            if active and not (regular_decision or execution_event):
                continue
            if signal > expiry:
                continue
            forward_row = past(forwards, signal, config['forward_max_age_seconds'])
            forward = float(forward_row.price) if forward_row is not None else None
            refresh = (signal.second == 0 and signal.minute % config['surface_refresh_minutes'] == 0
                       and not (active and config['iv_mode'] == 'constant_entry_iv'))
            if refresh and not options.empty and not forwards.empty:
                # Persisted causal surface cache is independent of trading variants.
                surface_key = json.dumps([series, plan['forward_contract'], str(signal),
                                          config['rate'], config['surface_lookback_minutes'],
                                          config['surface_max_log_moneyness'], config['surface_min_observations'],
                                          config['forward_max_age_seconds'],
                                          sorted((k, v['mtime_ns'], v['bytes']) for k, v in data.sources.items() if day in k and 'Tick' in k)])
                from hashlib import sha256
                surface_file = data.cache / ('surface_' + sha256(surface_key.encode()).hexdigest() + '.json')
                if surface_file.exists():
                    item = json.loads(surface_file.read_text())
                    fitted = None if item is None else Smile(
                        pd.Timestamp(item['timestamp']), item['forward'], np.array(item['coefficients']),
                        item['x_min'], item['x_max'], item['observations'],
                        pd.Timestamp(item['oldest_observation']), item['rejected'])
                else:
                    fitted = fit_surface(options, forwards, signal, expiry, config)
                    item = None if fitted is None else {**fitted.__dict__, 'coefficients': fitted.coefficients.tolist(),
                                                       'timestamp': str(fitted.timestamp), 'oldest_observation': str(fitted.oldest_observation)}
                    surface_file.write_text(json.dumps(item))
                if fitted is not None:
                    last_smile = fitted
            smile = last_smile if last_smile is not None and (
                signal - last_smile.timestamp).total_seconds() <= config['surface_max_stale_minutes'] * 60 else None
            if active and config['iv_mode'] == 'constant_entry_iv':
                smile = entry_smile
            if not active:
                if not (config['entry_time'] <= signal.strftime('%H:%M') <= config['latest_entry_time']):
                    continue
                if signal < next_entry_signal:
                    continue
                if forward is None or smile is None:
                    entry_metadata['last_failure'] = 'no_fresh_forward_or_reliable_causal_surface'
                    continue
                try:
                    legs, objectives = choose_book(recent_chain(options, signal, config), forward, expiry, signal, smile, config)
                except ValueError as error:
                    entry_metadata['last_failure'] = str(error)
                    continue
                # Identical entry decision and package across A/B/C.
                check = [option_order(chain, l, signal, l['quantity'], config) for l in legs]
                for leg, attempted in zip(legs, check):
                    unconstrained = next_trade(chain.get((leg['strike'], leg['right']), pd.DataFrame()),
                                               signal, config['option_fill_seconds'], leg['quantity'], False, float('inf'))
                    reason = ('eligible' if attempted is not None else
                              'no_subsequent_trade_in_window' if unconstrained is None else
                              'strict_one_lot_rejection' if config['strict_one_lot'] and abs(leg['quantity']) > 1 else
                              'reported_volume_participation_rejection')
                    frames['entry_attempts'].append(pd.DataFrame([dict(
                        book_id=plan['book_id'], signal_timestamp=signal, strike=leg['strike'],
                        right=leg['right'], quantity=leg['quantity'], execution_status=reason,
                        next_timestamp=unconstrained['timestamp'] if unconstrained is not None else None,
                        participation_proxy=unconstrained['participation_proxy'] if unconstrained is not None else None)]))
                if config['execution_mode'] == 'package_feasibility' and not all(f is not None for f in check):
                    entry_metadata['last_failure'] = 'missing_subsequent_leg_trade_or_liquidity_bound'
                    # A failed future window is not known until its deadline.
                    next_entry_signal = signal + pd.Timedelta(seconds=config['option_fill_seconds'])
                    continue
                for leg in legs:
                    leg['contract_date'] = series
                results = [start_entry(s, legs, chain, signal) for s in states]
                if not all(r[0] for r in results):
                    entry_metadata['last_failure'] = results[0][1]
                    continue
                active = True
                entry_smile = smile
                entry_metadata.update(entry_timestamp=signal, entry_forward=forward,
                                      entry_smile_timestamp=smile.timestamp,
                                      entry_status=results[0][1], **{f'leg_{i}': f'{l["right"]} {l["strike"]} x{l["quantity"]}' for i, l in enumerate(legs)})
                objectives['book_id'] = plan['book_id']
                frames['quantity_candidates'].append(objectives)
                net_credit = -sum(l['quantity'] * l['observed_signal_premium'] for l in legs)
                geometry, summary = expiration_geometry(legs, forward, net_credit, config['multipliers']['TXO'])
                geometry['book_id'] = plan['book_id']
                frames['payoff_geometry'].append(geometry)
                entry_metadata.update(summary)
                frames['entry_wings'].append(pd.DataFrame([{**l, 'book_id': plan['book_id'], 'entry_forward': forward,
                    'signal_timestamp': signal, 'expiry': expiry} for l in legs if l['quantity'] > 0]))
            if not active:
                continue
            for state in states:
                if not regular_decision and id(state) not in triggered_states:
                    continue
                is_exit = (((expiry.date() - signal.date()).days <= config['exit_dte'] and
                            signal.strftime('%H:%M') >= config['exit_time']) or state.failed_entry)
                if is_exit and (regular_decision or state.option_event):
                    for lot in state.lots:
                        if lot['quantity'] and not lot['pending']:
                            fill = option_order(chain, lot, signal, -lot['quantity'], config)
                            if fill is not None:
                                lot['pending'] = True
                                q = -lot['quantity']
                                state.schedule(fill['timestamp'], lambda lot=lot, q=q, fill=fill, state=state:
                                               state.option_fill(lot, q, fill, 'partial_unwind' if state.failed_entry else 'exit'))
                            else:
                                lot['pending'] = True
                                state.schedule(signal + pd.Timedelta(seconds=config['option_fill_seconds']),
                                               lambda lot=lot: lot.update(pending=False))
                if smile is None or forward is None:
                    state.risk.append(dict(book_id=state.book_id, variant=state.variant,
                                           timestamp=signal, decision_status='unavailable_surface_or_forward'))
                    continue
                delta, gamma = 0., 0.
                for lot in state.lots:
                    if not lot['quantity']:
                        continue
                    iv = lot['entry_iv'] if config['iv_mode'] == 'constant_entry_iv' else smile.iv(lot['strike'], forward)
                    g = black76(forward, lot['strike'], year_fraction(expiry, signal), iv, lot['right'], config['rate'])
                    delta += lot['quantity'] * g.delta
                    gamma += lot['quantity'] * g.gamma
                    if (regular_decision and state.variant in ('C', 'H') and state.entry_complete and not is_exit and lot['quantity'] > 0
                            and not lot['activated'] and not lot['pending']
                            and lot['generation'] < config['max_generations']
                            and (expiry.date() - signal.date()).days >= config['minimum_child_dte']
                            and abs(g.delta) >= config['activation_delta']):
                        harvest(state, lot, signal, g.delta, chain, options, forwards, expiry, smile)
                if state.entry_complete and not state.profiles:
                    portfolio_profile(state, signal, forward, expiry, smile, 'initial')
                hedge_multiplier = config['multipliers'][config['hedge_product']]
                normalized = delta + state.futures.quantity * hedge_multiplier / config['multipliers']['TXO']
                state.risk.append(dict(book_id=state.book_id, variant=state.variant, timestamp=signal,
                    decision_status='available', forward=forward, option_delta=delta, normalized_delta=normalized,
                    gamma=gamma, hedge_inventory=state.futures.quantity, smile_timestamp=smile.timestamp,
                    surface_age_seconds=(signal - smile.timestamp).total_seconds(), observations=smile.observations))
                all_closed = not any(l['quantity'] or l['pending'] for l in state.lots)
                if state.variant != 'A' and state.entry_complete and not state.pending_hedge and (
                        regular_decision or state.option_event or not state.hedges) and (
                        abs(normalized) > config['delta_band'] or all_closed):
                    target = 0 if all_closed else hedge_target(delta, config['multipliers']['TXO'],
                                                               hedge_multiplier, config.get('fractional_hedge', False))
                    q = target - state.futures.quantity
                    if q:
                        fill = next_trade(hedge, signal, config['futures_fill_seconds'], q,
                                          False, config['max_reported_volume_participation'])
                        if fill is not None:
                            state.pending_hedge = True
                            reason = 'close' if all_closed else 'delta_hedge'
                            state.schedule(fill['timestamp'], lambda q=q, fill=fill, state=state, reason=reason:
                                           state.hedge_fill(q, fill, reason))
                        else:
                            state.pending_hedge = True
                            state.schedule(signal + pd.Timedelta(seconds=config['futures_fill_seconds']),
                                           lambda state=state: setattr(state, 'pending_hedge', False))
            if active and all(s.entry_complete and not s.queue and not s.futures.quantity and
                              not any(l['quantity'] for l in s.lots) for s in states):
                break
        if not active:
            break
        if active:
            for state in states:
                state.advance(end + pd.Timedelta(minutes=5))
                if day == str(expiry.date()):
                    final = float(plan['final_underlying'])
                    for lot in state.lots:
                        if lot['quantity']:
                            state.option_fill(lot, -lot['quantity'],
                                dict(timestamp=expiry, signal_timestamp=expiry, price=payoff(final, lot['strike'], lot['right']),
                                     contract_date=series), 'expiration', settlement=True)
                    # MTX/TMF map explicitly to TX same-series final index settlement.
                    hedge_expiries = data.futures_expiry() if state.futures.quantity else None
                    hrow = hedge_expiries.loc[plan['hedge_contract']] if hedge_expiries is not None else None
                    if hrow is not None and hrow.expiry.date() == expiry.date():
                        close_quantity = -state.futures.quantity
                        realized = state.futures.trade(close_quantity, float(hrow.settlement_price),
                                                       config['multipliers'][config['hedge_product']])
                        state.cash += realized
                        state.hedges.append(dict(book_id=state.book_id, variant=state.variant, timestamp=hrow.expiry,
                            reason='mapped_TX_final_settlement', cash_flow=realized, realized_pnl=realized,
                            signal_timestamp=hrow.expiry, price_source='final_underlying_settlement',
                            execution_price=float(hrow.settlement_price), raw_trade_price=None,
                            quantity=close_quantity, inventory_after=0, cost=0, slippage_pnl=0))
                forward_row = past(forwards, end, config['forward_max_age_seconds'])
                hedge_row = past(hedge, end, config['forward_max_age_seconds'])
                daily_nav(state, day, end, None if forward_row is None else float(forward_row.price),
                          None if hedge_row is None else float(hedge_row.price), expiry,
                          entry_smile if config['iv_mode'] == 'constant_entry_iv' else last_smile,
                          option_marks(data, day, series))
            if all(not s.queue and not s.futures.quantity and not any(l['quantity'] for l in s.lots) for s in states):
                break
    for state in states:
        open_options = sum(abs(l['quantity']) for l in state.lots)
        complete = active and open_options == 0 and state.futures.quantity == 0 and not state.queue
        summary = {**plan, **entry_metadata, 'variant': state.variant, 'entered': active,
                   'hedge_product': config['hedge_product'],
                   'hedge_sizing': 'NON_EXECUTABLE_fractional' if config.get('fractional_hedge') else 'integer_executable_model',
                   'execution_mode': config['execution_mode'], 'adverse_ticks': config['adverse_ticks'],
                   'premium_slippage': config['premium_slippage'], 'iv_mode': config['iv_mode'],
                   'complete': complete, 'failed_entry': state.failed_entry, 'open_options': open_options,
                   'open_futures': state.futures.quantity, 'net_pnl': state.cash if complete else np.nan,
                   'costs': state.costs, 'slippage_pnl': state.slippage,
                   'gross_pnl': state.cash + state.costs - state.slippage if complete else np.nan,
                   'option_cash_pnl': sum(t['cash_flow'] for t in state.trades),
                   'hedge_cash_pnl': sum(h['cash_flow'] for h in state.hedges)}
        summary.pop('days', None)
        if complete and abs(summary['option_cash_pnl'] + summary['hedge_cash_pnl'] - state.cash) > 1e-5:
            raise AssertionError('final cash reconciliation failed')
        frames['book_summary'].append(pd.DataFrame([summary]))
        for key, records in [('trade_ledger', state.trades), ('hedge_ledger', state.hedges),
                             ('recycling_ledger', state.recycling), ('daily_nav', state.nav),
                             ('risk', state.risk), ('gamma_profiles', state.profiles), ('mark_ledger', state.marks)]:
            if records:
                frames[key].append(pd.DataFrame(records))
    return {key: pd.concat(value, ignore_index=True) if value else pd.DataFrame() for key, value in frames.items()}


def build_plans(data: LocalData, config: dict, start: str, end: str) -> tuple[list[dict], pd.DataFrame]:
    daily = data.daily('TaiwanFuturesDaily', 'TX')
    days = sorted(daily[(daily.date >= start) & (daily.date <= end) &
                         (daily.trading_session == 'position')].date.unique())
    expiries = data.expiry().reset_index(drop=True).sort_values(['expiry', 'contract_month'])
    plans, skips, reserved = [], [], ''
    for day in days:
        if day <= reserved:
            continue
        dte = (expiries.expiry.dt.tz_localize(None).dt.normalize() - pd.Timestamp(day)).dt.days
        eligible = expiries[(dte >= config['entry_dte'][0]) & (dte <= config['entry_dte'][1])]
        # Monthly first is a declared baseline universe rule; weekly kept intact
        # and may be enabled. Full expiry map, never fixed-Wednesday inference.
        if config['monthly_only']:
            eligible = eligible[eligible.contract_month.str.fullmatch(r'\d{6}')]
        if eligible.empty:
            continue
        row = eligible.iloc[0]
        forward = data.futures_contract(day, row.expiry)
        hedge = data.futures_contract(day, row.expiry, config['hedge_product'])
        if forward is None or hedge is None or str(row.expiry.date()) > end:
            skips.append(dict(date=day, reason='no_maturity_matched_future_or_expiry_beyond_sample'))
            continue
        book_id = f'{day}_{row.contract_month}'
        plans.append(dict(book_id=book_id, entry_date=day, series=str(row.contract_month), expiry=row.expiry,
                          forward_contract=forward, hedge_contract=hedge,
                          final_underlying=float(row.settlement_price),
                          days=[d for d in days if day <= d <= str(row.expiry.date())]))
        # Reserve through expiry across all variants, including failed exits.
        reserved = str(row.expiry.date())
        if config.get('max_books') and len(plans) >= config['max_books']:
            break
    return plans, pd.DataFrame(skips)
