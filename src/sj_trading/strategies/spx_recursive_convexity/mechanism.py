"""Model-based renewal experiments, not historical or executable market PnL.

All transaction prices are generated from an explicit Black-76 quote model.
Orders use the next model observation; decisions cannot see later path points.
"""
from dataclasses import dataclass, field
from math import exp, floor, log, sqrt
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sj_trading.strategies.txo_recursive_convexity.book import choose_book, recycle_budget
from sj_trading.strategies.txo_recursive_convexity.engine import FuturesAccount
from sj_trading.strategies.txo_recursive_convexity.model import black76, hedge_target
from sj_trading.strategies.txo_recursive_convexity.surface import Smile

VARIANTS = ('A', 'B', 'H', 'C')
SIMULATION_LABEL = 'synthetic_model_transaction_not_historical'


@dataclass
class ModelLot:
    lot_id: str
    strike: float
    right: str
    component: str
    generation: int = 0
    parent_id: str | None = None
    quantity: int = 0
    basis: float = 0.0
    entry_fee: float = 0.0
    activated: bool = False
    pending: bool = False


@dataclass
class ModelState:
    variant: str
    cash: float = 0.0
    option_realized: float = 0.0
    fees: float = 0.0
    slippage: float = 0.0
    futures: FuturesAccount = field(default_factory=FuturesAccount)
    lots: list[ModelLot] = field(default_factory=list)
    orders: list[dict] = field(default_factory=list)
    trades: list[dict] = field(default_factory=list)
    recycling: list[dict] = field(default_factory=list)
    risk: list[dict] = field(default_factory=list)
    profiles: list[dict] = field(default_factory=list)
    pending_hedge: bool = False


def quote_iv(strike: float, forward: float, atm_iv: float, config: dict) -> float:
    return float(np.clip(atm_iv - config['skew'] * log(strike / forward), .03, 2.0))


def option_mark(lot: ModelLot, forward: float, t: float, atm_iv: float, config: dict):
    return black76(forward, lot.strike, t, quote_iv(lot.strike, forward, atm_iv, config),
                   lot.right, config['rate'])


def generated_price(mark: float, quantity: float, product: str, config: dict) -> tuple[float, float, float]:
    if product == 'option':
        halfspread = max(config['option_halfspread_points'], mark * config['option_halfspread_pct'])
        multiplier, fee = config['option_multiplier'], config['option_fee']
    else:
        halfspread = config['future_halfspread_points']
        multiplier, fee = config['hedge_multiplier'], config['future_fee']
    price = max(0., mark + np.sign(quantity) * halfspread)
    return float(price), -abs(quantity) * abs(price - mark) * multiplier, abs(quantity) * fee


def initial_book(config: dict) -> tuple[list[dict], pd.DataFrame]:
    forward, sigma = config['initial_forward'], config['initial_iv']
    t = config['entry_dte'] / 365
    timestamp = pd.Timestamp('2000-01-01', tz='UTC')  # Model-time anchor, not a market date.
    expiry = timestamp + pd.Timedelta(days=config['entry_dte'])
    strikes = np.arange(forward * .5, forward * 1.5 + config['strike_step'], config['strike_step'])
    rows = [dict(timestamp=timestamp, strike=float(k), right=right,
                 price=black76(forward, float(k), t, quote_iv(float(k), forward, sigma, config), right, config['rate']).price)
            for k in strikes for right in ('call', 'put')]
    book_config = dict(wing_selector='z', wing_z=config['wing_z'], wing_budget=config['wing_budget'],
                       wing_quantity_min=config['wing_quantity_min'], wing_quantity_max=config['wing_quantity_max'],
                       stress_sigma=2.5, symmetry_weight=1., quantity_penalty=.005, debit_penalty=2., rate=config['rate'])
    smile = Smile(timestamp, forward, np.array([sigma, -config['skew'], 0]), -.7, .5,
                  len(rows), timestamp, 0)
    return choose_book(pd.DataFrame(rows), forward, expiry, timestamp, smile, book_config)


def geometry(state: ModelState, step: int, forward: float, t: float, sigma: float,
             config: dict, label: str, event_id: str) -> None:
    """Frozen strike IV: cash delta/gamma are actual derivatives of option value."""
    for shock in config['shock_grid']:
        shocked = forward * (1 + shock)
        value = delta = gamma = 0.
        for lot in state.lots:
            if lot.quantity:
                iv = quote_iv(lot.strike, forward, sigma, config)
                g = black76(shocked, lot.strike, t, iv, lot.right, config['rate'])
                value += lot.quantity * g.price * config['option_multiplier']
                delta += lot.quantity * g.delta * config['option_multiplier']
                gamma += lot.quantity * g.gamma * config['option_multiplier']
        state.profiles.append(dict(variant=state.variant, step=step, event_id=event_id, label=label,
            shock=shock, shocked_forward=shocked, option_value=value, cash_option_delta=delta,
            cash_portfolio_delta=delta+state.futures.quantity*config['hedge_multiplier'],
            cash_gamma=gamma, volatility_assumption='frozen_strike_IV_at_snapshot',
            price_source='synthetic_risk_model'))


def fill_option(state: ModelState, lot: ModelLot, quantity: int, step: int, signal: int,
                forward: float, t: float, sigma: float, config: dict, reason: str) -> float:
    if step <= signal:
        raise AssertionError('model fill must follow signal')
    mark = option_mark(lot, forward, t, sigma, config).price
    price, slip, fee = generated_price(mark, quantity, 'option', config)
    old = lot.quantity
    realized = 0.
    if old:
        if quantity * old >= 0 or abs(quantity) > abs(old):
            raise AssertionError('invalid simulated close')
        gross = -quantity * (price-lot.basis) * config['option_multiplier']
        state.option_realized += gross
        realized = gross-fee-abs(quantity)*lot.entry_fee
    else:
        lot.basis = price
        lot.entry_fee = fee / abs(quantity)
    lot.quantity += quantity
    lot.pending = False
    flow = -quantity*price*config['option_multiplier']-fee
    state.cash += flow
    state.fees += fee
    state.slippage += slip
    state.trades.append(dict(variant=state.variant, step=step, signal_step=signal, product='option',
        lot_id=lot.lot_id, parent_id=lot.parent_id, strike=lot.strike, right=lot.right,
        component=lot.component, generation=lot.generation, quantity=quantity,
        model_mark=mark, execution_price=price, cash_flow=flow, fee=fee,
        slippage_pnl=slip, realized_pnl=realized, reason=reason, price_source=SIMULATION_LABEL))
    return realized


def apply_orders(state: ModelState, step: int, forward: float, t: float, sigma: float, config: dict) -> None:
    due = [o for o in state.orders if o['fill_step'] == step]
    state.orders = [o for o in state.orders if o['fill_step'] != step]
    for order in due:
        if order['product'] == 'future':
            price, slip, fee = generated_price(forward, order['quantity'], 'future', config)
            realized = state.futures.trade(order['quantity'], price, config['hedge_multiplier'])
            state.cash += realized-fee
            state.fees += fee
            state.slippage += slip
            state.pending_hedge = False
            state.trades.append(dict(variant=state.variant, step=step, signal_step=order['signal_step'],
                product='future', quantity=order['quantity'], execution_price=price, model_mark=forward,
                cash_flow=realized-fee, realized_pnl=realized, fee=fee, slippage_pnl=slip,
                reason=order['reason'], price_source=SIMULATION_LABEL))
            continue
        lot = state.lots[order['lot_index']]
        if order['reason'] == 'child':
            mark = option_mark(lot, forward, t, sigma, config).price
            price, _, fee = generated_price(mark, order['quantity'], 'option', config)
            spend = order['quantity']*price*config['option_multiplier']+fee
            record = state.recycling[order['record_index']]
            if spend > order['budget'] + 1e-8 or price > order['limit_price'] + 1e-8:
                record['status'] = 'child_limit_or_budget_rejected'
                lot.pending = False
                continue
            parent = next(l for l in state.lots if l.lot_id == lot.parent_id)
            parent.quantity += record['harvest_quantity']
            geometry(state, step, forward, t, sigma, config, 'matched_pre_roll', record['event_id'])
            parent.quantity -= record['harvest_quantity']
            geometry(state, step, forward, t, sigma, config, 'matched_post_harvest', record['event_id'])
            fill_option(state, lot, order['quantity'], step, order['signal_step'], forward, t, sigma, config, 'child')
            record.update(status='child_filled', child_spend=spend, child_fill_step=step,
                          child_execution_price=price)
            geometry(state, step, forward, t, sigma, config, 'post_roll', record['event_id'])
            continue
        if order['reason'] == 'harvest':
            geometry(state, step, forward, t, sigma, config, 'before_harvest', order['event_id'])
        profit = fill_option(state, lot, order['quantity'], step, order['signal_step'], forward, t, sigma, config, order['reason'])
        if order['reason'] != 'harvest':
            continue
        fraction = config['recycle_fraction'] if state.variant == 'C' else 0.
        budget = recycle_budget(profit, fraction)
        record = dict(variant=state.variant, event_id=order['event_id'], parent_id=lot.lot_id,
            parent_generation=lot.generation, parent_strike=lot.strike, right=lot.right,
            parent_entry_price=lot.basis, harvest_execution_price=state.trades[-1]['execution_price'],
            activation_step=order['signal_step'], activation_delta=order['activation_delta'],
            harvest_step=step, harvest_quantity=-order['quantity'], realized_parent_profit=profit,
            recycling_fraction=fraction, recycling_budget=budget, child_spend=0.,
            child_id=None, child_quantity=0, child_strike=None, child_generation=None,
            status='harvest_keep_cash' if state.variant == 'H' else 'insufficient_budget')
        state.recycling.append(record)
        if state.variant != 'C' or budget <= 0 or t*365 < config['minimum_child_dte']:
            continue
        sign = 1 if lot.right == 'call' else -1
        target = forward*exp(sign*config['wing_z']*sigma*sqrt(t))
        strike = round(target/config['strike_step'])*config['strike_step']
        if strike <= 0 or strike == lot.strike or (strike-forward)*sign <= 0:
            record['status'] = 'no_distinct_OTM_strike'
            continue
        child = ModelLot(lot_id=f'child_{len(state.lots)}', strike=strike, right=lot.right,
                         component=f'recycled_{lot.right}', generation=lot.generation+1,
                         parent_id=lot.lot_id, pending=True)
        mark = option_mark(child, forward, t, sigma, config).price
        limit, _, unit_fee = generated_price(mark, 1, 'option', config)
        # Predetermined affordable price limit; future price can only reject it.
        limit *= 1 + config['child_limit_buffer']
        unit_cost = limit*config['option_multiplier']+unit_fee
        units = min(floor(budget/unit_cost), config['max_child_contracts']) if unit_cost > 0 else 0
        if units < 1:
            continue
        record.update(child_id=child.lot_id, child_quantity=units, child_strike=strike,
                      child_generation=child.generation, status='child_pending')
        state.lots.append(child)
        state.orders.append(dict(product='option', lot_index=len(state.lots)-1, quantity=units,
            signal_step=step, fill_step=step+1, reason='child', budget=budget,
            limit_price=limit, record_index=len(state.recycling)-1))


def reconcile(state: ModelState, step: int, forward: float, t: float, sigma: float,
              config: dict, save: bool) -> float:
    value = unrealized = delta = gamma = 0.
    for lot in state.lots:
        if lot.quantity:
            greek = option_mark(lot, forward, t, sigma, config)
            value += lot.quantity*greek.price*config['option_multiplier']
            unrealized += lot.quantity*(greek.price-lot.basis)*config['option_multiplier']
            delta += lot.quantity*greek.delta
            gamma += lot.quantity*greek.gamma*config['option_multiplier']
    hedge_unrealized = state.futures.unrealized(forward, config['hedge_multiplier'])
    nav = state.cash + value + hedge_unrealized
    attributed = state.option_realized+unrealized+state.futures.realized+hedge_unrealized-state.fees
    if abs(nav-attributed) > 1e-6:
        raise AssertionError('synthetic cash/position accounting does not reconcile')
    if save:
        state.risk.append(dict(variant=state.variant, step=step, forward=forward, atm_iv=sigma,
            remaining_dte=t*365, cash=state.cash, option_value=value, nav=nav,
            normalized_delta=delta+state.futures.quantity*config['hedge_multiplier']/config['option_multiplier'],
            cash_gamma=gamma, hedge_inventory=state.futures.quantity,
            reconciliation_residual=nav-attributed, source='synthetic_model_not_market_data'))
    return delta


def simulate_path(forwards: np.ndarray, ivs: np.ndarray, config: dict,
                  save_risk: bool = True) -> dict[str, pd.DataFrame]:
    if len(forwards) != len(ivs) or len(forwards) < 3 or not np.isfinite(forwards).all() or min(forwards) <= 0:
        raise ValueError('invalid synthetic path')
    if not np.isfinite(ivs).all() or min(ivs) <= 0:
        raise ValueError('invalid synthetic IV path')
    if len(forwards) != config['steps']+1 or not np.isclose(forwards[0],config['initial_forward']) or not np.isclose(ivs[0],config['initial_iv']):
        raise ValueError('path must agree with the declared initial observation and step count')
    if not 0 < config['exit_dte'] < config['minimum_child_dte'] <= config['entry_dte']:
        raise ValueError('model requires positive exit DTE and a longer child-entry maturity cutoff')
    legs, candidates = initial_book(config)
    states = [ModelState(v) for v in VARIANTS]
    last = len(forwards)-1
    for state in states:
        for i, leg in enumerate(legs):
            state.lots.append(ModelLot(lot_id=f'original_{i}', strike=leg['strike'], right=leg['right'],
                                       component=leg['component'], pending=True))
            state.orders.append(dict(product='option', lot_index=i, quantity=leg['quantity'],
                                     signal_step=0, fill_step=1, reason='entry'))
    for step in range(1, last+1):
        t = (config['entry_dte']-(config['entry_dte']-config['exit_dte'])*step/last)/365
        forward, sigma = float(forwards[step]), float(ivs[step])
        for state in states:
            apply_orders(state, step, forward, t, sigma, config)
            delta = reconcile(state, step, forward, t, sigma, config, save_risk)
            if step == 1 and save_risk:
                geometry(state, step, forward, t, sigma, config, 'initial', 'initial')
            if step == last:
                continue
            exiting = step == last-1
            for index, lot in enumerate(state.lots):
                if not lot.quantity or lot.pending:
                    continue
                if exiting:
                    lot.pending = True
                    state.orders.append(dict(product='option', lot_index=index, quantity=-lot.quantity,
                                             signal_step=step, fill_step=step+1, reason='exit'))
                elif (state.variant in ('H','C') and lot.quantity > 0 and not lot.activated
                      and lot.generation < config['max_generations'] and t*365 >= config['minimum_child_dte']):
                    greek = option_mark(lot, forward, t, sigma, config)
                    if abs(greek.delta) >= config['activation_delta']:
                        q = max(1, floor(lot.quantity*config['harvest_fraction']))
                        lot.activated, lot.pending = True, True
                        state.orders.append(dict(product='option', lot_index=index, quantity=-q,
                            signal_step=step, fill_step=step+1, reason='harvest',
                            activation_delta=greek.delta, event_id=f'{lot.lot_id}_{step}'))
            if state.variant == 'A' or state.pending_hedge:
                continue
            normalized = delta+state.futures.quantity*config['hedge_multiplier']/config['option_multiplier']
            if exiting or abs(normalized) > config['delta_band']:
                target = 0 if exiting else hedge_target(delta, config['option_multiplier'], config['hedge_multiplier'])
                q = target-state.futures.quantity
                if q:
                    state.pending_hedge = True
                    state.orders.append(dict(product='future', quantity=q, signal_step=step,
                                             fill_step=step+1, reason='close' if exiting else 'hedge'))
    records = []
    for state in states:
        if any(l.quantity or l.pending for l in state.lots) or state.futures.quantity or state.orders:
            raise AssertionError('synthetic position disappears or remains unresolved')
        cash_sum = sum(row['cash_flow'] for row in state.trades)
        if abs(cash_sum-state.cash) > 1e-6:
            raise AssertionError('synthetic final ledger fails reconciliation')
        records.append(dict(variant=state.variant, net_pnl=state.cash, fees=state.fees,
            slippage_pnl=state.slippage, gross_pnl=state.cash+state.fees-state.slippage,
            option_cash_pnl=sum(x['cash_flow'] for x in state.trades if x['product']=='option'),
            hedge_cash_pnl=sum(x['cash_flow'] for x in state.trades if x['product']=='future'),
            transactions=len(state.trades), harvested=len(state.recycling),
            children_filled=sum(r['status']=='child_filled' for r in state.recycling),
            max_generation=max((l.generation for l in state.lots if any(
                tr.get('lot_id')==l.lot_id for tr in state.trades)), default=0),
            source='synthetic_model_not_historical'))
    frames = dict(summary=pd.DataFrame(records), quantity_candidates=candidates)
    for key, attr in [('trade_ledger','trades'),('recycling_ledger','recycling'),('risk','risk'),('gamma_profiles','profiles')]:
        rows = [row for state in states for row in getattr(state, attr)]
        frames[key] = pd.DataFrame(rows)
    comparison = frames['summary'].set_index('variant').net_pnl
    frames['paired_comparisons'] = pd.DataFrame([dict(B_minus_A=comparison.B-comparison.A,
        H_minus_B=comparison.H-comparison.B,C_minus_H=comparison.C-comparison.H,
        C_minus_B=comparison.C-comparison.B)])
    return frames


def deterministic_paths(config: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    count = config['steps']
    x = np.linspace(0,1,count+1)
    specifications = {
        'flat': ([0,1],[1,1]),
        'slow_up': ([0,1],[1,1.05]),
        'slow_down': ([0,1],[1,.95]),
        'persistent_crash': ([0,.25,.5,.75,1],[1,.86,.73,.62,.53]),
        'persistent_rally': ([0,.25,.5,.75,1],[1,1.15,1.32,1.52,1.75]),
        'crash_reversal': ([0,.45,1],[1,.76,1.04]),
        'rally_reversal': ([0,.45,1],[1,1.24,.96]),
    }
    result = {name:(config['initial_forward']*np.interp(x, times, levels),
                    np.full(count+1, config['initial_iv'])) for name,(times,levels) in specifications.items()}
    result['rough_flat'] = (config['initial_forward']*np.exp(.025*np.sin(12*np.pi*x)),
                            np.full(count+1, config['initial_iv']))
    crash = result['crash_reversal'][0]
    result['crash_vol_spike'] = (crash, config['initial_iv']+1.5*np.maximum(-np.log(crash/config['initial_forward']),0))
    return result


def stochastic_path(config: dict, seed: int, realized_vol: float, jumps: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dt = (config['entry_dte']-config['exit_dte'])/365/config['steps']
    noise = rng.normal(size=config['steps'])
    increments = -.5*realized_vol**2*dt+realized_vol*sqrt(dt)*noise
    if jumps:
        intensity, mean, vol = 3., -.10, .07
        numbers = rng.poisson(intensity*dt, size=config['steps'])
        increments += np.array([rng.normal(mean,vol,size=n).sum() if n else 0. for n in numbers])
        increments -= intensity*(exp(mean+.5*vol**2)-1)*dt
    forwards = config['initial_forward']*np.exp(np.r_[0,np.cumsum(increments)])
    return forwards, np.full(len(forwards), config['initial_iv'])


def run_mechanisms(config: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    all_tables: dict[str,list] = {}
    generated = []
    cases = list(deterministic_paths(config).items())
    for regime, vol, jumps in [('low_realized',.10,False),('matched_diffusion',.20,False),
                               ('high_realized',.35,False),('unpriced_jump_model',.12,True)]:
        for i in range(config['paths_per_regime']):
            seed = config['seed']+i
            cases.append((f'{regime}_{i}', stochastic_path(config,seed,vol,jumps)))
    for number,(name,(forwards,ivs)) in enumerate(cases):
        tables = simulate_path(forwards,ivs,config,save_risk=number<9)
        regime = name if number<9 else name.rsplit('_',1)[0]
        for table,frame in tables.items():
            if frame.empty or (table=='quantity_candidates' and number>0):
                continue
            frame = frame.copy();frame['path_id']=name;frame['regime']=regime
            all_tables.setdefault(table,[]).append(frame)
        if number<9:
            generated.append(pd.DataFrame(dict(path_id=name,step=np.arange(len(forwards)),forward=forwards,atm_iv=ivs)))
    merged = {key:pd.concat(value,ignore_index=True) for key,value in all_tables.items()}
    for key,frame in merged.items():
        frame.to_parquet(output/f'{key}.parquet',index=False)
    merged['trade_ledger'].to_parquet(output/'trades.parquet',index=False)
    merged['risk'].to_parquet(output/'equity.parquet',index=False)
    pd.concat(generated).to_parquet(output/'generated_paths.parquet',index=False)
    paired=merged['paired_comparisons']
    mc=paired[paired.regime.isin(['low_realized','matched_diffusion','high_realized','unpriced_jump_model'])]
    rows=[]
    for regime,g in mc.groupby('regime'):
        for metric in ['B_minus_A','H_minus_B','C_minus_H','C_minus_B']:
            values=g[metric];se=values.std(ddof=1)/sqrt(len(values)) if len(values)>1 else np.nan
            rows.append(dict(regime=regime,contrast=metric,paths=len(values),mean=values.mean(),
                             median=values.median(),standard_error=se,lower_95=values.mean()-1.96*se,
                             upper_95=values.mean()+1.96*se,meaning='Monte_Carlo_model_uncertainty_not_market_evidence'))
    pd.DataFrame(rows).to_parquet(output/'monte_carlo_comparisons.parquet',index=False)
    profiles=merged['gamma_profiles']
    keys=['path_id','event_id','step','shock']
    after=profiles[(profiles.variant=='C')&(profiles.label=='post_roll')]
    before=profiles[(profiles.variant=='C')&(profiles.label=='matched_pre_roll')]
    if len(after):
        net=after.merge(before,on=keys,suffixes=('_after','_before'))
        net['gamma_change']=net.cash_gamma_after-net.cash_gamma_before
        net.to_parquet(output/'net_gamma_restoration.parquet',index=False)
    peaks=[]
    selected=profiles[(profiles.variant=='C') & profiles.label.isin(['matched_pre_roll','post_roll'])]
    for (path,event),group in selected.groupby(['path_id','event_id']):
        for side,sign in [('left',-1),('right',1)]:
            for label,frame in group[group.shock*sign>=0].groupby('label'):
                peak=frame.loc[frame.cash_gamma.idxmax()]
                peaks.append(dict(path_id=path,event_id=event,side=side,label=label,
                    peak_shock=float(peak.shock) if peak.cash_gamma>0 else None,
                    peak_gamma=float(peak.cash_gamma),grid_limited=True))
    pd.DataFrame(peaks).to_parquet(output/'gamma_peak_locations.parquet',index=False)
    (output/'effective_config.json').write_text(json.dumps(config,indent=2))
    audit=dict(status='synthetic_mechanism_experiment',historical_market_data=False,
               source_files=[],paths=len(cases),seed=config['seed'],quote_model='Black76, exogenous flat/skew IV',
               fills='Generated adverse-side model prices at next model step; never historical observations.',
               clock='Equally spaced model time across 25 calendar days, 20*78 decisions by default; no NYSE calendar inference.',
               jump_model='Jump risk absent from Black quote prices by construction: apparent edge is assumed mispricing, not discovered.',
               omitted='Actual liquidity, US assignment/delivery, basis, historical spreads/fees and margin.',
               hypothesis='Gamma relocation can be demonstrated; profitable historical renewal cannot be established by simulations.')
    (output/'data_audit.json').write_text(json.dumps(audit,indent=2))
    (output/'input_coverage.json').write_text(json.dumps(audit,indent=2))
    (output/'assumptions.json').write_text(json.dumps(audit,indent=2))
    result=dict(status='model_only',paths=len(cases),historical_profitability_established=False,
                maximum_generation=int(merged['summary'].max_generation.max()),
                filled_children=int((merged['recycling_ledger'].status=='child_filled').sum()) if 'recycling_ledger' in merged else 0)
    (output/'summary.json').write_text(json.dumps(result,indent=2))
    model_charts(merged,output)
    return result


def model_charts(tables: dict, output: Path) -> None:
    risk=tables['risk']
    for name,group in risk.groupby('path_id'):
        fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True)
        for variant,data in group.groupby('variant'):
            axes[0].plot(data.step,data.forward,label=variant,linewidth=.7)
            axes[1].plot(data.step,data.nav,label=variant)
            axes[2].plot(data.step,data.cash_gamma,label=variant)
            axes[3].plot(data.step,data.hedge_inventory,label=variant)
        for ax,label in zip(axes,['Generated forward','Synthetic PnL, $','Cash gamma','Hedge units']):
            ax.set_ylabel(label)
        axes[0].legend();axes[0].set_title(f'MODEL ONLY: {name}')
        fig.tight_layout();fig.savefig(output/f'model_{name}.png',dpi=120);plt.close(fig)
    profiles=tables['gamma_profiles']
    for name,g in profiles[(profiles.variant=='C') & profiles.label.isin(['matched_pre_roll','post_roll'])].groupby('path_id'):
        fig,ax=plt.subplots(figsize=(10,5))
        for (event,label),frame in g.groupby(['event_id','label']):
            ax.plot(frame.shock,frame.cash_gamma,label=f'{event} {label}',linewidth=.8)
        ax.set(xlabel='Forward shock, frozen strike IV',ylabel='Cash gamma',title=f'MODEL ONLY gamma renewal: {name}')
        ax.legend(fontsize=6);fig.tight_layout();fig.savefig(output/f'gamma_{name}.png',dpi=120);plt.close(fig)
