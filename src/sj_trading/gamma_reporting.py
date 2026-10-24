"""Tables and figures consume actual Result objects only; no demo performance."""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sj_trading.gamma_scalping import Result


def research_figures(results: dict[str, Result], sensitivity: pd.DataFrame) -> list:
    if not results:
        return []
    figures = []
    plt.rcParams.update({'figure.figsize': (11, 4.5), 'axes.grid': True, 'grid.alpha': .2,
                         'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

    def new(title: str, ylabel: str):
        fig, ax = plt.subplots(layout='constrained')
        ax.set(title=title, ylabel=ylabel)
        figures.append(fig)
        return ax

    ax = new('1. Cumulative net P&L', 'NTD')
    for name, result in results.items():
        ax.plot(result.daily.date, result.daily.net_pnl.cumsum(), label=name)
    ax.legend(ncol=3)
    ax = new('2. Drawdown from running equity peak', 'NTD')
    for name, result in results.items():
        ax.plot(result.daily.date, result.daily.drawdown, label=name)
    ax.legend(ncol=3)
    primary = results.get('daily', next(iter(results.values())))
    d, t = primary.daily, primary.trades
    ax = new('3. Entry implied vs subsequent realized volatility', 'Annualized volatility (%)')
    ax.plot(t.entry, t.entry_iv*100, 'o-', label='Execution entry IV')
    ax.plot(t.entry, t.realized_vol*100, 'o-', label='Subsequent RV (ex post)')
    ax.legend()
    ax = new('4. Remaining delta after integer TMF hedge', 'NTD per index point')
    ax.plot(d.date, d.delta, label='Option delta')
    ax.plot(d.date, d.residual_delta, label='Residual option + TMF delta')
    ax.axhline(0, color='black', lw=.7)
    ax.legend()
    ax = new('5. Actual held TMF hedge', 'Contracts (negative = short)')
    ax.step(d.date, d.hedge, where='post')
    ax = new('6. Gross trading P&L vs net P&L', 'NTD')
    pd.DataFrame({name: {'gross': r.trades.gross_pnl.sum(), 'net': r.trades.net_pnl.sum()}
                  for name, r in results.items()}).T.plot.bar(ax=ax, rot=25)
    ax = new('7. Transaction cost scenarios (illustrative)', 'Net P&L (NTD)')
    subset = sensitivity.loc[(sensitivity.parameter == 'costs') & sensitivity.status.eq('exploratory')] if not sensitivity.empty else pd.DataFrame()
    if not subset.empty:
        subset.pivot(index='value', columns='policy', values='net_pnl').reindex(['zero','low','medium','high']).plot.bar(ax=ax, rot=0)
    else:
        ax.text(.5,.5,'No executable cost sensitivity runs',ha='center',transform=ax.transAxes)
    ax = new('8. Hedge policy: turnover vs net P&L', 'Net P&L (NTD)')
    ax.set_xlabel('Executed TMF rebalances / closes')
    for name, result in results.items():
        x, y = result.daily.hedge_transactions.sum(), result.daily.net_pnl.sum()
        ax.scatter(x, y)
        ax.annotate(name, (x, y))
    ax = new('9. Realized minus implied variance vs hedged net P&L', 'Trade net P&L (NTD)')
    ax.set_xlabel('Annualized variance spread (unit volatility squared)')
    for name, result in results.items():
        if name != 'unhedged':
            ax.scatter(result.trades.variance_spread, result.trades.net_pnl, label=name, alpha=.6)
    ax.axhline(0, color='black', lw=.7)
    ax.legend(ncol=3)
    ax = new('10. Trade-level net P&L distribution', 'Trade count')
    ax.set_xlabel('Net P&L (NTD)')
    for name, result in results.items():
        ax.hist(result.trades.net_pnl, bins=min(20, max(1, len(result.trades))), alpha=.4, label=name)
    ax.legend(ncol=3)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout='constrained')
    for ax, column, unit in zip(axes, ['gamma','theta','vega'], ['NTD / point²','NTD / calendar day','NTD / 1 vol point']):
        values = d[column] / (365 if column == 'theta' else 100 if column == 'vega' else 1)
        ax.plot(d.date, values)
        ax.set_ylabel(f'{column.title()} ({unit})')
    axes[0].set_title('11. Portfolio Greek exposures')
    figures.append(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout='constrained')
    for column in ['equity','cash','margin','available_cash']:
        axes[0].plot(d.date, d[column], label=column)
    axes[0].set(title='12. Capital and simplified TMF margin', ylabel='NTD')
    axes[0].legend(ncol=4)
    axes[1].plot(d.date, d.margin_utilization*100)
    axes[1].set_ylabel('Initial margin / equity (%)')
    figures.append(fig)
    for index in [0, 1, 2, 3, 4, 10, 11]:
        for axis in figures[index].axes:
            locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    return figures


def regime_tables(results: dict[str, Result], data: pd.DataFrame) -> pd.DataFrame:
    """Entry regimes use ONLY observations strictly before entry, same contract.

    Fixed descriptive cutoffs, not optimized. Fewer than 20 observations is
    unknown. IV/RV outcome buckets are separately labeled ex-post.
    """
    rows = []
    for name, result in results.items():
        for trade in result.trades.to_dict('records'):
            orders = result.orders
            ids = orders.loc[orders.trade_id.eq(trade['trade_id']) & orders.instrument.eq('TMF'), 'contract']
            if ids.empty:
                candidates = data.loc[data.instrument.eq('TMF') & data.expiry.eq(trade['expiry']), 'contract'].unique()
                code = candidates[0] if len(candidates) == 1 else None
            else:
                code = ids.iloc[0]
            before = data.loc[data.contract.eq(code) & (data.date < trade['entry'])].sort_values('date').tail(21)
            trend = vol = 'unknown (insufficient prior history)'
            if len(before) == 21 and before.close.notna().all():
                move = before.close.iloc[-1]/before.close.iloc[0]-1
                trend = 'up' if move > .02 else 'down' if move < -.02 else 'sideways'
                elapsed = (before.date.iloc[-1]-before.date.iloc[0]).days/365
                rv = np.sqrt(np.square(np.diff(np.log(before.close))).sum()/elapsed)
                vol = 'high' if rv >= .25 else 'low' if rv < .15 else 'middle'
            rows.append(dict(policy=name, year=trade['entry'].year, trend=trend, prior_volatility=vol,
                             iv_rv_bucket_ex_post=trade['iv_rv_bucket'], net_pnl=trade['net_pnl']))
    return pd.DataFrame(rows)
