"""Descriptive research diagnostics. No parameter ranking or causal regression claims."""
from itertools import product
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def path_metrics(ticks: pd.DataFrame, minutes: int = 5) -> dict:
    # Known outright contract only. Empty intervals stay missing; no forward fill.
    bars = ticks.set_index('timestamp').price.resample(f'{minutes}min', closed='right', label='right').last()
    returns = np.log(bars / bars.shift(1)).dropna().to_numpy()
    prices = ticks.price.to_numpy()
    total_return = float(np.log(prices[-1] / prices[0]))
    rv = float(sum(returns ** 2))
    return dict(return_=total_return, RV=rv, RQ=float(len(returns) / 3 * sum(returns ** 4)),
                PR=rv - total_return ** 2, intraday_range=float(prices.max() / prices.min() - 1),
                max_drawdown=float(np.min(prices / np.maximum.accumulate(prices) - 1)),
                max_rally=float(np.max(prices / np.minimum.accumulate(prices) - 1)),
                sign_reversals=int(sum(returns[1:] * returns[:-1] < 0)),
                bar_count=len(returns), missing_bars=int(bars.isna().sum()),
                session_open=float(prices[0]), session_close=float(prices[-1]))


def return_buckets(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    records = []
    labels = ['strong_downside', 'moderate_downside', 'quiet', 'moderate_upside', 'strong_upside']
    for mode in ('fixed', 'empirical'):
        data = frame.copy()
        data['bucket'] = (pd.cut(data.return_, [-np.inf, -.03, -.01, .01, .03, np.inf], labels=labels)
                          if mode == 'fixed' else pd.cut(data.return_.rank(method='average', pct=True),
                          [0, .1, .3, .7, .9, 1], labels=labels, include_lowest=True))
        for (variant, bucket), group in data.groupby(['variant', 'bucket'], observed=True):
            p = group.daily_pnl.dropna()
            if len(p):
                records.append(dict(mode=mode, variant=variant, bucket=str(bucket), count=len(p),
                                    mean=p.mean(), median=p.median(), p10=p.quantile(.1),
                                    p90=p.quantile(.9), win_rate=(p > 0).mean()))
    return pd.DataFrame(records)


def tail_concentration(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, group in summary[summary.complete].groupby('variant'):
        pnl = group.net_pnl.sort_values(ascending=False)
        total = pnl.sum()
        positive = pnl[pnl > 0]
        for n in (0, 1, 3, 5, 10):
            rows.append(dict(variant=variant, exclude_best=n, books=len(pnl),
                             removed_profitable_books=min(n, len(positive)),
                             remaining_pnl=total-positive.head(n).sum(), total_pnl=total,
                             top_share=positive.head(n).sum() / total if total > 0 else np.nan,
                             top_positive_profit_share=positive.head(n).sum()/positive.sum() if len(positive) else np.nan))
    return pd.DataFrame(rows)


def event_diagnostics(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if daily.empty:
        return pd.DataFrame(), pd.DataFrame()
    regressions = []
    for variant, group in daily.groupby('variant'):
        clean = group.dropna(subset=['daily_pnl', 'return_', 'RV', 'RQ', 'PR'])
        x = clean[['return_', 'RV', 'RQ', 'PR']].to_numpy()
        if len(x) >= 8:
            # Scaled regressors help conditioning; include rank/condition number.
            scale = np.maximum(x.std(axis=0), 1e-12)
            design = np.column_stack([np.ones(len(x)), x / scale])
            beta, _, rank, _ = np.linalg.lstsq(design, clean.daily_pnl, rcond=None)
            residual = clean.daily_pnl.to_numpy() - design @ beta
            total_variation = float(sum((clean.daily_pnl - clean.daily_pnl.mean()) ** 2))
            for name, coefficient in zip(['alpha', 'return_', 'RV', 'RQ', 'PR'],
                                         np.r_[beta[0], beta[1:] / scale]):
                regressions.append(dict(variant=variant, term=name, coefficient=coefficient,
                                        observations=len(x), rank=rank, condition=np.linalg.cond(design),
                                        r_squared=1-float(sum(residual**2))/total_variation if total_variation else np.nan,
                                        interpretation='descriptive_only_correlated_regressors'))
    events = []
    market = daily.drop_duplicates(['date', 'book_id']).sort_values('date')
    threshold = market.return_.abs().quantile(.9)
    for i in range(len(market)):
        row = market.iloc[i]
        if abs(row.return_) >= threshold:
            events.append(dict(date=row.date, book_id=row.book_id,
                               event='large_downside' if row.return_ < 0 else 'large_upside'))
        if row.RQ >= market.RQ.quantile(.9):
            events.append(dict(date=row.date, book_id=row.book_id, event='high_quarticity'))
        if row.max_drawdown < -.02 and row.max_rally > .02:
            events.append(dict(date=row.date, book_id=row.book_id, event='intraday_reversal'))
        if i:
            previous = market.iloc[i - 1]
            # Adjacent observed sessions within same book, not adjacent calendar days.
            if (previous.book_id == row.book_id and pd.Timestamp(row.date) - pd.Timestamp(previous.date) <= pd.Timedelta(days=4)
                    and previous.return_ * row.return_ < 0 and
                    min(abs(previous.return_), abs(row.return_)) >= threshold):
                events.append(dict(date=row.date, previous_date=previous.date, book_id=row.book_id,
                                   event='two_session_reversal'))
    event_frame = pd.DataFrame(events)
    if not event_frame.empty:
        event_frame = event_frame.merge(daily, on=['date', 'book_id'], how='left')
        previous = daily[['date', 'book_id', 'variant', 'daily_pnl', 'nav']].rename(
            columns={'date': 'previous_date', 'daily_pnl': 'first_move_pnl', 'nav': 'first_move_nav'})
        if 'previous_date' in event_frame:
            event_frame = event_frame.merge(previous, on=['previous_date', 'book_id', 'variant'], how='left')
            event_frame['two_session_pnl'] = event_frame.first_move_pnl + event_frame.daily_pnl
    return event_frame, pd.DataFrame(regressions)


def wing_research(tables: dict, multiplier: float) -> pd.DataFrame:
    wings, ledger = tables['entry_wings'], tables['trade_ledger']
    if wings.empty or ledger.empty:
        return pd.DataFrame()
    rows = []
    for wing in wings.to_dict('records'):
        book = tables['book_summary'][tables['book_summary'].book_id == wing['book_id']]
        final = float(book.iloc[0].final_underlying)
        from .model import payoff
        for variant in sorted(ledger.variant.unique()):
            own = ledger[(ledger.book_id == wing['book_id']) & (ledger.variant == variant) &
                         (ledger.component == wing['component'])]
            if own.empty:
                continue
            descendants = ledger[(ledger.book_id == wing['book_id']) & (ledger.variant == variant) &
                                 (ledger.component == f'recycled_{wing["right"]}')]
            cost = -own.loc[own.reason == 'entry', 'cash_flow'].sum()
            proceeds = own.loc[own.reason != 'entry', 'cash_flow'].sum()
            marks = tables.get('mark_ledger', pd.DataFrame())
            max_mark = np.nan
            if len(marks):
                observed = marks[(marks.book_id == wing['book_id']) & (marks.variant == variant) &
                                 (marks.component == wing['component'])]
                max_mark = observed.mark.max()
            rows.append({**wing, 'variant': variant, 'actual_entry_spend': cost,
                         'realized_exit_proceeds': proceeds, 'wing_cash_pnl': proceeds - cost,
                         'descendant_cash_pnl': descendants.cash_flow.sum() if len(descendants) else 0,
                         'max_observed_exit_fill': own.loc[own.quantity < 0, 'execution_price'].max(),
                         'max_daily_risk_mark': max_mark,
                         'expiry_payoff_if_held': wing['quantity'] * payoff(final, wing['strike'], wing['right']) * multiplier,
                         'hedge_contribution_book': float(book[book.variant == variant].iloc[0].hedge_cash_pnl)})
    return pd.DataFrame(rows)


def diagnose(tables: dict, output: Path, config: dict) -> dict:
    summary = tables['book_summary']
    ledger = tables['trade_ledger']
    if len(ledger):
        keys = ['book_id', 'lot_id', 'timestamp', 'signal_timestamp', 'strike', 'right', 'quantity', 'execution_price', 'reason']
        a = ledger[ledger.variant == 'A'][keys].reset_index(drop=True)
        b = ledger[ledger.variant == 'B'][keys].reset_index(drop=True)
        if not a.equals(b):
            raise AssertionError('A/B must have identical option trades for causal hedge comparison')
        # Expiration geometry uses actual modeled entry fills and configured costs.
        from .book import expiration_geometry
        curves = []
        for book_id, book in summary[summary.variant == 'A'].groupby('book_id'):
            entry = ledger[(ledger.variant == 'A') & (ledger.book_id == book_id) & (ledger.reason == 'entry')]
            if len(entry) != 4 or book.iloc[0].failed_entry:
                continue
            legs = entry[['strike', 'right', 'quantity']].to_dict('records')
            curve, geometry = expiration_geometry(legs, float(book.iloc[0].entry_forward),
                entry.cash_flow.sum() / config['multipliers']['TXO'], config['multipliers']['TXO'])
            curve['book_id'] = book_id
            curve['premium_basis'] = 'actual_modeled_entry_cash_after_costs'
            curves.append(curve)
            for key, value in geometry.items():
                summary.loc[summary.book_id == book_id, key] = value
        if curves:
            tables['payoff_geometry'] = pd.concat(curves, ignore_index=True)
    daily = tables['daily_nav'].copy()
    paths = tables['path_metrics'].drop_duplicates(['book_id', 'date']) if not tables['path_metrics'].empty else pd.DataFrame()
    if len(paths):
        paths = paths.sort_values(['book_id', 'date']).copy()
        previous_close = paths.groupby('book_id').session_close.shift(1)
        paths['close_to_close_return'] = np.log(paths.session_close / previous_close)
        paths['overnight_log_return'] = np.log(paths.session_open / previous_close)
    if not daily.empty:
        daily = daily.sort_values(['variant', 'book_id', 'date'])
        # Preserve missing NAV: never bridge a missing mark with a fabricated zero.
        daily['daily_pnl'] = daily.groupby(['variant', 'book_id']).nav.diff()
        first = daily.groupby(['variant', 'book_id']).cumcount() == 0
        daily.loc[first, 'daily_pnl'] = daily.loc[first, 'nav']
        daily = daily.merge(paths, on=['date', 'book_id'], how='left') if len(paths) else daily
    tables['daily_analysis'] = daily
    tables['return_buckets'] = return_buckets(daily) if len(paths) else pd.DataFrame()
    if len(paths):
        final_sessions = paths.sort_values('date').groupby('book_id').tail(1)[['book_id', 'session_close']]
        cycles = summary[summary.complete].merge(final_sessions, on='book_id')
        if len(cycles):
            cycles['return_'] = np.log(cycles.session_close / cycles.entry_forward)
            cycles['daily_pnl'] = cycles.net_pnl
            cycles['outcome_definition'] = 'entry_forward_to_exit_day_regular_close_ex_post_not_a_fill'
            tables['cycle_outcomes'] = cycles
            tables['cycle_return_buckets'] = return_buckets(cycles)
    tables['tail_concentration'] = tail_concentration(summary)
    tables['event_summary'], tables['descriptive_regression'] = event_diagnostics(daily) if len(paths) else (pd.DataFrame(), pd.DataFrame())
    tables['wing_research'] = wing_research(tables, config['multipliers']['TXO'])
    wings = tables['wing_research']
    if len(wings):
        if len(paths):
            severity = paths.assign(absolute_session_return=paths.return_.abs()).groupby('book_id').agg(
                max_absolute_session_return=('absolute_session_return', 'max'),
                cycle_RV=('RV', 'sum'), cycle_RQ=('RQ', 'sum'), cycle_PR=('PR', 'sum')).reset_index()
            wings = wings.merge(severity, on='book_id')
            wings['initial_premium_forward_ratio'] = wings.observed_signal_premium / wings.entry_forward
            # Ex-post descriptive bins only; never used in signals or sizing.
            wings['initial_cost_bucket'] = pd.cut(wings.initial_premium_forward_ratio.rank(pct=True),
                [0, 1/3, 2/3, 1], labels=['cheap', 'middle', 'expensive'], include_lowest=True)
            wings['path_severity_bucket'] = pd.cut(wings.max_absolute_session_return.rank(pct=True),
                [0, 1/3, 2/3, 1], labels=['mild', 'middle', 'severe'], include_lowest=True)
            tables['wing_research'] = wings
            tables['tail_cost_severity'] = wings.groupby(
                ['variant', 'right', 'initial_cost_bucket', 'path_severity_bucket'], observed=True).agg(
                cycles=('book_id', 'nunique'), wing_spend=('actual_entry_spend', 'sum'),
                exit_proceeds=('realized_exit_proceeds', 'sum'), wing_pnl=('wing_cash_pnl', 'sum'),
                descendant_pnl=('descendant_cash_pnl', 'sum')).reset_index()
        tables['wing_spend_payoff'] = wings.groupby(['variant', 'right']).agg(
            cycles=('book_id', 'nunique'), cumulative_wing_spend=('actual_entry_spend', 'sum'),
            cumulative_exit_proceeds=('realized_exit_proceeds', 'sum'),
            cumulative_descendant_pnl=('descendant_cash_pnl', 'sum')).reset_index()
    comparisons = summary.pivot(index='book_id', columns='variant', values='net_pnl')
    if {'A', 'B', 'C'} <= set(comparisons):
        comparisons['B_minus_A'] = comparisons.B - comparisons.A
        comparisons['C_minus_B'] = comparisons.C - comparisons.B
    if {'B', 'H'} <= set(comparisons):
        comparisons['H_minus_B'] = comparisons.H - comparisons.B
    if {'C', 'H'} <= set(comparisons):
        comparisons['C_minus_H'] = comparisons.C - comparisons.H
    tables['paired_comparisons'] = comparisons.reset_index()
    # Matched gamma differences isolate the addition of fresh inventory.
    profiles = tables['gamma_profiles']
    if not profiles.empty:
        slope_rows = []
        for keys, group in profiles.groupby(['book_id', 'variant', 'timestamp', 'label']):
            for side in (-1, 1):
                branch = group[group.shock * side >= 0].copy()
                branch['absolute_log_shock'] = abs(np.log1p(branch.shock))
                branch = branch.sort_values('absolute_log_shock')
                branch['outward_gamma_derivative'] = np.gradient(branch.gamma, branch.absolute_log_shock)
                branch['side'] = 'put' if side == -1 else 'call'
                slope_rows.append(branch)
        tables['outward_gamma_slope'] = pd.concat(slope_rows, ignore_index=True)
        before = profiles[profiles.label == 'matched_before_child']
        after = profiles[profiles.label == 'after_recycling']
        tables['gamma_restoration'] = after.merge(before, on=['book_id', 'variant', 'timestamp', 'shock'], suffixes=('_after', '_before'))
        if len(tables['gamma_restoration']):
            tables['gamma_restoration']['incremental_gamma'] = tables['gamma_restoration'].gamma_after - tables['gamma_restoration'].gamma_before
        original = profiles[profiles.label == 'matched_before_harvest_inventory']
        net_gamma = after.merge(original, on=['book_id', 'variant', 'timestamp', 'shock'], suffixes=('_after', '_before'))
        if len(net_gamma):
            net_gamma['net_gamma_change'] = net_gamma.gamma_after - net_gamma.gamma_before
            tables['gamma_recycling_net'] = net_gamma
    for name, frame in tables.items():
        frame.to_parquet(output / f'{name}.parquet', index=False)
    tables['trade_ledger'].to_parquet(output / 'trades.parquet', index=False)
    tables['daily_nav'].to_parquet(output / 'equity.parquet', index=False)
    completed = summary[summary.complete]
    metrics = completed.groupby('variant').agg(books=('net_pnl', 'size'), net_pnl=('net_pnl', 'sum'),
        gross_pnl=('gross_pnl', 'sum'), costs=('costs', 'sum'), slippage_pnl=('slippage_pnl', 'sum'),
        hedge_cash_pnl=('hedge_cash_pnl', 'sum'), option_cash_pnl=('option_cash_pnl', 'sum')).reset_index()
    metrics.to_parquet(output / 'metrics.parquet', index=False)
    result = dict(requested_start=config['start'], requested_end=config['end'],
                  candidate_books=int(summary.book_id.nunique()),
                  entered_books=int(summary[summary.entered].book_id.nunique()),
                  completed_books=int(completed.book_id.nunique()), metrics=metrics.to_dict('records'),
                  intact_package_books=int(summary[summary.entered & ~summary.failed_entry].book_id.nunique()),
                  partial_unwind_books=int(summary[summary.failed_entry].book_id.nunique()),
                  interpretation='trade-tick-based modeled execution under stated latency/slippage assumptions',
                  warning='Zero default fees/taxes; no historical bid/ask, margin or capacity proof. Small sample is not evidence of underpricing.')
    questions = research_answers(tables, metrics, result)
    (output / 'research_questions.json').write_text(json.dumps(questions, indent=2, default=str))
    (output / 'summary.json').write_text(json.dumps(result, indent=2))
    findings = [f"Requested {config['start']} through {config['end']}; {result['entered_books']} entered books; {result['completed_books']} fully reconciled books.",
                'H1: Report wing spend versus proceeds across ALL cycles; profitable tails alone do not establish underpricing.',
                'H2: B-A isolates mechanical hedge contribution with identical options; inspect paired_comparisons and costs.',
                'H3: C-B isolates recycling; inspect genealogy and matched outward gamma restoration, including zero-event samples.',
                'H4: Inspect return buckets and descriptive regression. RQ=N/3 sum(r^4), PR=RV-intraday_log_return^2; no causal inference.',
                'Holdout survival, bilateral tail means and event concentration require adequate completed cycles; missing/empty samples are inconclusive.']
    (output / 'findings.txt').write_text('\n'.join(findings) + '\n')
    with (output / 'findings.txt').open('a') as stream:
        stream.write('\nMeasured answers (scope restricted to this run):\n')
        for key, value in questions.items():
            stream.write(f'{key}: {value}\n')
    make_charts(tables, output)
    event_book_charts(tables, output)
    return result


def research_answers(tables: dict, metrics: pd.DataFrame, result: dict) -> dict:
    summary, paired = tables['book_summary'], tables['paired_comparisons']
    a = summary[(summary.variant == 'A') & summary.entered]
    answers = dict(
        two_sided_static_tails=bool((a.far_left_slope < 0).all() and (a.far_right_slope > 0).all()) if len(a) else None,
        shoulder_minima_NTD=a[['left_shoulder_min', 'right_shoulder_min']].min().to_dict() if len(a) else {},
        hedge_increment_NTD=float(paired.B_minus_A.sum()) if 'B_minus_A' in paired and paired.B_minus_A.notna().any() else None,
        recycling_increment_NTD=float(paired.C_minus_B.sum()) if 'C_minus_B' in paired and paired.C_minus_B.notna().any() else None,
        attribution=metrics.to_dict('records'),
        candidate_entry_failure_fraction=(result['candidate_books']-result['entered_books'])/result['candidate_books'] if result['candidate_books'] else None,
        execution_survival='This run is one envelope scenario; inspect execution_stress for survival thresholds.',
        holdout='2026 frozen holdout only' if result['requested_start'].startswith('2026') else 'This is not the 2026 holdout.',
        parameter_dependence='Compare staged neighboring parameter results; no best-parameter selection is performed.',
        underpricing='Not established by profitable extremes; independent-cycle spend/payoff and execution survival are required.')
    attempts = tables.get('entry_attempts', pd.DataFrame())
    if len(attempts):
        answers['leg_attempt_execution_status_counts'] = attempts.execution_status.value_counts().to_dict()
        statuses = []
        for book, group in attempts.groupby('book_id'):
            no_trade_at_every_signal = all((g.execution_status == 'no_subsequent_trade_in_window').any()
                                           for _, g in group.groupby('signal_timestamp'))
            entered = bool(summary[(summary.book_id == book) & (summary.variant == 'A')].entered.iloc[0])
            statuses.append(dict(book_id=book, entered=entered,
                                 missing_trade_at_every_attempt=no_trade_at_every_signal))
        answers['entry_failure_breakdown'] = statuses
    if 'wing_spend_payoff' in tables:
        answers['wing_economics'] = tables['wing_spend_payoff'].to_dict('records')
    if 'gamma_restoration' in tables and len(tables['gamma_restoration']):
        g = tables['gamma_restoration']
        answers['child_gamma_addition'] = dict(events=int(g[['book_id', 'timestamp']].drop_duplicates().shape[0]),
            mean_put_tail_increment=float(g.loc[g.shock <= -.05, 'incremental_gamma'].mean()),
            mean_call_tail_increment=float(g.loc[g.shock >= .05, 'incremental_gamma'].mean()),
            interpretation='Matched inventory addition; does not prove net harvest-plus-child superiority.')
    else:
        answers['child_gamma_addition'] = 'No filled child event: renewal untested in this sample.'
    buckets = tables['return_buckets']
    if len(buckets):
        answers['ordinary_cycle_and_two_sided_daily_buckets'] = buckets[buckets['mode'] == 'fixed'].to_dict('records')
    answers['largest_event_dependence'] = tables['tail_concentration'].to_dict('records')
    events = tables['event_summary']
    if len(events) and 'two_session_pnl' in events:
        reversal = events[events.event == 'two_session_reversal']
        answers['violent_reversal_pnl'] = reversal[['date', 'variant', 'first_move_pnl', 'daily_pnl', 'two_session_pnl']].to_dict('records')
    else:
        answers['violent_reversal_pnl'] = 'No qualifying adjacent-session reversal: inconclusive.'
    regression = tables['descriptive_regression']
    answers['direction_RV_RQ_PR'] = regression.to_dict('records') if len(regression) else 'Insufficient daily observations.'
    return answers


def make_charts(tables: dict, output: Path) -> None:
    daily = tables.get('daily_analysis', pd.DataFrame())
    if len(daily):
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        for variant, group in daily.groupby('variant'):
            group = group.sort_values('date')
            # Sum completed prior-book PnL; do not fill missing current NAV.
            offset, previous, last = 0., None, 0.
            equity = []
            for row in group.itertuples():
                if previous is not None and row.book_id != previous:
                    offset += last
                equity.append(offset + row.nav)
                previous, last = row.book_id, row.nav
            dates = pd.to_datetime(group.date)
            axes[0].plot(dates, equity, label=variant)
            axes[1].plot(dates, np.array(equity) - np.maximum.accumulate(equity), label=variant)
        axes[0].set_ylabel('Cumulative PnL, NT$'); axes[1].set_ylabel('Drawdown, NT$')
        axes[0].legend(); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(output / '01_nav.png', dpi=130); plt.close(fig)
    geometry = tables.get('payoff_geometry', pd.DataFrame())
    if len(geometry):
        fig, ax = plt.subplots(figsize=(9, 5))
        for book, group in list(geometry.groupby('book_id'))[:4]:
            ax.plot(group.forward, group.pnl, label=book)
        ax.axhline(0, color='black', linewidth=.6); ax.legend(fontsize=7)
        ax.set(xlabel='Terminal underlying', ylabel='Static terminal PnL, NT$')
        fig.tight_layout(); fig.savefig(output / '02_geometry.png', dpi=130); plt.close(fig)
    risk = tables.get('risk', pd.DataFrame())
    if len(risk) and 'gamma' in risk:
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        for variant, group in risk.groupby('variant'):
            for ax, column in zip(axes, ['forward', 'normalized_delta', 'gamma', 'hedge_inventory']):
                ax.plot(group.timestamp, group[column], label=variant, linewidth=.7)
                ax.set_ylabel(column)
        axes[0].legend(); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(output / '03_path_risk_inventory.png', dpi=130); plt.close(fig)
    profiles = tables.get('gamma_profiles', pd.DataFrame())
    if len(profiles):
        fig, ax = plt.subplots(figsize=(10, 5))
        for (book, label, ts), group in list(profiles[profiles.variant == 'C'].groupby(['book_id', 'label', 'timestamp']))[:12]:
            ax.plot(group.shock, group.gamma, label=f'{book} {label}', alpha=.7)
        ax.set(xlabel='Forward shock (frozen strike IV)', ylabel='Option gamma, points')
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(output / '04_gamma_profiles.png', dpi=130); plt.close(fig)
    genealogy = tables.get('recycling_ledger', pd.DataFrame())
    if len(genealogy):
        fig, ax = plt.subplots(figsize=(12, max(3, len(genealogy)*.65)))
        for i, row in enumerate(genealogy.itertuples()):
            ax.scatter([row.harvest_timestamp], [i], color='black', s=20)
            ax.annotate(f'{row.book_id} {row.right} K={row.parent_strike:g}',
                        (row.harvest_timestamp, i), xytext=(4, 5), textcoords='offset points', fontsize=7)
            if row.child_quantity > 0:
                ax.annotate('', xy=(row.child_entry_timestamp, i+.25), xytext=(row.harvest_timestamp, i),
                            arrowprops=dict(arrowstyle='->', color='tab:green'))
                ax.annotate(f'gen {row.generation} K={row.child_strike:g} x{row.child_quantity}; spend {row.child_spend:,.0f}',
                            (row.child_entry_timestamp, i+.25), xytext=(4, -10), textcoords='offset points', fontsize=7)
            else:
                ax.annotate(row.status, (row.harvest_timestamp, i), xytext=(4, -10), textcoords='offset points', fontsize=7)
        ax.set(yticks=[], xlabel='Actual harvest/child fill timestamp', title='Convexity genealogy: filled children and failed renewals')
        fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(output / '05_genealogy.png', dpi=130); plt.close(fig)


def event_book_charts(tables: dict, output: Path) -> None:
    events = tables['event_summary']
    if events.empty:
        return
    books = set(events.book_id)
    for source in ('trade_ledger', 'hedge_ledger', 'recycling_ledger', 'risk', 'daily_nav'):
        frame = tables[source]
        if len(frame):
            frame[frame.book_id.isin(books)].to_parquet(output / f'event_{source}.parquet', index=False)
    # Largest absolute events first, not hand-picked dates. All event rows remain
    # in event_summary even though only six book figures are rendered.
    selected = events.assign(severity=events.return_.abs()).sort_values('severity', ascending=False).book_id.drop_duplicates().head(6)
    for book in selected:
        risk = tables['risk'][tables['risk'].book_id == book]
        nav = tables['daily_analysis'][tables['daily_analysis'].book_id == book]
        if 'gamma' not in risk:
            continue
        fig, axes = plt.subplots(5, 1, figsize=(11, 11), sharex=True)
        for variant, group in risk.groupby('variant'):
            for ax, name in zip([axes[0], axes[2], axes[3], axes[4]],
                                ['forward', 'normalized_delta', 'gamma', 'hedge_inventory']):
                ax.plot(group.timestamp, group[name], label=variant, linewidth=.7)
                ax.set_ylabel(name)
        for variant, group in nav.groupby('variant'):
            axes[1].plot(pd.to_datetime(group.date).dt.tz_localize('Asia/Taipei'), group.nav, label=variant)
        axes[1].set_ylabel('Book PnL, NT$'); axes[0].legend()
        axes[0].set_title(f'Algorithmic event book {book}; all transactions exported')
        fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(output / f'event_{book}.png', dpi=120); plt.close(fig)


def staged_parameters(config: dict) -> list[tuple[str, dict]]:
    """One-factor staged perturbations, no giant Cartesian optimizer."""
    specifications = [
        ('geometry', 'entry_dte', [[14, 21], [20, 30], [30, 45]]),
        ('geometry', 'wing_z', [1., 1.25, 1.5, 1.75, 2.]),
        ('geometry', 'wing_budget', [.7, .8, .9, 1.]),
        ('hedge', 'delta_band', [.1, .2, .3, .4]),
        ('hedge', 'hedge_interval_minutes', [1, 5, 15]),
        ('recycle', 'activation_delta', [.35, .5, .65]),
        ('recycle', 'recycle_fraction', [.25, .5, .75]),
        ('recycle', 'max_generations', [1, 2, 3]),
        ('diagnostic', 'iv_mode', ['constant_entry_iv']),
        ('diagnostic', 'wing_delta', [.1, .15, .2, .25]),
        ('diagnostic', 'hedge_product', ['TMF']),
        ('diagnostic', 'fractional_hedge', [True]),
        ('diagnostic', 'strict_one_lot', [True]),
    ]
    runs = []
    for stage, key, values in specifications:
        for value in values:
            override = {key: value}
            if key == 'wing_delta':
                override['wing_selector'] = 'delta'
            runs.append((f'{stage}_{key}_{value}', override))
    return runs


def execution_parameters() -> list[tuple[str, dict]]:
    return [(f'{mode}_ticks{tick}_pct{pct}', dict(execution_mode=mode, adverse_ticks=tick, premium_slippage=pct))
            for mode, pct, tick in product(['package_feasibility', 'sequential_with_unwind'], [0., .01, .025, .05], [0, 1, 2, 3])]
