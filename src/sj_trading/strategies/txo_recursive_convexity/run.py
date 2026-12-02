"""Offline entry points shared by CLI-executed research notebooks."""
from copy import deepcopy
import json
import os
from pathlib import Path

import pandas as pd

from .data import LocalData
from .engine import build_plans, run_book
from .research import diagnose, execution_parameters, staged_parameters


def run_sample(root: Path, config: dict, output: Path,
               variants: tuple[str, ...] = ('A', 'B', 'C')) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    (output / 'effective_config.json').write_text(json.dumps(config, indent=2))
    data = LocalData(root)
    plans, skips = build_plans(data, config, config['start'], config['end'])
    if not plans:
        raise ValueError('No eligible complete-expiry cycles in requested offline sample')
    collected: dict[str, list] = {}
    for plan in plans:
        print(f"Book {plan['book_id']} TX={plan['forward_contract']} hedge={plan['hedge_contract']}", flush=True)
        tables = run_book(data, plan, config, variants=variants)
        for name, frame in tables.items():
            if len(frame):
                collected.setdefault(name, []).append(frame)
        # Do not start new books while an inventory is unresolved.
        summary = tables['book_summary']
        if ((summary.open_options > 0) | (summary.open_futures != 0)).any():
            print('Stopping: unresolved inventory remains explicitly reported.', flush=True)
            break
    names = ['book_summary', 'trade_ledger', 'hedge_ledger', 'recycling_ledger', 'daily_nav',
             'risk', 'gamma_profiles', 'quantity_candidates', 'payoff_geometry', 'entry_wings', 'path_metrics', 'mark_ledger', 'entry_attempts']
    tables = {name: pd.concat(collected[name], ignore_index=True) if name in collected else pd.DataFrame() for name in names}
    skips.to_parquet(output / 'calendar_exclusions.parquet', index=False)
    audit = dict(status='executed_offline', files=list(data.sources.values()),
                 source_identity='filename_size_mtime_ns; derived caches invalidate on source change',
                 cache_version='v2', requested_start=config['start'], requested_end=config['end'],
                 planned_books=len(plans), executed_candidate_books=tables['book_summary'].book_id.nunique(),
                 missing_policy='No fabricated fills. Missing marks remain missing. Stop on unresolved inventory.',
                 option_volume='Unverified; participation is a reported-volume proxy, not capacity.',
                 futures_volume='FinMind double-sided; never equated to option volume.',
                 expiry='Full series joined to TXO actual final settlement; monthly-only baseline.',
                 futures='Fixed life-of-book; previous-day volume rank, TX expiry >= option expiry; missing monthly TX dates use validated monthly TXO proxy.',
                 session=f'Asia/Taipei localized wall clock; day only {config["session_start"]}-{config["session_end"]}; last decision {config["last_decision_time"]}.',
                 nonoverlap='Reserve through expiry across all variants, including failed exits.')
    for filename in ('data_audit.json', 'input_coverage.json'):
        (output / filename).write_text(json.dumps(audit, indent=2, default=str))
    assumptions = dict(config=config, execution='trade-tick-based modeled execution under stated latency/slippage assumptions',
                       variants=list(variants), harvest_control='H harvests original wings like C and retains all proceeds; it purchases no children.',
                       no_bid_ask=True, no_atomic_package_claim=True,
                       costs_warning='Commission and tax default zero; enter actual costs before economic interpretation.',
                       contract_specs='Multipliers supplied by research brief, not inferred from raw fields.',
                       tick_size='Configured conservative research assumptions; not inferred historical schedule.',
                       margin='No margin schedules available; cash PnL experiment, no capital return or retail feasibility claim.',
                       mark='Positive daily option settlement; otherwise fresh causal risk model; missing stays missing.',
                       surface='Recency-weighted Huber quadratic on OTM trades; clamped log-moneyness edges, IV 1%-400%.',
                       same_second='Volume-weighted price; source row list preserved; no exchange sequence inferred.',
                       child_limit='Signal observed price plus buffer; future trade rejects limit, never resizes order.',
                       fractional='Non-executable sizing benchmark if enabled; all ordinary variants integer.',
                       splits='2020-24 development; 2025 secondary validation (not conceptually pristine); 2026 frozen holdout.')
    (output / 'assumptions.json').write_text(json.dumps(assumptions, indent=2))
    result = diagnose(tables, output, config)
    # Explicit empty artifacts when a module has no events or is not the current study.
    for name in ('parameter_results', 'execution_stress'):
        pd.DataFrame({'status': ['not_this_notebook']}).to_parquet(output / f'{name}.parquet', index=False)
    return result


def run_study(root: Path, config: dict, output: Path, kind: str) -> pd.DataFrame:
    specs = execution_parameters() if kind == 'execution' else staged_parameters(config)
    cap = int(os.environ.get('SJ_RECURSIVE_STUDY_LIMIT', '0'))
    if cap:
        specs = specs[:cap]
    rows = []
    for label, override in specs:
        effective = {**deepcopy(config), **override}
        if effective['hedge_product'] == 'TMF':
            effective['start'] = max(effective['start'], '2024-07-29')
            if effective['start'] >= effective['end']:
                rows.append(dict(experiment=label, status='outside_TMF_coverage'))
                continue
        directory = output / label.replace(' ', '').replace('[', '').replace(']', '').replace(',', '_')
        result = run_sample(root, effective, directory)
        for metric in result['metrics']:
            rows.append(dict(experiment=label, status='completed', **metric,
                             override=json.dumps(override, sort_keys=True)))
        if not result['metrics']:
            rows.append(dict(experiment=label, status='no_completed_books', override=json.dumps(override)))
    frame = pd.DataFrame(rows)
    frame.to_parquet(output / ('execution_stress.parquet' if kind == 'execution' else 'parameter_results.parquet'), index=False)
    return frame


def collect_study(output: Path) -> dict:
    """Index/aggregate child runs without pretending partial studies are full."""
    children = sorted(p.parent for p in output.rglob('summary.json') if p.parent != output)
    manifests, all_files = [], {}
    for child in children:
        summary = json.loads((child / 'summary.json').read_text())
        manifests.append(dict(study=str(child.relative_to(output)), **summary))
        for item in json.loads((child / 'data_audit.json').read_text())['files']:
            all_files[item['file']] = item
    result = dict(status='executed_offline', child_runs=manifests,
                  study_limit=int(os.environ.get('SJ_RECURSIVE_STUDY_LIMIT', '0')),
                  pilot=os.environ.get('SJ_RECURSIVE_PILOT') == '1', files=list(all_files.values()))
    for name in ('data_audit', 'input_coverage', 'study_manifest'):
        (output / f'{name}.json').write_text(json.dumps(result, indent=2))
    (output / 'assumptions.json').write_text(json.dumps(dict(
        rule='Each child assumptions.json and effective_config.json is authoritative.',
        operational_study_limit=result['study_limit'], pilot=result['pilot']), indent=2))
    for table in ('book_summary', 'trade_ledger', 'hedge_ledger', 'recycling_ledger', 'daily_nav', 'event_summary'):
        frames = []
        for child in children:
            frame = pd.read_parquet(child / f'{table}.parquet')
            if len(frame):
                frame['study'] = str(child.relative_to(output))
                frames.append(frame)
        pd.concat(frames, ignore_index=True).to_parquet(output / f'{table}.parquet', index=False) if frames else pd.DataFrame().to_parquet(output / f'{table}.parquet')
    (output / 'summary.json').write_text(json.dumps(dict(child_runs=len(children),
        pilot=result['pilot'], operational_study_limit=result['study_limit']), indent=2))
    for table in ('parameter_results', 'execution_stress'):
        if not (output / f'{table}.parquet').exists():
            pd.DataFrame({'status': ['not_this_notebook']}).to_parquet(output / f'{table}.parquet')
    return result
