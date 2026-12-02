"""Offline, estimate-only US data request. No paid download or account mutation."""
from datetime import date, timedelta
import json
from pathlib import Path


def write_request(root: Path, output: Path) -> dict:
    config=json.loads((root/'strategies/spx_recursive_convexity/config.json').read_text())
    requests=[]
    for cohort in config['historical_pilot']['cohorts']:
        for dataset,symbol,schema in [('OPRA.PILLAR','SPXW.OPT','cbbo-1m'),
                                      ('GLBX.MDP3','MES.FUT','bbo-1m')]:
            requests.append(dict(cohort=cohort['label'],dataset=dataset,symbols=[symbol],
                stype_in='parent',schema=schema,start=cohort['start'],
                end=str(date.fromisoformat(cohort['end'])+timedelta(days=1)),
                operation='metadata.get_cost_only',
                scope='Parent-level upper-bound quote; verify provider symbol mapping and availability before narrowing actual instrument IDs.'))
    result=dict(status='estimate_only_no_purchase',purchase_authorized=False,paid_downloads_enabled=False,
        target='European PM-settled SPXW + MES, separate roots and settlement conventions',
        requests=requests,exact_cost_usd=None,
        cost_status='Not quoted: authenticated provider metadata access has not been configured. No fabricated dollar estimate.',
        credit='Databento advertises $125 initial credits; entitlement and whether scope fits remain unverified.',
        entry='09:45 America/New_York; first suitable 20–30 actual calendar DTE; fixed body through <=5 DTE exit',
        options='Use actual instrument definitions, PM expiry/calendar and settlement. Exclude AM-settled SPX contracts.',
        hedge='Actual dated MES contract not expiring before option; deterministic volume rule using past observations only; record rolls.',
        model='SPX cash index options need carry/dividend/forward basis and settlement validation; TXO/ES Black-76 cannot be transplanted blindly.',
        narrow_scope='After metadata lookup, explicitly enumerate one expiry, body/wing/local-smile/renewal strikes per cycle. Any contract cap causing missing future candidates invalidates the cycle, not permission to fill theoretically.',
        cohorts='Preselected quiet/crash/rebound event strata, not pristine out-of-sample or an optimization set.',
        acceptance_checks=['Full contract definitions and actual expiry/settlement records',
            'Continuous regular-session option quotes and matched dated futures, common timezone and calendar',
            'Bid/ask sizes and original quote age; snapshot-only freshness limitation explicit',
            'Strict next observation after signal, no simultaneous ordering assumed',
            'ABHC identical entry with causal sizing, commission/slippage envelope, reconciliation',
            'At least one completed quiet, crash and rebound cycle before any full-history purchase'],
        pending=['Provider credentials/entitlements','Actual metadata cost quote','Complete US intraday acquisition',
                 'US settlement/carry-aware historical engine adapter and complete-cycle pilot'],
        not_authorized=['Paid market-data download','Orders','Account creation'])
    output.mkdir(parents=True,exist_ok=True)
    (output/'us_pilot_request.json').write_text(json.dumps(result,indent=2))
    return result
