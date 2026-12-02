"""Offline audits of acquired US samples; never present snapshots as trade fills."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd

from sj_trading.paths import StrategyPaths


def next_quote(quotes: pd.DataFrame, signal: pd.Timestamp, quantity: int,
               max_latency: pd.Timedelta = pd.Timedelta(minutes=2),
               max_age: pd.Timedelta = pd.Timedelta(minutes=1)) -> dict | None:
    """Conservative quote-based feasibility, not a guaranteed exchange execution.

    Caller supplies one contract only. Missing original event times fail closed.
    quantity > 0 buys at ask; quantity < 0 sells at bid. Same-time snapshots
    cannot fill decisions. A snapshot interval label is not an original event.
    """
    if not quantity or signal.tzinfo is None:
        raise ValueError('nonzero integer quantity and aware signal required')
    if not isinstance(quantity, int):
        raise ValueError('integer lots required')
    required = {'available_timestamp','event_timestamp','bid','ask','bid_size','ask_size'}
    if not required.issubset(quotes.columns):
        raise ValueError('quote schema missing required fields')
    q = quotes.copy()
    for field in ['available_timestamp','event_timestamp']:
        q[field] = pd.to_datetime(q[field], utc=True)
    q = q[(q.available_timestamp > signal) & (q.available_timestamp <= signal+max_latency)]
    q = q[q.event_timestamp.notna() & (q.event_timestamp <= q.available_timestamp)
          & ((q.available_timestamp-q.event_timestamp) <= max_age)]
    side, size = ('ask','ask_size') if quantity>0 else ('bid','bid_size')
    q = q[(q.bid>0) & (q.ask>=q.bid) & (q[size]>=abs(quantity))]
    if q.empty:
        return None
    first = q[q.available_timestamp == q.available_timestamp.min()]
    # Conservative deterministic treatment of simultaneous rows without sequence.
    price = first[side].max() if quantity>0 else first[side].min()
    return dict(signal_timestamp=signal,fill_timestamp=first.available_timestamp.iloc[0],
                execution_price=float(price),quantity=quantity,
                price_source='observed_adverse_side_quote_feasibility', guaranteed_fill=False)


def audit_vendor_sample(root: Path, output: Path) -> dict:
    path = root/'data/cache/spx_recursive_convexity/vendor_samples/cboe_options_215.zip'
    if not path.exists():
        return {'status':'not_acquired'}
    frames, inventory = [], []
    total = 0
    with ZipFile(path) as outer:
        for member in outer.infolist():
            if not member.filename.endswith('.zip'):
                continue
            if member.file_size>10_000_000:
                raise ValueError('sample compressed-size limit')
            with ZipFile(BytesIO(outer.read(member))) as inner:
                for item in inner.infolist():
                    if not item.filename.endswith('.csv'):
                        continue
                    total += item.file_size
                    if total>25_000_000:
                        raise ValueError('sample uncompressed-size limit')
                    frame = pd.read_csv(BytesIO(inner.read(item)))
                    inventory.append(dict(archive_member=member.filename,csv_member=item.filename,
                        rows=len(frame),symbols=sorted(frame.underlying_symbol.unique().tolist()),
                        timestamps=int(frame.quote_datetime.nunique()),fields=list(frame.columns)))
                    # Keep the one-minute example, avoid repeated hourly variants.
                    if '60sec_' in member.filename:
                        frame['_source_archive']=str(path)
                        frame['_source_member']=item.filename
                        frame['_source_row']=range(len(frame))
                        frames.append(frame)
    result = dict(status='real_quote_sample_only',inventory=inventory,
        original_quote_event_timestamp=False,matched_futures=False,
        complete_option_cycles=False,
        limitation='One 09:39 snapshot plus hourly examples, not continuous one-minute option history. Interval labels do not prove quote freshness. No original event time or matched MES hedge feed.')
    if frames:
        frame=pd.concat(frames,ignore_index=True)
        frame['available_timestamp']=pd.to_datetime(frame.quote_datetime).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
        frame['event_timestamp']=pd.NaT
        frame['right']=frame.option_type.map({'C':'call','P':'put'})
        frame['price_source']='observed_interval_quote_unknown_event_age'
        frame.to_parquet(output/'vendor_quote_sample.parquet',index=False)
    (output/'vendor_sample_audit.json').write_text(json.dumps(result,indent=2))
    return result


def audit_public(root: Path, output: Path) -> dict:
    output.mkdir(parents=True,exist_ok=True)
    derived=StrategyPaths(root,'spx_recursive_convexity').derived/'us_eod'
    sample=audit_vendor_sample(root,output)
    result=dict(status='no_public_daily_data',historical_backtest=False,vendor_sample=sample,
        theta_sample=dict(status='not_downloaded_size_cap',advertised_bytes=3771994492,
                          url='https://thetadata.net/docs/sample_data.zip'))
    if (derived/'spy_quotes.parquet').exists():
        data=pd.read_parquet(derived/'spy_quotes.parquet')
        data['quote_date']=pd.to_datetime(data.quote_date)
        data['expiration']=pd.to_datetime(data.expiration)
        data['dte']=(data.expiration-data.quote_date).dt.days
        data['weekend_label']=data.quote_date.dt.dayofweek>=5
        data['valid_quote']=(data.bid>0)&(data.ask>=data.bid)
        data['spread']=data.ask-data.bid
        data['duplicate_key']=data.duplicated(['quote_date','act_symbol','expiration','strike','right'],keep=False)
        data.to_parquet(output/'audited_daily_quotes.parquet',index=False)
        coverage=data.groupby(['cohort','quote_date']).agg(rows=('right','size'),expiries=('expiration','nunique'),
            valid_quotes=('valid_quote','sum'),weekend_label=('weekend_label','max'),
            dte_min=('dte','min'),dte_max=('dte','max')).reset_index()
        coverage.to_parquet(output/'daily_coverage.parquet',index=False)
        screen=[]
        for (cohort,date),g in data.groupby(['cohort','quote_date']):
            eligible=g[g.dte.between(20,30)&g.valid_quote]
            # Vendor deltas are only indicative; no forward exists for z selection.
            for expiry,chain in eligible.groupby('expiration'):
                calls=chain[chain.right=='call'].set_index('strike')
                puts=chain[chain.right=='put'].set_index('strike')
                common=calls.index.intersection(puts.index)
                if common.empty:
                    continue
                score=(calls.loc[common,'delta'].abs()-.5).abs()+(puts.loc[common,'delta'].abs()-.5).abs()
                if score.dropna().empty:
                    continue
                body_strike=score.idxmin()  # Indicative vendor-delta proxy, not known ATM-forward.
                legs=[]
                for right,side in [('call',1),('put',-1)]:
                    c=chain[chain.right==right]
                    body=c[c.strike==body_strike].iloc[0]
                    legs.append(dict(role='body',right=right,strike=body.strike,bid=body.bid,ask=body.ask))
                    wing=c[(c.strike-body_strike)*side>0]
                    distance=(wing.delta.abs()-.15).abs().dropna()
                    if len(distance):
                        row=wing.loc[distance.idxmin()]
                        legs.append(dict(role='wing',right=right,strike=row.strike,bid=row.bid,ask=row.ask))
                if len(legs)==4 and len({(x['right'],x['strike']) for x in legs})==4:
                    credit=sum(x['bid'] for x in legs if x['role']=='body')
                    cost=sum(2*x['ask'] for x in legs if x['role']=='wing')
                    screen.append(dict(cohort=cohort,quote_date=date,expiration=expiry,
                        indicative_body_bid_points=credit,minimum_2_per_side_ask_points=cost,
                        minimum_wing_cost_ratio=cost/credit if credit>0 else None,
                        execution_feasible=False,reason='No synchronized intraday timestamps, sizes or forward'))
        pd.DataFrame(screen).to_parquet(output/'indicative_cost_screen.parquet',index=False)
        result.update(status='public_data_audited',rows=len(data),dates=int(data.quote_date.nunique()),
            weekend_dates=int(data.loc[data.weekend_label,'quote_date'].nunique()),
            duplicate_rows=int(data.duplicate_key.sum()),valid_quotes=int(data.valid_quote.sum()),
            indicative_chains=len(screen),coverage=coverage.assign(quote_date=lambda x:x.quote_date.astype(str)).to_dict('records'),
            acquisition=json.loads((derived/'acquisition_manifest.json').read_text()),
            limitation='Sparse dated snapshots, unverified original collection/Greeks, no timestamp/size/forward. Vendor vol is retained as provider_vol, not trade volume. No fill or historical PnL inferred.')
        fig,ax=plt.subplots(figsize=(10,4))
        for label,g in coverage.groupby('cohort'):
            ax.plot(g.quote_date,g.rows,'o',label=label)
        ax.set(ylabel='Available option rows',title='Actual free SPY snapshot coverage (date labels unverified)');ax.legend()
        fig.tight_layout();fig.savefig(output/'public_coverage.png',dpi=120);plt.close(fig)
    for name in ['data_audit.json','input_coverage.json','summary.json']:
        (output/name).write_text(json.dumps(result,indent=2,default=str))
    (output/'assumptions.json').write_text(json.dumps(dict(historical_pnl=False,missing_values='Remain missing',
        prices='Observed public bid/ask only for screening; never execution fills',network='None in this offline audit'),indent=2))
    return result


def rebuild_public_cache(root: Path) -> dict:
    """Rebuild a transparently partial sample from successful public responses offline."""
    from hashlib import sha256

    paths=StrategyPaths(root,'spx_recursive_convexity')
    config=json.loads(paths.config.read_text())['historical_pilot']
    version=config['public_archive_commit']
    frames=[];sources=[];expected={}
    directory=root/'data/cache/spx_recursive_convexity/dolthub'
    for metadata in sorted(directory.glob('*.metadata.json')):
        info=json.loads(metadata.read_text());sql=info.get('sql','')
        if f"AS OF '{version}'" not in sql:
            continue
        payload=metadata.with_name(metadata.name.replace('.metadata.json','.json')).read_bytes()
        if sha256(payload).hexdigest()!=info['sha256']:
            raise ValueError('public cache checksum mismatch')
        data=json.loads(payload)
        if data.get('query_execution_status')!='Success':
            continue
        if sql.startswith('SELECT date, COUNT(*) AS quotes'):
            for row in data['rows']:expected[row['date']]=int(row['quotes'])
        if not sql.startswith('SELECT * FROM option_chain ') or not data['rows']:
            continue
        frame=pd.DataFrame(data['rows'])
        frame['_source_response']=str(metadata.with_name(metadata.name.replace('.metadata.json','.json')))
        frame['_source_sha256']=info['sha256'];frame['_provider_row']=range(len(frame))
        frames.append(frame);sources.append(info)
    if not frames:
        return {'status':'no_cached_public_observations'}
    data=pd.concat(frames,ignore_index=True)
    data=data[data.act_symbol=='SPY'].copy()
    keys=['date','act_symbol','expiration','strike','call_put']
    market=[c for c in data.columns if not c.startswith('_')]
    if data.drop_duplicates(market).duplicated(keys).any():
        raise ValueError('conflicting observations in pinned archive')
    data=data.drop_duplicates(keys).copy()
    data['cohort']=None
    coverage=[]
    for cohort in config['cohorts']:
        mask=data.date.between(cohort['start'],cohort['end'])
        data.loc[mask,'cohort']=cohort['label']
        actual=data[mask].groupby('date').size()
        wanted={d:n for d,n in expected.items() if cohort['start']<=d<=cohort['end']}
        coverage.append(dict(**cohort,rows=int(mask.sum()),expected_rows=sum(wanted.values()),
            complete=bool(wanted) and actual.to_dict()==wanted,
            available_dates=[dict(date=d,quotes=int(n)) for d,n in actual.items()],
            market_calendar_verified=False))
    data=data[data.cohort.notna()].rename(columns={'date':'quote_date','call_put':'provider_call_put','vol':'provider_vol'})
    data['right']=data.provider_call_put.map({'Call':'call','Put':'put'})
    if data.right.isna().any():raise ValueError('unrecognized option right')
    for field in ['strike','bid','ask','provider_vol','delta','gamma','theta','vega','rho']:
        data[field]=pd.to_numeric(data[field],errors='coerce')
    data['price_source']='public_dated_snapshot_not_intraday'
    destination=paths.derived/'us_eod';destination.mkdir(parents=True,exist_ok=True)
    data.to_parquet(destination/'spy_quotes.parquet',index=False)
    result=dict(status='complete_cached_public_sample' if all(c['complete'] for c in coverage) else 'partial_cached_public_sample',
        commit=version,coverage=coverage,rows=len(data),sources=sources,
        exact_quote_timestamps=False,underlying_prices=False,quote_sizes=False,
        limitation='Only successful checksummed cached observations retained. Missing observations are not filled. Date labels include weekends and do not establish market timestamps.')
    (destination/'acquisition_manifest.json').write_text(json.dumps(result,indent=2))
    return result
