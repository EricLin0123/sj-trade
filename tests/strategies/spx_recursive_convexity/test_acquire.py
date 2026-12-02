from hashlib import sha256
import json
from urllib.parse import urlencode

import pytest

from sj_trading.strategies.spx_recursive_convexity.acquire import BASE_URL, PublicSQL


def test_public_cache_is_offline_checksummed_and_read_only(tmp_path, monkeypatch):
    client=PublicSQL(tmp_path,max_requests=0)
    sql='SELECT date FROM option_chain LIMIT 1'
    url=BASE_URL+'master?'+urlencode({'q':sql})
    key=sha256(url.encode()).hexdigest()
    payload=json.dumps({'query_execution_status':'Success','rows':[{'date':'2020-03-02'}]}).encode()
    (client.cache/f'{key}.json').write_bytes(payload)
    (client.cache/f'{key}.metadata.json').write_text(json.dumps({'sha256':sha256(payload).hexdigest(),'url':url}))
    assert client.query(sql)['rows']==[{'date':'2020-03-02'}]
    assert client.requests==0
    (client.cache/f'{key}.json').write_text('{}')
    with pytest.raises(ValueError,match='checksum'):client.query(sql)
    for invalid in ['DELETE FROM option_chain','SELECT 1; SELECT 2']:
        with pytest.raises(ValueError,match='read-only'):client.query(invalid)
    with pytest.raises(RuntimeError,match='budget'):client.query('SELECT 2')


def test_offline_rebuild_keeps_partial_coverage_and_weekend_labels(tmp_path):
    from sj_trading.strategies.spx_recursive_convexity.us_data import rebuild_public_cache

    version='a'*32
    strategy=tmp_path/'strategies/spx_recursive_convexity';strategy.mkdir(parents=True)
    strategy.joinpath('config.json').write_text(json.dumps({'historical_pilot':{
        'public_archive_commit':version,'cohorts':[{'label':'test','start':'2019-11-01','end':'2019-11-10'}]}}))
    cache=tmp_path/'data/cache/spx_recursive_convexity/dolthub';cache.mkdir(parents=True)
    observation=dict(date='2019-11-02',act_symbol='SPY',expiration='2019-11-29',strike='300',call_put='Call',
        bid='1',ask='2',vol='.2',delta='.15',gamma='.01',theta='-.1',vega='.2',rho='.01')
    for key,sql,rows in [('quotes',f"SELECT * FROM option_chain AS OF '{version}'",[observation]),
        ('counts',f"SELECT date, COUNT(*) AS quotes FROM option_chain AS OF '{version}'",[{'date':'2019-11-02','quotes':2}])]:
        payload=json.dumps({'query_execution_status':'Success','rows':rows}).encode()
        (cache/f'{key}.json').write_bytes(payload)
        (cache/f'{key}.metadata.json').write_text(json.dumps({'sql':sql,'sha256':sha256(payload).hexdigest()}))
    result=rebuild_public_cache(tmp_path)
    assert result['status']=='partial_cached_public_sample'
    assert result['coverage'][0]['expected_rows']==2
    assert result['rows']==1
    import pandas as pd
    data=pd.read_parquet(tmp_path/'data/derived/spx_recursive_convexity/us_eod/spy_quotes.parquet')
    assert data.quote_date.iloc[0]=='2019-11-02'
    assert 'timestamp' not in data and 'volume' not in data
    assert data.provider_vol.iloc[0]==.2
    assert data.right.iloc[0]=='call'
