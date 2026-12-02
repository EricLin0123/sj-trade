import pandas as pd
import pytest

from sj_trading.strategies.spx_recursive_convexity.us_data import next_quote


def quotes():
    t=pd.Timestamp('2020-03-10 09:45',tz='America/New_York')
    return t,pd.DataFrame(dict(available_timestamp=[t,t+pd.Timedelta(minutes=1),t+pd.Timedelta(minutes=1)],
        event_timestamp=[t,t+pd.Timedelta(seconds=59),t+pd.Timedelta(seconds=58)],
        bid=[10.,11.,10.5],ask=[11.,12.,12.5],bid_size=[2,2,2],ask_size=[2,2,2]))


def test_strict_next_snapshot_adverse_side_and_same_time_ambiguity():
    t,q=quotes()
    buy=next_quote(q,t,2);sell=next_quote(q,t,-2)
    assert buy['execution_price']==12.5
    assert sell['execution_price']==10.5
    assert buy['fill_timestamp']>t
    assert not buy['guaranteed_fill']


@pytest.mark.parametrize('defect',['missing_age','old_quote','insufficient_size','crossed','future_event'])
def test_unusable_quotes_are_not_fills(defect):
    t,q=quotes()
    if defect=='missing_age':q['event_timestamp']=pd.NaT
    if defect=='old_quote':q['event_timestamp']=t-pd.Timedelta(hours=1)
    if defect=='insufficient_size':q['ask_size']=1
    if defect=='crossed':q['ask']=1
    if defect=='future_event':q['event_timestamp']=q.available_timestamp+pd.Timedelta(seconds=1)
    assert next_quote(q,t,2) is None


def test_eastern_dst_and_next_observation_not_same_second():
    winter=pd.Timestamp('2020-02-18 09:45',tz='America/New_York')
    summer=pd.Timestamp('2020-03-23 09:45',tz='America/New_York')
    assert winter.tz_convert('UTC').hour==14
    assert summer.tz_convert('UTC').hour==13
    t,q=quotes()
    assert next_quote(q.iloc[:1],t,1) is None
    with pytest.raises(ValueError):next_quote(q,t,1.5)
