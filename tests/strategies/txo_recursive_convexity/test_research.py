import pandas as pd

from sj_trading.strategies.txo_recursive_convexity.research import tail_concentration


def test_leave_winners_out_never_removes_losing_books():
    summary=pd.DataFrame(dict(variant=['C']*4,complete=[True]*4,net_pnl=[100.,10.,-20.,-30.]))
    results=tail_concentration(summary).set_index('exclude_best')
    assert results.loc[1,'remaining_pnl']==-40
    assert results.loc[5,'remaining_pnl']==-50
    assert results.loc[5,'removed_profitable_books']==2
    assert results.loc[5,'top_positive_profit_share']==1
