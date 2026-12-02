# TXO IV crush event study

The November 6–9, 2026 study compares five fixed TXO portfolios with an integer TMF hedge set at entry. It reports both the best historical timing selected with hindsight and the first eligible entry/exit benchmark. The archived study's best-timed short straddle earned NT$49,210, while its first-available benchmark lost NT$6,860. See the [archived report](../../reports/archive/TXO_IV_Crush_Backtest_Report.pdf).

The study uses Shioaji trade-stamped bid/ask observations with size and age checks, an assumed NT$30 per contract per side, and official VIXTWN observations for event context. The notebook retains the original Taiwan-time exit cutoff. A newly acquired cache may differ from the original snapshot.

## Reproduce

If you have the original cache, copy its tick Parquet files, manifest and two VIXTWN text files into `data/cache/txo_iv_crush/`. Otherwise run read-only Shioaji acquisition separately:

```sh
uv run python -m sj_trading.strategies.txo_iv_crush.short_iv_history
```

For the optional index context chart, save the official TAIFEX VIXTWN downloads for [November 6](https://www.taifex.com.tw/enl/eng7/getVixData?filesname=20261106) and [November 9](https://www.taifex.com.tw/enl/eng7/getVixData?filesname=20261109) there as `vix_20261106.txt` and `vix_20261109.txt`.

```sh
uv run sj-trading run txo_iv_crush
uv run pytest tests/strategies/txo_iv_crush
```

The notebook runs offline and exports a data audit, timing summary, fill ledger, exit-liquidation P&L series and charts. The inline results saved in the source notebook come from the original study, restored from commit `6ffd4da`. The archived PDF generator was unavailable in Git history.
