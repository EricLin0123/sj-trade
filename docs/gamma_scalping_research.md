# TXO / TMF gamma scalping research summary

The [executed notebook](../notebooks/txo_gamma_scalping_research.ipynb) now contains
a completed historical pilot, all seven hedge policies, sensitivity tables, and
twelve charts. It runs offline after acquisition. No orders were placed.

## Data actually acquired

Read-only Shioaji authentication succeeded using the existing local credentials,
in simulation mode. Ten exact-contract probes returned **60,510 minute bars**,
including the October TMF and same-strike TXO calls/puts. Current contract lookup
excluded expired October contracts, but explicit exact `BaseContract` historical
queries succeeded. An absent current-catalog entry is not evidence that historical
prices are unavailable. The combined futures catalog also contains TMF metadata;
the earlier audit incorrectly checked only a separate TMF shard.

API bars are sparse/asynchronous and contain no official daily settlement.
Accordingly, the research also acquired **8,776 official TAIFEX observations**:
8,758 October-expiry TXO chain rows plus 18 actual TMF rows. They cover all 18
sessions from **September 21 to October 19, 2026**, with exact report dates checked
against each request. The official calendar excludes September 25/28 and October 9.
The October 23 typhoon closure is outside this window. Original OHLC and missing
cells remain intact; a separate `mark_field='settlement'` selects official marks.
No theoretical prices replace observations.

Raw bars, report caches, contract identities and provenance are under ignored
`data/gamma_scalping_raw/`; normalized inputs and the verified calendar are under
`data/gamma_scalping/`. The notebook records input SHA-256 hashes. Credentials,
accounts and raw login output are not included in these artifacts.

The earlier local-cache audit found sparse 2024–2025 entry reports and four
unpaired 2026 option series. That was a cache limitation, not a demonstrated API
limitation; acquisition has now resolved it for one completed monthly sample.

## Pilot setup and findings

The entry signal on September 21 selects the nearest valid ATM strike, **48,100**,
from the full available October chain. Buy one call and put on September 22,
29 calendar days before the verified October 21 expiry. The October 16 five-DTE
signal closes all positions at the next session, October 19 (two DTE). The timing
is explicit: no same-close signal and fill, and no newly calculated hedge is
applied retrospectively to an earlier movement.

**Execution is the explicitly labeled next-official-settlement accounting
approximation. Settlement marks are not demonstrated executable prices.**
Scenario starting capital is NTD 200,000. Medium costs use illustrative brokerage
commissions/spreads/slippage and currently verified tax rates, not a historical
broker-fee reconstruction. Constant TMF initial/maintenance margins are scenario
assumptions of NTD 20,000/15,000 per contract, not verified historical margins.

| Hedge policy | Net P&L, NTD |
|---|---:|
| Unhedged | −43,960 |
| Daily | −18,615 |
| Every two sessions | +39,503 |
| Every five sessions | +7,635 |
| One-TMF residual threshold | −15,026 |
| Two-TMF residual threshold | −896 |
| Three-TMF residual threshold | +25,964 |

Daily hedging improves net P&L by **NTD 25,345** versus unhedged, but still loses
money. Its gross loss is NTD 17,700 and total modeled costs NTD 915. The worst daily
change is about −NTD 37,678. The two-session policy has the largest observed net
profit in this pilot; **one trade cannot identify a reliable preferred frequency**.
No parameters were selected to maximize this trade's P&L.

Entry IV is approximately **20.57%**, subsequent daily-sampled realized volatility
**20.93%**, and the annualized variance spread approximately **0.00148**. A slightly
positive variance spread did not produce positive daily-hedged P&L. With one trade,
no correlation, regime effect or general profitability conclusion is estimable.

## Capital and limitations

The option reference premium alone is **NTD 111,500**; NTD 100,000 cannot fund this
one-straddle entry. At NTD 200,000 the baseline scenario executes without rejected
hedges or forced liquidation. Minimum cash is approximately NTD 73,979, and the
maximum capital committed including reserved initial margin is NTD 186,021.
These are scenario results, not verified real-world margin feasibility.

Only one development trade is available. There is **no independent out-of-sample
profitability evidence**; later complete expiries are reserved for that purpose.
Sparse last trades and calculated settlements, daily rather than intraday hedging,
integer sizing, assumed constant margins, current rather than effective-dated tax
rules, scenario spreads/slippage and no financing limit the conclusions. Price
limits, executable depth, intraday margin calls, partial fills and stressed
liquidation are not modeled. The baseline requires actual matching expiries and
exits before expiry; it does not substitute continuous futures or assume rolls.

## Reproduction and next experiments

Run `uv sync`, then execute the notebook with the repository Python environment.
Run `uv run pytest` for the focused validation suite; synthetic mathematical
fixtures remain isolated in tests, never historical notebook results.

For small read-only reacquisition, use verified identities and session dates:

```sh
uv run python -m sj_trading.gamma_acquisition \
  --identities data/gamma_scalping_raw/broker_identities.json \
  --calendar data/gamma_scalping/calendar.csv \
  --calendar-source 'TAIFEX official 2026 calendar; verify exceptional closures' \
  --official-settlements \
  --normalized-output data/gamma_scalping
```

The CLI reuses the existing `.env` parser, uses one simulation login, suppresses
broker/account output, caches exact contract observations, and has no order API.
The standing API-acquisition preference is now recorded in `AGENTS.md`.

Next: expand to multiple independent expiries without tuning to this pilot; obtain
synchronized executable observations and historical margin/commission/tax schedules;
validate adverse regimes and a reserved out-of-sample window. Trading viability
remains unestablished.

Sources checked October 25, 2026:
[TXO specifications](https://www.taifex.com.tw/enl/eng2/tXO),
[TMF specifications](https://www.taifex.com.tw/enl/eng2/tMF),
[TAIFEX 2026 holidays](https://www.taifex.com.tw/file/taifex/eng/eng11/TAIFEX%20Holiday%20Schedule%202026.pdf),
[TAIFEX calendar/closure notice](https://www.taifex.com.tw/enl/eng4/calendar),
and [current transaction taxes](https://www.taifex.com.tw/enl/eng9/tradersQAProducts).
Per-date official report URLs are preserved alongside cached reports.
