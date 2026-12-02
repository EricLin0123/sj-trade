# TXO recursive convexity

Offline, falsifiable research into a fixed short ATM straddle plus unequal integer long wings, mechanical futures hedging, and bounded recycling of realized wing profits. No orders, authentication, API calls or runtime network dependencies. No claim to reproduce a fund.

H1: Does ex-ante wing expenditure across independent cycles earn sufficient subsequent tail value? Profitable crash options alone do not establish underpricing.

H2: Does **B−A** show added PnL from mechanical hedging of the same option book after execution stress? Positive option gamma is conditional, not assumed for the entire book.

H3: Does **C−B** compensate for harvest/child turnover? Genealogy, realized-profit budgets, matched gamma profiles and outward gamma derivatives operationalize renewal rather than assuming it.

H4: Are daily PnL and tails associated with direction, realized variance, quarticity and path roughness? Descriptive regression is not causal evidence; regressors are correlated.

## Implementation and fixed baseline

`config.json` freezes the requested baseline. Monthly series only; full weekly and Friday identity is preserved in the loader and tested. Entry is the first eligible day for the earliest monthly expiry at 20–30 calendar DTE, 09:15–09:30. Candidate books reserve the interval through expiry across all variants to prevent overlapping residual inventory; this deliberately leaves gaps after successful early exits. An attempted package must finish its five-minute window before another entry signal can be tried; failures at 09:15 therefore cannot inform a 09:16 retry. Failed exit/hedge attempts remain pending until their deadline. After the final entry window fails, skip the cycle rather than picking a better later date. Regular-session risk decisions run from 08:45 through 13:40, with day-end marks at 13:45 (actual expiry event at 13:30). Normal liquidation begins at 09:00 on the first session with at most 5 calendar DTE. Missing exits retry; actual final underlying settlement closes remaining options. A failed package in sequential mode is unwound starting at the fill-window deadline; unfilled unwinds remain positions.

The body is one short call and put at the common recently traded strike nearest the forward and is never recentered. Wings use current ±1.5 ATM-standardized sigma (or diagnostic delta selection); quantities 2–8 minimize an ex-ante objective: budget error + stressed left/right asymmetry + small contract-count penalty + large-debit penalty. The complete candidate table is exported. Approximately 90% of observed past straddle premium is targeted, not guaranteed.

A has no hedge. B adds integer MTX hedging at 5-minute decisions and after option transactions; normalized delta is TXO delta points plus hedge inventory converted by multipliers, relative to one body unit. Ties use Python round-to-even. Hedging starts at the initial package-window deadline; inventory and cash still change at individual fills. A futures fill updates risk but does not trigger another hedge. C additionally harvests an activated positive-quantity wing once, retaining the original short body. Harvest quantity rounds down, with a minimum one contract; thus a one-contract child is fully harvested if activated. A child cannot spend more than 50% of positive realized parent PnL net of both acquisition and harvest fees. The child quantity is decided using the observed signal premium plus a 25% raw-price limit buffer (configurable), then capped at eight; a subsequent trade above the limit rejects the order, never retroactively resizes it. Maximum depth is three per side; at least seven calendar DTE remain. Profit cash cannot finance the short body or unrelated new exposure. Rehedges follow actual harvest/child fill events.

TX forward and hedge maturities are fixed for each book. Select the highest previous regular-session volume outright whose actual expiry is no earlier than the option, breaking ties by full label. There is no continuous future and no in-book roll. MTX/TMF dates/final values explicitly map to TX same-series records; TMF starts no earlier than 2024-07-29. The fractional hedge is a separately labeled non-executable sizing diagnostic.

## Data discoveries and provenance

The archive was inspected offline. Two discoveries materially affected the first engineering pilots:

* TX final-settlement records are absent for all of 2020 (also other gaps). All **556** overlapping TX/TXO full-series records have matching dates and final index values. Missing **monthly** TX dates/values therefore use a labeled monthly TXO proxy, validated against every available monthly overlap at runtime. Weekly futures do not inherit option weekly dates.
* Some TXO tick partitions encode monthly series as `202002.0`. The loader maps only `^\d{6}\.0$` to the six-digit monthly key, retaining `raw_contract_date`. It never truncates weekly/Friday labels. Earlier pilots that omitted these trades are superseded.

Ticks are trades, not quotes. Strictly subsequent timestamps are required. All rows at the first eligible second are weighted by reported volume for a deterministic price; no sequencing within that second is inferred. Source file and every source-row ordinal at that second are retained. Option volume conventions remain unverified; quantity/volume is only a reported-volume participation proxy, not proven capacity. Baseline participation cannot exceed one at the selected timestamp. Strict one-lot feasibility rejects a multi-lot order, and therefore can reject every baseline book. No capacity or margin feasibility is asserted.

Only one relevant calendar-day file per product and expiry/maturity is scanned, in projected Arrow batches with early expiry/session filtering. No entire tick directory is concatenated. Raw rows, normalized seconds and causal surfaces are cached under `data/derived/txo_recursive_convexity/v2/`, invalidated by source filename/size/mtime and surface parameters. Remove this derived folder to rebuild entirely from `data/raw/`. Raw data is never modified. Each result records actual input files and cache version.

## Model, accounting and limitations

Black-76 uses futures forward, configurable r=0, annual theta and robust bracketed/Newton IV inversion. Invalid prices/IVs are rejected. A recency-weighted Huber quadratic uses latest known OTM observations per strike/right in the previous 15 minutes, refreshed every five minutes, requiring at least six observations and both moneyness sides. It uses a contemporaneous past TX trade within 60 seconds for each IV observation. No option volume weights are used. Surface edge IVs are clamped; fitted IVs are bounded at 1%–400%. Previous causal fits may persist at most 15 minutes, with staleness metadata. `constant_entry_iv` is an independent diagnostic: original/child IVs stay fixed at their own entry, a frozen initial smile selects children, and hedge availability does not depend on later rolling fits. Its deliberately aged smile is not claimed to be fresh market information. Missing fresh forward/surface means unavailable risk decisions.

Model marks NEVER become fills. Daily NAV prefers positive daily TXO settlement premiums; if absent it uses a fresh causal risk mark, otherwise NAV stays missing. Actual option final underlying settlement produces terminal payoff. Futures use average-cost realized accounting and explicit open-position PnL; no notional cash exchange is fabricated. Every day reconciles cash + option value + futures unrealized PnL with realized/unrealized attribution. Incomplete inventories stop subsequent books. No position is silently deleted.

Multipliers are supplied assumptions (TXO/MTX=50, TMF=10, TX=200), not raw-data fields. A one-point tick stress is a configurable research assumption, NOT an inferred historical price schedule or spread. Option slippage is max(configured ticks, premium percentage); futures use ticks. Gross PnL, adverse-slippage PnL and configured fees/taxes are separate. Commission/tax defaults are zero and visibly warned. There is no historical margin schedule or justified capital denominator, so the reports show cash PnL and omit Sharpe/percentage returns and retail capital-feasibility claims.

Stress profiles use **frozen strike IV at the contemporaneous forward** for each option across the forward grid. This makes reported Black delta/gamma consistent with derivatives of the shocked value under that assumption. Stress values are in NT$ while delta/gamma are option-point Greeks (multiply by the TXO multiplier for cash derivatives); futures are linear and contribute no gamma. Initial, pre-harvest, pre-child and matched post-child profiles are saved; child gamma addition does not by itself establish that net recycling improved economics. `outward_gamma_slope` is dGamma/d|log shock| by side. No literal exponential payoff is claimed.

RV=sum five-minute adjacent observed log returns squared; RQ=N/3 sum fourth powers, an unannualized normalized quarticity proxy; PR=RV−regular-session log-return², a research path-roughness proxy which can be negative. Empty bars stay missing. Directional event labels use regular-session first-to-last returns and explicitly exclude overnight gaps; additional close-to-close/overnight measures are exported. Event thresholds are empirical within the observed booked sample, not a full-market event census. Two-session reversal labels require opposite large returns within the same book and at most a four-day gap. Top-event removal operates on complete books, preserving event clusters. Gaps, small samples and event concentration limit inference.

## Notebooks and commands

All use the existing runner and write only into its supplied output directory. No extra dependency was added. If the default uv cache is unwritable, prefix commands with `UV_CACHE_DIR=/tmp/sj-uv-cache`; use `UV_OFFLINE=1` to prohibit uv network access. Jupyter requires permission to bind local kernel sockets in restricted environments.

```sh
# First audit three candidate cycles, January–April 2020.
UV_OFFLINE=1 SJ_RECURSIVE_PILOT=1 uv run --no-sync sj-trading run txo_recursive_convexity --timeout 7200
# Full development sample (2020–2024), no parameter optimization.
UV_OFFLINE=1 uv run --no-sync sj-trading run txo_recursive_convexity --timeout 7200
# Full staged one-factor sensitivity and 32-case execution matrix.
UV_OFFLINE=1 uv run --no-sync sj-trading run txo_recursive_convexity --notebook 02_sensitivity.ipynb --timeout 7200
# Frozen 2025 validation, 2026 holdout and yearly fixed-rule forward evaluation.
UV_OFFLINE=1 uv run --no-sync sj-trading run txo_recursive_convexity --notebook 03_out_of_sample.ipynb --timeout 7200
# Algorithmic tail/quarticity/reversal study of development books.
UV_OFFLINE=1 uv run --no-sync sj-trading run txo_recursive_convexity --notebook 04_event_studies.ipynb --timeout 7200
```

Engineering smoke runs can combine `SJ_RECURSIVE_PILOT=1` with `SJ_RECURSIVE_STUDY_LIMIT=4` for the first four staged cases and E0–E3, or `SJ_RECURSIVE_FORWARD_YEARS=0` to omit yearly forward runs while checking three books in each validation/holdout split. These limits are operational caps, not completed full studies; they are recorded in study manifests.

Artifacts include book/option/hedge/recycling ledgers, daily NAV and leg PnL, risk history, mark ledger, path measures, quantity objectives, actual-entry payoff geometry, ex-ante wing diagnostics, paired B−A/C−B, gamma restoration/derivatives, return buckets, descriptive regression, tail concentration, coverage/assumptions/configuration and PNG figures. Each child parameter/split run is self-contained; parent study runs index and aggregate children with a study label.

## Findings and execution status

**Earlier exploratory runs are superseded.** Final research uses causal window deadlines, full regular-session coverage, actual final dates, and the monthly `.0` normalization. The run index under `outputs/txo_recursive_convexity/final_run_index.json` identifies the authoritative artifacts; do not cite older runs merely because their notebook status is completed.

The full development request is 2020-01-01–2024-12-31: 58 candidate cycles, 19 complete books. Actual modeled fills span 2020-01-20–2024-08-16; later candidates failed the fixed screen. At E0 and zero configured commissions/taxes, modeled cash PnL is A −95,882, B +167,947, C +32,583 NT$. Thus mechanical hedging adds approximately 263,829 relative to the identical static options, whereas recycling subtracts approximately 135,365 relative to B. These are trade-tick-based modeled results under explicit assumptions, not exact historical execution.

All static books have two-sided far-tail terminal slopes, but substantial shoulder losses. The ordinary-cycle cost and weak bilateral empirical tail/reversal evidence do not establish tail underpricing or a fourth-moment edge. The complete run's machine-readable research answers report initial shoulder geometry, cumulative wing spend/payoff, daily return buckets, direction/RV/RQ/PR regression, winner removal and gamma renewal.

Two funded children demonstrate generation-one outward renewal. There is no empirical multi-generation renewal chain in this sample. Matched net harvest-plus-child gamma increases farther in the activated tail while falling nearer the forward; this geometry does not establish superior economics. Child cash PnL and C−B remain separately attributed.

Validation 2025 and historical holdout 2026-01-01–2026-10-01 have no feasible baseline packages (0/11 and 0/8 candidates respectively). There is no holdout profitability evidence. The 2025 sample is not conceptually pristine. Annual forward runs use frozen rules, not an adaptive optimizer, and their boundary resets change entry cohorts.

The pilot covers candidate cycles beginning 2020-01-20, 2020-02-20 and 2020-03-19. With causal retry windows, only January's package enters. Complete package/unwind × tick × premium stress is run on that pilot; staged geometry and E0–E3 stresses are also run over development. The entire remaining multi-year staged parameter study and full multi-year 32-case matrix are implemented but not claimed completed. Broad parameter plateaus have not been established. No parameters were selected on 2026.

Optional implied-distribution moments and controls D/E/F are absent. There is no historical bid/ask, option-capacity validation, actual commission/tax calibration or margin schedule. Raw data remains unchanged; no network/API authentication or acquisition is used.

### Authoritative outputs and final checks

- Primary: `outputs/txo_recursive_convexity/20261113T163910Z_ebc4778d/`.
- Four full-development geometry cases and E0–E3: `20261113T162100Z_bd4a6c18/` (operational study limit 4).
- Full frozen validation/holdout and annual forward checks: `20261113T162346Z_87dcea61/`.
- Full event/genealogy report: `20261113T162350Z_a93903f2/`.
- Additional full-development execution/IV/fractional diagnostics and matched MTX/TMF samples: `release_diagnostics/`.
- Complete 32-case pilot matrix: `release_pilot_matrix/`.

All names above are beneath `outputs/txo_recursive_convexity/`. `final_run_index.json` identifies the authoritative set and source hashes. The primary folder contains the full engineering report, question-by-question measured answers, ex-ante cost/severity groupings, daily/cycle buckets, and `final_validation.json`. Three sensitivity ledger *description* labels were reconciled from recorded option inventory; no quantities, timestamps, prices or cash flows changed, and those corrections are audited separately.

| Full-development cash PnL, NT$ | A | B | C |
|---|---:|---:|---:|
| E0, zero configured fees | -95,882 | 167,947 | 32,583 |
| E1, one adverse configured point | -123,657 | 95,072 | -38,062 |
| E2 | -148,032 | 25,597 | -105,037 |
| E3 | -170,412 | -41,883 | -170,017 |

Removing the best winning book leaves B at −35,579 and C at −98,064. Of 58 candidate entries, 39 fail (67.2%): two have a missing leg trade at every modeled attempt, many mix trade gaps with participation rejection, and one never reaches a usable chain/surface. These distinctions are exported; absence of a feasible model fill is not proof that the option never traded.

Final verification: **30 offline tests passed; `uv build` passed**. Primary run: 465 option events, 1,700 hedge events, five harvests, two funded children, no open inventory, no missing option daily marks, and maximum reconciliation residual below NT$0.000001. Raw source size/mtime checks pass. No network, authentication, acquisition or orders were performed. Existing shared CLI/templates and dependency/lock files were not changed.

## Harvest-and-keep-cash control

`05_harvest_control.ipynb` reruns identical development entries as A/B/H/C. H follows C's original-wing harvest trigger and integer quantity, buys no children and continues hedging. H−B measures the harvest policy; C−H measures renewal purchases plus their hedging consequences. Default primary notebooks still run A/B/C unchanged. This additional control does not retune baseline parameters.

The 2020–2024 development rerun (`20261113T181614Z_6b79f267`, 19 completed books) reproduced A/B/C exactly: A −NT$95,881.81, B +NT$167,947.19, C +NT$32,582.68. H earned +NT$43,703.38. Thus H−B = −NT$124,243.82 and C−H = −NT$11,120.69. Most of C−B's drag came from harvesting, but buying replacement wings still reduced modeled PnL. These are E0 trade-tick-based modeled executions, zero configured commission/tax, not quoted or precisely executable historical returns. Neither a US result nor proof of underpricing follows.
