# Project: Taiwan Index Options Gamma Scalping Backtesting Research

You are a quantitative derivatives researcher and Python engineer.

I am a retail trader in Taiwan studying options pricing,
dynamic delta hedging, and volatility trading.

My existing repository contains integrations with SinoPac
Securities' Shioaji API, including market data and trading APIs.

Your task is to inspect the existing repository and implement
a rigorous historical backtesting research project in a
Jupyter Notebook.

IMPORTANT:

- Do not create a separate standalone project.
- Work within my existing repository.
- Reuse existing Shioaji integrations and data utilities.
- Do not place real orders.
- Do not modify live trading logic unnecessarily.
- Do not assume historical data exists without verifying it.
- Do not fabricate missing historical observations.
- Document every assumption and data limitation.
- Deliver an executable and well-documented Jupyter Notebook.

============================================================

1. # RESEARCH OBJECTIVE

Investigate whether a retail trader can profitably implement
a long-gamma, dynamically delta-hedged options strategy in
Taiwan's derivatives market.

Instruments:

1. Taiwan Index Options (TXO)
2. Micro Taiwan Index Futures (TMF)

The main question is:

Can the realized volatility captured through dynamic
delta hedging exceed the implied volatility premium,
theta decay, transaction costs, and hedging imperfections?

We want to determine whether Gamma Scalping has historically
generated positive risk-adjusted returns for a retail trader
using TXO and TMF.

Do not assume the strategy is profitable.

============================================================ 2. DATA DISCOVERY
============================================================

First inspect the repository.

Identify:

- Existing Shioaji API initialization
- Authentication mechanism
- Historical futures data retrieval functions
- Historical options data retrieval functions
- Existing local databases
- CSV or Parquet historical data
- Existing option pricing utilities
- Contract lookup functionality
- Existing research or backtesting infrastructure

Reuse existing functions wherever possible.

Determine whether historical data contains:

For TXO:

- Trading date
- Option expiration
- Strike price
- Call/Put
- Open
- High
- Low
- Close
- Settlement price
- Volume
- Open interest
- Bid/ask prices, if available

For TMF:

- Trading date
- Contract expiration
- Open
- High
- Low
- Close
- Settlement price
- Volume

Also inspect whether historical option Greeks or implied
volatility are available.

If historical Greeks are unavailable, calculate them.

If Shioaji does not provide sufficient historical options
data, investigate using Taiwan Futures Exchange (TAIFEX)
historical datasets.

Implement a modular data adapter that can accept both
Shioaji and TAIFEX data.

Use existing local Parquet data whenever available.

Do not download massive datasets unnecessarily.

Clearly report:

- Available historical period
- Missing fields
- Missing trading days
- Available contract expirations
- Data resolution
- Data quality problems

Never substitute theoretical option prices for missing
historical market prices without explicitly labeling
the experiment as model-based.

============================================================ 3. CONTRACT SPECIFICATIONS
============================================================

Use the correct contract multipliers:

TXO:
NTD 50 per index point.

TMF:
NTD 10 per index point.

Therefore:

1 TXO contract has the same point-value multiplier as
5 TMF contracts.

However, option delta must be considered.

For an options portfolio:

Delta exposure in NTD per index point:

D = 50 × Σ(quantity_i × delta_i)

A TMF contract has approximately NTD 10 per index point
of exposure.

The target TMF hedge is:

N_TMF = -D / 10

Actual trading must use integer contracts.

Example:

One TXO call with delta = 0.5 requires approximately
2.5 short TMF contracts.

It is impossible to hedge this perfectly using TMF.

Implement configurable integer rounding and analyze
the residual delta exposure.

Confirm actual TAIFEX contract specifications,
settlement conventions, trading calendars,
and contract availability from authoritative sources.

Avoid assuming that TXO and TMF expiration dates
or settlement procedures are identical.

============================================================ 4. OPTIONS PRICING AND GREEKS
============================================================

Use Black-76 as the primary pricing model for
European options on futures.

For each historical option observation:

Calculate or estimate:

- Implied volatility
- Delta
- Gamma
- Theta
- Vega

Use the observed market option price to solve for
implied volatility.

Do not use a constant assumed IV for the main backtest.

Use the appropriate maturity-matched futures price as
the pricing reference.

Handle:

- Near-zero time to expiration
- Illiquid options
- Invalid IV solutions
- Deep ITM/OTM options
- Stale prices
- Arbitrage-bound violations
- Contract expiration and settlement

Clearly document the delta convention used.

Black-76 futures delta should be distinguished from
spot delta.

If necessary, explain the impact of discounting and
interest rates.

Calculate the portfolio Greeks:

Portfolio Delta
Portfolio Gamma
Portfolio Theta
Portfolio Vega

All calculations must correctly incorporate
contract multipliers.

============================================================ 5. BASE STRATEGY: LONG ATM STRADDLE
============================================================

Construct the following strategy:

Buy:
1 ATM TXO Call
1 ATM TXO Put

Both options must have:

- Same strike
- Same expiration
- Same entry date

Select the strike closest to the underlying
futures price.

Entry conditions:

- Target 30 calendar days to expiration
- Acceptable range: 20–40 days
- Sufficient liquidity
- Valid market prices
- Both call and put available

Exit conditions:

- Exit when approximately 5 calendar days remain
  until expiration
- Or before expiration if required by the data
  or contract settlement rules

Do not assume these rules are optimal.

They are the baseline parameters.

Avoid overlapping positions initially.

After exiting a straddle, open the next eligible
position according to a deterministic rule.

Maintain a complete trade log.

============================================================ 6. STRATEGY A: UNHEDGED LONG STRADDLE
============================================================

Implement a benchmark strategy:

Buy one ATM straddle.

Hold until the exit condition.

Do not delta hedge.

Calculate:

- Daily mark-to-market P&L
- Total option premium paid
- Closing proceeds
- Transaction costs
- Net P&L
- Maximum drawdown
- Capital required

This represents a volatility-oriented strategy
without dynamic hedging.

============================================================ 7. STRATEGY B: DAILY DELTA-HEDGED STRADDLE
============================================================

Implement dynamic delta hedging using TMF.

Initial position:

Long 1 TXO Call
Long 1 TXO Put

Calculate combined portfolio delta.

Determine the required TMF hedge:

Target TMF position =
round(-Portfolio Delta Exposure / 10)

Include configurable rounding rules.

Each trading day:

1. Observe option and futures prices.
2. Calculate implied volatility and Greeks.
3. Calculate portfolio delta.
4. Determine the target hedge.
5. Compare target hedge with existing TMF position.
6. Trade the required number of TMF contracts.
7. Update cash, transaction costs, margin usage,
   and portfolio equity.
8. Record the remaining delta exposure.

VERY IMPORTANT:

Enforce a realistic information and execution timeline.

If signals use day t closing prices, do not assume the
strategy can also transact at those same closing prices.

The default backtest should execute resulting orders
at the next available executable observation, such as
day t+1 open.

If synchronized opening prices are unavailable,
implement and clearly label a settlement-price
mark-to-market approximation.

Keep signal timestamps and execution timestamps separate.

Use the actual hedge position held during each interval
when calculating futures P&L.

Do not retrospectively apply the newly calculated hedge
to an earlier price movement.

At strategy exit:

Close the straddle and all associated TMF positions.

Account for contract rolls or expiration when necessary.

============================================================ 8. HEDGING FREQUENCY COMPARISON
============================================================

Compare several hedging policies.

A. No hedging

B. Daily hedging

C. Hedging every 2 trading days

D. Hedging every 5 trading days

E. Delta threshold hedging

For threshold hedging:

Only rebalance when the delta exposure exceeds
a configurable threshold.

Examples:

- 1 TMF equivalent
- 2 TMF equivalents
- 3 TMF equivalents

Also test whether the expected benefit from
rebalancing exceeds estimated transaction costs.

The purpose is to identify the trade-off between:

- Delta tracking error
- Trading frequency
- Transaction costs
- Gamma capture
- Portfolio risk

For strategies with identical option entry and exit dates,
compare their incremental performance directly.

============================================================ 9. TRANSACTION COST MODEL
============================================================

Implement configurable transaction costs.

Include:

TXO:

- Brokerage commission per contract per side
- Transaction tax
- Bid/ask spread
- Slippage

TMF:

- Brokerage commission per contract per side
- Transaction tax
- Bid/ask spread
- Slippage

Use historically appropriate fee and tax rules
where they can be verified.

Do not invent a single universal fee schedule.

Allow the user to enter their actual brokerage
commission rates.

Run sensitivity analysis under:

- Zero transaction costs
- Low transaction costs
- Medium transaction costs
- High transaction costs

Clearly distinguish:

Gross trading profit
Net trading profit

The main reported performance must use net P&L.

If bid/ask data are available, use executable bid/ask
prices rather than midpoints.

Otherwise explicitly model the execution spread.

============================================================ 10. CAPITAL AND MARGIN CONSTRAINTS
============================================================

Assume the trader has limited capital.

Use configurable starting capital.

Example scenarios:

NTD 100,000
NTD 200,000
NTD 500,000

These are scenario parameters, not assumed actual funds.

Calculate:

- Initial option premium
- TMF initial margin
- TMF maintenance margin
- Available cash
- Daily portfolio equity
- Maximum margin utilization
- Liquidity buffer
- Forced liquidation risk

Do not assume that a long straddle eliminates
all intraday futures margin requirements.

When capital is insufficient for the required hedge:

- Do not execute an impossible trade.
- Record the rejected hedge.
- Keep the existing position unchanged.
- Quantify residual delta and resulting risk.

Model a clearly documented forced-liquidation rule
where margin requirements are violated.

Use historical margin schedules if available,
or explicitly label simplified margin assumptions.

============================================================ 11. GAMMA SCALPING P&L ATTRIBUTION
============================================================

Decompose strategy P&L into:

1. Option mark-to-market P&L
2. Futures hedging P&L
3. Transaction costs
4. Financing and cash adjustments, if modeled
5. Total net P&L

Additionally implement an approximate Greek-based
attribution:

Delta contribution

Gamma contribution:

0.5 × Gamma × (ΔF)^2

Theta contribution:

Theta × Δt

Vega contribution:

Vega × ΔIV

Calculate the contributions using the correct
contract multipliers and Greek conventions.

Explain that this is a local Taylor approximation,
not an exact accounting identity.

Include a residual term for:

- Higher-order Greeks
- Discrete time effects
- Changes in volatility surface
- Model approximation errors

Test the hypothesis:

Does realized variance captured by the hedge
exceed the implied variance priced into the options?

Do not equate terminal straddle profit with
realized-volatility capture.

============================================================ 12. IMPLIED VS REALIZED VOLATILITY
============================================================

For every trade, record:

- Entry implied volatility
- Subsequent realized volatility
- Realized variance
- Implied variance
- Variance spread
- Total Gamma Scalping P&L

Test whether:

Higher realized variance relative to implied variance
is associated with better hedged-straddle performance.

Use a consistent annualization convention.

Analyze:

- IV > RV
- IV ≈ RV
- IV < RV

Create scatter plots relating:

Realized variance minus implied variance

versus

Delta-hedged net P&L.

Also examine whether the apparent relationship
survives transaction costs and different hedge rules.

============================================================ 13. PERFORMANCE ANALYSIS
============================================================

Calculate:

- Total net P&L
- Mean P&L per trade
- Median P&L per trade
- Win rate
- Profit factor
- Maximum drawdown
- Sharpe ratio
- Sortino ratio
- Number of trades
- Average hedge transactions per trade
- Total fees and taxes
- Average margin utilization
- Worst single-day loss
- Worst trade
- Residual delta exposure

Only calculate annualized return metrics when the
capital accounting makes them meaningful.

Compare all strategies on the same historical dates.

Use the same option entries and exits when comparing
different hedging policies.

Analyze results by:

- Calendar year
- High-volatility periods
- Low-volatility periods
- Market uptrends
- Market downtrends
- Sideways markets

Avoid arbitrary regime definitions based on
future information.

============================================================ 14. VISUALIZATIONS
============================================================

Create professional Matplotlib charts inside
the Jupyter Notebook.

Required charts:

1. Cumulative net P&L by strategy

2. Portfolio drawdown

3. TXO implied volatility versus subsequent
   realized volatility

4. Daily portfolio Delta exposure

5. TMF hedge position over time

6. Gross versus net P&L

7. Transaction cost sensitivity

8. Hedge frequency versus net P&L

9. Realized-minus-implied variance versus
   hedged-straddle P&L

10. Distribution of trade-level P&L

11. Gamma, Theta, and Vega exposure over time

12. Capital and margin utilization

Use readable labels and sensible units.

All charts must use real backtest outputs.

Never fabricate performance data.

============================================================ 15. VALIDATION AND ROBUSTNESS
============================================================

Implement checks for:

- Look-ahead bias
- Incorrect multiplier application
- Incorrect option expiration selection
- Missing trading days
- Data alignment errors
- Invalid Greeks
- Incorrect hedge P&L accounting
- Duplicated transaction costs
- Unrealistic execution assumptions
- Contract roll errors
- Missing liquidity
- Margin violations

Create unit tests for:

1. Black-76 pricing and Greeks
2. Implied volatility inversion
3. Delta-to-TMF conversion
4. Hedge P&L accounting
5. Straddle payoff
6. Cash accounting
7. Transaction costs
8. Rebalancing logic

Include sensitivity analyses for:

- DTE at entry
- DTE at exit
- ATM strike selection
- Hedging frequency
- Delta thresholds
- Transaction costs
- Slippage
- Starting capital

Separate parameter exploration from
out-of-sample performance evaluation.

Do not select the best parameters on the entire
historical period and present that result as an
unbiased estimate of future profitability.

============================================================ 16. JUPYTER NOTEBOOK STRUCTURE
============================================================

Create:

notebooks/txo_gamma_scalping_research.ipynb

Use the following sections:

1. Research Motivation
2. Strategy Mechanics
3. Market and Contract Specifications
4. Data Sources and Quality
5. Black-76 and Greeks
6. Strategy Construction
7. Daily Delta Hedging Engine
8. Transaction Costs and Margin
9. Backtest Results
10. P&L Attribution
11. Implied vs Realized Volatility
12. Robustness Analysis
13. Practical Trading Limitations
14. Conclusions

The notebook should contain:

- Explanatory Markdown
- Mathematical equations in LaTeX
- Executable Python cells
- Clear tables
- Matplotlib figures
- Interpretations of results

The notebook should run from top to bottom.

Use a fixed random seed only where randomness
is genuinely required.

Keep configuration parameters near the beginning
of the notebook.

Avoid embedding brokerage credentials or API secrets.

============================================================ 17. FINAL RESEARCH QUESTIONS
============================================================

The notebook must answer:

Q1:
Did daily delta-hedged long straddles outperform
unhedged long straddles historically?

Q2:
Did Gamma Scalping generate positive net profits
after realistic fees, taxes, and slippage?

Q3:
How much did discrete TMF contract sizing
reduce hedging effectiveness?

Q4:
What hedging frequency produced the most favorable
historical trade-off between profit and trading costs?

Q5:
Was profitability related to the difference between
realized and implied variance?

Q6:
How sensitive were the results to entry IV,
time to expiration, and market regime?

Q7:
Could a trader with NTD 100,000–200,000
have executed the strategy under realistic
margin requirements?

Q8:
What were the largest historical losses,
and under what market conditions did they occur?

Q9:
Did any apparent profitability remain in
out-of-sample testing?

Q10:
Is this strategy practically viable for a
Taiwanese retail trader?

============================================================ 18. IMPLEMENTATION INSTRUCTIONS
============================================================

Proceed in this order:

Step 1:
Inspect the existing repository and identify
available market data and utilities.

Step 2:
Verify the actual historical data coverage.

Step 3:
Implement necessary data normalization and
validation functions.

Step 4:
Implement Black-76 and the Greeks.

Step 5:
Implement the baseline unhedged strategy.

Step 6:
Implement daily TMF delta hedging.

Step 7:
Implement transaction costs and margin constraints.

Step 8:
Implement alternative rebalancing policies.

Step 9:
Run historical backtests using real data.

Step 10:
Create charts, tables, and research conclusions.

If historical data is missing:

Do not invent results.

Create a working notebook with clear data requirements,
automated loaders, validation checks, and instructions
for obtaining the missing historical data.

Clearly distinguish completed analyses from
experiments that could not be executed.

============================================================ 19. EXPECTED OUTPUT
============================================================

Primary deliverable:

A complete Jupyter Notebook:

notebooks/txo_gamma_scalping_research.ipynb

Supporting Python modules may be created where useful.

Also provide a concise research summary explaining:

- Data actually used
- Period successfully backtested
- Strategies evaluated
- Main historical findings
- Net profitability after costs
- Capital requirements
- Major limitations
- Most important next experiments

I care much more about realistic, reproducible
research than impressive-looking returns.

Do not optimize for a positive backtest result.

Optimize for methodological correctness,
realistic execution, and reliable conclusions.

Start by examining the repository.
