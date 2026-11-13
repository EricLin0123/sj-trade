# Repository Guidelines

## Project Structure & Module Organization

This is a long-term Taiwan futures/options strategy research workspace. Read
`docs/strategy-development.md` for conventions and `docs/raw-data.txt` for actual
local dataset coverage and schema. Keep the root free of notebooks and generated
reports. Each strategy owns `strategies/<strategy_id>/README.md`, `config.json`,
and numbered notebooks (`01_backtest.ipynb`, `02_sensitivity.ipynb`, etc.). Use a
stable lowercase snake_case ID such as `txo_iron_condor` consistently across paths.
Put reusable strategy code in `src/sj_trading/strategies/<strategy_id>/`, shared
utilities in `src/sj_trading/`, and focused tests in `tests/`. Preserve raw data
under `data/raw/`; use `data/derived/<strategy_id>/` for rebuilt inputs and
`outputs/<strategy_id>/<run_id>/` for generated results. Only curated shareable
reports belong in `reports/`. Research briefs belong in `docs/prompts/`.

## Build, Test, and Development Commands

- `uv sync --locked` installs Python dependencies and the editable local package.
- `uv run jupyter lab` starts the notebook environment.
- `uv run sj-trading new <strategy_id>` scaffolds a strategy without overwriting.
- `uv run sj-trading list` lists strategy workspaces.
- `uv run sj-trading run <strategy_id>` executes the primary notebook into a
  unique result folder with source/configuration/lock snapshots and metadata.
- `uv run pytest` runs focused calculation and workflow tests.
- `uv build` checks the installable package.

Use `sj_trading.paths.project_root` / `StrategyPaths` for paths in nested
notebooks; do not add sys.path hacks. A completed strategy notebook must show
clear inline results and export its actual input audit, metrics, trades and
equity into its output directory. Never imply the generated scaffold is a
completed backtest. Existing historical scripts cited below may be absent from
this checkout; verify paths before attempting to reuse them.

## Coding Style & Naming Conventions

Use four-space indentation, type hints for function interfaces, `snake_case` for functions and variables, and `UPPER_CASE` for constants. Follow the existing script's standard-library, third-party, then local import order. Prefer `pathlib.Path` for filesystem paths. No formatter or linter is configured; keep changes consistent with nearby code and avoid unrelated notebook output churn.

## Testing Guidelines

Use focused `pytest` tests under `tests/` for calculation changes and workflow
behavior. Run `uv run pytest`. Also execute the affected notebook and inspect
its `data_audit.json`, summary, trade ledger, equity and charts. Check missing
observations remain missing rather than being silently filled. Keep ordinary
tests offline against cached or synthetic fixture data. Do not add tests that
merely mirror trivial implementation details.

## Commit & Pull Request Guidelines

The short Git history uses brief subjects (`CP`, `working API`); it does not establish a formal convention. Write a concise imperative subject that names the change. In pull requests, explain the data or calculation affected, give the command used to verify it, and include before-and-after chart images when visuals change.

## Security & Configuration

Keep Shioaji credentials in the ignored `.env` file, never in code or notebooks.
Ordinary backtests read the local raw archive or derived caches; keep acquisition
separate from calculation. Do not commit API keys, account details or raw logs.

## Historical Market Data Acquisition Preference

When applicable local cached price data is missing or insufficient, proactively
use the existing Shioaji integration and locally configured brokerage credentials
to acquire historical market prices through the API. Do not stop at reporting
that the local cache is incomplete. This is standing authorization for read-only
market-data authentication and retrieval; it does not authorize placing orders,
changing positions, or other trading/account mutations.

Keep credentials local in the ignored `.env`; never print or persist credentials,
account details, or raw authentication output. Reuse cached data and an existing
authenticated session when applicable, query only the necessary contracts/date
ranges, and cache acquired public market observations with provenance. Verify
expired-contract availability by querying the API; an absent current-catalog
entry alone does not establish that historical prices are unavailable. If actual
API limitations or data quality prevent a valid backtest, document the evidence
and investigate the appropriate public TAIFEX source without inventing prices.

## Verified Shioaji Login and Price Retrieval

Verified 2026-11-09 with Shioaji 1.7.8 in this project's `uv` environment.
Start with this working method rather than probing login modes again. The
executed `txo_short_iv.ipynb` contains the historical case study; its acquisition
implementation is in `src/sj_trading/short_iv_history.py`.

### Login

- Use native Python through `uv run python ...`; no CLI server is required.
- Read `SJ_API_KEY` and `SJ_SEC_KEY` from the ignored repository `.env`, using
  `_read_env(Path('.env'))` in `iron_condor_pnl.py` or the notebook's local parser.
- The verified configuration is:

  ```python
  import shioaji as sj

  api = sj.Shioaji(simulation=True)
  api.login(
      api_key=secrets['SJ_API_KEY'],
      secret_key=secrets['SJ_SEC_KEY'],
      subscribe_trade=False,
  )
  ```

- This login supplied real exchange snapshots and streaming bid/ask books.
  Simulation authentication does not make these observed quotes modeled prices.
  No CA activation was needed for this read-only workflow.
- `simulation=False` returned `BadRequestError` with the configured credentials
  in that run. Start with the verified simulation login for market data; do not
  repeatedly retry production or infer a permanent production-account limitation.
- Reuse one authenticated client for lookup, snapshots and streaming. Wrap broker
  operations in `quiet_broker_output()` from
  `src/sj_trading/gamma_acquisition.py`, which suppresses native stdout/stderr as
  well as Python output. Never display login return values, raw exceptions,
  credentials or account data. Report the operation and exception type only.
- For a task-owned client, call `api.logout()` in `finally`, guarding logout
  errors so an unauthenticated logout cannot hide the original failure. If
  retaining a shared session, unsubscribe only subscriptions created by the task.
- This workflow authorizes market-data reads only, never orders or account changes.

### Contracts and snapshots

```python
options = list(api.contracts.options('TXO'))
futures = list(api.contracts.futures('TXF'))
micro_futures = list(api.contracts.futures('TMF'))
contract = api.contracts.get(code)
snapshots = api.snapshots(contracts)  # maximum 500 per batch; notebook uses 400
```

- Materialize collections with `list(...)` before slicing. In the installed
  version, root enumeration yielded typed Info objects with attributes such as
  `code`, `delivery_date`, `strike_price`, and `option_right.value`. Read attributes
  explicitly: `dict(info)` raised `TypeError`. When starting with a Base contract,
  use `api.contracts.info(contract)` for descriptive fields as needed.
- Select actual expiry dates rather than guessing ticker suffixes. Exclude
  futures aliases with a nonempty `target_code` when selecting dated contracts.
- Snapshot `buy_price` / `sell_price` are bid / ask and `buy_volume` /
  `sell_volume` are displayed sizes. `close` is the last trade, not an executable
  quote or necessarily an official settlement. Match snapshots by `code` rather
  than assuming response order.
- Decode `ts` with `pd.to_datetime(ts)`: Shioaji market timestamps encode Taiwan
  wall-clock time; do not add eight hours. For cached strings with mixed fractional
  precision, use `pd.to_datetime(series, format='mixed')`.
- Many option snapshots in the verified run had old last-trade timestamps. A
  snapshot alone did not establish fresh option-book prices. Use streaming books
  for executable-entry research.

### Fresh streaming bid/ask prices

Register the callback before subscribing, using the same authenticated client:

```python
books = {}


def on_book(event):
    if event.bid_price and event.ask_price:
        books[event.code] = {
            'bid': float(event.bid_price[0]),
            'ask': float(event.ask_price[0]),
            'bid_size': int(event.bid_volume[0]),
            'ask_size': int(event.ask_volume[0]),
            'timestamp': str(event.datetime),
        }


api.set_on_bidask_fop_v1_callback(on_book)
for contract in selected_contracts:
    api.subscribe(contract, quote_type=sj.QuoteType.BidAsk)
```

- These methods were verified with 1.7.8. Keep callbacks free of printing and
  account data. Use a bounded collection window: the run received 150 books from
  151 requested contracts after waiting 35 seconds following subscription setup.
  That observation does not guarantee every contract delivers an event in 35 seconds.
- Subscribe only relevant expiries and strikes. Cache public observations with
  contract identity, expiry, event timestamp, retrieval timestamp and source
  (`stream_bidask` or `snapshot`). Do not silently replace missing live books
  with old snapshots. Closed or quiet markets may produce no new event.
- Require positive bid, ask >= bid, adequate displayed size for the intended
  quantity, and fresh event timestamps. The notebook used a five-minute maximum
  age with 60 seconds of clock tolerance. Inspect synchronization between option
  legs and futures too. Use acquisition time for frozen-run reproducibility and
  current time when deciding whether a quote remains actionable.
- Entry estimates sell at bid and buy at ask. Future liquidation prices are
  modeled estimates with explicit spread/slippage assumptions, not live quotes.
  Independent leg books do not guarantee a simultaneous package fill.

### Historical intraday ticks (verified 2026-11-09)

- `pd.DataFrame({**api.ticks(contract, date='2026-11-06')})` returned `ts`,
  `close`, `volume`, `bid_price`, `bid_volume`, `ask_price`, `ask_volume`, and
  `tick_type` for TXO, TXF and TMF. These are trade-stamped book observations,
  not a complete record of every historical quote update.
- The API request date is a trading date, not a calendar-day filter. The Nov 9
  trade-date response included Friday Nov 6's night session; querying Nov 10
  during Monday Nov 9's night session returned the available current-night ticks.
  Filter actual Taiwan timestamps and declare a common acquisition cutoff.
- The historical backtest uses backward-only alignment with explicit quote-age
  limits and displayed-size checks. Do not fill sparse far-month quotes over
  arbitrary gaps or independently optimize each leg's high/low.
- Official VIXTWN intraday files can be retrieved from
  `https://www.taifex.com.tw/enl/eng7/getVixData?filesname=YYYYMMDD`.
  Verified files contain whitespace-delimited date, time, and index values; time
  labels are zero-padded to eight digits (`HHMMSScc`). They do not provide night
  index observations. Preserve the downloaded files and source provenance.

### Local execution pitfalls

- If the default uv cache is blocked, use
  `UV_CACHE_DIR=/tmp/sj-uv-cache uv run --no-sync ...` with the existing installed
  environment. `MPLCONFIGDIR=/tmp/sj-mpl` avoids an unwritable matplotlib cache.
- Scripts in `/tmp` need `PYTHONPATH=.` to import repository-root modules;
  merely running them from the repository does not add it to their import path.
- Restricted execution failed during native API initialization in the original
  run; the managed network-capable execution path succeeded. Jupyter also needed
  permission to bind local kernel sockets. Treat these as environment issues,
  not proof of invalid credentials. Use the tool's applicable approval mechanism
  without exposing secrets or changing trading mode.
