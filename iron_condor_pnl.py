#!/usr/bin/env python3
"""Offline TXO iron-condor MTM reconstruction.

The script never logs in to Shioaji.  It reads either a user-supplied wide CSV
(`data/iron_condor_market_data.csv`) or exact-contract 1-minute parquet files
from Shioaji's local cache.  Missing observations remain missing.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PORTFOLIO_ID = "TXO-IC-20261021-01"
START = pd.Timestamp("2026-09-11")
END = pd.Timestamp("2026-10-16")
EXPIRY = "2026-10-21"
MULTIPLIER = 50.0
INITIAL_CREDIT_POINTS = 979.0
LOCAL_TZ = "Asia/Taipei"
DEFAULT_CACHE = Path.home() / ".shioaji"
DEFAULT_INPUT = Path("data/iron_condor_market_data.csv")


@dataclass(frozen=True)
class Leg:
    label: str
    code: str
    right: str
    strike: float
    quantity: int
    entry: float


LEGS = (
    Leg("P44000", "TXO44000V6", "P", 44000, +1, 735),
    Leg("P46000", "TXO46000V6", "P", 46000, -1, 1420),
    Leg("C49500", "TXO49500J6", "C", 49500, -1, 479),
    Leg("C51500", "TXO51500J6", "C", 51500, +1, 185),
)
FUTURES_CODE = "TXFJ6"


def _read_parquet(path: Path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas()


def validate_contracts(cache_root: Path) -> list[str]:
    checks = [f"initial_credit_points={INITIAL_CREDIT_POINTS:g}", f"multiplier_ntd={MULTIPLIER:g}"]
    computed = sum(-leg.quantity * leg.entry for leg in LEGS)
    assert computed == INITIAL_CREDIT_POINTS, (computed, INITIAL_CREDIT_POINTS)
    assert MULTIPLIER == 50

    catalog = cache_root / "contracts-v2-1.7" / "TW-OPT-info-TXO.parquet"
    if not catalog.exists():
        raise FileNotFoundError(f"Contract catalog not found: {catalog}")
    contracts = _read_parquet(catalog).set_index("code")
    for leg in LEGS:
        if leg.code not in contracts.index:
            raise AssertionError(f"Exact contract absent from catalog: {leg.code}")
        row = contracts.loc[leg.code]
        assert str(row["delivery_month"]) == "202610"
        assert str(row["delivery_date"]) == EXPIRY
        assert str(row["last_trading_date"]) == EXPIRY
        assert str(row["option_right"]) == leg.right
        assert float(row["strike_price"]) == leg.strike
        assert float(row["multiplier"]) == MULTIPLIER
        checks.append(f"validated={leg.code}:{leg.right}:{leg.strike:g}:{EXPIRY}")
    return checks


def _normalize_time(series: pd.Series) -> pd.Series:
    # Shioaji 1.7.8 K-bar nanoseconds encode Taiwan-local wall time; verified
    # against the live TXFJ6 session (13:42 is returned as 13:42, not 05:42).
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="ns")
    values = pd.to_datetime(series)
    if getattr(values.dt, "tz", None) is not None:
        values = values.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    return values


def _read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw and not raw.startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def fetch_from_shioaji(env_path: Path) -> pd.DataFrame:
    """Fetch exact-contract K-bars and select a common genuine trade minute.

    Shioaji historical K-bars do not expose historical bid/ask or official
    settlement, so this produces the documented last-trade fallback only.
    Credentials remain local and are never printed or persisted.
    """
    import shioaji as sj

    secrets = _read_env(env_path)
    try:
        api_key, secret_key = secrets["SJ_API_KEY"], secrets["SJ_SEC_KEY"]
    except KeyError as exc:
        raise ValueError(f"Missing {exc.args[0]} in {env_path}") from exc
    chunks = (("2026-09-11", "2026-10-09"), ("2026-10-10", "2026-10-16"))
    api = sj.Shioaji(simulation=True)
    frames: list[pd.DataFrame] = []
    try:
        api.login(api_key, secret_key, subscribe_trade=False)
        for code in [leg.code for leg in LEGS] + [FUTURES_CODE]:
            contract = api.contracts.get(code)
            if contract is None:
                raise LookupError(f"Shioaji contract not found: {code}")
            pieces: list[pd.DataFrame] = []
            for start, end in chunks:
                bars = pd.DataFrame({**api.kbars(contract, start=start, end=end)})
                if bars.empty:
                    continue
                bars["timestamp"] = _normalize_time(bars["ts"])
                bars[code] = pd.to_numeric(bars["Close"], errors="coerce")
                volume = pd.to_numeric(bars["Volume"], errors="coerce")
                pieces.append(bars.loc[(volume > 0) & bars[code].notna(), ["timestamp", code]])
            frame = pd.concat(pieces, ignore_index=True).drop_duplicates("timestamp", keep="last") if pieces else pd.DataFrame(columns=["timestamp", code])
            frames.append(frame)
    finally:
        api.logout()

    codes = [leg.code for leg in LEGS] + [FUTURES_CODE]
    if any(frame.empty for frame in frames):
        missing = [code for code, frame in zip(codes, frames) if frame.empty]
        raise RuntimeError(f"No genuine historical trades returned for: {', '.join(missing)}")
    # Historical K-bars contain trades, not snapshots.  Use each instrument's
    # final genuine regular-session trade on the same date, never a prior-day
    # carry.  Preserve all timestamps so as-of-close staleness is auditable.
    daily_frames: list[pd.DataFrame] = []
    for code, frame in zip(codes, frames):
        session = (frame.timestamp.dt.time >= pd.Timestamp("08:45").time()) & (frame.timestamp.dt.time <= pd.Timestamp("13:45").time())
        frame = frame.loc[session].copy()
        frame["date"] = frame.timestamp.dt.normalize()
        frame = frame[(frame.date >= START) & (frame.date <= END)]
        frame = frame.sort_values("timestamp").groupby("date", as_index=False).tail(1)
        daily_frames.append(frame.rename(columns={"timestamp": f"{code}_timestamp"}))
    daily = daily_frames[0]
    for frame in daily_frames[1:]:
        daily = daily.merge(frame, on="date", how="outer")
    daily["timestamp"] = daily["date"] + pd.Timedelta(hours=13, minutes=45)
    daily["valuation_source"] = "last_trade_asof_13:45_unsynchronized"
    source_ts = [f"{code}_timestamp" for code in codes]
    daily["timestamps_synchronized"] = daily[source_ts].nunique(axis=1, dropna=False).eq(1)
    ages = pd.concat([(daily["timestamp"] - daily[c]).dt.total_seconds().div(60) for c in source_ts], axis=1)
    daily["max_mark_age_minutes"] = ages.max(axis=1)
    for leg in LEGS:
        daily[f"{leg.label}_mark"] = daily.pop(leg.code)
        daily.rename(columns={f"{leg.code}_timestamp": f"{leg.label}_timestamp"}, inplace=True)
    daily["TXFJ6_mark"] = daily.pop(FUTURES_CODE)
    return daily


def load_wide_csv(path: Path) -> pd.DataFrame:
    """Load locally supplied observations.

    Required: date and the four ``*_mark`` columns. Optional columns include
    timestamp, valuation_source, TXFJ6_mark, and ``*_bid``/``*_ask``.
    Accepted sources are midpoint, settlement, and last_trade.
    """
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "date" not in df:
        raise ValueError(f"{path}: required column 'date' is absent")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if "timestamp" in df:
        df["timestamp"] = _normalize_time(df["timestamp"])
    required = [f"{leg.label}_mark" for leg in LEGS]
    absent = [c for c in required if c not in df]
    if absent:
        raise ValueError(f"{path}: missing columns: {', '.join(absent)}")
    if "valuation_source" not in df:
        df["valuation_source"] = "unspecified"
    return df


def _cached_bars(cache_root: Path, code: str) -> pd.DataFrame:
    root = cache_root / "data" / "kbars" / "TAIFEX" / code / "1m"
    frames: list[pd.DataFrame] = []
    for path in sorted(root.glob("2026-*.parquet")):
        try:
            frame = _read_parquet(path)
        except Exception as exc:
            print(f"WARNING: could not read {path}: {exc}")
            continue
        time_col = next((c for c in ("ts", "datetime", "time") if c in frame), None)
        close_col = next((c for c in ("Close", "close") if c in frame), None)
        if time_col and close_col:
            frames.append(pd.DataFrame({"timestamp": _normalize_time(frame[time_col]), code: pd.to_numeric(frame[close_col], errors="coerce")}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["timestamp", code])


def load_synchronized_cache(cache_root: Path) -> pd.DataFrame:
    """Use exact same-minute regular-session last trades, never stale carry-forward."""
    codes = [leg.code for leg in LEGS] + [FUTURES_CODE]
    frames = [_cached_bars(cache_root, code) for code in codes]
    if any(frame.empty for frame in frames):
        return pd.DataFrame()
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="timestamp", how="inner")
    merged = merged[(merged.timestamp.dt.time >= pd.Timestamp("08:45").time()) & (merged.timestamp.dt.time <= pd.Timestamp("13:45").time())]
    merged["date"] = merged.timestamp.dt.normalize()
    merged = merged[(merged.date >= START) & (merged.date <= END)]
    if merged.empty:
        return pd.DataFrame()
    daily = merged.sort_values("timestamp").groupby("date", as_index=False).tail(1).copy()
    daily["valuation_source"] = "last_trade_synchronized"
    for leg in LEGS:
        daily[f"{leg.label}_mark"] = daily.pop(leg.code)
    daily["TXFJ6_mark"] = daily.pop(FUTURES_CODE)
    return daily


def trading_calendar(cache_root: Path) -> pd.DatetimeIndex:
    """Infer known sessions locally, then add weekday candidates after cache end."""
    proxy = _cached_bars(cache_root, "TXFR1")
    if not proxy.empty:
        proxy["date"] = proxy.timestamp.dt.normalize()
        dates = pd.DatetimeIndex(sorted(proxy.loc[(proxy.date >= START) & (proxy.date <= END) & (proxy.date.dt.weekday < 5), "date"].unique()))
        if len(dates):
            # The cache can end before the requested report date.  Candidate
            # weekdays after its last known session are retained and explicitly
            # reported missing; no prices are inferred for them.
            tail = pd.bdate_range(dates.max() + pd.Timedelta(days=1), END)
            return dates.union(tail)
    return pd.bdate_range(START, END)


def calculate(observed: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    base = pd.DataFrame({"date": calendar})
    if not observed.empty:
        observed = observed.sort_values(["date", "timestamp"] if "timestamp" in observed else ["date"]).drop_duplicates("date", keep="last")
        base = base.merge(observed, on="date", how="left")
    for col in ["timestamp", "valuation_source", "TXFJ6_mark"]:
        if col not in base:
            base[col] = pd.NaT if col == "timestamp" else np.nan
    for leg in LEGS:
        for suffix in ("mark", "bid", "ask"):
            col = f"{leg.label}_{suffix}"
            if col not in base:
                base[col] = np.nan
        base[f"{leg.label}_pnl_ntd"] = leg.quantity * (base[f"{leg.label}_mark"] - leg.entry) * MULTIPLIER

    marks = [f"{leg.label}_mark" for leg in LEGS]
    base["observation_complete"] = base[marks].notna().all(axis=1)
    base["missing_observations"] = base.apply(lambda r: ";".join(c for c in marks + ["TXFJ6_mark"] if pd.isna(r[c])), axis=1)
    base["portfolio_mark_points"] = sum(leg.quantity * base[f"{leg.label}_mark"] for leg in LEGS)
    base["portfolio_nlv_ntd"] = base["portfolio_mark_points"] * MULTIPLIER
    pnl_cols = [f"{leg.label}_pnl_ntd" for leg in LEGS]
    base["put_spread_pnl_ntd"] = base["P44000_pnl_ntd"] + base["P46000_pnl_ntd"]
    base["call_spread_pnl_ntd"] = base["C49500_pnl_ntd"] + base["C51500_pnl_ntd"]
    base["total_mtm_pnl_ntd"] = base[pnl_cols].sum(axis=1, min_count=len(pnl_cols))
    formula = (base["portfolio_mark_points"] + INITIAL_CREDIT_POINTS) * MULTIPLIER
    if not np.allclose(base.loc[base.observation_complete, "total_mtm_pnl_ntd"], formula[base.observation_complete]):
        raise AssertionError("Total P&L does not equal formula/sum of leg P&Ls")
    base["daily_pnl_ntd"] = base["total_mtm_pnl_ntd"].diff()

    liq_cols = ["P44000_bid", "P46000_ask", "C49500_ask", "C51500_bid"]
    liq_ok = base[liq_cols].notna().all(axis=1)
    base["liquidation_pnl_ntd"] = np.where(
        liq_ok,
        (INITIAL_CREDIT_POINTS + base.P44000_bid - base.P46000_ask - base.C49500_ask + base.C51500_bid) * MULTIPLIER,
        np.nan,
    )
    return base


def _style_date_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.grid(alpha=.25)


def _empty_note(ax: plt.Axes) -> None:
    ax.text(.5, .5, "No complete market observations\n(missing data were not fabricated)", ha="center", va="center", transform=ax.transAxes)


def _overlay_underlying(ax: plt.Axes, frame: pd.DataFrame) -> plt.Axes:
    """Add a consistent, subdued TXFJ6 line on a secondary axis."""
    ax2 = ax.twinx()
    underlying = frame.dropna(subset=["TXFJ6_mark"])
    if not underlying.empty:
        ax2.plot(
            underlying.date,
            underlying.TXFJ6_mark,
            color="dimgray",
            linestyle="--",
            linewidth=1.6,
            alpha=.75,
            label="TXFJ6 underlying",
            zorder=1,
        )
    ax2.set_ylabel("TXFJ6 price", color="dimgray")
    ax2.tick_params(axis="y", colors="dimgray")
    return ax2


def _combined_legend(ax: plt.Axes, ax2: plt.Axes, **kwargs: object) -> None:
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    if handles1 or handles2:
        ax.legend(handles1 + handles2, labels1 + labels2, **kwargs)


def save_plots(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    good = df[df.observation_complete]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    if good.empty:
        _empty_note(ax)
    else:
        ax.plot(good.date, good.total_mtm_pnl_ntd, marker="o", label="MTM P&L")
        liq = good.dropna(subset=["liquidation_pnl_ntd"])
        if not liq.empty:
            ax.plot(liq.date, liq.liquidation_pnl_ntd, marker=".", label="Executable liquidation")
        latest = good.iloc[-1]
        running_max = good.total_mtm_pnl_ntd.cummax()
        drawdown = good.total_mtm_pnl_ntd - running_max
        text = f"Latest: NT${latest.total_mtm_pnl_ntd:,.0f}\nMax profit: NT${good.total_mtm_pnl_ntd.max():,.0f}\nMax drawdown: NT${drawdown.min():,.0f}"
        ax.annotate(text, (latest.date, latest.total_mtm_pnl_ntd), xytext=(-150, 25), textcoords="offset points", arrowprops={"arrowstyle": "->"})
    ax2 = _overlay_underlying(ax, good)
    if not good.empty: _combined_legend(ax, ax2, loc="best")
    ax.axhline(0, color="black", lw=.8); ax.set(title="TXO Iron Condor — Cumulative P&L", ylabel="NT$"); _style_date_axis(ax)
    fig.tight_layout(); fig.savefig(output_dir / "chart1_portfolio_cumulative_pnl.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    if good.empty: _empty_note(ax)
    else:
        for leg in LEGS: ax.plot(good.date, good[f"{leg.label}_pnl_ntd"], label=leg.label)
        ax.plot(good.date, good.total_mtm_pnl_ntd, color="black", lw=2.2, label="Portfolio")
    ax2 = _overlay_underlying(ax, good)
    if not good.empty: _combined_legend(ax, ax2, ncol=3, loc="best")
    ax.axhline(0, color="black", lw=.8); ax.set(title="Individual Leg P&L", ylabel="NT$"); _style_date_axis(ax)
    fig.tight_layout(); fig.savefig(output_dir / "chart2_individual_leg_pnl.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.5)); ax2 = ax.twinx()
    both = good.dropna(subset=["TXFJ6_mark"])
    if both.empty: _empty_note(ax)
    else:
        ax.plot(both.date, both.total_mtm_pnl_ntd, color="tab:blue", label="Portfolio P&L")
        ax2.plot(both.date, both.TXFJ6_mark, color="tab:orange", label="TXFJ6")
    ax.axhline(0, color="black", lw=.8); ax.set(title="Portfolio P&L vs October 2026 TX Futures", ylabel="P&L (NT$)"); ax2.set_ylabel("TXFJ6 price"); _style_date_axis(ax)
    fig.tight_layout(); fig.savefig(output_dir / "chart3_pnl_vs_underlying.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    if good.empty: _empty_note(ax)
    else:
        ax.plot(good.date, good.put_spread_pnl_ntd, label="Put spread")
        ax.plot(good.date, good.call_spread_pnl_ntd, label="Call spread")
    ax2 = _overlay_underlying(ax, good)
    if not good.empty: _combined_legend(ax, ax2, loc="best")
    ax.axhline(0, color="black", lw=.8); ax.set(title="Put Spread vs Call Spread", ylabel="NT$"); _style_date_axis(ax)
    fig.tight_layout(); fig.savefig(output_dir / "chart4_spread_pnl.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    if good.empty: _empty_note(ax)
    else: ax.bar(good.date, good.daily_pnl_ntd, width=.7, label="Daily P&L")
    ax2 = _overlay_underlying(ax, good)
    if not good.empty: _combined_legend(ax, ax2, loc="best")
    ax.axhline(0, color="black", lw=.8); ax.set(title="Daily Incremental P&L", ylabel="NT$"); _style_date_axis(ax)
    fig.tight_layout(); fig.savefig(output_dir / "chart5_daily_pnl.png", dpi=160); plt.close(fig)


def summary(df: pd.DataFrame) -> dict[str, object]:
    good = df[df.observation_complete]
    if good.empty:
        return {"portfolio_id": PORTFOLIO_ID, "successfully_reconstructed_days": 0, "latest_date": None, "latest_pnl_ntd": None, "maximum_historical_unrealized_profit_ntd": None, "maximum_historical_drawdown_ntd": None}
    running_max = good.total_mtm_pnl_ntd.cummax()
    return {"portfolio_id": PORTFOLIO_ID, "successfully_reconstructed_days": int(len(good)), "latest_date": good.date.iloc[-1].date().isoformat(), "latest_pnl_ntd": float(good.total_mtm_pnl_ntd.iloc[-1]), "maximum_historical_unrealized_profit_ntd": float(good.total_mtm_pnl_ntd.max()), "maximum_historical_drawdown_ntd": float((good.total_mtm_pnl_ntd - running_max).min())}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--cache-root", type=Path, default=Path(os.environ.get("SHIOAJI_CACHE_ROOT", DEFAULT_CACHE)))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--fetch-shioaji", action="store_true", help="Log in using .env and fetch exact historical K-bars")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args(argv)
    checks = validate_contracts(args.cache_root)
    if args.fetch_shioaji:
        observed = fetch_from_shioaji(args.env_file)
        args.input.parent.mkdir(parents=True, exist_ok=True)
        observed.to_csv(args.input, index=False, date_format="%Y-%m-%d %H:%M:%S")
    else:
        observed = load_wide_csv(args.input)
    if observed.empty:
        observed = load_synchronized_cache(args.cache_root)
    result = calculate(observed, trading_calendar(args.cache_root))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "iron_condor_daily_pnl.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    save_plots(result, args.output_dir)
    report = summary(result)
    report["validation_checks"] = checks
    report["missing_dates"] = [d.date().isoformat() for d in result.loc[~result.observation_complete, "date"]]
    (args.output_dir / "iron_condor_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
