#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ORB MNQ - Optimización Robusta con Walk-Forward Analysis
=========================================================
VERSIÓN OPTIMIZADA — 6 mejoras de rendimiento aplicadas:
C1: Bucle de señales portado a Numba @njit (~30x por trial)
C2: OR pre-calculado en build_numpy_cache (ya era único; se documenta)
C3: bdate_range global precalculado (evita recálculo en cada trial)
C4: Progressive pruning en WFA (top 20% entre folds)
C5: Vectorización de time_m (elimina apply fila a fila)
C6: Caché plano + run_backtest_score_only @njit + early-exit en _eval_single_trial
    → Elimina pd.DataFrame y compute_metrics en el ~72% de trials con score=0
    → Reduce tiempo IS de ~13 min a ~2-3 min con 1.9M trials
"""

from __future__ import annotations

import itertools
import json
import math
import multiprocessing as mp
import os
import random
import warnings
from datetime import date, time
from pathlib import Path
from typing import Any
from numba import njit
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pytz

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 0) CONSTANTES DE OPTIMIZACIÓN NUMÉRICA
# =============================================================================
DIR_LONG  = 1
DIR_SHORT = -1

EXIT_SL       = 1
EXIT_TP       = 2
EXIT_TRAIL_SL = 3
EXIT_FAILURE  = 4
EXIT_FORCED   = 5

EXIT_LABELS = {
    EXIT_SL:       "SL",
    EXIT_TP:       "TP",
    EXIT_TRAIL_SL: "TRAIL_SL",
    EXIT_FAILURE:  "FAILURE_EXIT",
    EXIT_FORCED:   "FORCED_CLOSE"
}

# =============================================================================
# 0.5) CONFIGURACIÓN GLOBAL
# =============================================================================

CSV_PATH   = "MNQ_5Y_INTRADAY_CLEAN.csv"
DATA_TZ    = "UTC"
TRADING_TZ = "America/New_York"

TICK_SIZE          = 0.25
USD_PER_POINT      = 2.0
INITIAL_EQUITY     = 50_000.0
COMMISSION_PER_SIDE = 0.85
SLIPPAGE_TICKS     = 1

SESSION_OPEN_ET        = "09:30"
OR_DURATION_MINUTES    = 15
CONFIRM_CANDLE_MINUTES = 5

WF_TRAIN_MONTHS = 18
WF_TEST_MONTHS  = 6
WF_STEP_MONTHS  = 6

MIN_TRADES_IS       = 100
MIN_TRADES_OOS_FOLD = 20
FRAGILITY_THRESHOLD = 0.30

MAX_RANDOM_TRIALS = 80000
MAX_GRID_TRIALS   = 500

OUTPUT_DIR  = Path("orb_optimization_results_MNQ")
RANDOM_SEED = 56

# CAMBIO 3 — Placeholder global; se inicializa en main()
_GLOBAL_BDATE_RANGE: "pd.DatetimeIndex" = None  # type: ignore

# =============================================================================
# 1) ESPACIO DE PARÁMETROS
# =============================================================================

PARAM_SPACE = {
    "max_counter_wick_pct":   [0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60],
    "min_break_distance_pts": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], # Ajustado a MNQ
    "min_or_width_pts":       [10.0, 20.0, 30.0, 40.0],      # Ajustado a MNQ
    "max_or_width_pts":       [60.0, 80.0, 100.0, 110.0, 120.0],
    "tp_rr":                  [2.0],
    "sl_buffer_pts":          [1.0, 2.0, 3.0, 4.0],                # Ajustado
    "last_entry_time":        ["10:30", "11:00", "11:30", "12:00"],
    "force_close_time":       ["15:00", "15:30", "15:45"],
    "max_trades_per_session": [1, 2],
    "use_vwap_filter":        [True, False],
}


def is_valid_combo(p: dict) -> bool:
    if p["min_or_width_pts"] >= p["max_or_width_pts"]:
        return False
    last_h,  last_m  = [int(x) for x in p["last_entry_time"].split(":")]
    close_h, close_m = [int(x) for x in p["force_close_time"].split(":")]
    if (close_h * 60 + close_m) <= (last_h * 60 + last_m + 30):
        return False
    return True

# =============================================================================
# 2) MOTOR DE DATOS
# =============================================================================

def parse_hhmm(hhmm: str) -> time:
    parts = hhmm.strip().split(":")
    return time(int(parts[0]), int(parts[1]))

def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV no encontrado: {csv_file.resolve()}")

    df = pd.read_csv(
        csv_file,
        skip_blank_lines=True,
        parse_dates=["DateTime"],
        usecols=["DateTime", "Open", "High", "Low", "Close", "Vol"],
    )
    if df.empty:
        raise ValueError("El CSV está vacío.")

    df = df.dropna(subset=["DateTime", "Open", "High", "Low", "Close", "Vol"]).copy()
    for col in ["Open", "High", "Low", "Close", "Vol"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Vol"]).copy()
    df = df.sort_values("DateTime").drop_duplicates(subset=["DateTime"], keep="last").copy()
    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df = df.dropna(subset=["DateTime"]).copy()
    df["DateTime"] = df["DateTime"].dt.tz_localize(DATA_TZ).dt.tz_convert(TRADING_TZ)
    df = df.set_index("DateTime").sort_index()
    df.index.name = "DateTime_ET"
    df = df[
        (df["High"] >= df["Low"]) &
        (df["Open"] >= df["Low"]) & (df["Open"] <= df["High"]) &
        (df["Close"] >= df["Low"]) & (df["Close"] <= df["High"]) &
        (df["Vol"] >= 0)
    ].copy()
    if df.empty:
        raise ValueError("No quedan filas tras validación OHLC.")

    df["Date_ET"] = df.index.date
    df["Time_ET"] = df.index.time

    session_open_t = parse_hhmm(SESSION_OPEN_ET)
    force_close_t  = parse_hhmm("15:45")
    rth_mask = (df["Time_ET"] >= session_open_t) & (df["Time_ET"] <= force_close_t)
    df["Typical_Price"] = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["VWAP_1m"] = np.nan
    rth = df.loc[rth_mask, ["Date_ET", "Typical_Price", "Vol"]].copy()
    if not rth.empty:
        rth["TPV"]     = rth["Typical_Price"] * rth["Vol"]
        rth["Cum_TPV"] = rth.groupby("Date_ET", sort=False)["TPV"].cumsum()
        rth["Cum_Vol"] = rth.groupby("Date_ET", sort=False)["Vol"].cumsum()
        rth["VWAP_1m"] = np.where(rth["Cum_Vol"] > 0, rth["Cum_TPV"] / rth["Cum_Vol"], np.nan)
        df.loc[rth.index, "VWAP_1m"] = rth["VWAP_1m"]

    return df

def build_confirmation_candles(df_1m: pd.DataFrame) -> pd.DataFrame:
    session_open_t = parse_hhmm(SESSION_OPEN_ET)
    force_close_t  = parse_hhmm("15:45")
    rth_mask = (df_1m["Time_ET"] >= session_open_t) & (df_1m["Time_ET"] <= force_close_t)
    rth_1m = df_1m.loc[rth_mask].copy()
    if rth_1m.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Vol", "Date_ET", "VWAP"])

    freq = f"{CONFIRM_CANDLE_MINUTES}min"
    daily_frames = []

    for date_et, day_df in rth_1m.groupby("Date_ET", sort=True):
        if day_df.empty:
            continue
        session_open_dt = day_df.index[0].normalize() + pd.Timedelta(
            hours=session_open_t.hour, minutes=session_open_t.minute
        )
        agg = day_df[["Open", "High", "Low", "Close", "Vol"]].resample(
            freq, label="left", closed="left", origin=session_open_dt
        ).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Vol": "sum"})
        agg = agg.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        if agg.empty:
            continue
        agg["Date_ET"] = date_et
        last_minute_index = agg.index + pd.Timedelta(minutes=CONFIRM_CANDLE_MINUTES - 1)
        vwap_series = day_df["VWAP_1m"].reindex(last_minute_index)
        agg["VWAP"] = vwap_series.to_numpy()
        daily_frames.append(agg)

    if not daily_frames:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Vol", "Date_ET", "VWAP"])
    confirm_df = pd.concat(daily_frames).sort_index()
    confirm_df.index.name = "DateTime_ET"
    return confirm_df

# =============================================================================
# 3) MOTOR DE BACKTEST
# =============================================================================

def build_numpy_cache(df_1m: pd.DataFrame, df_confirm: pd.DataFrame) -> tuple[dict, dict]:
    """
    C2+C5: OR pre-calculado y cacheado; time_m vectorizado.
    """
    cache_1m      = {}
    cache_confirm = {}

    print(" -> Pre-procesando Caché 1m (NumPy)...")
    df_1m_copy = df_1m.copy()
    df_1m_copy['time_m'] = (
        df_1m_copy.index.hour * 60 + df_1m_copy.index.minute
    ).astype(np.int32)

    for date_et, group in df_1m_copy.groupby("Date_ET"):
        cache_1m[date_et] = {
            "time_m": group["time_m"].values,
            "open":   group["Open"].values.astype(np.float64),
            "high":   group["High"].values.astype(np.float64),
            "low":    group["Low"].values.astype(np.float64),
            "close":  group["Close"].values.astype(np.float64),
        }

    print(" -> Pre-procesando Caché Confirmación (NumPy)...")
    df_confirm_copy = df_confirm.copy()
    df_confirm_copy['time_m'] = (
        df_confirm_copy.index.hour * 60 + df_confirm_copy.index.minute
    ).astype(np.int32)

    session_open_m = parse_hhmm(SESSION_OPEN_ET).hour * 60 + parse_hhmm(SESSION_OPEN_ET).minute
    or_end_m       = session_open_m + OR_DURATION_MINUTES

    for date_et, group in df_confirm_copy.groupby("Date_ET"):
        if group.empty:
            continue
        day_1m = cache_1m.get(date_et)
        if day_1m is None:
            continue

        times_1m = day_1m["time_m"]
        or_mask  = (times_1m >= session_open_m) & (times_1m < or_end_m)
        if not np.any(or_mask):
            continue

        or_high  = float(np.max(day_1m["high"][or_mask]))
        or_low   = float(np.min(day_1m["low"][or_mask]))
        or_width = or_high - or_low

        cache_confirm[date_et] = {
            "or_high":  or_high,
            "or_low":   or_low,
            "or_width": or_width,
            "time_m":   group["time_m"].values,
            "open":     group["Open"].values.astype(np.float64),
            "high":     group["High"].values.astype(np.float64),
            "low":      group["Low"].values.astype(np.float64),
            "close":    group["Close"].values.astype(np.float64),
            "vwap":     group["VWAP"].values.astype(np.float64),
        }

    return cache_1m, cache_confirm



def run_backtest_with_params(
    cache_1m:     dict,
    cache_confirm: dict,
    params:       dict,
    date_filter:  tuple | None = None,
) -> pd.DataFrame:

    max_wick  = params["max_counter_wick_pct"]
    min_break = params["min_break_distance_pts"]
    min_or    = params["min_or_width_pts"]
    max_or    = params["max_or_width_pts"]
    tp_rr     = params["tp_rr"]
    sl_buf    = params["sl_buffer_pts"]

    last_entry_t  = parse_hhmm(params["last_entry_time"])
    last_entry_m  = last_entry_t.hour * 60 + last_entry_t.minute

    force_close_t = parse_hhmm(params["force_close_time"])
    force_close_m = force_close_t.hour * 60 + force_close_t.minute

    max_trades   = params["max_trades_per_session"]
    use_vwap     = params["use_vwap_filter"]

    session_open_m = parse_hhmm(SESSION_OPEN_ET).hour * 60 + parse_hhmm(SESSION_OPEN_ET).minute
    or_end_m       = session_open_m + OR_DURATION_MINUTES
    slippage_pts   = SLIPPAGE_TICKS * TICK_SIZE

    valid_dates = list(cache_confirm.keys())
    if date_filter is not None:
        start_d, end_d = date_filter
        valid_dates = [d for d in valid_dates if start_d <= d <= end_d]

    trades = []

    # --- ESPECIFICACIONES MONETARIAS MNQ ---
    usd_per_point = 2.0
    commission_total = 1.70  # 0.85 * 2
    max_risk_usd = 250.0
    tick_size = 0.25

    for date_et in valid_dates:
        day_confirm = cache_confirm[date_et]
        day_1m      = cache_1m.get(date_et)
        if day_1m is None: continue

        or_high  = day_confirm["or_high"]
        or_low   = day_confirm["or_low"]
        or_width = day_confirm["or_width"]

        if or_width < min_or or or_width > max_or: continue

        (
            t_entry, t_exit, t_sl, t_tp, t_risk,
            t_dir, t_exit_reason, t_exit_m, t_entry_m, t_contracts
        ) = run_day_signals(
            day_confirm["time_m"], day_confirm["open"], day_confirm["high"], day_confirm["low"], day_confirm["close"], day_confirm["vwap"],
            or_high, or_low,
            day_1m["time_m"], day_1m["open"], day_1m["high"], day_1m["low"], day_1m["close"],
            int(or_end_m), int(last_entry_m), int(force_close_m),
            float(max_wick), float(min_break), bool(use_vwap),
            float(tp_rr), float(sl_buf), float(slippage_pts), int(max_trades),
            float(usd_per_point), float(max_risk_usd), float(tick_size)
        )

        for j in range(len(t_entry)):
            direction_int   = int(t_dir[j])
            entry_price     = float(t_entry[j])
            exit_price_val  = float(t_exit[j])
            sl_price        = float(t_sl[j])
            tp_price_val    = float(t_tp[j])
            risk_pts        = float(t_risk[j])
            exit_reason_int = int(t_exit_reason[j])
            exit_m_val      = int(t_exit_m[j])
            entry_fill_m    = int(t_entry_m[j])
            contracts       = int(t_contracts[j])

            direction_str  = "LONG" if direction_int == DIR_LONG else "SHORT"
            direction_sign = 1 if direction_int == DIR_LONG else -1

            pnl_gross = (exit_price_val - entry_price) * direction_sign * usd_per_point * contracts
            pnl_net   = pnl_gross - (commission_total * contracts)
            rr_real   = (((exit_price_val - entry_price) / risk_pts) * direction_sign if risk_pts > 0 else np.nan)

            trades.append({
                "date":          str(date_et),
                "entry_m":       entry_fill_m,
                "exit_m":        exit_m_val,
                "direction":     direction_str,
                "contracts":     contracts,
                "entry_price":   round(entry_price, 4),
                "sl":            round(sl_price, 4),
                "tp":            round(tp_price_val, 4),
                "risk_pts":      round(risk_pts, 4),
                "or_high":       round(or_high, 4),
                "or_low":        round(or_low, 4),
                "or_width":      round(or_width, 4),
                "exit_price":    round(exit_price_val, 4),
                "exit_reason":   EXIT_LABELS[exit_reason_int] if exit_reason_int < len(EXIT_LABELS) else str(exit_reason_int),
                "pnl_gross_usd": round(pnl_gross, 4),
                "pnl_net_usd":   round(pnl_net, 4),
                "rr_real":       round(float(rr_real), 4) if pd.notna(rr_real) else np.nan,
            })

    df = pd.DataFrame(trades)
    if df.empty: return df

    base_dates       = pd.to_datetime(df["date"])
    df["entry_time"] = base_dates + pd.to_timedelta(df["entry_m"], unit="m")
    df["exit_time"]  = base_dates + pd.to_timedelta(df["exit_m"],  unit="m")
    df["entry_hour"]    = df["entry_time"].dt.hour
    df["entry_weekday"] = df["entry_time"].dt.day_name()
    df["entry_year"]    = df["entry_time"].dt.year
    df["entry_month"]   = df["entry_time"].dt.month
    df = df.drop(columns=["entry_m", "exit_m"])
    return df


# =============================================================================
# 4) MÉTRICAS Y SCORE COMPUESTO
# =============================================================================

def compute_metrics(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty or len(trades_df) == 0:
        return {
            "total_trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "expectancy": 0.0, "total_pnl": 0.0, "max_drawdown_usd": 0.0,
            "max_drawdown_pct": 0.0, "sharpe": 0.0, "avg_rr": 0.0,
            "pct_tp": 0.0, "pct_sl": 0.0, "pct_forced": 0.0,
            "stability_cv": 999.0, "annual_pnls": {},
        }

    n          = len(trades_df)
    wins_mask  = trades_df["pnl_net_usd"] > 0
    losses_mask= trades_df["pnl_net_usd"] < 0

    win_rate     = wins_mask.mean()
    gross_profit = trades_df.loc[wins_mask,  "pnl_net_usd"].sum()
    gross_loss   = abs(trades_df.loc[losses_mask, "pnl_net_usd"].sum())

    profit_factor = (
        gross_profit / gross_loss if gross_loss > 0
        else (999.0 if gross_profit > 0 else 0.0)
    )
    expectancy = trades_df["pnl_net_usd"].mean()
    total_pnl  = trades_df["pnl_net_usd"].sum()

    equity          = INITIAL_EQUITY + trades_df["pnl_net_usd"].cumsum()
    running_max     = equity.cummax()
    drawdown_pct_series = (equity - running_max) / running_max
    max_dd_pct      = abs(float(drawdown_pct_series.min())) * 100.0
    max_dd_usd      = float((equity - running_max).min())

    if len(trades_df) >= 2:
        daily_pnl = trades_df.groupby("date")["pnl_net_usd"].sum()
        daily_pnl.index = pd.to_datetime(daily_pnl.index)

        start_date = daily_pnl.index.min()
        end_date   = daily_pnl.index.max()

        # C3 — Reutiliza el rango global precalculado
        all_business_days = _GLOBAL_BDATE_RANGE[
            (_GLOBAL_BDATE_RANGE >= start_date) & (_GLOBAL_BDATE_RANGE <= end_date)
        ]

        daily_pnl_complete = daily_pnl.reindex(all_business_days, fill_value=0.0)
        daily_ret = daily_pnl_complete / INITIAL_EQUITY

        sharpe = (
            float((daily_ret.mean() / daily_ret.std(ddof=1)) * np.sqrt(252))
            if daily_ret.std(ddof=1) > 0 else 0.0
        )
    else:
        sharpe = 0.0

    avg_rr    = float(trades_df["rr_real"].mean()) if "rr_real" in trades_df.columns else 0.0
    pct_tp    = (trades_df["exit_reason"] == "TP").mean() * 100
    pct_sl    = (trades_df["exit_reason"] == "SL").mean() * 100
    pct_forced= (trades_df["exit_reason"] == "FORCED_CLOSE").mean() * 100

    if "entry_year" in trades_df.columns:
        annual_pnls = trades_df.groupby("entry_year")["pnl_net_usd"].sum()
        annual_dict = {int(k): round(float(v), 2) for k, v in annual_pnls.items()}
        cv = (
            float(annual_pnls.std(ddof=1) / abs(annual_pnls.mean()))
            if len(annual_pnls) >= 2 and annual_pnls.mean() != 0 else 999.0
        )
    else:
        annual_dict = {}
        cv = 999.0

    return {
        "total_trades":    n,
        "win_rate":        round(win_rate * 100, 4),
        "profit_factor":   round(profit_factor, 4),
        "expectancy":      round(expectancy, 4),
        "total_pnl":       round(total_pnl, 4),
        "max_drawdown_usd":round(max_dd_usd, 4),
        "max_drawdown_pct":round(max_dd_pct, 4),
        "sharpe":          round(sharpe, 4),
        "avg_rr":          round(avg_rr, 4),
        "pct_tp":          round(pct_tp, 2),
        "pct_sl":          round(pct_sl, 2),
        "pct_forced":      round(pct_forced, 2),
        "stability_cv":    round(cv, 4),
        "annual_pnls":     annual_dict,
    }


def composite_score(metrics: dict, n_years: float = 5.0) -> float:
    n = metrics.get("total_trades", 0)
    if n < MIN_TRADES_IS:
        return 0.0
    if metrics.get("total_pnl", 0) <= 0:
        return 0.0
    if metrics.get("profit_factor", 0) <= 1.0:
        return 0.0

    pf       = min(metrics["profit_factor"], 5.0) / 5.0
    exp_norm = max(0.0, min(metrics["expectancy"] / 50.0, 2.0)) / 2.0
    sharpe   = max(0.0, min(metrics["sharpe"], 4.0)) / 4.0

    dd_pct = metrics["max_drawdown_pct"]
    if dd_pct <= 5.0:
        dd_score = 1.0
    elif dd_pct <= 10.0:
        dd_score = 1.0 - (dd_pct - 5.0) / 10.0
    elif dd_pct <= 20.0:
        dd_score = 0.5 - (dd_pct - 10.0) / 20.0
    else:
        dd_score = 0.0

    trades_per_year = n / n_years
    if trades_per_year >= 100:
        freq_score = 1.0
    elif trades_per_year >= 40:
        freq_score = math.log(trades_per_year / 40.0) / math.log(100.0 / 40.0)
    else:
        freq_score = 0.0

    cv = metrics.get("stability_cv", 999.0)
    if cv <= 0.5:
        stability_score = 1.0
    elif cv <= 1.5:
        stability_score = 1.0 - (cv - 0.5) / 2.0
    else:
        stability_score = 0.0

    score = (
        0.25 * pf +
        0.25 * exp_norm +
        0.20 * sharpe +
        0.20 * dd_score +
        0.10 * freq_score
    )
    score *= (0.5 + 0.5 * stability_score)
    return round(score, 6)


# =============================================================================
# 5) GENERADOR DE TRIALS
# =============================================================================

def generate_trials(param_space: dict, max_trials: int, seed: int = RANDOM_SEED) -> list[dict]:
    keys       = list(param_space.keys())
    all_values = [param_space[k] for k in keys]
    total = 1
    for v in all_values:
        total *= len(v)
    print(f"  Espacio total de combinaciones: {total:,}")

    if total <= MAX_GRID_TRIALS:
        print(f"  Usando grid search completo ({total} trials)")
        combos = list(itertools.product(*all_values))
        trials = [dict(zip(keys, c)) for c in combos]
    else:
        print(f"  Espacio grande → random search ({max_trials} trials, seed={seed})")
        rng     = random.Random(seed)
        seen    = set()
        trials  = []
        attempts = 0
        while len(trials) < max_trials and attempts < max_trials * 20:
            combo = tuple(rng.choice(v) for v in all_values)
            if combo not in seen:
                seen.add(combo)
                trials.append(dict(zip(keys, combo)))
            attempts += 1

    valid = [t for t in trials if is_valid_combo(t)]
    print(f"  Trials válidos tras filtros cruzados: {len(valid):,}")
    return valid


# =============================================================================
# 6) OPTIMIZACIÓN IN-SAMPLE — C6: Caché plano + scorer @njit + early-exit
# =============================================================================
# Pipeline por trial:
#   1. run_backtest_score_only() @njit  → pnl array (sin DataFrame, sin Python)
#   2. _fast_pnl_check()         @njit  → descarta ~72% de trials en <1 μs
#   3. Solo ~28% llegan a run_backtest_with_params() + compute_metrics()
#
# run_backtest_with_params() se conserva íntegro para WFA/sensitivity/reports.

from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict

_G_CACHE_1M      = None
_G_CACHE_CONFIRM = None
_G_FLAT_CACHE    = None   # C6: caché plano para @njit scorer


def _init_worker(cache_1m, cache_confirm, flat_cache=None):
    global _G_CACHE_1M, _G_CACHE_CONFIRM, _G_FLAT_CACHE
    _G_CACHE_1M      = cache_1m
    _G_CACHE_CONFIRM = cache_confirm
    _G_FLAT_CACHE    = flat_cache


def build_flat_cache(cache_1m: dict, cache_confirm: dict) -> dict:
    """
    C6 — Convierte los dicts de arrays por día en arrays numpy planos.
    Todos los días concatenados → permite iterar en @njit sin tocar Python.
    """
    valid_dates = sorted(d for d in cache_confirm if d in cache_1m)
    n_days = len(valid_dates)

    c_start   = np.empty(n_days, dtype=np.int32)
    c_end     = np.empty(n_days, dtype=np.int32)
    m_start   = np.empty(n_days, dtype=np.int32)
    m_end     = np.empty(n_days, dtype=np.int32)
    or_highs  = np.empty(n_days, dtype=np.float64)
    or_lows   = np.empty(n_days, dtype=np.float64)
    or_widths = np.empty(n_days, dtype=np.float64)

    c_tm, c_op, c_hi, c_lo, c_cl, c_vw = [], [], [], [], [], []
    m_tm, m_op, m_hi, m_lo, m_cl       = [], [], [], [], []

    c_off = 0
    m_off = 0
    for i, d in enumerate(valid_dates):
        dc = cache_confirm[d]
        dm = cache_1m[d]
        cn = len(dc["time_m"])
        mn = len(dm["time_m"])

        c_start[i]   = c_off;      c_end[i]   = c_off + cn
        m_start[i]   = m_off;      m_end[i]   = m_off + mn
        or_highs[i]  = dc["or_high"]
        or_lows[i]   = dc["or_low"]
        or_widths[i] = dc["or_width"]

        c_tm.append(dc["time_m"]);  c_op.append(dc["open"])
        c_hi.append(dc["high"]);    c_lo.append(dc["low"])
        c_cl.append(dc["close"]);   c_vw.append(dc["vwap"])

        m_tm.append(dm["time_m"]);  m_op.append(dm["open"])
        m_hi.append(dm["high"]);    m_lo.append(dm["low"])
        m_cl.append(dm["close"])

        c_off += cn
        m_off += mn

    return {
        "dates":    valid_dates,
        "c_start":  c_start,  "c_end":   c_end,
        "m_start":  m_start,  "m_end":   m_end,
        "or_highs": or_highs, "or_lows": or_lows, "or_widths": or_widths,
        "c_time_m": np.concatenate(c_tm).astype(np.int32),
        "c_open":   np.concatenate(c_op).astype(np.float64),
        "c_high":   np.concatenate(c_hi).astype(np.float64),
        "c_low":    np.concatenate(c_lo).astype(np.float64),
        "c_close":  np.concatenate(c_cl).astype(np.float64),
        "c_vwap":   np.concatenate(c_vw).astype(np.float64),
        "m_time_m": np.concatenate(m_tm).astype(np.int32),
        "m_open":   np.concatenate(m_op).astype(np.float64),
        "m_high":   np.concatenate(m_hi).astype(np.float64),
        "m_low":    np.concatenate(m_lo).astype(np.float64),
        "m_close":  np.concatenate(m_cl).astype(np.float64),
    }


@njit(cache=True)
def simulate_trade_arrays(
    times, highs, lows, closes, direction_sign,
    entry_price, sl_price, risk_pts, force_close_m,
    contracts, tick_size
):
    phase = 0
    sl_current = sl_price
    
    price_1_5r = entry_price + (1.5 * risk_pts) if direction_sign == 1 else entry_price - (1.5 * risk_pts)
    price_2r = entry_price + (2.0 * risk_pts) if direction_sign == 1 else entry_price - (2.0 * risk_pts)

    contracts_active = contracts
    gross_points_accum = 0.0

    curr_5m_ext = lows[0] if direction_sign == 1 else highs[0]
    prev_5m_ext = sl_current

    exit_m = times[0]
    exit_reason = 0 

    for k in range(len(times)):
        curr_t = times[k]
        curr_h = highs[k]
        curr_l = lows[k]
        curr_c = closes[k]

        if curr_t % 5 == 0:
            prev_5m_ext = curr_5m_ext 
            curr_5m_ext = curr_l if direction_sign == 1 else curr_h
        else:
            if direction_sign == 1:
                if curr_l < curr_5m_ext: curr_5m_ext = curr_l
            else:
                if curr_h > curr_5m_ext: curr_5m_ext = curr_h

        if curr_t >= force_close_m:
            pts = (curr_c - entry_price) * direction_sign
            gross_points_accum += contracts_active * pts
            exit_reason = EXIT_FORCED
            exit_m = curr_t
            contracts_active = 0
            break

        if direction_sign == 1:
            if curr_l <= sl_current:
                pts = (sl_current - entry_price)
                gross_points_accum += contracts_active * pts
                exit_reason = EXIT_TRAIL_SL if phase > 0 else EXIT_SL
                exit_m = curr_t
                contracts_active = 0
                break
        else:
            if curr_h >= sl_current:
                pts = (entry_price - sl_current)
                gross_points_accum += contracts_active * pts
                exit_reason = EXIT_TRAIL_SL if phase > 0 else EXIT_SL
                exit_m = curr_t
                contracts_active = 0
                break

        if phase == 0:
            if direction_sign == 1 and curr_h >= price_1_5r:
                phase = 1
                sl_current = entry_price + tick_size
            elif direction_sign == -1 and curr_l <= price_1_5r:
                phase = 1
                sl_current = entry_price - tick_size

        if phase == 1:
            if (direction_sign == 1 and curr_h >= price_2r) or (direction_sign == -1 and curr_l <= price_2r):
                phase = 2
                half = math.floor(contracts_active / 2.0)
                if half > 0:
                    pts = (price_2r - entry_price) * direction_sign
                    gross_points_accum += half * pts
                    contracts_active -= half

        if phase == 2:
            if direction_sign == 1:
                if prev_5m_ext > sl_current:
                    sl_current = prev_5m_ext - tick_size
            else:
                if prev_5m_ext < sl_current:
                    sl_current = prev_5m_ext + tick_size

    if contracts_active > 0:
        pts = (closes[-1] - entry_price) * direction_sign
        gross_points_accum += contracts_active * pts
        exit_reason = EXIT_FORCED
        exit_m = times[-1]

    avg_pts = gross_points_accum / contracts
    avg_exit_price = entry_price + avg_pts if direction_sign == 1 else entry_price - avg_pts

    return exit_m, avg_exit_price, exit_reason

@njit(cache=True)
def run_day_signals(
    c_times, c_open, c_high, c_low, c_close, c_vwap,
    or_high, or_low,
    future_times, future_opens, future_highs, future_lows, future_closes,
    or_end_m, last_entry_m, force_close_m,
    max_wick, min_break, use_vwap,
    tp_rr, sl_buf, slippage_pts, max_trades,
    usd_per_point, max_risk_usd, tick_size
):
    trades_entry_arr       = np.empty(max_trades, dtype=np.float64)
    trades_exit_arr        = np.empty(max_trades, dtype=np.float64)
    trades_sl_arr          = np.empty(max_trades, dtype=np.float64)
    trades_tp_arr          = np.empty(max_trades, dtype=np.float64)
    trades_risk_arr        = np.empty(max_trades, dtype=np.float64)
    trades_dir_arr         = np.empty(max_trades, dtype=np.int32)
    trades_exit_reason_arr = np.empty(max_trades, dtype=np.int32)
    trades_exit_m_arr      = np.empty(max_trades, dtype=np.int32)
    trades_entry_m_arr     = np.empty(max_trades, dtype=np.int32)
    trades_contracts_arr   = np.empty(max_trades, dtype=np.int32)
    n_trades = 0

    for i in range(len(c_times)):
        if n_trades >= max_trades: break

        c_time = c_times[i]
        if c_time < or_end_m or c_time >= last_entry_m: continue

        cl, op, hi, lo, vwap_val = c_close[i], c_open[i], c_high[i], c_low[i], c_vwap[i]
        rng = hi - lo
        long_signal, short_signal = False, False

        if cl > (or_high + min_break):
            upper_wick = hi - (op if op > cl else cl)
            wick_pct = upper_wick / rng if rng > 0.0 else 1e9
            if wick_pct <= max_wick and ((not use_vwap) or (not np.isnan(vwap_val) and cl > vwap_val)):
                long_signal = True

        if cl < (or_low - min_break):
            lower_wick = (op if op < cl else cl) - lo
            wick_pct = lower_wick / rng if rng > 0.0 else 1e9
            if wick_pct <= max_wick and ((not use_vwap) or (not np.isnan(vwap_val) and cl < vwap_val)):
                short_signal = True

        if long_signal == short_signal: continue

        direction = 1 if long_signal else -1
        entry_fill_m = c_time + 5  

        idx_1m = np.searchsorted(future_times, entry_fill_m)
        if idx_1m >= len(future_times): continue

        raw_entry_price = future_opens[idx_1m]

        if direction == 1:
            entry_price = raw_entry_price + slippage_pts
            sl_price = or_low - sl_buf
            risk_pts = entry_price - sl_price
        else:
            entry_price = raw_entry_price - slippage_pts
            sl_price = or_high + sl_buf
            risk_pts = sl_price - entry_price

        if risk_pts <= 0.0 or risk_pts > 200.0: continue

        risk_usd = risk_pts * usd_per_point
        contracts = math.floor(max_risk_usd / risk_usd) if risk_usd > 0 else 0
        if contracts < 1: continue

        tp_price = (entry_price + risk_pts * tp_rr) if direction == 1 else (entry_price - risk_pts * tp_rr)

        exit_m_val, exit_price, exit_reason = simulate_trade_arrays(
            future_times[idx_1m:], future_highs[idx_1m:], future_lows[idx_1m:], future_closes[idx_1m:],
            direction, entry_price, sl_price, risk_pts, force_close_m,
            contracts, tick_size
        )

        trades_entry_arr[n_trades]       = entry_price
        trades_exit_arr[n_trades]        = exit_price
        trades_sl_arr[n_trades]          = sl_price
        trades_tp_arr[n_trades]          = tp_price
        trades_risk_arr[n_trades]        = risk_pts
        trades_dir_arr[n_trades]         = direction
        trades_exit_reason_arr[n_trades] = exit_reason
        trades_exit_m_arr[n_trades]      = exit_m_val
        trades_entry_m_arr[n_trades]     = entry_fill_m
        trades_contracts_arr[n_trades]   = contracts
        n_trades += 1

    return (
        trades_entry_arr[:n_trades], trades_exit_arr[:n_trades], trades_sl_arr[:n_trades],
        trades_tp_arr[:n_trades], trades_risk_arr[:n_trades], trades_dir_arr[:n_trades],
        trades_exit_reason_arr[:n_trades], trades_exit_m_arr[:n_trades], trades_entry_m_arr[:n_trades],
        trades_contracts_arr[:n_trades]
    )

@njit(cache=True)
def run_backtest_score_only(
    c_start, c_end, m_start, m_end, or_highs, or_lows, or_widths,
    c_time_m, c_open, c_high, c_low, c_close, c_vwap,
    m_time_m, m_open, m_high, m_low, m_close,
    day_indices, max_wick, min_break, min_or, max_or,
    tp_rr, sl_buf, last_entry_m, force_close_m,
    or_end_m, max_trades, use_vwap, slippage_pts,
    usd_per_point, commission_total, tick_size, max_risk_usd
):
    max_total = len(day_indices) * max_trades
    pnl_out   = np.empty(max_total, dtype=np.float64)
    n_total   = 0

    for di in range(len(day_indices)):
        day_idx  = day_indices[di]
        or_high  = or_highs[day_idx]
        or_low   = or_lows[day_idx]
        or_width = or_widths[day_idx]

        if or_width < min_or or or_width > max_or: continue

        cs = c_start[day_idx]; ce = c_end[day_idx]
        ms = m_start[day_idx]; me = m_end[day_idx]

        (t_entry, t_exit, _, _, _, t_dir, _, _, _, t_contracts) = run_day_signals(
            c_time_m[cs:ce], c_open[cs:ce], c_high[cs:ce], c_low[cs:ce], c_close[cs:ce], c_vwap[cs:ce],
            or_high, or_low,
            m_time_m[ms:me], m_open[ms:me], m_high[ms:me], m_low[ms:me], m_close[ms:me],
            or_end_m, last_entry_m, force_close_m,
            max_wick, min_break, use_vwap,
            tp_rr, sl_buf, slippage_pts, max_trades,
            usd_per_point, max_risk_usd, tick_size
        )

        for j in range(len(t_entry)):
            direction_sign = 1 if t_dir[j] == 1 else -1
            contracts = t_contracts[j]
            pnl_gross = (t_exit[j] - t_entry[j]) * direction_sign * usd_per_point * contracts
            pnl_net   = pnl_gross - (commission_total * contracts)
            pnl_out[n_total] = pnl_net
            n_total += 1

    return pnl_out[:n_total]

@njit(cache=True)
def _fast_pnl_check(pnl_arr: np.ndarray, min_trades: int) -> float:
    """
    C6 — Filtro de 3 condiciones duras en Numba puro (<1 μs).
    Devuelve 0.0 si el trial debe descartarse, 1.0 si pasa.
    """
    n = len(pnl_arr)
    if n < min_trades:
        return 0.0

    total_pnl    = 0.0
    gross_profit = 0.0
    gross_loss   = 0.0
    for i in range(n):
        p = pnl_arr[i]
        total_pnl += p
        if p > 0.0:
            gross_profit += p
        else:
            gross_loss -= p

    if total_pnl <= 0.0:
        return 0.0

    pf = gross_profit / gross_loss if gross_loss > 0.0 else 999.0
    return 0.0 if pf <= 1.0 else 1.0


_ZERO_METRICS = {
    f"is_{k}": 0.0 for k in [
        "total_trades", "win_rate", "profit_factor", "expectancy",
        "total_pnl", "max_drawdown_usd", "max_drawdown_pct",
        "sharpe", "avg_rr", "pct_tp", "pct_sl", "pct_forced", "stability_cv",
    ]
}

# Constantes fijas (evita parse_hhmm en cada trial)
_SESSION_OPEN_M = 9 * 60 + 30   # 09:30
_OR_END_M       = _SESSION_OPEN_M + 15  # + OR_DURATION_MINUTES


def _params_to_scalars(params: dict) -> tuple:
    """Extrae escalares del dict de params para @njit."""
    last_h,  last_m  = [int(x) for x in params["last_entry_time"].split(":")]
    close_h, close_m = [int(x) for x in params["force_close_time"].split(":")]
    return (
        float(params["max_counter_wick_pct"]),
        float(params["min_break_distance_pts"]),
        float(params["min_or_width_pts"]),
        float(params["max_or_width_pts"]),
        float(params["tp_rr"]),
        float(params["sl_buffer_pts"]),
        int(last_h * 60 + last_m),
        int(close_h * 60 + close_m),
        int(params["max_trades_per_session"]),
        bool(params["use_vwap_filter"]),
        float(SLIPPAGE_TICKS * TICK_SIZE),
    )


def _eval_single_trial(args):
    """
    C6 — Pipeline optimizado de 3 pasos:
      1. run_backtest_score_only() @njit  → pnl array (sin pandas)
      2. _fast_pnl_check()         @njit  → early-exit ~72% de trials
      3. Solo ~28% → run_backtest_with_params() + compute_metrics()
    """
    try:
        params, date_filter, n_years = args
        fc = _G_FLAT_CACHE

        # Resolver índices de días válidos para este date_filter
        if date_filter is not None:
            start_d, end_d = date_filter
            day_indices = np.array(
                [i for i, d in enumerate(fc["dates"]) if start_d <= d <= end_d],
                dtype=np.int32,
            )
        else:
            day_indices = np.arange(len(fc["dates"]), dtype=np.int32)

        if len(day_indices) == 0:
            return {**params, **_ZERO_METRICS, "is_score": 0.0}

        (max_wick, min_break, min_or, max_or, tp_rr, sl_buf,
         last_entry_m, force_close_m,
         max_trades, use_vwap, slippage_pts) = _params_to_scalars(params)

        # Llamada inyectada en _eval_single_trial para MNQ
        pnl_arr = run_backtest_score_only(
            fc["c_start"], fc["c_end"], fc["m_start"], fc["m_end"],
            fc["or_highs"], fc["or_lows"], fc["or_widths"],
            fc["c_time_m"], fc["c_open"], fc["c_high"], fc["c_low"],
            fc["c_close"],  fc["c_vwap"],
            fc["m_time_m"], fc["m_open"], fc["m_high"],
            fc["m_low"],    fc["m_close"],
            day_indices,
            max_wick, min_break, min_or, max_or,
            tp_rr, sl_buf, last_entry_m, force_close_m,
            _OR_END_M, max_trades, use_vwap, slippage_pts,
            # --- INCORPORACIÓN DE SIZING INTEGRAL MNQ ---
            2.0,   # usd_per_point
            1.70,  # commission_total (0.85 * 2)
            0.25,  # tick_size
            250.0   # max_risk_usd
        )

        # ── PASO 2: filtro rápido @njit — descarta ~72% sin pandas ────────
        if _fast_pnl_check(pnl_arr, MIN_TRADES_IS) == 0.0:
            return {**params, **_ZERO_METRICS, "is_score": 0.0}

        # ── PASO 3: ~28% llegan aquí — DataFrame completo + métricas ──────
        trades_df = run_backtest_with_params(
            _G_CACHE_1M, _G_CACHE_CONFIRM, params, date_filter
        )
        metrics = compute_metrics(trades_df)
        score   = composite_score(metrics, n_years=n_years)
        return {
            **params,
            **{f"is_{k}": v for k, v in metrics.items() if k != "annual_pnls"},
            "is_score": score,
        }
    except Exception as e:
        return {**args[0], **_ZERO_METRICS, "is_score": 0.0, "_error": str(e)}


def run_is_optimization(cache_1m, cache_confirm, trials, date_filter, n_years, verbose=False):
    global _G_FLAT_CACHE

    if _G_FLAT_CACHE is None:
        print("  [C6] Construyendo caché plano (flat cache)...")
        _G_FLAT_CACHE = build_flat_cache(cache_1m, cache_confirm)
        n_days = len(_G_FLAT_CACHE["dates"])
        print(f"  [C6] Flat cache listo: {n_days} días, "
              f"{len(_G_FLAT_CACHE['c_time_m']):,} velas confirm, "
              f"{len(_G_FLAT_CACHE['m_time_m']):,} barras 1m")

    flat_cache = _G_FLAT_CACHE
    args_list  = [(p, date_filter, n_years) for p in trials]
    n_workers  = max(1, (os.cpu_count() or 4) - 2)
    chunksize  = max(1, len(args_list) // (n_workers * 4))

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(cache_1m, cache_confirm, flat_cache),
    ) as executor:
        results = list(executor.map(_eval_single_trial, args_list, chunksize=chunksize))

    return pd.DataFrame(results).sort_values("is_score", ascending=False).reset_index(drop=True)


# =============================================================================
# 7) WALK-FORWARD ANALYSIS
# =============================================================================

def date_add_months(d: date, months: int) -> date:
    month = d.month - 1 + months
    year  = d.year + month // 12
    month = month % 12 + 1
    import calendar
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)

def build_wf_folds(
    all_dates:    list[date],
    train_months: int,
    test_months:  int,
    step_months:  int,
) -> list[dict]:
    if not all_dates:
        return []
    start    = min(all_dates)
    end      = max(all_dates)
    folds    = []
    fold_idx = 0
    is_start = start

    while True:
        is_end    = date_add_months(is_start, train_months)
        oos_start = is_end
        oos_end   = date_add_months(oos_start, test_months)
        if oos_end > end:
            break
        folds.append({
            "fold":      fold_idx,
            "is_start":  is_start,
            "is_end":    is_end,
            "oos_start": oos_start,
            "oos_end":   oos_end,
        })
        is_start = date_add_months(is_start, step_months)
        fold_idx += 1

    print(f"  Walk-forward folds generados: {len(folds)}")
    for f in folds:
        print(f"  Fold {f['fold']}: IS [{f['is_start']} → {f['is_end']}) | OOS [{f['oos_start']} → {f['oos_end']})")
    return folds

def run_walk_forward(
    cache_1m:     dict,
    cache_confirm: dict,
    trials:       list[dict],
    folds:        list[dict],
    top_n_is:     int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """
    C4 — Progressive pruning: a partir del fold 1, sólo se evalúan
    el top 20% de trials supervivientes del fold anterior.
    """
    wf_rows          = []
    all_oos_trades   = []
    fold_equity_curves = []
    surviving_trials = trials

    for fold in folds:
        fold_idx   = fold["fold"]
        is_filter  = (fold["is_start"], fold["is_end"])
        oos_filter = (fold["oos_start"], fold["oos_end"])
        is_years   = WF_TRAIN_MONTHS / 12.0
        oos_years  = WF_TEST_MONTHS  / 12.0

        print(f"\n  [Fold {fold_idx}] Optimizando IS ({len(surviving_trials):,} trials)...")
        is_results = run_is_optimization(
            cache_1m, cache_confirm, surviving_trials, is_filter, is_years, verbose=False
        )

        top_20pct = max(500, int(len(surviving_trials) * 0.20))
        surviving_trials = [
            {k: is_results.iloc[i][k] for k in PARAM_SPACE.keys()
             if k in is_results.columns}
            for i in range(min(top_20pct, len(is_results)))
        ]
        print(f"  [Fold {fold_idx}] → Pruning: {top_20pct} trials para fold {fold_idx + 1}")

        top_is = is_results.head(top_n_is)
        print(f"  [Fold {fold_idx}] Evaluando {len(top_is)} configs en OOS...")

        fold_oos_results = []

        for _, row in top_is.iterrows():
            param_keys_set = set(PARAM_SPACE.keys())
            params = {c: row[c] for c in row.index if c in param_keys_set}

            trades_oos  = run_backtest_with_params(cache_1m, cache_confirm, params, oos_filter)
            metrics_oos = compute_metrics(trades_oos)
            score_oos   = composite_score(metrics_oos, n_years=oos_years)

            is_metrics  = {k.replace("is_", ""): row[k] for k in row.index if k.startswith("is_")}
            is_score    = float(row["is_score"])
            is_pf       = float(is_metrics.get("profit_factor", 0))
            oos_pf      = float(metrics_oos.get("profit_factor", 0))
            oos_efficiency = (oos_pf / is_pf) if is_pf > 0 else 0.0

            wf_row = {
                "fold":       fold_idx,
                "is_start":   str(fold["is_start"]),
                "is_end":     str(fold["is_end"]),
                "oos_start":  str(fold["oos_start"]),
                "oos_end":    str(fold["oos_end"]),
                **params,
                "is_score":   is_score,
                **{f"is_{k}": v for k, v in is_metrics.items()},
                **{f"oos_{k}": v for k, v in metrics_oos.items() if k != "annual_pnls"},
                "oos_score":  score_oos,
                "oos_efficiency": round(oos_efficiency, 4),
                "is_trades_sufficient": len(trades_oos) >= MIN_TRADES_OOS_FOLD,
            }
            wf_rows.append(wf_row)
            fold_oos_results.append((score_oos, metrics_oos, trades_oos, params))

        if fold_oos_results:
            fold_oos_results.sort(key=lambda x: x[0], reverse=True)
            best_oos_trades = fold_oos_results[0][2]
            if not best_oos_trades.empty:
                all_oos_trades.append(best_oos_trades)
                fold_equity_curves.append({
                    "fold":   fold_idx,
                    "trades": best_oos_trades,
                    "params": fold_oos_results[0][3],
                })

    wf_df = pd.DataFrame(wf_rows)
    oos_concat_legacy = (
        pd.concat(all_oos_trades, ignore_index=True) if all_oos_trades else pd.DataFrame()
    )
    return wf_df, oos_concat_legacy, fold_equity_curves


# =============================================================================
# 8) SENSITIVITY CHECK
# =============================================================================

def check_sensitivity(
    cache_1m:    dict,
    cache_confirm: dict,
    top_params:  list[dict],
    param_space: dict,
    n_years:     float,
    n_neighbors: int = 8,
) -> list[dict]:
    """Sensitivity check paralelizado."""

    all_jobs = []
    for base_idx, params in enumerate(top_params):
        all_jobs.append((base_idx, True, params))
        for key in params:
            if key not in param_space:
                continue
            space_values = param_space[key]
            if len(space_values) < 2 or params[key] not in space_values:
                continue
            idx = space_values.index(params[key])
            for neighbor_idx in [idx - 1, idx + 1]:
                if 0 <= neighbor_idx < len(space_values):
                    neighbor = {**params, key: space_values[neighbor_idx]}
                    if is_valid_combo(neighbor):
                        all_jobs.append((base_idx, False, neighbor))

    args_list = [(p, None, n_years) for _, _, p in all_jobs]
    n_workers = max(1, (os.cpu_count() or 4) // 2)
    chunksize = max(1, len(args_list) // (n_workers * 4))

    flat_cache = _G_FLAT_CACHE  # ya construido en run_is_optimization

    flat_scores = []
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(cache_1m, cache_confirm, flat_cache),
    ) as executor:
        for res in executor.map(_eval_single_trial, args_list, chunksize=chunksize):
            flat_scores.append(res.get("is_score", 0.0))

    base_scores = {}
    neighbor_scores_by_base = defaultdict(list)

    for (base_idx, is_base, _), score in zip(all_jobs, flat_scores):
        if is_base:
            base_scores[base_idx] = score
        else:
            neighbor_scores_by_base[base_idx].append(score)

    sensitivity_results = []
    for base_idx, params in enumerate(top_params):
        base_score   = base_scores.get(base_idx, 0.0)
        neighbors    = neighbor_scores_by_base.get(base_idx, [])
        min_neighbor = min(neighbors) if neighbors else base_score
        avg_neighbor = float(np.mean(neighbors)) if neighbors else base_score
        fragile = (
            base_score > 0 and
            (base_score - min_neighbor) / base_score > FRAGILITY_THRESHOLD
        )
        sensitivity_results.append({
            **params,
            "base_score":         round(base_score, 6),
            "min_neighbor_score": round(min_neighbor, 6),
            "avg_neighbor_score": round(avg_neighbor, 6),
            "score_drop_pct":     round((base_score - min_neighbor) / base_score * 100, 2) if base_score > 0 else 0.0,
            "fragile":            fragile,
            "n_neighbors_tested": len(neighbors),
        })

    return sensitivity_results


# =============================================================================
# 9) GRÁFICOS
# =============================================================================

def plot_equity_curve(trades_df: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(14, 6))
    if not trades_df.empty:
        equity = INITIAL_EQUITY + trades_df["pnl_net_usd"].cumsum()
        ax.plot(np.arange(1, len(equity) + 1), equity, linewidth=1.5, color="#2196F3")
        ax.fill_between(np.arange(1, len(equity) + 1), INITIAL_EQUITY, equity,
                        where=equity >= INITIAL_EQUITY, alpha=0.15, color="green")
        ax.fill_between(np.arange(1, len(equity) + 1), INITIAL_EQUITY, equity,
                        where=equity < INITIAL_EQUITY, alpha=0.15, color="red")
        ax.axhline(y=INITIAL_EQUITY, color="gray", linestyle="--", alpha=0.5)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Trade #"); ax.set_ylabel("Equity (USD)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_is_oos_equity(trades_is: pd.DataFrame, trades_oos: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, trades, label, color in [
        (axes[0], trades_is,  "In-Sample",               "#2196F3"),
        (axes[1], trades_oos, "Out-of-Sample (WFA)",      "#FF5722"),
    ]:
        if not trades.empty:
            equity = INITIAL_EQUITY + trades["pnl_net_usd"].cumsum()
            ax.plot(np.arange(1, len(equity) + 1), equity, linewidth=1.5, color=color)
            ax.axhline(y=INITIAL_EQUITY, color="gray", linestyle="--", alpha=0.5)
            ax.fill_between(np.arange(1, len(equity) + 1), INITIAL_EQUITY, equity,
                            where=equity >= INITIAL_EQUITY, alpha=0.15, color="green")
            ax.fill_between(np.arange(1, len(equity) + 1), INITIAL_EQUITY, equity,
                            where=equity < INITIAL_EQUITY, alpha=0.15, color="red")
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_xlabel("Trade #"); ax.set_ylabel("Equity (USD)")
        ax.grid(True, alpha=0.3)
    plt.suptitle("Comparación IS vs OOS - Mejor Configuración", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_wf_fold_equity(fold_equity_curves: list[dict], path: Path):
    n_folds = len(fold_equity_curves)
    if n_folds == 0:
        return
    fig, ax = plt.subplots(figsize=(16, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, n_folds))
    cumulative_trade = 0
    for i, fold_data in enumerate(fold_equity_curves):
        trades   = fold_data["trades"]
        fold_idx = fold_data["fold"]
        if trades.empty:
            continue
        equity_delta = trades["pnl_net_usd"].cumsum()
        x = np.arange(cumulative_trade + 1, cumulative_trade + len(equity_delta) + 1)
        ax.plot(x, INITIAL_EQUITY + equity_delta, linewidth=1.5, color=colors[i],
                label=f"Fold {fold_idx} OOS")
        ax.axvline(x=cumulative_trade + 0.5, color="gray", linestyle=":", alpha=0.4)
        cumulative_trade += len(equity_delta)
    ax.axhline(y=INITIAL_EQUITY, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Equity Curves OOS por Fold (Walk-Forward)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Trade # acumulado"); ax.set_ylabel("Equity (USD)")
    ax.legend(loc="upper left", fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_parameter_heatmap(results_df: pd.DataFrame, param_x: str, param_y: str,
                            value_col: str, path: Path, title: str = ""):
    if results_df.empty or param_x not in results_df.columns or param_y not in results_df.columns:
        return
    pivot = results_df.pivot_table(index=param_y, columns=param_x, values=value_col, aggfunc="mean")
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 7))
    data = pivot.to_numpy(dtype=float)
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax, label=value_col)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels([str(c) for c in pivot.columns], rotation=45, ha="right")
    ax.set_yticklabels([str(i) for i in pivot.index])
    ax.set_xlabel(param_x); ax.set_ylabel(param_y)
    ax.set_title(title or f"Heatmap: {param_y} vs {param_x}", fontsize=12, fontweight="bold")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7,
                        color="black" if 0.3 < (val - vmin) / max(vmax - vmin, 1e-9) < 0.7 else "white")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_score_distribution(results_df: pd.DataFrame, score_col: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    scores     = results_df[score_col].dropna()
    scores_pos = scores[scores > 0]
    if len(scores_pos) > 0:
        ax.hist(scores_pos, bins=40, edgecolor="black", alpha=0.75, color="#2196F3")
        p95 = np.percentile(scores_pos, 95)
        ax.axvline(x=p95, color="red", linestyle="--", label=f"P95 = {p95:.4f}")
        ax.legend()
    ax.set_title("Distribución de Scores IS (trials con score > 0)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Score compuesto IS"); ax.set_ylabel("Frecuencia")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_pnl_by_year(trades_df: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    if not trades_df.empty and "entry_year" in trades_df.columns:
        yearly = trades_df.groupby("entry_year")["pnl_net_usd"].sum()
        colors = ["#4CAF50" if v >= 0 else "#F44336" for v in yearly.values]
        ax.bar(yearly.index.astype(str), yearly.values, color=colors, alpha=0.85, edgecolor="black")
        for i, (year, val) in enumerate(yearly.items()):
            ax.text(i, val + (abs(val) * 0.02), f"${val:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Año"); ax.set_ylabel("PnL neto (USD)")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_oos_efficiency(wf_df: pd.DataFrame, path: Path):
    if wf_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(wf_df["is_score"], wf_df["oos_score"], alpha=0.4, s=20, c="#2196F3")
    max_val = max(wf_df["is_score"].max(), wf_df["oos_score"].max())
    ax.plot([0, max_val], [0, max_val], "r--", alpha=0.5, label="IS = OOS")
    ax.set_xlabel("IS Score"); ax.set_ylabel("OOS Score")
    ax.set_title("IS Score vs OOS Score por configuración/fold", fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# =============================================================================
# 10) ANÁLISIS DE IMPORTANCIA DE PARÁMETROS
# =============================================================================

def compute_parameter_importance(results_df: pd.DataFrame, param_keys: list[str],
                                  score_col: str) -> dict:
    importance = {}
    for key in param_keys:
        if key not in results_df.columns:
            continue
        group_means = results_df.groupby(key)[score_col].mean()
        importance[key] = float(group_means.var()) if len(group_means) > 1 else 0.0
    max_var = max(importance.values()) if importance else 1.0
    if max_var > 0:
        importance = {k: round(v / max_var, 4) for k, v in importance.items()}
    return importance


# =============================================================================
# 11) REPORTE FINAL
# =============================================================================

def print_final_report(
    best_params:    dict,
    is_metrics:     dict,
    oos_metrics:    dict,
    sensitivity_info: dict,
    top10_is:       pd.DataFrame,
    top10_oos:      pd.DataFrame,
    output_dir:     Path,
):
    sep = "=" * 80
    print(f"\n{sep}")
    print("RESUMEN FINAL - OPTIMIZACIÓN ORB MES")
    print(sep)

    print("\n MEJOR CONFIGURACIÓN RECOMENDADA")
    for k, v in best_params.items():
        print(f"    {k}: {v}")

    print("\n MÉTRICAS IN-SAMPLE (período completo)")
    for k, v in is_metrics.items():
        if k != "annual_pnls":
            print(f"    {k}: {v}")

    print("\n MÉTRICAS OUT-OF-SAMPLE (WFA concatenado)")
    for k, v in oos_metrics.items():
        if k != "annual_pnls":
            print(f"    {k}: {v}")

    print("\n ANÁLISIS DE FRAGILIDAD")
    fragile    = sensitivity_info.get("fragile", False)
    score_drop = sensitivity_info.get("score_drop_pct", 0)
    n_neigh    = sensitivity_info.get("n_neighbors_tested", 0)
    print(f"    Vecinos testados: {n_neigh}")
    print(f"    Caída máxima de score en vecindad: {score_drop:.1f}%")
    if fragile:
        print("    ⚠️  CONFIGURACIÓN FRÁGIL — el score cae >30% con pequeños cambios.")
        print("    Se recomienda buscar la 2ª mejor configuración no frágil.")
    else:
        print("    ✅ Configuración ROBUSTA — comportamiento estable en vecindad.")

    print("\n EVALUACIÓN PARA PROP FIRM")
    max_dd_pct = oos_metrics.get("max_drawdown_pct", 999)
    oos_pf     = oos_metrics.get("profit_factor", 0)
    oos_trades = oos_metrics.get("total_trades", 0)
    print(f"    DD máximo OOS: {max_dd_pct:.2f}% (límite típico 5-10%)")
    print(f"    PnL OOS total: ${oos_metrics.get('total_pnl', 0):,.2f}")
    print(f"    Trades OOS totales: {oos_trades}")
    if max_dd_pct <= 8.0 and oos_pf > 1.1 and oos_trades >= 30:
        print("    ✅ APTA para evaluación de prop firm con gestión de riesgo adecuada.")
    elif max_dd_pct <= 12.0 and oos_pf > 1.05:
        print("    ⚠️  VIABLE con reducción de tamaño de posición y stop del día.")
    else:
        print("    ❌ RIESGO ELEVADO. No recomendada directamente para prop sin ajustes.")

    print(f"\n  Archivos guardados en: {output_dir.resolve()}")
    print(sep)


def save_final_conclusion(
    best_params:       dict,
    is_metrics:        dict,
    oos_metrics:       dict,
    sensitivity_results: list[dict],
    param_importance:  dict,
    output_dir:        Path,
):
    path = output_dir / "conclusion_final.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("CONCLUSIÓN FINAL - OPTIMIZACIÓN ORB MES\n")
        f.write("=" * 60 + "\n\n")
        f.write("MEJOR CONFIGURACIÓN\n")
        for k, v in best_params.items():
            f.write(f"  {k}: {v}\n")
        f.write("\nMÉTRICAS IS\n")
        for k, v in is_metrics.items():
            if k != "annual_pnls":
                f.write(f"  {k}: {v}\n")
        f.write("\nMÉTRICAS OOS (WFA)\n")
        for k, v in oos_metrics.items():
            if k != "annual_pnls":
                f.write(f"  {k}: {v}\n")
        f.write("\nPARÁMETROS MÁS SENSIBLES (mayor varianza de score)\n")
        for p, var in sorted(param_importance.items(), key=lambda x: -x[1])[:5]:
            f.write(f"  {p}: varianza relativa {var:.4f}\n")
        f.write("\nPARÁMETROS MÁS ROBUSTOS (menor varianza de score)\n")
        for p, var in sorted(param_importance.items(), key=lambda x: x[1])[:5]:
            f.write(f"  {p}: varianza relativa {var:.4f}\n")
        fragile_configs = [s for s in sensitivity_results if s.get("fragile", False)]
        f.write(f"\nConfiguraciones frágiles detectadas (top 10): {len(fragile_configs)}\n")
        is_pf  = is_metrics.get("profit_factor", 0)
        oos_pf = oos_metrics.get("profit_factor", 0)
        oos_eff = oos_pf / is_pf if is_pf > 0 else 0
        f.write(f"Efficiency ratio (OOS PF / IS PF): {oos_eff:.2f}\n")
        f.write(f"Max Drawdown OOS: {oos_metrics.get('max_drawdown_pct', 999):.2f}%\n")
        f.write(f"Sharpe OOS: {oos_metrics.get('sharpe', 0):.2f}\n\n")
        max_dd_pct = oos_metrics.get("max_drawdown_pct", 999)
        fragile_any = any(s.get("fragile", False) for s in sensitivity_results[:1])
        if max_dd_pct <= 8.0 and oos_pf > 1.1 and oos_eff > 0.5 and not fragile_any:
            verdict = "APTA para prop firm. Proceder con tamaño estándar."
        elif max_dd_pct <= 12.0 and oos_pf > 1.05:
            verdict = "VIABLE para prop firm con reducción de tamaño inicial 50% y stop diario."
        else:
            verdict = "NO recomendada para prop sin revisión adicional de parámetros."
        f.write(f"VEREDICTO FINAL: {verdict}\n")


# =============================================================================
# 12) MAIN
# =============================================================================

def main():
    print("\n" + "=" * 80)
    print("ORB MNQ - OPTIMIZACIÓN ROBUSTA CON WALK-FORWARD ANALYSIS")
    print("=" * 80)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1/7 CARGA DE DATOS ───────────────────────────────────────────────────
    print("\n[1/7] Cargando y preparando datos...")
    df_1m = load_and_prepare_data(CSV_PATH)
    print(f"  Datos 1m cargados: {len(df_1m):,} filas")
    print(f"  Rango: {df_1m.index.min()} → {df_1m.index.max()}")

    all_dates = sorted(df_1m["Date_ET"].unique().tolist())
    n_years   = (max(all_dates) - min(all_dates)).days / 365.25
    print(f"  Período: {min(all_dates)} → {max(all_dates)} ({n_years:.1f} años)")

    # ── 2/7 VELAS DE CONFIRMACIÓN ────────────────────────────────────────────
    print("\n[2/7] Construyendo velas de confirmación...")
    df_confirm = build_confirmation_candles(df_1m)
    print(f"  Velas de confirmación: {len(df_confirm):,}")

    # ── 2.8/7 CACHÉ NUMÉRICO ─────────────────────────────────────────────────
    print("\n[2.8/7] Generando Caché Numérico para motor optimizado...")
    cache_1m, cache_confirm = build_numpy_cache(df_1m, df_confirm)

    # C3 — bdate_range global
    global _GLOBAL_BDATE_RANGE
    _GLOBAL_BDATE_RANGE = pd.bdate_range(
        start=df_1m.index.min().date(),
        end=df_1m.index.max().date()
    )
    print(f"  bdate_range global: {len(_GLOBAL_BDATE_RANGE)} días hábiles precalculados")

    # ── 3/7 ESPACIO DE PARÁMETROS ────────────────────────────────────────────
    print("\n[3/7] Generando espacio de parámetros...")
    trials = generate_trials(PARAM_SPACE, MAX_RANDOM_TRIALS, RANDOM_SEED)

    # ── 4/7 OPTIMIZACIÓN IS GLOBAL ───────────────────────────────────────────
    print(f"\n[4/7] Optimización IS global ({len(trials):,} trials)...")
    is_results = run_is_optimization(
        cache_1m, cache_confirm, trials,
        date_filter=None,
        n_years=n_years,
        verbose=True,
    )

    is_results.to_csv(OUTPUT_DIR / "all_trials_is.csv", index=False)
    print(f"  Guardado: all_trials_is.csv ({len(is_results):,} trials)")

    top10_is = is_results.head(10)
    top10_is.to_csv(OUTPUT_DIR / "top10_is.csv", index=False)
    print("  Guardado: top10_is.csv")

    # ── 5/7 WALK-FORWARD ANALYSIS ────────────────────────────────────────────
    print("\n[5/7] Walk-Forward Analysis...")
    folds = build_wf_folds(all_dates, WF_TRAIN_MONTHS, WF_TEST_MONTHS, WF_STEP_MONTHS)

    if not folds:
        print("  ⚠️  No hay suficientes datos para walk-forward. Saltando fase WFA.")
        wf_df = pd.DataFrame()
        oos_trades_concat = pd.DataFrame()
        fold_equity_curves = []
    else:
        wf_df, oos_trades_concat, fold_equity_curves = run_walk_forward(
            cache_1m, cache_confirm, trials, folds, top_n_is=15
        )
        wf_df.to_csv(OUTPUT_DIR / "walk_forward_results.csv", index=False)
        print(f"\n  Guardado: walk_forward_results.csv ({len(wf_df)} rows)")
        if not oos_trades_concat.empty:
            oos_trades_concat.to_csv(OUTPUT_DIR / "oos_trades_concat.csv", index=False)
            print("  Guardado: oos_trades_concat.csv")

    # ── 6/7 SELECCIÓN MEJOR CONFIGURACIÓN ───────────────────────────────────
    print("\n[6/7] Seleccionando mejor configuración...")
    param_keys = list(PARAM_SPACE.keys())

    if not wf_df.empty and "oos_score" in wf_df.columns:
        param_agg_cols = [c for c in param_keys if c in wf_df.columns]
        exclude_cols   = {"fold", "is_start", "is_end", "oos_start", "oos_end",
                          "is_trades_sufficient"} | set(param_agg_cols)
        numeric_cols_for_agg = [
            c for c in wf_df.columns
            if c not in exclude_cols and pd.api.types.is_numeric_dtype(wf_df[c])
            and wf_df[c].dtype.kind in ("i", "u", "f")
        ]
        agg_dict = {c: "mean" for c in numeric_cols_for_agg}
        wf_agg   = wf_df.groupby(param_agg_cols, as_index=False).agg(agg_dict)
        wf_agg   = wf_agg.sort_values("oos_score", ascending=False).reset_index(drop=True)
        wf_agg.to_csv(OUTPUT_DIR / "top_oos_robustness.csv", index=False)
        print("  Guardado: top_oos_robustness.csv")
        top10_oos = wf_agg.head(10)
        top10_oos.to_csv(OUTPUT_DIR / "top10_oos.csv", index=False)
        print("  Guardado: top10_oos.csv")
        best_row    = wf_agg.iloc[0]
        best_params = {k: best_row[k] for k in param_agg_cols}
    else:
        top10_oos   = pd.DataFrame()
        best_row    = is_results.iloc[0]
        best_params = {k: best_row[k] for k in param_keys if k in best_row.index}

    print(f"\n  Mejor configuración seleccionada:")
    for k, v in best_params.items():
        print(f"    {k}: {v}")

    best_is_trades  = run_backtest_with_params(cache_1m, cache_confirm, best_params)
    best_is_metrics = compute_metrics(best_is_trades)

    # Re-evalúa best_params como config única en cada fold OOS
    print("\n  Re-evaluando config ganadora como estrategia única en todos los folds OOS...")
    single_config_oos_trades = []
    for fold in folds:
        oos_filter  = (fold["oos_start"], fold["oos_end"])
        fold_trades = run_backtest_with_params(cache_1m, cache_confirm, best_params, oos_filter)
        if not fold_trades.empty:
            fold_trades["fold"] = fold["fold"]
            single_config_oos_trades.append(fold_trades)
            nt  = len(fold_trades)
            pnl = fold_trades["pnl_net_usd"].sum()
            print(f"    Fold {fold['fold']}: {nt} trades, PnL=${pnl:,.0f}")

    if single_config_oos_trades:
        oos_trades_concat2 = pd.concat(single_config_oos_trades, ignore_index=True)
        oos_trades_concat2.to_csv(OUTPUT_DIR / "oos_trades_single_config.csv", index=False)
        best_oos_metrics = compute_metrics(oos_trades_concat2)
        print(f"  OOS real (config única): PF={best_oos_metrics['profit_factor']:.4f} "
              f"DD={best_oos_metrics['max_drawdown_pct']:.2f}% "
              f"Trades={best_oos_metrics['total_trades']}")
    else:
        best_oos_metrics = {
            "total_trades": 0, "profit_factor": 0.0,
            "max_drawdown_pct": 999.0, "total_pnl": 0.0,
            "sharpe": 0.0, "win_rate": 0.0, "expectancy": 0.0,
        }

    # Guardar best_params como JSON
    with open(OUTPUT_DIR / "best_params.json", "w") as f:
        clean_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()}
        json.dump(clean_params, f, indent=2)
    print("  Guardado: best_params.json (listo para usar en live)")

    # ── Sensitivity check top 10 ─────────────────────────────────────────────
    print("\n  Ejecutando sensitivity check top 10 configs...")
    top10_params = []
    for _, row in is_results.head(10).iterrows():
        p = {k: row[k] for k in param_keys if k in row.index}
        top10_params.append(p)

    sensitivity_results = check_sensitivity(
        cache_1m, cache_confirm, top10_params, PARAM_SPACE, n_years=n_years
    )
    sens_df = pd.DataFrame(sensitivity_results)
    sens_df.to_csv(OUTPUT_DIR / "sensitivity_analysis.csv", index=False)
    print("  Guardado: sensitivity_analysis.csv")
    best_sensitivity = sensitivity_results[0] if sensitivity_results else {
        "fragile": False, "score_drop_pct": 0.0, "n_neighbors_tested": 0
    }

    # Importancia de parámetros
    param_importance = compute_parameter_importance(is_results, param_keys, "is_score")

    # ── 7/7 GRÁFICOS ─────────────────────────────────────────────────────────
    print("\n[7/7] Generando gráficos...")
    plot_equity_curve(best_is_trades, "Equity Curve IS - Mejor Configuración",
                      OUTPUT_DIR / "equity_curve_is.png")
    if not oos_trades_concat.empty:
        plot_equity_curve(oos_trades_concat, "Equity Curve OOS Walk-Forward Concatenado",
                          OUTPUT_DIR / "equity_curve_oos.png")
    plot_is_oos_equity(
        best_is_trades,
        oos_trades_concat if not oos_trades_concat.empty else pd.DataFrame(),
        OUTPUT_DIR / "equity_is_vs_oos.png"
    )
    if fold_equity_curves:
        plot_wf_fold_equity(fold_equity_curves, OUTPUT_DIR / "wf_fold_equity_curves.png")

    heatmap_pairs = [
        ("tp_rr",               "max_counter_wick_pct",  "is_score"),
        ("min_break_distance_pts", "sl_buffer_pts",       "is_score"),
        ("min_or_width_pts",    "max_or_width_pts",       "is_score"),
        ("last_entry_time",     "tp_rr",                  "is_score"),
    ]
    for param_x, param_y, value_col in heatmap_pairs:
        if param_x in is_results.columns and param_y in is_results.columns:
            fname = f"heatmap_{param_y}_vs_{param_x}.png"
            plot_parameter_heatmap(is_results, param_x, param_y, value_col,
                                   OUTPUT_DIR / fname,
                                   title=f"Score medio: {param_y} vs {param_x}")

    plot_score_distribution(is_results, "is_score", OUTPUT_DIR / "score_distribution.png")
    if not best_is_trades.empty:
        plot_pnl_by_year(best_is_trades, "PnL por Año IS - Mejor Configuración",
                         OUTPUT_DIR / "pnl_by_year_is.png")
    if not wf_df.empty:
        plot_oos_efficiency(wf_df, OUTPUT_DIR / "oos_efficiency_scatter.png")

    # ── REPORTE FINAL ─────────────────────────────────────────────────────────
    print_final_report(
        best_params=best_params,
        is_metrics=best_is_metrics,
        oos_metrics=best_oos_metrics,
        sensitivity_info=best_sensitivity,
        top10_is=top10_is,
        top10_oos=top10_oos,
        output_dir=OUTPUT_DIR,
    )
    save_final_conclusion(
        best_params=best_params,
        is_metrics=best_is_metrics,
        oos_metrics=best_oos_metrics,
        sensitivity_results=sensitivity_results,
        param_importance=param_importance,
        output_dir=OUTPUT_DIR,
    )
    print(f"\n  Optimización completada. Todos los archivos en {OUTPUT_DIR.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()