from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_engine import classify_asset, compute_indicators


@dataclass
class BacktestSummary:
    total_return_pct: float
    cagr_pct: float
    win_rate_pct: float
    max_drawdown_pct: float
    profit_factor: float
    trade_count: int
    final_equity: float
    buy_hold_return_pct: float
    buy_hold_mdd_pct: float
    equity_df: pd.DataFrame
    trades_df: pd.DataFrame


def _calc_fee(gross: float, fee_discount: float, min_fee: float) -> float:
    if gross <= 0:
        return 0.0
    return max(float(min_fee), float(gross) * 0.001425 * float(fee_discount))


def run_backtest(
    df: pd.DataFrame,
    code: str,
    name: str,
    strategy_mode: str = "A: 區間＋趨勢組合",
    initial_capital: float = 1_000_000.0,
    fee_discount: float = 0.28,
    min_fee: float = 20.0,
    vol_mult: float = 1.5,
    trail_stop_pct: float = 0.07,
) -> BacktestSummary:
    """
    嚴格防未來函數回測引擎：
    - 第 T 日收盤產生訊號，第 T+1 日開盤撮合（含漲跌停簡易流動性保護）
    - 精算台股手續費折扣、最低 20 元低消及證交稅（ETF 0.1% / 普通股 0.3%）
    """
    if df is None or len(df) < 35:
        empty_eq = pd.DataFrame(columns=["date", "equity", "buy_hold_equity", "drawdown_pct"])
        empty_tr = pd.DataFrame()
        return BacktestSummary(0.0, 0.0, 0.0, 0.0, 0.0, 0, initial_capital, 0.0, 0.0, empty_eq, empty_tr)

    rets = df["Close"].pct_change().dropna().tail(30)
    ann_vol = float(rets.std() * np.sqrt(252) * 100.0) if len(rets) >= 5 else 25.0
    prof = classify_asset(code, name, ann_vol if math.isfinite(ann_vol) else 25.0)
    lookback = prof["lookback"]
    tax_rate = prof["tax_rate"]

    ind = compute_indicators(df, lookback=lookback)
    dates = ind.index
    opens = ind["Open"].to_numpy(dtype=float)
    closes = ind["Close"].to_numpy(dtype=float)
    ma20s = ind["MA20"].to_numpy(dtype=float)
    vol_ma20s = ind["VOL_MA20"].to_numpy(dtype=float)
    vols = ind["Volume"].to_numpy(dtype=float)
    atrs = ind["ATR14"].to_numpy(dtype=float)
    k9s = ind["K9"].to_numpy(dtype=float)
    d9s = ind["D9"].to_numpy(dtype=float)
    box_tops = ind["BOX_TOP"].to_numpy(dtype=float)
    box_bots = ind["BOX_BOT"].to_numpy(dtype=float)
    low_mins = ind["LOW_MIN"].to_numpy(dtype=float)

    cash = float(initial_capital)
    shares = 0
    entry_price = 0.0
    entry_cost_total = 0.0
    entry_date = None
    highest_close = 0.0
    pending_action: str | None = None
    pending_reason: str = ""

    equity_rows = []
    trades = []
    peak_equity = float(initial_capital)

    # 計算同期 Buy & Hold（第 lookback 日開盤買進並持有至期末）
    bh_idx = min(lookback, len(ind) - 1)
    bh_entry = opens[bh_idx]
    bh_max_shares = int(initial_capital // (bh_entry * (1.0 + 0.001425 * fee_discount))) if bh_entry > 0 else 0
    bh_shares = (bh_max_shares // 1000) * 1000 if bh_max_shares >= 1000 else bh_max_shares
    bh_cash = float(initial_capital) - (bh_shares * bh_entry + _calc_fee(bh_shares * bh_entry, fee_discount, min_fee)) if bh_shares > 0 else float(initial_capital)
    bh_peak = float(initial_capital)
    bh_mdd = 0.0

    for i in range(len(ind)):
        dt = dates[i]

        # 1. 先於第 T 日開盤執行第 T-1 日收盤產生的待執行訊號
        if pending_action == "BUY" and shares == 0 and i >= 1:
            exec_price = opens[i]
            prev_c = closes[i - 1]
            # 台股 10% 漲停鎖死防呆：開盤接近漲停 (>= +9.5%) 視為買不到
            if exec_price > 0 and exec_price < prev_c * 1.095:
                max_shares = int(cash // (exec_price * (1.0 + 0.001425 * fee_discount)))
                buy_shares = (max_shares // 1000) * 1000 if max_shares >= 1000 else max_shares
                if buy_shares > 0:
                    gross = buy_shares * exec_price
                    fee = _calc_fee(gross, fee_discount, min_fee)
                    total_paid = gross + fee
                    if total_paid <= cash:
                        cash -= total_paid
                        shares = buy_shares
                        entry_price = exec_price
                        entry_cost_total = total_paid
                        entry_date = dt
                        highest_close = closes[i]
            pending_action = None

        elif pending_action == "SELL" and shares > 0 and i >= 1:
            exec_price = opens[i]
            prev_c = closes[i - 1]
            # 台股 10% 跌停鎖死防呆：開盤接近跌停 (<= -9.5%) 順延賣出
            if exec_price > 0 and exec_price > prev_c * 0.905:
                gross = shares * exec_price
                fee = _calc_fee(gross, fee_discount, min_fee)
                tax = gross * tax_rate
                net_received = gross - fee - tax
                pnl = net_received - entry_cost_total
                ret_pct = (pnl / entry_cost_total) * 100.0 if entry_cost_total > 0 else 0.0
                cash += net_received
                trades.append(
                    {
                        "進場日期": entry_date.strftime("%Y-%m-%d"),
                        "出場日期": dt.strftime("%Y-%m-%d"),
                        "股數": shares,
                        "買進開盤價": round(entry_price, 2),
                        "賣出開盤價": round(exec_price, 2),
                        "淨損益(元)": round(pnl),
                        "報酬率(%)": round(ret_pct, 2),
                        "出場原因": pending_reason,
                    }
                )
                shares = 0
                entry_price = 0.0
                entry_cost_total = 0.0
                entry_date = None
                highest_close = 0.0
                pending_action = None

        if shares > 0:
            highest_close = max(highest_close, closes[i])

        # 記錄當日收盤淨值
        cur_equity = cash + shares * closes[i]
        peak_equity = max(peak_equity, cur_equity)
        dd_pct = ((cur_equity - peak_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0

        if i < bh_idx:
            bh_eq = float(initial_capital)
        else:
            bh_eq = bh_cash + bh_shares * closes[i]
        bh_peak = max(bh_peak, bh_eq)
        bh_dd = ((bh_eq - bh_peak) / bh_peak) * 100.0 if bh_peak > 0 else 0.0
        bh_mdd = min(bh_mdd, bh_dd)

        equity_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "equity": round(cur_equity, 0),
                "buy_hold_equity": round(bh_eq, 0),
                "drawdown_pct": round(dd_pct, 2),
            }
        )

        # 最後一根 K 棒不產生次日訊號
        if i < lookback or i >= len(ind) - 1 or pending_action is not None:
            continue

        c = closes[i]
        atr = atrs[i] if math.isfinite(atrs[i]) and atrs[i] > 0 else c * 0.02
        b_top = box_tops[i]
        b_bot = box_bots[i]
        if not (math.isfinite(b_top) and math.isfinite(b_bot)):
            continue
        b_mid = (b_top + b_bot) / 2.0
        stop_line = max(0.01, low_mins[i] - atr * prof["sl_atr"])

        # 2. 僅用第 T 日收盤(含)以前資料產生訊號，待第 T+1 日開盤執行
        if strategy_mode.startswith("A"):
            buy_upper = b_bot + atr * prof["buy_atr"]
            sell_target = max(b_mid, ma20s[i])
            if shares == 0:
                if c <= buy_upper and (k9s[i] >= d9s[i] or k9s[i] < 30.0):
                    pending_action = "BUY"
            else:
                if c <= stop_line:
                    pending_action = "SELL"
                    pending_reason = "觸及箱型停損線"
                elif c >= sell_target and c > entry_price * 1.005:
                    pending_action = "SELL"
                    pending_reason = "達區間中軸/月線停利"
        else:
            ma_up = ma20s[i] >= ma20s[i - 1]
            vol_ok = vols[i] >= vol_mult * max(vol_ma20s[i], 1.0)
            if shares == 0:
                if c > ma20s[i] and ma_up and vol_ok:
                    pending_action = "BUY"
            else:
                if c <= highest_close * (1.0 - trail_stop_pct):
                    pending_action = "SELL"
                    pending_reason = f"高點回落 {trail_stop_pct*100:.0f}% 移動停利"
                elif c < ma20s[i]:
                    pending_action = "SELL"
                    pending_reason = "收盤跌破 MA20 月線"

    equity_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trades)
    final_equity = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else initial_capital
    total_ret = ((final_equity - initial_capital) / initial_capital) * 100.0
    days_span = max(1, (dates[-1] - dates[0]).days)
    years = max(days_span / 365.25, 1 / 252)
    cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if final_equity > 0 else -100.0
    mdd = float(equity_df["drawdown_pct"].min()) if not equity_df.empty else 0.0

    if not trades_df.empty:
        wins = trades_df[trades_df["淨損益(元)"] > 0]["淨損益(元)"].sum()
        losses = abs(trades_df[trades_df["淨損益(元)"] < 0]["淨損益(元)"].sum())
        win_rate = (len(trades_df[trades_df["淨損益(元)"] > 0]) / len(trades_df)) * 100.0
        pf = (wins / losses) if losses > 0 else (99.0 if wins > 0 else 0.0)
    else:
        win_rate = 0.0
        pf = 0.0

    final_bh_equity = float(equity_df["buy_hold_equity"].iloc[-1]) if not equity_df.empty else initial_capital
    bh_ret = ((final_bh_equity - initial_capital) / initial_capital) * 100.0

    return BacktestSummary(
        total_return_pct=round(total_ret, 2),
        cagr_pct=round(cagr, 2),
        win_rate_pct=round(win_rate, 1),
        max_drawdown_pct=round(mdd, 2),
        profit_factor=round(pf, 2),
        trade_count=len(trades_df),
        final_equity=round(final_equity, 0),
        buy_hold_return_pct=round(bh_ret, 2),
        buy_hold_mdd_pct=round(bh_mdd, 2),
        equity_df=equity_df,
        trades_df=trades_df,
    )
