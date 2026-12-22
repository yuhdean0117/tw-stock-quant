from __future__ import annotations

import numpy as np
import pandas as pd

HIGH_DIV_KEYWORDS = ("高股息", "高息", "優息", "息收", "存股", "股息")
BOND_KEYWORDS = ("債", "美債", "公債", "公司債", "金融債", "投資級")
INDEX_KEYWORDS = ("台灣50", "臺灣50", "加權", "S&P500", "NASDAQ", "道瓊", "市值", "MSCI", "0050", "006208")


def classify_asset(code: str, name: str, ann_vol_pct: float) -> dict:
    """依標的代號、名稱與波動率分類並匹配區間與突破參數"""
    c_up = code.strip().upper()
    is_etf = c_up.startswith("00")
    is_lev = is_etf and (c_up.endswith(("L", "R")) or ("正2" in name) or ("反1" in name))
    is_bond = (not is_lev) and ((is_etf and c_up.endswith("B")) or any(k in name for k in BOND_KEYWORDS))
    is_high_div = (not is_lev) and (not is_bond) and any(k in name for k in HIGH_DIV_KEYWORDS)
    is_index = is_etf and (not is_lev) and (not is_bond) and any(k in name for k in INDEX_KEYWORDS)

    if is_lev:
        return {
            "type_id": "LEVERAGED",
            "type_name": "槓桿／反向型 ETF",
            "lookback": 25,
            "max_prem": 0.5 if "債" in name else 0.8,
            "buy_atr": 0.25,
            "sell_atr": 0.15,
            "sl_atr": 0.35,
            "tax_rate": 0.001,
            "advice": "短線快進快出，嚴禁向下無限攤平；買進前務必檢查溢價是否超標。",
        }
    if is_bond:
        return {
            "type_id": "BOND_ETF",
            "type_name": "債券型 ETF",
            "lookback": 45,
            "max_prem": 0.5,
            "buy_atr": 0.30,
            "sell_atr": 0.10,
            "sl_atr": 0.50,
            "tax_rate": 0.001,
            "advice": "波動較緩且具配息緩衝，適合於箱底分批低接、反彈至箱頂壓力區分批減碼。",
        }
    if is_high_div:
        return {
            "type_id": "HIGH_DIV_ETF",
            "type_name": "高股息 ETF",
            "lookback": 40,
            "max_prem": 0.6,
            "buy_atr": 0.30,
            "sell_atr": 0.15,
            "sl_atr": 0.45,
            "tax_rate": 0.001,
            "advice": "只買便宜綠區、不追高點紅區，兼顧領息與區間降成本。",
        }
    if is_index:
        return {
            "type_id": "INDEX_ETF",
            "type_name": "市值／指數型 ETF",
            "lookback": 35,
            "max_prem": 0.6,
            "buy_atr": 0.25,
            "sell_atr": 0.10,
            "sl_atr": 0.40,
            "tax_rate": 0.001,
            "advice": "月線向上時回測箱底積極承接；箱頂可只賣一半，其餘守月線移動停利。",
        }
    if ann_vol_pct >= 32.0:
        return {
            "type_id": "HIGH_VOL_STOCK",
            "type_name": "高波動成長個股",
            "lookback": 25,
            "max_prem": 99.0,
            "buy_atr": 0.30,
            "sell_atr": 0.20,
            "sl_atr": 0.45,
            "tax_rate": 0.003,
            "advice": "股價活潑、洗盤劇烈，依 ATR 放寬停損緩衝；單檔資金建議控管在 20% 內。",
        }
    return {
        "type_id": "STEADY_STOCK",
        "type_name": "穩健防禦個股",
        "lookback": 35,
        "max_prem": 99.0,
        "buy_atr": 0.25,
        "sell_atr": 0.15,
        "sl_atr": 0.35,
        "tax_rate": 0.003,
        "advice": "區間明確、股性溫和，適合於箱底買進、箱頂果斷停利落袋。",
    }


def compute_indicators(df: pd.DataFrame, lookback: int = 25) -> pd.DataFrame:
    """計算技術指標與滾動箱型區間（嚴格使用歷史視窗，不含未來資料）"""
    out = df.copy()
    out["MA5"] = out["Close"].rolling(5, min_periods=1).mean()
    out["MA10"] = out["Close"].rolling(10, min_periods=1).mean()
    out["MA20"] = out["Close"].rolling(20, min_periods=1).mean()
    out["MA60"] = out["Close"].rolling(60, min_periods=1).mean()
    out["VOL_MA20"] = out["Volume"].rolling(20, min_periods=1).mean()

    hl = out["High"] - out["Low"]
    hc = (out["High"] - out["Close"].shift()).abs()
    lc = (out["Low"] - out["Close"].shift()).abs()
    out["ATR14"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14, min_periods=1).mean()

    low9 = out["Low"].rolling(9, min_periods=1).min()
    high9 = out["High"].rolling(9, min_periods=1).max()
    rsv_s = ((out["Close"] - low9) / (high9 - low9).replace(0, np.nan) * 100.0).fillna(50.0)
    k_list, d_list = [], []
    k_val, d_val = 50.0, 50.0
    for rsv in rsv_s:
        k_val = (2.0 / 3.0) * k_val + (1.0 / 3.0) * float(rsv)
        d_val = (2.0 / 3.0) * d_val + (1.0 / 3.0) * k_val
        k_list.append(round(k_val, 2))
        d_list.append(round(d_val, 2))
    out["K9"] = k_list
    out["D9"] = d_list

    # 滾動箱型上下緣（使用 quantile + max/min 組合，避免未來函數）
    q85 = out["High"].rolling(lookback, min_periods=5).quantile(0.85)
    hmax = out["Close"].rolling(lookback, min_periods=5).max()
    out["BOX_TOP"] = (q85 * 0.5 + hmax * 0.5)

    q15 = out["Low"].rolling(lookback, min_periods=5).quantile(0.15)
    lmin = out["Close"].rolling(lookback, min_periods=5).min()
    out["BOX_BOT"] = (q15 * 0.5 + lmin * 0.5)

    out["LOW_MIN"] = out["Low"].rolling(lookback, min_periods=5).min()
    out["HIGH_MAX"] = out["High"].rolling(lookback, min_periods=5).max()
    return out


def analyze_asset_snapshot(
    df: pd.DataFrame,
    code: str,
    name: str,
    market: str,
    nav_cache: dict | None = None,
    custom_lookback: int | None = None,
) -> dict | None:
    """產出單一標的最新區間操作建議與雙策略訊號（策略A:區間＋趨勢, 策略B:突破動能）"""
    if df is None or len(df) < 20:
        return None

    rets = df["Close"].pct_change().dropna().tail(30)
    ann_vol = round(float(rets.std() * np.sqrt(252) * 100.0), 1) if len(rets) >= 5 else 25.0
    if not np.isfinite(ann_vol):
        ann_vol = 25.0

    prof = classify_asset(code, name, ann_vol)
    lookback = custom_lookback if custom_lookback is not None else prof["lookback"]
    ind = compute_indicators(df, lookback=lookback)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]

    live_price, est_nav, prem_pct = (nav_cache or {}).get(code, (None, None, None))
    curr_price = float(live_price) if (live_price and live_price > 0) else float(last["Close"])
    prev_close = float(prev["Close"])
    chg_pct = round(((curr_price - prev_close) / prev_close) * 100.0, 2) if prev_close > 0 else 0.0

    ma20 = float(last["MA20"])
    ma20_up = float(last["MA20"]) >= float(prev["MA20"])
    atr = float(last["ATR14"]) if np.isfinite(last["ATR14"]) and last["ATR14"] > 0 else max(0.01, curr_price * 0.02)

    box_top = round(float(last["BOX_TOP"]), 2)
    box_bot = round(float(last["BOX_BOT"]), 2)
    if box_top < box_bot:
        box_top, box_bot = box_bot, box_top
    box_mid = round((box_top + box_bot) / 2.0, 2)

    buy_low = round(box_bot, 2)
    buy_high = round(box_bot + atr * prof["buy_atr"], 2)
    sell_a = round(max(box_mid, ma20), 2)
    sell_b = round(box_top - atr * prof["sell_atr"], 2)
    sell_low, sell_high = min(sell_a, sell_b), max(sell_a, sell_b)
    stop_loss = round(max(0.01, float(last["LOW_MIN"]) - atr * prof["sl_atr"]), 2)

    pos_pct = int(round((curr_price - box_bot) / max(box_top - box_bot, 0.01) * 100.0, 0))
    amp_pct = round((box_top - box_bot) / max(box_bot, 0.01) * 100.0, 1)
    vol_lots = int(round(float(last["VOL_MA20"]) / 1000.0, 0))
    vol_ratio = round(float(last["Volume"]) / max(float(last["VOL_MA20"]), 1.0), 2)

    is_etf = code.startswith("00")
    is_over_prem = is_etf and prem_pct is not None and prem_pct > prof["max_prem"]

    # 策略 A 訊號：區間便宜買區 + 非溢價超標
    sig_range_buy = (pos_pct <= 25) and (not is_over_prem)
    # 策略 B 訊號：突破動能（站上 MA20 + 放量 >= 1.5 倍）
    sig_breakout = (curr_price > ma20) and ma20_up and (vol_ratio >= 1.5) and (not is_over_prem)

    if is_over_prem:
        status = f"⛔ 溢價過高 ({prem_pct:+.2f}%)"
    elif curr_price <= stop_loss:
        status = "🔴 跌破停損線"
    elif sig_range_buy and sig_breakout:
        status = "🚀 雙策略共振"
    elif sig_range_buy:
        status = "🟢 區間便宜買區"
    elif sig_breakout:
        status = "🔥 放量突破動能"
    elif pos_pct >= 75:
        status = "🔴 高點壓力區"
    else:
        status = "🟡 中間震盪觀望"

    reward_space = max(0.0, sell_low - curr_price)
    risk_space = max(0.0, curr_price - stop_loss)
    rr_ratio = round(reward_space / risk_space, 2) if risk_space > 0.005 else (99.0 if reward_space > 0 else 0.0)

    return {
        "code": code,
        "name": name,
        "market": market,
        "title": f"{code} {name}",
        "type_name": prof["type_name"],
        "advice": prof["advice"],
        "lookback": lookback,
        "ann_vol": ann_vol,
        "curr_price": round(curr_price, 2),
        "chg_pct": chg_pct,
        "status": status,
        "sig_range_buy": sig_range_buy,
        "sig_breakout": sig_breakout,
        "is_over_prem": is_over_prem,
        "buy_range": f"{buy_low:.2f} ～ {buy_high:.2f}",
        "sell_range": f"{sell_low:.2f} ～ {sell_high:.2f}",
        "stop_loss": stop_loss,
        "box_range": f"{box_bot:.2f} ～ {box_top:.2f}",
        "box_top": box_top,
        "box_bot": box_bot,
        "pos_pct": pos_pct,
        "amp_pct": amp_pct,
        "ma20": round(ma20, 2),
        "ma20_up": ma20_up,
        "k9": float(last["K9"]),
        "d9": float(last["D9"]),
        "vol_lots": vol_lots,
        "vol_ratio": vol_ratio,
        "rr_ratio": rr_ratio,
        "prem_pct": prem_pct,
        "est_nav": est_nav,
        "ind_df": ind,
    }
