from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta

import pandas as pd
import requests
import urllib3
import yfinance as yf

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "market_cache.db")


def safe_float(val, default=None):
    if val is None:
        return default
    s = str(val).strip().replace(",", "")
    if s in ("", "-", "--", "---", "N/A", "nan", "NaN", "None", "null"):
        return default
    try:
        num = float(s)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _is_valid_tw_symbol(code: str) -> bool:
    """僅保留普通股(4碼數字)與 ETF(00開頭4~6碼)，排除權證與特殊憑證"""
    c = code.strip().upper()
    if not c:
        return False
    if len(c) == 4 and c.isdigit():
        return True
    if c.startswith("00") and 4 <= len(c) <= 6 and c[:-1].isdigit():
        return True
    return False


def clean_daily_df(df: pd.DataFrame | None) -> pd.DataFrame:
    """清理日線 OHLCV：處理 MultiIndex、去時區、去重排序、移除休市佔位棒"""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        if "Close" in out.columns.get_level_values(0):
            out.columns = out.columns.get_level_values(0)
        else:
            out.columns = out.columns.get_level_values(1)
    if any(col not in out.columns for col in ("Open", "High", "Low", "Close")):
        return pd.DataFrame()
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Close"])
    out = out[out["Close"] > 0]
    if out.empty:
        return pd.DataFrame()

    out["Open"] = out["Open"].fillna(out["Close"])
    out["High"] = out["High"].fillna(out["Close"])
    out["Low"] = out["Low"].fillna(out["Close"])
    out["Volume"] = out["Volume"].fillna(0.0)

    idx = pd.to_datetime(out.index, errors="coerce")
    valid = ~idx.isna()
    out = out.loc[valid].copy()
    idx = idx[valid]
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()

    placeholder = (
        (out["Volume"] <= 0)
        & (out["Open"] == out["High"])
        & (out["High"] == out["Low"])
        & (out["Low"] == out["Close"])
    )
    return out.loc[~placeholder].copy()


class MarketCacheDB:
    """SQLite 本地快取：支援 WAL 併發模式與執行緒鎖，確保多人同時查詢穩定"""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS universe (
                    code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    market TEXT NOT NULL,
                    is_etf INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_bars (
                    ticker TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (ticker, trade_date)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_bars_ticker ON daily_bars (ticker, trade_date)"
            )

    def get_universe(self, max_age_hours: int = 24) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT code, name, ticker, market, is_etf, updated_at FROM universe ORDER BY code"
            ).fetchall()
        if not rows:
            return []
        latest_ts = max(r[5] for r in rows)
        try:
            age = datetime.now() - datetime.fromisoformat(latest_ts)
            if age > timedelta(hours=max_age_hours):
                return []
        except ValueError:
            return []
        return [
            {"code": r[0], "name": r[1], "ticker": r[2], "market": r[3], "is_etf": bool(r[4])}
            for r in rows
        ]

    def save_universe(self, items: list[dict]) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM universe")
            conn.executemany(
                "INSERT OR REPLACE INTO universe (code, name, ticker, market, is_etf, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                [(x["code"], x["name"], x["ticker"], x["market"], int(x["is_etf"]), now_iso) for x in items],
            )

    def get_bars(self, ticker: str, lookback_days: int = 260) -> pd.DataFrame:
        cutoff = (datetime.now() - timedelta(days=int(lookback_days * 1.6))).strftime("%Y-%m-%d")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT trade_date, open, high, low, close, volume
                FROM daily_bars
                WHERE ticker = ? AND trade_date >= ?
                ORDER BY trade_date ASC
                """,
                (ticker, cutoff),
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
        df["Date"] = pd.to_datetime(df["Date"])
        return df.set_index("Date")

    def save_bars(self, ticker: str, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return
        records = [
            (
                ticker,
                dt.strftime("%Y-%m-%d"),
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                float(row["Volume"]),
            )
            for dt, row in df.iterrows()
        ]
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO daily_bars (ticker, trade_date, open, high, low, close, volume) VALUES (?, ?, ?, ?, ?, ?, ?)",
                records,
            )


def fetch_tw_universe(cache_db: MarketCacheDB, force_refresh: bool = False) -> list[dict]:
    """取得台股上市 + 上櫃普通股與 ETF 清單（排除權證）"""
    if not force_refresh:
        cached = cache_db.get_universe(max_age_hours=24)
        if cached:
            return cached

    entries: list[dict] = []
    seen: set[str] = set()
    session = requests.Session()
    try:
        endpoints = [
            ("上市", "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", "Code", "Name", ".TW"),
            ("上櫃", "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes", "SecuritiesCompanyCode", "CompanyName", ".TWO"),
        ]
        for market, url, code_k, name_k, suffix in endpoints:
            for attempt in range(2):
                try:
                    resp = session.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10, verify=False)
                    resp.raise_for_status()
                    data = resp.json()
                    for item in data:
                        if not isinstance(item, dict):
                            continue
                        code = str(item.get(code_k, "")).strip().upper()
                        name = str(item.get(name_k, "")).strip()
                        if code and name and _is_valid_tw_symbol(code) and code not in seen:
                            seen.add(code)
                            entries.append(
                                {
                                    "code": code,
                                    "name": name,
                                    "ticker": f"{code}{suffix}",
                                    "market": market,
                                    "is_etf": code.startswith("00"),
                                }
                            )
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(0.8)
    finally:
        session.close()

    if entries:
        cache_db.save_universe(entries)
    return entries


def fetch_etf_nav_map() -> dict[str, tuple[float | None, float | None, float | None]]:
    """抓取證交所全市場 ETF 即時市價、預估淨值與折溢價"""
    nav_map: dict[str, tuple[float | None, float | None, float | None]] = {}
    try:
        r = requests.get(
            "https://mis.twse.com.tw/stock/data/all_etf.txt",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
            verify=False,
        ).json()
        for grp in r.get("a1", []):
            if not isinstance(grp, dict):
                continue
            for item in grp.get("msgArray", []):
                if not isinstance(item, dict):
                    continue
                code = str(item.get("a", "")).strip().upper()
                mkt = safe_float(item.get("e"))
                nav = safe_float(item.get("f"))
                prem = safe_float(item.get("g"))
                if code and nav and nav > 0 and prem is not None:
                    nav_map[code] = (
                        mkt if (mkt and mkt > 0) else None,
                        round(nav, 4),
                        round(prem, 2),
                    )
    except Exception:
        pass
    return nav_map


def fetch_history_with_cache(
    ticker: str,
    cache_db: MarketCacheDB,
    period: str = "1y",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """讀取本地 SQLite 快取或向 Yahoo Finance 下載還原日線（含重試與防呆）"""
    if not force_refresh:
        cached = cache_db.get_bars(ticker, lookback_days=260 if period == "1y" else 130)
        if len(cached) >= 20 and (datetime.now().date() - cached.index[-1].date()).days <= 3:
            return cached

    for attempt in range(2):
        try:
            raw = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False, timeout=12)
            df = clean_daily_df(raw)
            if not df.empty:
                cache_db.save_bars(ticker, df)
                return df
        except Exception:
            if attempt == 0:
                time.sleep(0.6)
    return cache_db.get_bars(ticker, lookback_days=260)


def batch_fetch_history(
    tickers: list[str],
    cache_db: MarketCacheDB,
    period: str = "6mo",
    batch_size: int = 30,
    pause_sec: float = 0.4,
    progress_cb=None,
) -> dict[str, pd.DataFrame]:
    """分批下載多檔歷史日線，具備 Rate-Limit 間隔與本地快取寫入"""
    results: dict[str, pd.DataFrame] = {}
    missing_tickers: list[str] = []

    for t in tickers:
        cached = cache_db.get_bars(t, lookback_days=150)
        if len(cached) >= 25 and (datetime.now().date() - cached.index[-1].date()).days <= 3:
            results[t] = cached
        else:
            missing_tickers.append(t)

    total_batches = max(1, (len(missing_tickers) + batch_size - 1) // batch_size)
    for b_idx in range(0, len(missing_tickers), batch_size):
        chunk = missing_tickers[b_idx : b_idx + batch_size]
        if progress_cb:
            progress_cb(min(1.0, (b_idx + len(chunk)) / max(1, len(missing_tickers))), b_idx // batch_size + 1, total_batches)
        try:
            raw = yf.download(chunk, period=period, interval="1d", group_by="ticker", auto_adjust=True, progress=False, timeout=20)
            if raw is not None and not raw.empty:
                if len(chunk) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                    df_one = clean_daily_df(raw)
                    if not df_one.empty:
                        cache_db.save_bars(chunk[0], df_one)
                        results[chunk[0]] = df_one
                elif isinstance(raw.columns, pd.MultiIndex):
                    lvl0 = raw.columns.get_level_values(0)
                    lvl1 = raw.columns.get_level_values(1)
                    for t in chunk:
                        sub = None
                        if t in lvl0:
                            sub = raw[t].copy()
                        elif t in lvl1:
                            sub = raw.xs(t, axis=1, level=1).copy()
                        df_one = clean_daily_df(sub)
                        if not df_one.empty:
                            cache_db.save_bars(t, df_one)
                            results[t] = df_one
        except Exception:
            pass
        if b_idx + batch_size < len(missing_tickers):
            time.sleep(pause_sec)

    return results


def fetch_taiex_summary(cache_db: MarketCacheDB) -> dict | None:
    """抓取加權指數 (^TWII) 判斷大盤多空環境"""
    df = fetch_history_with_cache("^TWII", cache_db, period="6mo")
    if df is None or len(df) < 20:
        return None
    ma20 = df["Close"].rolling(20, min_periods=1).mean()
    low9 = df["Low"].rolling(9, min_periods=1).min()
    high9 = df["High"].rolling(9, min_periods=1).max()
    rsv_s = ((df["Close"] - low9) / (high9 - low9).replace(0, float("nan")) * 100.0).fillna(50.0)
    k_val, d_val = 50.0, 50.0
    for rsv in rsv_s:
        k_val = (2.0 / 3.0) * k_val + (1.0 / 3.0) * float(rsv)
        d_val = (2.0 / 3.0) * d_val + (1.0 / 3.0) * k_val
    last_c = float(df["Close"].iloc[-1])
    last_ma20 = float(ma20.iloc[-1])
    ma20_up = last_ma20 >= float(ma20.iloc[-2])
    return {
        "close": round(last_c, 2),
        "ma20": round(last_ma20, 2),
        "ma20_up": ma20_up,
        "k9": round(k_val, 1),
        "d9": round(d_val, 1),
        "is_bull": last_c >= last_ma20,
    }
