from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from backtest_engine import run_backtest
from data_provider import (
    MarketCacheDB,
    batch_fetch_history,
    fetch_etf_nav_map,
    fetch_history_with_cache,
    fetch_tw_universe,
)
from strategy_engine import analyze_asset_snapshot

st.set_page_config(
    page_title="台股量化區間與回測系統",
    page_icon=":material/analytics:",
    layout="wide",
)

@st.cache_resource
def get_cache_db() -> MarketCacheDB:
    return MarketCacheDB()


cache_db = get_cache_db()


@st.cache_data(ttl=3600, show_spinner=False)
def get_universe(force: bool = False) -> list[dict]:
    return fetch_tw_universe(cache_db, force_refresh=force)


@st.cache_data(ttl=120, show_spinner=False)
def get_etf_nav_cache() -> dict:
    return fetch_etf_nav_map()


def find_candidates(universe: list[dict], query: str) -> list[dict]:
    q = query.strip().upper()
    if not q:
        return []
    exact = [x for x in universe if x["code"] == q or x["name"].upper() == q]
    if exact:
        return exact
    partial = [x for x in universe if q in x["code"] or q in x["name"].upper()]
    partial.sort(key=lambda x: (0 if x["code"].startswith(q) else 1, len(x["name"])))
    return partial[:25]


with st.sidebar:
    st.header("系統與風控設定", anchor=False)
    fee_discount = st.number_input("券商手續費折數", min_value=0.05, max_value=1.0, value=0.28, step=0.01)
    min_fee = st.number_input("單筆最低手續費 (元)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
    if st.button("更新台股清單快取", icon=":material/sync:", width="stretch"):
        get_universe.clear()
        get_etf_nav_cache.clear()
        fetch_tw_universe(cache_db, force_refresh=True)
        st.rerun()
    st.caption("僅供量化研究與系統開發驗證，不構成任何投資建議。")

universe = get_universe()
nav_cache = get_etf_nav_cache()

st.title("台股全市場量化區間與回測系統", anchor=False)
st.caption(f"已載入 {len(universe):,} 檔上市／上櫃普通股與 ETF（已排除權證與下市標的）")

tab_scan, tab_diag, tab_bt = st.tabs(
    [
        ":material/radar: 盤後全市場掃描",
        ":material/candlestick_chart: 個股／ETF 區間診斷",
        ":material/query_stats: 無未來函數回測驗證",
    ]
)

# ==========================================
# 分頁 1：盤後全市場掃描
# ==========================================
with tab_scan:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        scope = st.segmented_control(
            "掃描範圍",
            ["全部 ETF", "熱門權值股 (前100檔)", "自選/指定市場全掃"],
            default="全部 ETF",
            required=True,
            key="scan_scope",
        )
        strat_filter = st.segmented_control(
            "訊號篩選",
            ["全部", "區間便宜買區", "放量突破動能", "雙策略共振"],
            default="全部",
            required=True,
            key="scan_strat_filter",
        )

    market_pick = "全部"
    max_scan = 200
    if scope == "自選/指定市場全掃":
        with st.container(horizontal=True, vertical_alignment="bottom"):
            market_pick = st.selectbox("市場別", ["全部", "上市", "上櫃"], key="scan_mkt")
            max_scan = st.slider("掃描上限檔數（建議 ≤300 以節省雲端記憶體）", min_value=50, max_value=min(500, max(100, len(universe))), value=150, step=50)

    if st.button("執行盤後掃描", icon=":material/play_arrow:", type="primary", key="btn_run_scan"):
        if scope == "全部 ETF":
            targets = [x for x in universe if x["is_etf"]]
        elif scope == "熱門權值股 (前100檔)":
            targets = [x for x in universe if not x["is_etf"]][:100]
        else:
            pool = universe if market_pick == "全部" else [x for x in universe if x["market"] == market_pick]
            targets = pool[:max_scan]

        prog = st.progress(0.0, text="準備讀取 SQLite 快取與下載缺漏日線...")
        bars_map = batch_fetch_history(
            [t["ticker"] for t in targets],
            cache_db,
            period="6mo",
            batch_size=30,
            pause_sec=0.35,
            progress_cb=lambda p, b, tb: prog.progress(p, text=f"分批下載中（第 {b}/{tb} 批，已啟用 Rate-Limit 保護）..."),
        )
        prog.empty()

        scan_rows = []
        for t in targets:
            df_t = bars_map.get(t["ticker"])
            if df_t is None or df_t.empty:
                continue
            snap = analyze_asset_snapshot(df_t, t["code"], t["name"], t["market"], nav_cache=nav_cache)
            if snap:
                scan_rows.append(snap)
        st.session_state["scan_results"] = scan_rows

    scan_rows = st.session_state.get("scan_results", [])
    if scan_rows:
        filtered = []
        for r in scan_rows:
            if strat_filter == "區間便宜買區" and not r["sig_range_buy"]:
                continue
            if strat_filter == "放量突破動能" and not r["sig_breakout"]:
                continue
            if strat_filter == "雙策略共振" and not (r["sig_range_buy"] and r["sig_breakout"]):
                continue
            filtered.append(r)

        st.caption(f"共掃描 {len(scan_rows)} 檔，符合篩選條件 {len(filtered)} 檔")
        if filtered:
            df_scan = pd.DataFrame(
                [
                    {
                        "代號": r["code"],
                        "名稱": r["name"],
                        "市場": r["market"],
                        "性質": r["type_name"],
                        "收盤/現價": r["curr_price"],
                        "漲跌%": r["chg_pct"],
                        "狀態燈號": r["status"],
                        "便宜買區": r["buy_range"],
                        "停利區": r["sell_range"],
                        "停損線": r["stop_loss"],
                        "箱型位階%": r["pos_pct"],
                        "量能倍數": r["vol_ratio"],
                        "賺賠比": r["rr_ratio"],
                    }
                    for r in filtered
                ]
            )
            st.dataframe(
                df_scan,
                hide_index=True,
                column_config={
                    "代號": st.column_config.TextColumn("代號", pinned=True),
                    "收盤/現價": st.column_config.NumberColumn("收盤/現價", format="%.2f"),
                    "漲跌%": st.column_config.NumberColumn("漲跌%", format="%+.2f%%"),
                    "箱型位階%": st.column_config.ProgressColumn("箱型位階%", min_value=0, max_value=100, format="%d%%"),
                },
                alt="台股盤後全市場區間與突破動能掃描結果",
            )
            csv_bytes = df_scan.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "匯出掃描結果 CSV",
                data=csv_bytes,
                file_name=f"tw_scan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                icon=":material/download:",
            )
    else:
        st.info("點擊「執行盤後掃描」即可建立本地 SQLite 快取並產出全市場訊號表。")

# ==========================================
# 分頁 2：個股／ETF 區間診斷
# ==========================================
with tab_diag:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        q_diag = st.text_input("輸入台股代號或名稱", value="2330", placeholder="例如：2330、台積電、00685L、00878、6488", key="diag_query")
        lb_diag = st.segmented_control("觀察天數", ["自動", "25日", "35日", "45日", "60日"], default="自動", required=True, key="diag_lb")

    cands = find_candidates(universe, q_diag)
    if not cands:
        st.warning("找不到符合的上市／上櫃標的，請確認代號或名稱。")
    else:
        if len(cands) > 1:
            opt_labels = [f"[{c['market']}] {c['code']} {c['name']}" for c in cands]
            picked = st.selectbox("請選擇標的", opt_labels, key="diag_pick")
            target = cands[opt_labels.index(picked)]
        else:
            target = cands[0]

        custom_lb = None if lb_diag == "自動" else int(lb_diag.replace("日", ""))
        df_one = fetch_history_with_cache(target["ticker"], cache_db, period="1y")
        res = analyze_asset_snapshot(df_one, target["code"], target["name"], target["market"], nav_cache=nav_cache, custom_lookback=custom_lb)

        if res:
            with st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.subheader(f"{res['title']}（{res['market']}）", anchor=False)
                    st.badge(res["type_name"], icon=":material/category:", color="blue")
                st.info(f"**操作策略建議**：{res['advice']}（目前狀態：{res['status']}）", icon=":material/psychology:")

                with st.container(horizontal=True):
                    st.metric("最新價", f"{res['curr_price']:.2f} 元", delta=f"{res['chg_pct']:+.2f}%", border=True)
                    st.metric("便宜買區", f"{res['buy_range']} 元", border=True)
                    st.metric("分批停利區", f"{res['sell_range']} 元", border=True)
                    st.metric("保命停損線", f"{res['stop_loss']:.2f} 元", border=True)

            chart_src = res["ind_df"].tail(60).reset_index()
            chart_src["date"] = chart_src["Date"].dt.strftime("%Y-%m-%d")
            chart_src["box_top"] = res["box_top"]
            chart_src["box_bot"] = res["box_bot"]
            chart_src["stop_loss"] = res["stop_loss"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"data": ["收盤價", "MA20月線", "箱頂壓力", "箱底支撐", "停損線"]},
                    "dataset": {"source": chart_src[["date", "Close", "MA20", "box_top", "box_bot", "stop_loss"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "scale": True},
                    "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                    "series": [
                        {"name": "收盤價", "type": "line", "encode": {"x": "date", "y": "Close"}},
                        {"name": "MA20月線", "type": "line", "encode": {"x": "date", "y": "MA20"}, "showSymbol": False},
                        {"name": "箱頂壓力", "type": "line", "encode": {"x": "date", "y": "box_top"}, "showSymbol": False},
                        {"name": "箱底支撐", "type": "line", "encode": {"x": "date", "y": "box_bot"}, "showSymbol": False},
                        {"name": "停損線", "type": "line", "encode": {"x": "date", "y": "stop_loss"}, "showSymbol": False},
                    ],
                },
                height=340,
                alt=f"{res['title']} 近60日收盤價與箱型支撐壓力線",
            )
        else:
            st.error("無法取得該標的歷史日線資料。", title="資料不足")

# ==========================================
# 分頁 3：無未來函數歷史回測驗證
# ==========================================
with tab_bt:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        q_bt = st.text_input("回測標的代號或名稱", value="00685L", key="bt_query")
        bt_mode = st.segmented_control(
            "回測策略模式",
            ["A: 區間＋趨勢組合", "B: 突破動能策略"],
            default="A: 區間＋趨勢組合",
            required=True,
            key="bt_mode",
        )
        bt_period = st.selectbox("回測區間", ["1y", "2y"], index=0, key="bt_period")

    with st.container(horizontal=True, vertical_alignment="bottom"):
        init_cap = st.number_input("初始資金 (元)", min_value=100_000, max_value=50_000_000, value=1_000_000, step=100_000, key="bt_cap")
        vol_mult = st.number_input("策略 B 放量倍數", min_value=1.0, max_value=5.0, value=1.5, step=0.1, key="bt_vol_mult")
        trail_pct = st.number_input("策略 B 移動停利回落 (%)", min_value=2.0, max_value=20.0, value=7.0, step=0.5, key="bt_trail")

    bt_cands = find_candidates(universe, q_bt)
    if not bt_cands:
        st.warning("找不到符合的回測標的。")
    else:
        bt_target = bt_cands[0]
        df_bt = fetch_history_with_cache(bt_target["ticker"], cache_db, period=bt_period, force_refresh=(bt_period == "2y"))
        summary = run_backtest(
            df_bt,
            bt_target["code"],
            bt_target["name"],
            strategy_mode=bt_mode,
            initial_capital=float(init_cap),
            fee_discount=float(fee_discount),
            min_fee=float(min_fee),
            vol_mult=float(vol_mult),
            trail_stop_pct=float(trail_pct) / 100.0,
        )

        st.caption(f"回測標的：{bt_target['code']} {bt_target['name']}（嚴格採用 T 日收盤訊號 → T+1 日開盤撮合，含 10% 漲跌停保護與稅費）")
        with st.container(horizontal=True):
            st.metric("總報酬率", f"{summary.total_return_pct:+.2f}%", border=True)
            st.metric("年化報酬 (CAGR)", f"{summary.cagr_pct:+.2f}%", border=True)
            st.metric("勝率", f"{summary.win_rate_pct:.1f}%", border=True)
            st.metric("最大回撤 (MDD)", f"{summary.max_drawdown_pct:.2f}%", border=True)
            st.metric("獲利因子 / 交易次數", f"{summary.profit_factor:.2f} / {summary.trade_count} 次", border=True)

        if not summary.equity_df.empty:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"data": ["帳戶淨值", "回撤%"]},
                    "dataset": {"source": summary.equity_df},
                    "xAxis": {"type": "category"},
                    "yAxis": [{"type": "value", "scale": True}, {"type": "value", "name": "回撤%"}],
                    "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                    "series": [
                        {"name": "帳戶淨值", "type": "line", "encode": {"x": "date", "y": "equity"}, "showSymbol": False},
                        {"name": "回撤%", "type": "line", "yAxisIndex": 1, "encode": {"x": "date", "y": "drawdown_pct"}, "showSymbol": False},
                    ],
                },
                height=320,
                alt=f"{bt_target['code']} 歷史回測權益曲線與回撤走勢",
            )

        if not summary.trades_df.empty:
            st.dataframe(summary.trades_df, hide_index=True, alt=f"{bt_target['code']} 回測逐筆交易明細")
        else:
            st.info("此期間內未觸發完整買賣交易。")
