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
    fetch_taiex_summary,
    fetch_tw_universe,
)
from news_analyzer import get_asset_news_report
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


@st.cache_data(ttl=300, show_spinner=False)
def get_taiex_banner() -> dict | None:
    return fetch_taiex_summary(cache_db)


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_news(code: str, name: str, ticker: str) -> dict:
    return get_asset_news_report(code, name, ticker)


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
        get_taiex_banner.clear()
        get_cached_news.clear()
        fetch_tw_universe(cache_db, force_refresh=True)
        st.rerun()
    st.caption("僅供量化研究與系統開發驗證，不構成任何投資建議。")

universe = get_universe()
nav_cache = fetch_etf_nav_map()
taiex = get_taiex_banner()

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("台股全市場量化區間與回測系統", anchor=False)
    with st.popover("白話小教室", icon=":material/help:"):
        st.markdown(
            "- **賺賠比**：預估可賺的空間 ÷ 跌破停損會賠的距離，**大於 1.5** 比較划算。\n"
            "- **ETF 折溢價**：買價跟真實淨值的差距，溢價過高代表買貴了，先等它降溫。\n"
            "- **MDD (最大回撤)**：歷史回測中從最高點跌到最低點的最大虧損幅度。\n"
            "- **無未來函數回測**：嚴格模擬「今天收盤看到訊號 → 明天開盤才買賣」，絕不偷看未來價格。"
        )

if taiex:
    kd_txt = f"9日 K={taiex['k9']} / D={taiex['d9']}"
    if taiex["is_bull"]:
        st.success(
            f"加權指數 {taiex['close']:,.2f} 點（站上月線 {taiex['ma20']:,.2f}，{kd_txt}）— 大盤偏多，可依各股區間積極操作",
            icon=":material/trending_up:",
        )
    else:
        st.warning(
            f"加權指數 {taiex['close']:,.2f} 點（低於月線 {taiex['ma20']:,.2f}，{kd_txt}）— 大盤偏防禦，建議縮減部位、嚴守停損",
            icon=":material/shield:",
        )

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
        q_diag = st.text_input(
            "輸入台股代號或名稱（支援網址 ?diag_query=代號 分享）",
            value="2330",
            placeholder="例如：2330、台積電、00685L、00878、6488",
            key="diag_query",
            bind="query-params",
        )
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

            news_report = get_cached_news(target["code"], target["name"], target["ticker"])
            if res["sig_range_buy"] and news_report["is_bearish_warning"]:
                st.error(
                    f"技術面雖已進入便宜買區，但近即時新聞情緒偏空（綜合分數 {news_report['combined_score']:+d}），建議先等止跌訊號出現再分批進場，避免接刀！",
                    title="防接刀風險提醒",
                    icon=":material/warning:",
                )
            elif news_report["overall_level"] == "positive":
                st.success(
                    f"新聞面判讀：**{news_report['overall_label']}**（國內 {news_report['tw_score']:+d} ／ 國際 {news_report['intl_score']:+d}）",
                    icon=":material/newspaper:",
                )
            elif news_report["overall_level"] == "negative":
                st.warning(
                    f"新聞面判讀：**{news_report['overall_label']}**（國內 {news_report['tw_score']:+d} ／ 國際 {news_report['intl_score']:+d}），操作宜偏保守",
                    icon=":material/newspaper:",
                )
            else:
                st.info(
                    f"新聞面判讀：**{news_report['overall_label']}**（國內 {news_report['tw_score']:+d} ／ 國際 {news_report['intl_score']:+d}）",
                    icon=":material/newspaper:",
                )

            with st.expander("國內外即時財經新聞與情緒判讀", icon=":material/newspaper:"):
                col_tw, col_intl = st.columns(2)
                with col_tw:
                    st.markdown("**國內相關新聞**")
                    if news_report["tw_news"]:
                        df_tw_news = pd.DataFrame(news_report["tw_news"])[["情緒", "published", "source", "title", "link"]]
                        st.dataframe(
                            df_tw_news,
                            hide_index=True,
                            column_config={
                                "published": "時間",
                                "source": "來源",
                                "title": "新聞標題",
                                "link": st.column_config.LinkColumn("連結", display_text="閱讀"),
                            },
                            alt=f"{res['title']} 國內相關財經新聞",
                        )
                    else:
                        st.caption("暫無相關國內新聞")
                with col_intl:
                    st.markdown("**國際美股與總經新聞**")
                    if news_report["intl_news"]:
                        df_intl_news = pd.DataFrame(news_report["intl_news"])[["情緒", "published", "source", "title", "link"]]
                        st.dataframe(
                            df_intl_news,
                            hide_index=True,
                            column_config={
                                "published": "時間",
                                "source": "來源",
                                "title": "新聞標題",
                                "link": st.column_config.LinkColumn("連結", display_text="閱讀"),
                            },
                            alt=f"{res['title']} 國際美股與總經新聞",
                        )
                    else:
                        st.caption("暫無相關國際新聞")

            with st.expander("買幾張才不會賠過頭？（以損定量試算）", icon=":material/calculate:"):
                with st.container(horizontal=True, vertical_alignment="bottom"):
                    total_fund = st.number_input("可用總資金 (元)", min_value=10_000, max_value=100_000_000, value=500_000, step=50_000, key="ps_fund")
                    max_risk_pct = st.number_input("單筆最大可接受虧損 (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5, key="ps_risk")
                risk_budget = total_fund * (max_risk_pct / 100.0)
                buy_mid = float(res["buy_range"].split("～")[1].strip())
                sl_val = float(res["stop_loss"])
                per_share_risk = max(0.01, buy_mid - sl_val)
                max_shares = int(risk_budget // per_share_risk)
                aff_shares = int(total_fund // max(buy_mid, 0.01))
                rec_shares = min(max_shares, aff_shares)
                rec_lots = rec_shares // 1000
                st.info(
                    f"若以買進區上緣 **{buy_mid:.2f} 元** 進場、跌破 **{sl_val:.2f} 元** 停損（每股風險 {per_share_risk:.2f} 元），"
                    f"在單筆虧損上限 **NT$ {round(risk_budget):,}** 下：建議最多買進 **{rec_lots} 張**（約 **{rec_shares:,} 股**，需資金 NT$ {round(rec_shares * buy_mid):,} 元）。"
                )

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
        bt_view = st.segmented_control(
            "檢視方式",
            ["單一策略詳細", "雙策略 A vs B 並排 PK"],
            default="雙策略 A vs B 並排 PK",
            required=True,
            key="bt_view",
        )
        bt_mode = st.segmented_control(
            "單一策略模式",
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
        st.caption(f"回測標的：{bt_target['code']} {bt_target['name']}（嚴格採用 T 日收盤訊號 → T+1 日開盤撮合，含 10% 漲跌停保護與稅費）")

        if bt_view == "雙策略 A vs B 並排 PK":
            sum_a = run_backtest(
                df_bt, bt_target["code"], bt_target["name"], strategy_mode="A: 區間＋趨勢組合",
                initial_capital=float(init_cap), fee_discount=float(fee_discount), min_fee=float(min_fee),
            )
            sum_b = run_backtest(
                df_bt, bt_target["code"], bt_target["name"], strategy_mode="B: 突破動能策略",
                initial_capital=float(init_cap), fee_discount=float(fee_discount), min_fee=float(min_fee),
                vol_mult=float(vol_mult), trail_stop_pct=float(trail_pct) / 100.0,
            )
            pk_df = pd.DataFrame(
                [
                    {
                        "策略方案": "模式 A：區間＋趨勢組合",
                        "總報酬率%": sum_a.total_return_pct,
                        "年化報酬%": sum_a.cagr_pct,
                        "勝率%": sum_a.win_rate_pct,
                        "最大回撤(MDD)%": sum_a.max_drawdown_pct,
                        "獲利因子": sum_a.profit_factor,
                        "交易次數": sum_a.trade_count,
                    },
                    {
                        "策略方案": "模式 B：突破動能策略",
                        "總報酬率%": sum_b.total_return_pct,
                        "年化報酬%": sum_b.cagr_pct,
                        "勝率%": sum_b.win_rate_pct,
                        "最大回撤(MDD)%": sum_b.max_drawdown_pct,
                        "獲利因子": sum_b.profit_factor,
                        "交易次數": sum_b.trade_count,
                    },
                    {
                        "策略方案": "基準：買進持有不動 (Buy & Hold)",
                        "總報酬率%": sum_a.buy_hold_return_pct,
                        "年化報酬%": None,
                        "勝率%": None,
                        "最大回撤(MDD)%": sum_a.buy_hold_mdd_pct,
                        "獲利因子": None,
                        "交易次數": 1,
                    },
                ]
            )
            st.dataframe(pk_df, hide_index=True, alt=f"{bt_target['code']} 雙策略與買進持有績效比較表")

            if not sum_a.equity_df.empty and not sum_b.equity_df.empty:
                merged_eq = pd.DataFrame(
                    {
                        "date": sum_a.equity_df["date"],
                        "策略A淨值": sum_a.equity_df["equity"],
                        "策略B淨值": sum_b.equity_df["equity"],
                        "買進持有淨值": sum_a.equity_df["buy_hold_equity"],
                    }
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"data": ["策略A淨值", "策略B淨值", "買進持有淨值"]},
                        "dataset": {"source": merged_eq},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "scale": True},
                        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                        "series": [
                            {"name": "策略A淨值", "type": "line", "encode": {"x": "date", "y": "策略A淨值"}, "showSymbol": False},
                            {"name": "策略B淨值", "type": "line", "encode": {"x": "date", "y": "策略B淨值"}, "showSymbol": False},
                            {"name": "買進持有淨值", "type": "line", "encode": {"x": "date", "y": "買進持有淨值"}, "showSymbol": False, "lineStyle": {"type": "dashed"}},
                        ],
                    },
                    height=340,
                    alt=f"{bt_target['code']} 策略A、策略B與買進持有淨值比較曲線",
                )
        else:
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

            with st.container(horizontal=True):
                st.metric("總報酬率", f"{summary.total_return_pct:+.2f}%", delta=f"vs 死抱 {summary.total_return_pct - summary.buy_hold_return_pct:+.2f}%", border=True)
                st.metric("同期買進持有", f"{summary.buy_hold_return_pct:+.2f}%", border=True)
                st.metric("勝率", f"{summary.win_rate_pct:.1f}%", border=True)
                st.metric("最大回撤 (MDD)", f"{summary.max_drawdown_pct:.2f}%", border=True)
                st.metric("獲利因子 / 交易次數", f"{summary.profit_factor:.2f} / {summary.trade_count} 次", border=True)

            if not summary.equity_df.empty:
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"data": ["策略淨值", "買進持有淨值", "回撤%"]},
                        "dataset": {"source": summary.equity_df},
                        "xAxis": {"type": "category"},
                        "yAxis": [{"type": "value", "scale": True}, {"type": "value", "name": "回撤%"}],
                        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                        "series": [
                            {"name": "策略淨值", "type": "line", "encode": {"x": "date", "y": "equity"}, "showSymbol": False},
                            {"name": "買進持有淨值", "type": "line", "encode": {"x": "date", "y": "buy_hold_equity"}, "showSymbol": False, "lineStyle": {"type": "dashed"}},
                            {"name": "回撤%", "type": "line", "yAxisIndex": 1, "encode": {"x": "date", "y": "drawdown_pct"}, "showSymbol": False},
                        ],
                    },
                    height=320,
                    alt=f"{bt_target['code']} 歷史回測權益曲線與買進持有對照",
                )

            if not summary.trades_df.empty:
                st.dataframe(summary.trades_df, hide_index=True, alt=f"{bt_target['code']} 回測逐筆交易明細")
            else:
                st.info("此期間內未觸發完整買賣交易。")
