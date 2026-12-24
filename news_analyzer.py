from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import requests
import urllib3
import yfinance as yf

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

POS_KEYWORDS = (
    "優於預期", "創高", "大漲", "調升", "買超", "受惠", "成長", "降息", "強勁",
    "樂觀", "突破", "獲利", "訂單", "擴產", "看好", "反彈", "回溫",
    "surge", "beat", "upgrade", "rally", "bullish", "record", "growth", "rate cut", "soar", "strong",
)
NEG_KEYWORDS = (
    "下修", "重挫", "大跌", "虧損", "衰退", "關稅", "處置", "賣超", "利空",
    "警告", "違約", "鷹派", "升息", "裁員", "減資", "縮水", "崩", "承壓", "看淡",
    "plunge", "miss", "downgrade", "tariff", "recession", "selloff", "bearish", "hawkish", "warning", "slump",
)


def _format_pub_date(raw_date: str) -> str:
    if not raw_date:
        return ""
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%m/%d %H:%M")
    except Exception:
        return raw_date[:16]


def fetch_google_news_rss(
    query: str,
    hl: str = "zh-TW",
    gl: str = "TW",
    ceid: str = "TW:zh-Hant",
    limit: int = 8,
) -> list[dict]:
    """透過 Google News RSS 抓取即時新聞標題與來源（免 API Key）"""
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl={hl}&gl={gl}&ceid={ceid}"
    items: list[dict] = []
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6, verify=False)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for item in root.findall("./channel/item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = _format_pub_date((item.findtext("pubDate") or "").strip())
            source_el = item.find("source")
            source = (source_el.text or "").strip() if source_el is not None and source_el.text else "Google 新聞"
            if title:
                items.append(
                    {
                        "title": title,
                        "link": link,
                        "published": pub_date,
                        "source": source,
                    }
                )
    except Exception:
        pass
    return items


def fetch_yfinance_news(ticker: str, limit: int = 6) -> list[dict]:
    """從 Yahoo Finance 抓取美股／全球指數相關英文財經新聞"""
    items: list[dict] = []
    try:
        raw_news = yf.Ticker(ticker).news or []
        for entry in raw_news[:limit]:
            if not isinstance(entry, dict):
                continue
            content = entry.get("content") if isinstance(entry.get("content"), dict) else None
            if content:
                title = str(content.get("title") or "").strip()
                pub_raw = str(content.get("pubDate") or "")
                pub_str = pub_raw[:16].replace("T", " ") if pub_raw else ""
                provider = content.get("provider") or {}
                source = str(provider.get("displayName") or "Yahoo Finance").strip()
                canon = content.get("canonicalUrl") or {}
                link = str(canon.get("url") or "").strip()
            else:
                title = str(entry.get("title") or "").strip()
                ts = entry.get("providerPublishTime")
                pub_str = datetime.fromtimestamp(ts).strftime("%m/%d %H:%M") if ts else ""
                source = str(entry.get("publisher") or "Yahoo Finance").strip()
                link = str(entry.get("link") or "").strip()

            if title:
                items.append(
                    {
                        "title": title,
                        "link": link,
                        "published": pub_str,
                        "source": source,
                    }
                )
    except Exception:
        pass
    return items


def score_news_sentiment(items: list[dict]) -> dict:
    """依中英文關鍵字統計新聞情緒分數"""
    pos_hits = 0
    neg_hits = 0
    tagged_items: list[dict] = []

    for item in items:
        title_lower = item["title"].lower()
        p_cnt = sum(1 for kw in POS_KEYWORDS if kw in title_lower)
        n_cnt = sum(1 for kw in NEG_KEYWORDS if kw in title_lower)
        pos_hits += p_cnt
        neg_hits += n_cnt

        if p_cnt > n_cnt:
            tag = "🟢 偏多"
        elif n_cnt > p_cnt:
            tag = "🔴 偏空"
        else:
            tag = "⚪ 中性"

        tagged_items.append({**item, "情緒": tag})

    score = pos_hits - neg_hits
    if score >= 2:
        label = "偏多樂觀"
        level = "positive"
    elif score <= -2:
        label = "偏空警戒"
        level = "negative"
    else:
        label = "中性震盪"
        level = "neutral"

    return {
        "score": score,
        "pos_hits": pos_hits,
        "neg_hits": neg_hits,
        "label": label,
        "level": level,
        "is_bearish_warning": score <= -2,
        "items": tagged_items,
    }


def get_asset_news_report(code: str, name: str, ticker: str) -> dict:
    """整合單一標的之國內外即時新聞與情緒風控結果"""
    tw_query = f"{name} 台股" if name and name != code else f"{code} 台股"
    tw_news = fetch_google_news_rss(tw_query, hl="zh-TW", gl="TW", ceid="TW:zh-Hant", limit=8)

    # 依標的屬性挑選關聯度最高的國際指標新聞
    if "債" in name or code.endswith("B"):
        intl_ticker = "TLT"
        intl_query = "US Treasury yield Federal Reserve"
    elif any(k in name for k in ("台積", "半導體", "聯發", "鴻海", "台灣50", "加權", "正2")):
        intl_ticker = "^SOX"
        intl_query = "semiconductor AI Fed stock market"
    else:
        intl_ticker = "^GSPC"
        intl_query = "US stock market Federal Reserve economy"

    intl_news = fetch_yfinance_news(intl_ticker, limit=5)
    if not intl_news:
        intl_news = fetch_google_news_rss(intl_query, hl="en-US", gl="US", ceid="US:en", limit=5)

    # 若本身查的是個股，也補查該檔在 Yahoo Finance 的英文新聞（如有）
    if ticker.endswith((".TW", ".TWO")) and code == "2330":
        tsm_news = fetch_yfinance_news("TSM", limit=3)
        intl_news = tsm_news + intl_news

    tw_sent = score_news_sentiment(tw_news)
    intl_sent = score_news_sentiment(intl_news)
    combined_score = tw_sent["score"] + intl_sent["score"]

    if combined_score >= 2:
        overall_label = "國內外消息偏多"
        overall_level = "positive"
    elif combined_score <= -2:
        overall_label = "國內外消息偏空警戒"
        overall_level = "negative"
    else:
        overall_label = "消息面中性平穩"
        overall_level = "neutral"

    return {
        "tw_news": tw_sent["items"],
        "intl_news": intl_sent["items"],
        "tw_score": tw_sent["score"],
        "intl_score": intl_sent["score"],
        "combined_score": combined_score,
        "overall_label": overall_label,
        "overall_level": overall_level,
        "is_bearish_warning": combined_score <= -2,
    }
