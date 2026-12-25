"""Lightweight, fail-open live domain data feeds for recurring MiniBench topics.

Supports three public, no-API-key data sources:
  1. Weather: Open-Meteo Geocoding + 14-day Forecast API (global)
  2. Macro/Economic: FRED public CSV (fredgraph.csv)
  3. Markets/Prices: Yahoo Finance public chart API (stocks, ETFs, crypto, commodities, VIX, yields)

All requests use strict timeouts (8s) and fail open on any network/parse error.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
from typing import Any
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_S = 10
USER_AGENT = "Mozilla/5.0 (compatible; MetaculusForecastBot/1.0; +https://github.com/will-umeh/metaculus-bot)"
BOT_USER_AGENT = "MetaculusForecastBot/1.0 (+https://github.com/will-umeh/metaculus-bot)"

# ---------------------------------------------------------------------------
# 1. Weather (Open-Meteo)
# ---------------------------------------------------------------------------

_WEATHER_KEYWORDS = (
    "temperature",
    "rainfall",
    "precipitation",
    "snowfall",
    "snow",
    "wind speed",
    "windspeed",
    "weather",
    "celsius",
    "fahrenheit",
    "noaa",
    "national weather service",
    "open-meteo",
    "high temperature",
    "low temperature",
    "heatwave",
    "degrees f",
    "degrees c",
    "°f",
    "°c",
)

_CITY_PATTERNS = [
    re.compile(
        r"\b(?:in|at|for|near)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})(?:,\s*([A-Z]{2}|[A-Z][a-z]+))?"
    ),
    re.compile(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\s+(?:high|low|maximum|minimum|daily|average)?\s*(?:temperature|rainfall|precipitation|weather|snow)"
    ),
]

_CITY_STOPWORDS = {
    "The", "This", "That", "Will", "What", "When", "Where", "January", "February",
    "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday", "United", "National", "Weather", "Service", "Central",
    "Park", "Airport", "International", "Degrees", "Celsius", "Fahrenheit",
}


def detect_weather_location(text: str) -> str | None:
    lower = text.lower()
    if not any(kw in lower for kw in _WEATHER_KEYWORDS):
        return None
    for pattern in _CITY_PATTERNS:
        for match in pattern.finditer(text):
            city = match.group(1).strip()
            if city in _CITY_STOPWORDS or city.split()[0] in _CITY_STOPWORDS:
                continue
            if len(city) >= 3:
                return city
    return None


def fetch_weather_summary(location: str, timeout: int = REQUEST_TIMEOUT_S) -> str | None:
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if geo.status_code != 200:
            return None
        results = geo.json().get("results") or []
        if not results:
            return None
        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        name = place.get("name", location)
        country = place.get("country_code", "")

        fc = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,precipitation,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                "forecast_days": 14,
                "timezone": "auto",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if fc.status_code != 200:
            return None
        data = fc.json()
        cur = data.get("current") or {}
        daily = data.get("daily") or {}
        dates = daily.get("time") or []
        tmax = daily.get("temperature_2m_max") or []
        tmin = daily.get("temperature_2m_min") or []
        precip = daily.get("precipitation_sum") or []

        lines = [f"### Weather Forecast (Open-Meteo): {name}, {country} ({lat:.2f}, {lon:.2f})"]
        if cur.get("temperature_2m") is not None:
            c = cur["temperature_2m"]
            f = c * 9 / 5 + 32
            lines.append(
                f"Current ({cur.get('time', 'now')}): {c:.1f}°C ({f:.1f}°F), "
                f"precip {cur.get('precipitation', 0)} mm, wind {cur.get('wind_speed_10m', 0)} km/h"
            )
        for d, hi, lo, pr in zip(dates[:14], tmax[:14], tmin[:14], precip[:14]):
            if hi is None or lo is None:
                continue
            hi_f = hi * 9 / 5 + 32
            lo_f = lo * 9 / 5 + 32
            lines.append(
                f"  {d}: max {hi:.1f}°C ({hi_f:.1f}°F), min {lo:.1f}°C ({lo_f:.1f}°F), precip {pr or 0:.1f} mm"
            )
        return "\n".join(lines)
    except Exception as e:
        logger.info("Open-Meteo fetch failed for %s: %s", location, e)
        return None


# ---------------------------------------------------------------------------
# 2. Macro / Economic (FRED public CSV)
# ---------------------------------------------------------------------------

_FRED_URL_RE = re.compile(r"fred\.stlouisfed\.org/series/([A-Za-z0-9_]+)", re.IGNORECASE)

_FRED_KEYWORD_MAP: list[tuple[tuple[str, ...], str, str]] = [
    (("consumer price index", "us cpi", "cpi-u", "cpiaucsl"), "CPIAUCSL", "US CPI (All Urban)"),
    (("unemployment rate", "unrate"), "UNRATE", "US Unemployment Rate (%)"),
    (("federal funds", "fed funds", "fomc rate"), "DFF", "Effective Federal Funds Rate (%)"),
    (("10-year treasury", "10 year treasury", "10-year yield", "dgs10"), "DGS10", "10-Year Treasury Yield (%)"),
    (("2-year treasury", "2 year treasury", "2-year yield", "dgs2"), "DGS2", "2-Year Treasury Yield (%)"),
    (("high-yield", "high yield", "hy spread", "bamlh0a0hym2"), "BAMLH0A0HYM2", "ICE BofA US High Yield OAS (%)"),
    (("pce price", "pce inflation", "pcepi"), "PCEPI", "US PCE Price Index"),
    (("30-year fixed", "mortgage rate", "mortgage30us"), "MORTGAGE30US", "US 30-Year Fixed Mortgage Rate (%)"),
    (("nonfarm payroll", "non-farm payroll", "payems"), "PAYEMS", "US Nonfarm Payrolls (Thousands)"),
    (("initial jobless", "initial claims", "icsa"), "ICSA", "US Initial Jobless Claims"),
    (("us gdp", "gross domestic product"), "GDP", "US Nominal GDP (Billions USD)"),
]


def detect_fred_series(text: str, max_series: int = 3) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    for m in _FRED_URL_RE.finditer(text):
        sid = m.group(1).upper()
        if sid not in seen:
            seen.add(sid)
            found.append((sid, f"FRED {sid}"))

    lower = text.lower()
    for keywords, sid, label in _FRED_KEYWORD_MAP:
        if sid in seen:
            continue
        if any(kw in lower for kw in keywords):
            seen.add(sid)
            found.append((sid, label))
            if len(found) >= max_series:
                break

    return found[:max_series]


def fetch_fred_series(series_id: str, label: str = "", timeout: int = REQUEST_TIMEOUT_S) -> str | None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={quote(series_id)}&cosd=2024-01-01"
    try:
        resp = requests.get(url, headers={"User-Agent": BOT_USER_AGENT}, timeout=timeout)
        if resp.status_code != 200 or "," not in resp.text:
            return None
        rows: list[tuple[str, float]] = []
        reader = csv.reader(io.StringIO(resp.text))
        next(reader, None)  # header
        for row in reader:
            if len(row) < 2 or not row[1] or row[1] == ".":
                continue
            try:
                rows.append((row[0], float(row[1])))
            except ValueError:
                continue
        if not rows:
            return None
        recent = rows[-10:]
        latest_date, latest_val = recent[-1]
        prev_date, prev_val = recent[-2] if len(recent) >= 2 else (latest_date, latest_val)
        delta = latest_val - prev_val
        title = label or f"FRED {series_id}"
        tail_str = ", ".join(f"{d}: {v:g}" for d, v in recent[-6:])
        return (
            f"### {title} (FRED: {series_id})\n"
            f"Latest ({latest_date}): {latest_val:g} (change vs {prev_date}: {delta:+g})\n"
            f"Recent observations: {tail_str}"
        )
    except Exception as e:
        logger.info("FRED fetch failed for %s: %s", series_id, e)
        return None


# ---------------------------------------------------------------------------
# 3. Markets / Prices (Yahoo Finance public chart API)
# ---------------------------------------------------------------------------

_YAHOO_URL_RE = re.compile(r"finance\.yahoo\.com/quote/([A-Za-z0-9^=%._-]+)", re.IGNORECASE)
_DOLLAR_TICKER_RE = re.compile(r"\$([A-Z]{1,5})\b")

_MARKET_KEYWORD_MAP: list[tuple[tuple[str, ...], str, str]] = [
    (("s&p 500", "s&p500", "sp500", "^gspc"), "^GSPC", "S&P 500"),
    (("nasdaq-100", "nasdaq 100", "^ndx"), "^NDX", "Nasdaq-100"),
    (("nasdaq composite", "^ixic"), "^IXIC", "Nasdaq Composite"),
    (("dow jones", "djia", "^dji"), "^DJI", "Dow Jones"),
    (("vix", "volatility index", "^vix"), "^VIX", "CBOE VIX"),
    (("10-year treasury", "10-year yield", "^tnx"), "^TNX", "US 10Y Yield Index (x10)"),
    (("bitcoin", "btc-usd", "btc price"), "BTC-USD", "Bitcoin (USD)"),
    (("ethereum", "eth-usd", "eth price"), "ETH-USD", "Ethereum (USD)"),
    (("solana", "sol-usd"), "SOL-USD", "Solana (USD)"),
    (("gold price", "gold futures", "xau", "gc=f", "gold vs"), "GC=F", "Gold Futures (USD/oz)"),
    (("crude oil", "wti", "cl=f", "oil price"), "CL=F", "WTI Crude Oil Futures"),
    (("brent", "bz=f"), "BZ=F", "Brent Crude Oil Futures"),
    (("nvidia",), "NVDA", "NVIDIA (NVDA)"),
    (("microsoft",), "MSFT", "Microsoft (MSFT)"),
    (("apple",), "AAPL", "Apple (AAPL)"),
    (("amazon",), "AMZN", "Amazon (AMZN)"),
    (("alphabet", "google stock"), "GOOGL", "Alphabet (GOOGL)"),
    (("tesla",), "TSLA", "Tesla (TSLA)"),
    (("meta platforms", "meta stock"), "META", "Meta (META)"),
]


def detect_market_tickers(text: str, max_tickers: int = 4) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    for m in _YAHOO_URL_RE.finditer(text):
        ticker = m.group(1).upper().replace("%5E", "^")
        if ticker not in seen:
            seen.add(ticker)
            found.append((ticker, ticker))

    for m in _DOLLAR_TICKER_RE.finditer(text):
        ticker = m.group(1).upper()
        if ticker not in seen and ticker not in {"USD", "EUR", "GBP", "CAD", "AUD", "JPY"}:
            seen.add(ticker)
            found.append((ticker, ticker))

    lower = text.lower()
    # Only trigger broad company names like "apple" if finance/market context is present.
    has_market_context = any(
        w in lower
        for w in (
            "stock", "share", "price", "market", "close", "closing", "return",
            "outperform", "s&p", "nasdaq", "vix", "yield", "bitcoin", "crypto",
            "futures", "index", "etf", "yahoo finance", "ticker", "usd", "barrel", "ounce",
        )
    )
    for keywords, ticker, label in _MARKET_KEYWORD_MAP:
        if ticker in seen:
            continue
        if ticker in {"AAPL", "AMZN", "META", "MSFT", "NVDA", "GOOGL", "TSLA"} and not has_market_context:
            continue
        if any(kw in lower for kw in keywords):
            seen.add(ticker)
            found.append((ticker, label))
            if len(found) >= max_tickers:
                break

    return found[:max_tickers]


def fetch_yahoo_ticker(ticker: str, label: str = "", timeout: int = REQUEST_TIMEOUT_S) -> str | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker, safe='')}"
    try:
        resp = requests.get(
            url,
            params={"range": "1mo", "interval": "1d"},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        results = (resp.json().get("chart") or {}).get("result") or []
        if not results:
            return None
        res = results[0]
        meta: dict[str, Any] = res.get("meta") or {}
        closes_raw = (((res.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
        closes = [float(c) for c in closes_raw if c is not None]
        price = meta.get("regularMarketPrice")
        if price is None and closes:
            price = closes[-1]
        if price is None:
            return None
        price = float(price)

        parts = [f"Latest: {price:.4g} {meta.get('currency', '')}".strip()]
        if len(closes) >= 2 and closes[-2] > 0:
            chg_1d = (price - closes[-2]) / closes[-2] * 100
            parts.append(f"1d: {chg_1d:+.2f}%")
        if len(closes) >= 6 and closes[-6] > 0:
            chg_5d = (price - closes[-6]) / closes[-6] * 100
            parts.append(f"5d: {chg_5d:+.2f}%")
        if len(closes) >= 2 and closes[0] > 0:
            chg_1m = (price - closes[0]) / closes[0] * 100
            parts.append(f"1mo: {chg_1m:+.2f}%")
            parts.append(f"1mo range: {min(closes):.4g}–{max(closes):.4g}")
            # Daily realized volatility over the last month.
            log_rets = [
                math.log(closes[i] / closes[i - 1])
                for i in range(1, len(closes))
                if closes[i] > 0 and closes[i - 1] > 0
            ]
            if len(log_rets) >= 5:
                mean_r = sum(log_rets) / len(log_rets)
                var = sum((r - mean_r) ** 2 for r in log_rets) / (len(log_rets) - 1)
                daily_vol_pct = math.sqrt(var) * 100
                parts.append(f"daily vol: {daily_vol_pct:.2f}%")

        title = label or ticker
        return f"### {title} (Yahoo Finance: {ticker})\n" + " | ".join(parts)
    except Exception as e:
        logger.info("Yahoo Finance fetch failed for %s: %s", ticker, e)
        return None


# ---------------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------------

def fetch_live_domain_data_for_texts(
    question_text: str = "",
    resolution_criteria: str = "",
    fine_print: str = "",
    background_info: str = "",
) -> str:
    combined = "\n".join(
        t for t in (question_text, resolution_criteria, fine_print, background_info) if t
    )
    if not combined.strip():
        return ""

    sections: list[str] = []

    # 1. Weather
    city = detect_weather_location(combined)
    if city:
        w = fetch_weather_summary(city)
        if w:
            sections.append(w)

    # 2. Macro / FRED
    for sid, label in detect_fred_series(combined):
        f = fetch_fred_series(sid, label)
        if f:
            sections.append(f)

    # 3. Markets / Yahoo Finance
    for ticker, label in detect_market_tickers(combined):
        y = fetch_yahoo_ticker(ticker, label)
        if y:
            sections.append(y)

    if not sections:
        return ""
    return "## Live Domain Data Feeds (Fetched Live)\n\n" + "\n\n".join(sections)


def fetch_live_domain_data(question) -> str:
    """Convenience wrapper taking a MetaculusQuestion-like object."""
    try:
        return fetch_live_domain_data_for_texts(
            question_text=getattr(question, "question_text", "") or "",
            resolution_criteria=getattr(question, "resolution_criteria", "") or "",
            fine_print=getattr(question, "fine_print", "") or "",
            background_info=getattr(question, "background_info", "") or "",
        )
    except Exception as e:
        logger.warning("Live domain data fetch failed unexpectedly: %s", e)
        return ""
