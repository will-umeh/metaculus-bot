"""Read-only public prediction-market odds matcher (Polymarket, Manifold, Kalshi).

Queries public read-only APIs for active markets matching a Metaculus question,
keeps only high-relevance matches, and formats them as one reference signal for
the forecasters. Never creates markets or places trades. Always fails open.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_S = 8
USER_AGENT = "Mozilla/5.0 (compatible; MetaculusForecastBot/1.0; +https://github.com/will-umeh/metaculus-bot)"

MIN_RELEVANCE_SCORE = 0.42
MAX_MATCHES = 5

_STOPWORDS = {
    "will", "what", "when", "where", "which", "who", "how", "does", "did", "are", "was",
    "were", "been", "being", "have", "has", "had", "the", "and", "for", "with", "from",
    "that", "this", "these", "those", "into", "onto", "over", "under", "about", "above",
    "below", "between", "before", "after", "during", "through", "than", "then", "there",
    "their", "they", "them", "its", "your", "our", "any", "all", "more", "most", "less",
    "least", "higher", "lower", "greater", "fewer", "reach", "exceed", "become", "win",
    "end", "year", "month", "week", "day", "date", "time", "price", "value", "number",
    "total", "percent", "percentage", "rate", "level", "index", "market", "close",
    "closing", "resolve", "question", "yes", "no", "true", "false", "not", "by", "on",
    "in", "at", "of", "to", "as", "is", "be", "or", "an", "a",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class MarketMatch:
    platform: str
    title: str
    probability_summary: str
    volume_str: str
    relevance: float
    url: str = ""


def extract_keywords(text: str, max_tokens: int = 8) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    seen: set[str] = set()
    kept: list[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            kept.append(tok)
        if len(kept) >= max_tokens:
            break
    return kept


def compute_relevance(question_text: str, candidate_title: str) -> float:
    """Weighted token-overlap score in [0, 1] favoring distinctive entities and years."""
    q_tokens = set(extract_keywords(question_text, max_tokens=16))
    c_tokens = set(extract_keywords(candidate_title, max_tokens=16))
    if not q_tokens or not c_tokens:
        return 0.0
    overlap = q_tokens & c_tokens
    if not overlap:
        return 0.0
    # Require at least 2 overlapping non-stopword tokens unless question itself has only 1.
    if len(q_tokens) >= 2 and len(overlap) < 2:
        return 0.0
    # Penalize conflicting 4-digit years (e.g., 2025 vs 2027).
    q_years = {t for t in q_tokens if len(t) == 4 and t.startswith("20")}
    c_years = {t for t in c_tokens if len(t) == 4 and t.startswith("20")}
    if q_years and c_years and not (q_years & c_years):
        return 0.0

    # F1-like harmonic mean of recall on question tokens and precision on candidate tokens.
    recall = len(overlap) / len(q_tokens)
    precision = len(overlap) / len(c_tokens)
    score = 2 * recall * precision / (recall + precision)
    return round(score, 3)


def _format_volume(vol: float | None, prefix: str = "$") -> str:
    if vol is None or vol <= 0:
        return "n/a"
    if vol >= 1_000_000:
        return f"{prefix}{vol / 1_000_000:.1f}M"
    if vol >= 1_000:
        return f"{prefix}{vol / 1_000:.1f}k"
    return f"{prefix}{vol:.0f}"


def search_polymarket(query: str, question_text: str, timeout: int = REQUEST_TIMEOUT_S) -> list[MarketMatch]:
    matches: list[MarketMatch] = []
    try:
        resp = requests.get(
            "https://gamma-api.polymarket.com/public-search",
            params={"q": query, "events_status": "active", "limit_per_type": 8},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        for ev in data.get("events") or []:
            if ev.get("closed"):
                continue
            ev_slug = ev.get("slug") or ""
            for mkt in ev.get("markets") or []:
                if mkt.get("closed") or not mkt.get("active", True):
                    continue
                title = (mkt.get("question") or ev.get("title") or "").strip()
                if not title:
                    continue
                rel = compute_relevance(question_text, title)
                if rel < MIN_RELEVANCE_SCORE:
                    continue
                outcomes = mkt.get("outcomes")
                prices = mkt.get("outcomePrices")
                if isinstance(outcomes, str):
                    try:
                        outcomes = json.loads(outcomes)
                    except Exception:
                        outcomes = []
                if isinstance(prices, str):
                    try:
                        prices = json.loads(prices)
                    except Exception:
                        prices = []
                if not outcomes or not prices or len(outcomes) != len(prices):
                    continue
                pairs = []
                for o, p in zip(outcomes, prices):
                    try:
                        pairs.append(f"{o}: {float(p) * 100:.1f}%")
                    except (TypeError, ValueError):
                        continue
                if not pairs:
                    continue
                vol = mkt.get("volumeNum") or ev.get("volume")
                try:
                    vol_f = float(vol) if vol is not None else None
                except (TypeError, ValueError):
                    vol_f = None
                matches.append(
                    MarketMatch(
                        platform="Polymarket",
                        title=title,
                        probability_summary=", ".join(pairs[:4]),
                        volume_str=_format_volume(vol_f, "$"),
                        relevance=rel,
                        url=f"https://polymarket.com/event/{ev_slug}" if ev_slug else "",
                    )
                )
    except Exception as e:
        logger.info("Polymarket search failed: %s", e)
    return matches


def search_manifold(query: str, question_text: str, timeout: int = REQUEST_TIMEOUT_S) -> list[MarketMatch]:
    matches: list[MarketMatch] = []
    try:
        resp = requests.get(
            "https://api.manifold.markets/v0/search-markets",
            params={"term": query, "filter": "open", "sort": "liquidity", "limit": 10},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return []
        for mkt in resp.json() or []:
            if mkt.get("isResolved"):
                continue
            title = (mkt.get("question") or "").strip()
            if not title:
                continue
            rel = compute_relevance(question_text, title)
            if rel < MIN_RELEVANCE_SCORE:
                continue
            prob = mkt.get("probability")
            if prob is None:
                continue
            try:
                prob_str = f"Yes: {float(prob) * 100:.1f}%"
            except (TypeError, ValueError):
                continue
            vol = mkt.get("volume")
            try:
                vol_f = float(vol) if vol is not None else None
            except (TypeError, ValueError):
                vol_f = None
            matches.append(
                MarketMatch(
                    platform="Manifold",
                    title=title,
                    probability_summary=prob_str,
                    volume_str=_format_volume(vol_f, "M$"),
                    relevance=rel,
                    url=mkt.get("url") or "",
                )
            )
    except Exception as e:
        logger.info("Manifold search failed: %s", e)
    return matches


def search_kalshi(question_text: str, timeout: int = REQUEST_TIMEOUT_S) -> list[MarketMatch]:
    """Query Kalshi public open events/markets and match locally by title relevance."""
    matches: list[MarketMatch] = []
    try:
        resp = requests.get(
            "https://api.elections.kalshi.com/trade-api/v2/events",
            params={"status": "open", "with_nested_markets": "true", "limit": 100},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return []
        for ev in resp.json().get("events") or []:
            ev_title = (ev.get("title") or "").strip()
            for mkt in ev.get("markets") or []:
                title = (mkt.get("title") or ev_title).strip()
                if not title:
                    continue
                rel = compute_relevance(question_text, title)
                if rel < MIN_RELEVANCE_SCORE:
                    continue
                prob = _extract_kalshi_prob(mkt)
                if prob is None:
                    continue
                vol = mkt.get("volume")
                try:
                    vol_f = float(vol) if vol is not None else None
                except (TypeError, ValueError):
                    vol_f = None
                matches.append(
                    MarketMatch(
                        platform="Kalshi",
                        title=title,
                        probability_summary=f"Yes: {prob * 100:.1f}%",
                        volume_str=_format_volume(vol_f, ""),
                        relevance=rel,
                        url="",
                    )
                )
    except Exception as e:
        logger.info("Kalshi search failed: %s", e)
    return matches


def _extract_kalshi_prob(mkt: dict[str, Any]) -> float | None:
    # Support both dollar-denominated fields (0..1) and cent fields (0..100).
    for bid_k, ask_k, scale in (
        ("yes_bid_dollars", "yes_ask_dollars", 1.0),
        ("yes_bid", "yes_ask", 100.0),
    ):
        bid = mkt.get(bid_k)
        ask = mkt.get(ask_k)
        if bid is not None and ask is not None:
            try:
                b, a = float(bid) / scale, float(ask) / scale
                if 0.0 <= b <= 1.0 and 0.0 <= a <= 1.0 and (b > 0 or a < 1):
                    return (b + a) / 2.0
            except (TypeError, ValueError):
                pass
    for last_k, scale in (("last_price_dollars", 1.0), ("last_price", 100.0)):
        last = mkt.get(last_k)
        if last is not None:
            try:
                p = float(last) / scale
                if 0.0 <= p <= 1.0:
                    return p
            except (TypeError, ValueError):
                pass
    return None


def fetch_prediction_market_odds_for_text(question_text: str) -> str:
    keywords = extract_keywords(question_text, max_tokens=5)
    if not keywords:
        return ""
    query = " ".join(keywords)

    all_matches: list[MarketMatch] = []
    all_matches.extend(search_polymarket(query, question_text))
    all_matches.extend(search_manifold(query, question_text))
    all_matches.extend(search_kalshi(question_text))

    if not all_matches:
        return ""

    # Deduplicate by (platform, title) and rank by relevance descending.
    dedup: dict[tuple[str, str], MarketMatch] = {}
    for m in all_matches:
        key = (m.platform, m.title.lower())
        if key not in dedup or m.relevance > dedup[key].relevance:
            dedup[key] = m

    ranked = sorted(dedup.values(), key=lambda m: m.relevance, reverse=True)[:MAX_MATCHES]
    lines = [
        "## Public Prediction-Market Reference Odds (Read-Only)",
        "Note: Treat these as one external reference signal only; check whether their resolution criteria or dates differ from this question.",
    ]
    for m in ranked:
        lines.append(
            f"- [{m.platform}] {m.title} -> {m.probability_summary} (vol: {m.volume_str}, match: {m.relevance:.2f})"
        )
    return "\n".join(lines)


def fetch_prediction_market_odds(question) -> str:
    """Convenience wrapper taking a MetaculusQuestion-like object."""
    try:
        q_text = getattr(question, "question_text", "") or ""
        return fetch_prediction_market_odds_for_text(q_text)
    except Exception as e:
        logger.warning("Prediction-market lookup failed unexpectedly: %s", e)
        return ""
