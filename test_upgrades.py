"""Automated unit & integration tests for the 5-part Metaculus bot upgrade."""

from __future__ import annotations

import asyncio
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    DiscreteQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
)

from calibration_postprocess import (
    BINARY_MAX_PROB,
    BINARY_MIN_PROB,
    aggregate_any_prediction,
    aggregate_binary_mean,
    aggregate_multiple_choice_mean,
    aggregate_numeric_mean_and_widen,
    clamp_binary_probability,
)
from live_data_feeds import (
    detect_fred_series,
    detect_market_tickers,
    detect_weather_location,
    fetch_fred_series,
    fetch_live_domain_data_for_texts,
    fetch_weather_summary,
    fetch_yahoo_ticker,
)
from main import FallTemplateBot2026
from prediction_markets import (
    compute_relevance,
    extract_keywords,
    fetch_prediction_market_odds_for_text,
)
from resolution_fetcher import (
    extract_resolution_urls,
    fetch_resolution_sources_for_texts,
    fetch_url_text,
    html_to_readable_text,
)


class TestResolutionFetcher(unittest.TestCase):
    def test_extract_urls_priority_and_filtering(self):
        urls = extract_resolution_urls(
            resolution_criteria="Resolves via [FRED](https://fred.stlouisfed.org/series/DGS10) and https://www.metaculus.com/questions/123/",
            fine_print="Backup: http://127.0.0.1:8000/secret and https://en.wikipedia.org/wiki/Inflation.",
            background_info="Image https://example.com/chart.png and https://example.org/report",
            max_urls=3,
        )
        self.assertEqual(
            urls,
            [
                "https://fred.stlouisfed.org/series/DGS10",
                "https://en.wikipedia.org/wiki/Inflation",
                "https://example.org/report",
            ],
        )

    def test_html_to_readable_text(self):
        html = (
            "<html><head><title>CPI Report</title><style>body{color:red}</style></head>"
            "<body><nav>Menu</nav><h1>Headline</h1><p>CPI rose 2.7% YoY.</p>"
            "<script>alert(1)</script></body></html>"
        )
        title, text = html_to_readable_text(html)
        self.assertEqual(title, "CPI Report")
        self.assertIn("Headline", text)
        self.assertIn("CPI rose 2.7% YoY.", text)
        self.assertNotIn("alert(1)", text)
        self.assertNotIn("Menu", text)

    def test_live_wikipedia_and_fail_open(self):
        section = fetch_resolution_sources_for_texts(
            resolution_criteria="See https://en.wikipedia.org/wiki/Federal_Reserve for details."
        )
        self.assertIn("Resolution Source Content", section)
        self.assertIn("Federal Reserve", section)
        # Fail-open on bad/unreachable URL
        self.assertIsNone(fetch_url_text("https://nonexistent.invalid/page", timeout=2))


class TestCalibrationPostprocess(unittest.TestCase):
    def test_binary_mean_and_clamping(self):
        # Mean of [0.10, 0.20, 0.90] is 0.40 (median would be 0.20).
        self.assertAlmostEqual(aggregate_binary_mean([0.10, 0.20, 0.90]), 0.40, places=6)
        self.assertEqual(aggregate_binary_mean([0.99, 0.995, 1.0]), BINARY_MAX_PROB)
        self.assertEqual(aggregate_binary_mean([0.001, 0.01, 0.02]), BINARY_MIN_PROB)
        self.assertEqual(clamp_binary_probability(0.005), BINARY_MIN_PROB)
        self.assertEqual(clamp_binary_probability(0.995), BINARY_MAX_PROB)

    def test_multiple_choice_mean_and_bounds(self):
        p1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.99),
                PredictedOption(option_name="B", probability=0.01),
                PredictedOption(option_name="C", probability=0.00),
            ]
        )
        p2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=1.00),
                PredictedOption(option_name="B", probability=0.00),
                PredictedOption(option_name="C", probability=0.00),
            ]
        )
        agg = aggregate_multiple_choice_mean([p1, p2])
        probs = {o.option_name: o.probability for o in agg.predicted_options}
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertGreaterEqual(probs["C"], 0.009)
        self.assertLessEqual(probs["A"], 0.98)

    def _make_numeric_question(self, open_lower=True, open_upper=True):
        return NumericQuestion(
            question_text="Test numeric?",
            page_url="https://www.metaculus.com/questions/1/",
            id_of_post=1,
            id_of_question=1,
            upper_bound=100.0,
            lower_bound=0.0,
            open_upper_bound=open_upper,
            open_lower_bound=open_lower,
            cdf_size=201,
        )

    def test_numeric_mean_and_tight_widening(self):
        q = self._make_numeric_question(open_lower=True, open_upper=True)
        # Very tight distribution centered at 50 (p10=48, p50=50, p90=52)
        tight_pcts = [
            Percentile(value=47.0, percentile=0.05),
            Percentile(value=48.0, percentile=0.10),
            Percentile(value=49.0, percentile=0.25),
            Percentile(value=50.0, percentile=0.50),
            Percentile(value=51.0, percentile=0.75),
            Percentile(value=52.0, percentile=0.90),
            Percentile(value=53.0, percentile=0.95),
        ]
        d1 = NumericDistribution.from_question(tight_pcts, q)
        d2 = NumericDistribution.from_question(tight_pcts, q)
        agg = aggregate_numeric_mean_and_widen([d1, d2], q)
        cdf = agg.get_cdf()
        self.assertEqual(len(cdf), 201)
        # Strictly increasing
        for i in range(1, len(cdf)):
            self.assertGreater(cdf[i].percentile, cdf[i - 1].percentile)
        # Open-bound tail cushions respected
        self.assertGreaterEqual(cdf[0].percentile, 0.009)
        self.assertLessEqual(cdf[-1].percentile, 0.991)
        # IQR widened compared to raw tight distribution
        raw_cdf = d1.get_cdf()
        raw_x = [p.value for p in raw_cdf]
        raw_p = [p.percentile for p in raw_cdf]
        agg_x = [p.value for p in cdf]
        agg_p = [p.percentile for p in cdf]
        raw_iqr = float(np.interp(0.75, raw_p, raw_x) - np.interp(0.25, raw_p, raw_x))
        agg_iqr = float(np.interp(0.75, agg_p, agg_x) - np.interp(0.25, agg_p, agg_x))
        self.assertGreater(agg_iqr, raw_iqr)

    def test_discrete_question_widening(self):
        q = DiscreteQuestion(
            question_text="How many rate cuts?",
            page_url="https://www.metaculus.com/questions/2/",
            id_of_post=2,
            id_of_question=2,
            upper_bound=10.5,
            lower_bound=-0.5,
            open_upper_bound=False,
            open_lower_bound=False,
            cdf_size=12,
        )
        p1 = [
            Percentile(value=1.0, percentile=0.10),
            Percentile(value=2.0, percentile=0.50),
            Percentile(value=3.0, percentile=0.90),
        ]
        p2 = [
            Percentile(value=2.0, percentile=0.10),
            Percentile(value=3.0, percentile=0.50),
            Percentile(value=4.0, percentile=0.90),
        ]
        d1 = NumericDistribution.from_question(p1, q)
        d2 = NumericDistribution.from_question(p2, q)
        agg = aggregate_numeric_mean_and_widen([d1, d2], q)
        cdf = agg.get_cdf()
        self.assertEqual(len(cdf), 12)
        self.assertEqual(cdf[0].percentile, 0.0)
        self.assertEqual(cdf[-1].percentile, 1.0)

    def test_date_question_widening(self):
        lo = datetime(2026, 1, 1, tzinfo=timezone.utc)
        hi = datetime(2027, 1, 1, tzinfo=timezone.utc)
        q = DateQuestion(
            question_text="When will X happen?",
            page_url="https://www.metaculus.com/questions/3/",
            id_of_post=3,
            id_of_question=3,
            lower_bound=lo,
            upper_bound=hi,
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=201,
        )
        mid = datetime(2026, 6, 15, tzinfo=timezone.utc).timestamp()
        p1 = [
            Percentile(value=mid - 86400 * 10, percentile=0.10),
            Percentile(value=mid, percentile=0.50),
            Percentile(value=mid + 86400 * 10, percentile=0.90),
        ]
        d1 = NumericDistribution.from_question(p1, q)
        agg = aggregate_any_prediction([d1], q)
        cdf = agg.get_cdf()
        self.assertEqual(len(cdf), 201)
        self.assertEqual(cdf[0].percentile, 0.0)
        self.assertLessEqual(cdf[-1].percentile, 0.991)


class TestLiveDataFeeds(unittest.TestCase):
    def test_detectors(self):
        self.assertEqual(
            detect_weather_location("What will the high temperature in London be on Dec 30?"),
            "London",
        )
        self.assertIsNone(detect_weather_location("Will SpaceX launch Starship in January?"))

        fred = detect_fred_series(
            "Resolves via https://fred.stlouisfed.org/series/BAMLH0A0HYM2 and US unemployment rate."
        )
        ids = [s[0] for s in fred]
        self.assertIn("BAMLH0A0HYM2", ids)
        self.assertIn("UNRATE", ids)

        tickers = detect_market_tickers("Will NVIDIA outperform S&P 500 stock market close? $MSFT")
        t_ids = [t[0] for t in tickers]
        self.assertIn("MSFT", t_ids)
        self.assertIn("^GSPC", t_ids)
        self.assertIn("NVDA", t_ids)
        # No false positive on non-market "apple"
        self.assertEqual(detect_market_tickers("Will apple pie win the baking contest?"), [])

    def test_live_fetchers(self):
        w = fetch_weather_summary("London")
        self.assertIsNotNone(w)
        self.assertIn("Open-Meteo", w)

        f = fetch_fred_series("DGS10", "10Y Treasury")
        self.assertIsNotNone(f)
        self.assertIn("FRED: DGS10", f)

        y = fetch_yahoo_ticker("^GSPC", "S&P 500")
        self.assertIsNotNone(y)
        self.assertIn("Yahoo Finance: ^GSPC", y)

        combined = fetch_live_domain_data_for_texts(
            question_text="What will the S&P 500 closing price be?",
            resolution_criteria="Based on Yahoo Finance ^GSPC.",
        )
        self.assertIn("Live Domain Data Feeds", combined)


class TestPredictionMarkets(unittest.TestCase):
    def test_relevance_scoring(self):
        high = compute_relevance(
            "Will Bitcoin reach $100,000 in December 2026?",
            "Will Bitcoin reach $100,000 in December 2026?",
        )
        self.assertGreaterEqual(high, 0.8)
        # Conflicting year -> 0.0
        conflict = compute_relevance(
            "Will Bitcoin reach $100,000 in 2027?",
            "Will Bitcoin reach $100,000 in 2025?",
        )
        self.assertEqual(conflict, 0.0)
        # Unrelated -> 0.0
        unrelated = compute_relevance(
            "Will rainfall in Tokyo exceed 50mm?",
            "Will Arsenal win the Premier League?",
        )
        self.assertEqual(unrelated, 0.0)
        self.assertIn("bitcoin", extract_keywords("Will Bitcoin reach $100,000?"))

    def test_live_lookup_fail_open(self):
        # Should return either a formatted section or empty string without raising
        out = fetch_prediction_market_odds_for_text(
            "Will Bitcoin reach $100,000 in December?"
        )
        self.assertIsInstance(out, str)


class TestEnsembleSlotDispatchAndFallback(unittest.TestCase):
    def test_cross_family_dispatch_and_partial_failure_fallback(self):
        seen_slots: list[str] = []

        class MockEnsembleBot(FallTemplateBot2026):
            async def run_research(self, question):
                return "Mock research"

            async def summarize_research(self, question, research):
                return research

            async def _make_prediction(self, question, research):
                slot = self._active_forecaster_slot.get()
                seen_slots.append(slot)
                if slot == "forecaster_gpt":
                    raise RuntimeError("Simulated GPT provider timeout")
                val = 0.20 if slot == "forecaster_claude" else 0.60
                return ReasonedPrediction(prediction_value=val, reasoning=f"from {slot}")

        bot = MockEnsembleBot(
            research_reports_per_question=1,
            predictions_per_research_report=3,
            publish_reports_to_metaculus=False,
            llms={
                "default": GeneralLlm(model="openrouter/anthropic/claude-sonnet-5.5"),
                "forecaster_claude": GeneralLlm(model="openrouter/anthropic/claude-sonnet-5.5"),
                "forecaster_gpt": GeneralLlm(model="openrouter/openai/gpt-5.4"),
                "forecaster_gemini": GeneralLlm(model="openrouter/google/gemini-3.1-pro-preview"),
                "researcher": "no_research",
                "summarizer": GeneralLlm(model="openrouter/anthropic/claude-haiku-5.5"),
                "parser": GeneralLlm(model="openrouter/anthropic/claude-haiku-5.5"),
            },
        )
        q = BinaryQuestion(
            question_text="Will X happen?",
            page_url="https://www.metaculus.com/questions/99/",
            id_of_post=99,
            id_of_question=99,
        )
        report = asyncio.run(bot.forecast_question(q))
        self.assertEqual(set(seen_slots), {"forecaster_claude", "forecaster_gpt", "forecaster_gemini"})
        self.assertAlmostEqual(report.prediction, 0.40, places=6)


if __name__ == "__main__":
    unittest.main()
