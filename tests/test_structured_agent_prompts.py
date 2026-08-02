"""Agents on the schema-only structured-output path must not invite tool calls (#1130).

`with_structured_output` binds exactly one tool (the schema). A prompt that
primes tool use makes models emit an unknown `web_search` call, which discards
the structured attempt and forces a free-text retry — an extra LLM round trip
and the loss of typed output.

These assert the constraint reaches the *rendered* prompt each agent actually
sends, not merely that the constant is referenced in the module.
"""
from __future__ import annotations

import inspect
from unittest.mock import MagicMock

import pytest

import tradingagents.agents.analysts.sentiment_analyst as sentiment
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.trader.trader import create_trader
from tradingagents.agents.utils.structured import NO_EXTERNAL_TOOLS


def _capturing_llm(captured: dict, result):
    """LLM whose structured binding records the prompt it was handed."""
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: (
        captured.__setitem__("prompt", prompt) or result
    )
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm


def _prompt_text(prompt) -> str:
    """Flatten a captured prompt (str, message list, or objects) to text."""
    if isinstance(prompt, str):
        return prompt
    parts = []
    for m in prompt:
        parts.append(m.get("content", "") if isinstance(m, dict) else getattr(m, "content", ""))
    return "\n".join(str(p) for p in parts)


@pytest.mark.unit
def test_trader_prompt_states_constraint():
    from tradingagents.agents.schemas import TraderAction, TraderProposal

    captured = {}
    llm = _capturing_llm(captured, TraderProposal(action=TraderAction.BUY, reasoning="x"))
    create_trader(llm)({
        "company_of_interest": "NVDA",
        "investment_plan": "**Recommendation**: Buy",
    })
    assert NO_EXTERNAL_TOOLS in _prompt_text(captured["prompt"])


@pytest.mark.unit
def test_research_manager_prompt_states_constraint():
    from tradingagents.agents.schemas import PortfolioRating, ResearchPlan

    captured = {}
    llm = _capturing_llm(
        captured,
        ResearchPlan(
            recommendation=PortfolioRating.BUY, rationale="x", strategic_actions="y"
        ),
    )
    create_research_manager(llm)({
        "company_of_interest": "NVDA",
        "investment_debate_state": {
            "history": "h", "bull_history": "b", "bear_history": "r",
            "current_response": "", "judge_decision": "", "count": 1,
        },
    })
    assert NO_EXTERNAL_TOOLS in _prompt_text(captured["prompt"])


@pytest.mark.unit
def test_portfolio_manager_prompt_states_constraint():
    from tradingagents.agents.schemas import PortfolioDecision, PortfolioRating

    captured = {}
    llm = _capturing_llm(
        captured,
        PortfolioDecision(
            rating=PortfolioRating.HOLD,
            executive_summary="x",
            investment_thesis="y",
        ),
    )
    risk = {
        "history": "h", "aggressive_history": "a", "conservative_history": "c",
        "neutral_history": "n", "current_aggressive_response": "",
        "current_conservative_response": "", "current_neutral_response": "",
        "latest_speaker": "Neutral", "count": 1,
    }
    create_portfolio_manager(llm)({
        "company_of_interest": "NVDA",
        "risk_debate_state": risk,
        "investment_plan": "plan",
        "trader_investment_plan": "trader plan",
    })
    assert NO_EXTERNAL_TOOLS in _prompt_text(captured["prompt"])


@pytest.mark.unit
def test_sentiment_prompt_states_constraint(monkeypatch):
    from tradingagents.agents.schemas import SentimentBand, SentimentReport

    # Pre-fetched sources are stubbed so the prompt builds without network I/O.
    monkeypatch.setattr(sentiment, "fetch_stocktwits_messages", lambda *a, **k: "st")
    monkeypatch.setattr(sentiment, "fetch_reddit_posts", lambda *a, **k: "rd")
    monkeypatch.setattr(sentiment.get_news, "func", lambda *a, **k: "news", raising=False)

    captured = {}
    llm = _capturing_llm(captured, SentimentReport(
        overall_band=SentimentBand.BULLISH, overall_score=7.5,
        confidence="high", narrative="n",
    ))
    sentiment.create_sentiment_analyst(llm)({
        "company_of_interest": "NVDA", "trade_date": "2026-01-15",
        "asset_type": "stock", "messages": [],
    })
    text = _prompt_text(captured["prompt"])
    assert NO_EXTERNAL_TOOLS in text
    # This agent binds no tools, so tool-range wording must not reappear.
    assert "tool-call date ranges" not in text


@pytest.mark.unit
def test_sentiment_prompt_uses_injected_news_attribution():
    from tradingagents.agents.schemas import SentimentBand, SentimentReport

    class Toolkit:
        def prefetch_sentiment(self, ticker, start_date, end_date):
            return {
                "news": '[{"title": "company filing"}]',
                "news_source": "DSA / Anspire",
                "news_as_of": "2026-08-01 10:00:00",
                "stocktwits": "<unavailable>",
                "reddit": "<unavailable>",
            }

    captured = {}
    llm = _capturing_llm(captured, SentimentReport(
        overall_band=SentimentBand.NEUTRAL, overall_score=5,
        confidence="low", narrative="n",
    ))
    sentiment.create_sentiment_analyst(llm, Toolkit())({
        "company_of_interest": "600519", "trade_date": "2026-07-31",
        "asset_type": "stock", "messages": [],
    })

    text = _prompt_text(captured["prompt"])
    assert "News headlines — DSA / Anspire" in text
    assert "fetched as of 2026-08-01 10:00:00" in text
    assert "News headlines — Yahoo Finance" not in text


@pytest.mark.unit
def test_sentiment_prompt_uses_provider_neutral_sections_without_us_platform_rules():
    from tradingagents.agents.schemas import SentimentBand, SentimentReport

    class Toolkit:
        def prefetch_sentiment(self, ticker, start_date, end_date):
            return {
                "sections": [{
                    "key": "domestic_investor_community",
                    "label": "国内投资者社区观点（雪球、知乎、微博）",
                    "provider": "SearXNG",
                    "as_of": "2026-08-01 10:00:00",
                    "guidance": "不得虚构不存在的统计字段",
                    "records": [{"title": "社区观点", "published_date": None}],
                }],
                "news": "legacy-news",
                "news_source": "DSA",
                "news_as_of": "2026-08-01 10:00:00",
                "stocktwits": "legacy-stocktwits",
                "reddit": "legacy-reddit",
            }

    captured = {}
    llm = _capturing_llm(captured, SentimentReport(
        overall_band=SentimentBand.NEUTRAL, overall_score=5,
        confidence="low", narrative="n",
    ))
    sentiment.create_sentiment_analyst(llm, Toolkit())({
        "company_of_interest": "600519", "trade_date": "2026-07-31",
        "asset_type": "stock", "messages": [],
    })

    text = _prompt_text(captured["prompt"])
    assert captured["prompt"][0].type == "system"
    assert "社区观点" not in captured["prompt"][0].content
    assert captured["prompt"][1].type == "human"
    assert "社区观点" in captured["prompt"][1].content
    assert "国内投资者社区观点（雪球、知乎、微博）" in text
    assert "INJECTED_EVIDENCE_SECTIONS" in text
    assert "StockTwits messages" not in text
    assert "Reddit posts" not in text
    assert "Bullish/Bearish ratio" not in text
    assert "upvote score and comment count" not in text
    assert "Analyze only fields that are actually present" in text


@pytest.mark.unit
def test_tool_using_analysts_keep_their_date_guidance():
    # The analysts that really do call tools keep the wording that anchors their
    # tool date ranges (#836) — this fix is scoped to no-tool agents.
    import tradingagents.agents.analysts.market_analyst as market
    import tradingagents.agents.analysts.news_analyst as news
    for module in (market, news):
        assert "tool-call date ranges" in inspect.getsource(module)


@pytest.mark.unit
def test_constraint_text_is_unambiguous():
    assert "do not call external tools" in NO_EXTERNAL_TOOLS.lower()
    # No template braces: it is embedded in ChatPromptTemplate strings, where
    # braces would be parsed as input variables.
    assert "{" not in NO_EXTERNAL_TOOLS and "}" not in NO_EXTERNAL_TOOLS
