"""Optional run-scoped data toolkit injection for analyst data sources."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from tradingagents.agents.utils.agent_utils import (
    get_balance_sheet, get_cashflow, get_fundamentals, get_global_news,
    get_income_statement, get_indicators, get_macro_indicators, get_news,
    get_prediction_markets, get_stock_data, get_verified_market_snapshot,
)
from tradingagents.dataflows.reddit import fetch_reddit_posts
from tradingagents.dataflows.stocktwits import fetch_stocktwits_messages


class AgentDataToolkit(Protocol):
    @property
    def market_tools(self) -> Sequence[Any]: ...

    @property
    def news_tools(self) -> Sequence[Any]: ...

    @property
    def fundamentals_tools(self) -> Sequence[Any]: ...

    def prefetch_sentiment(self, ticker: str, start_date: str, end_date: str) -> dict[str, Any]: ...



class DefaultAgentDataToolkit:
    @property
    def market_tools(self) -> Sequence[Any]:
        return (get_stock_data, get_indicators, get_verified_market_snapshot)

    @property
    def news_tools(self) -> Sequence[Any]:
        return (get_news, get_global_news, get_macro_indicators, get_prediction_markets)

    @property
    def fundamentals_tools(self) -> Sequence[Any]:
        return (get_fundamentals, get_balance_sheet, get_cashflow, get_income_statement)

    def prefetch_sentiment(self, ticker: str, start_date: str, end_date: str) -> dict[str, Any]:
        return {
            "news": get_news.func(ticker, start_date, end_date),
            "news_source": "Yahoo Finance",
            "news_as_of": end_date,
            "stocktwits": fetch_stocktwits_messages(ticker, limit=30),
            "reddit": fetch_reddit_posts(ticker),
        }


DEFAULT_AGENT_DATA_TOOLKIT = DefaultAgentDataToolkit()
