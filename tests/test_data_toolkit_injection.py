"""Regression coverage for the optional run-scoped data toolkit seam."""

from copy import deepcopy
from unittest.mock import MagicMock, patch

from tradingagents.agents.utils.data_toolkit import DEFAULT_AGENT_DATA_TOOLKIT
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG


class FixtureToolkit:
    def __init__(self):
        self.market_tools = DEFAULT_AGENT_DATA_TOOLKIT.market_tools
        self.news_tools = DEFAULT_AGENT_DATA_TOOLKIT.news_tools
        self.fundamentals_tools = DEFAULT_AGENT_DATA_TOOLKIT.fundamentals_tools

    def prefetch_sentiment(self, ticker, start_date, end_date):
        return {"news": "fixture", "stocktwits": "fixture", "reddit": "fixture"}


def test_tool_nodes_use_the_exact_injected_tool_objects():
    toolkit = FixtureToolkit()
    graph = object.__new__(TradingAgentsGraph)
    graph.data_toolkit = toolkit

    nodes = graph._create_tool_nodes()

    assert list(nodes["market"].tools_by_name.values()) == list(toolkit.market_tools)
    assert list(nodes["news"].tools_by_name.values()) == list(toolkit.news_tools)
    assert list(nodes["fundamentals"].tools_by_name.values()) == list(toolkit.fundamentals_tools)


def test_default_toolkit_keeps_legacy_market_tools():
    nodes = TradingAgentsGraph._create_tool_nodes(None)
    assert set(nodes["market"].tools_by_name) == {
        "get_stock_data",
        "get_indicators",
        "get_verified_market_snapshot",
    }


def test_graph_constructor_accepts_toolkit_without_changing_default_shape(tmp_path):
    toolkit = FixtureToolkit()
    config = deepcopy(DEFAULT_CONFIG)
    config.update({
        "results_dir": str(tmp_path / "results"),
        "data_cache_dir": str(tmp_path / "cache"),
        "memory_log_path": str(tmp_path / "memory.md"),
    })
    client = MagicMock()
    client.get_llm.return_value = MagicMock()

    with patch("tradingagents.graph.trading_graph.create_llm_client", return_value=client):
        graph = TradingAgentsGraph(config=config, data_toolkit=toolkit)

    assert graph.data_toolkit is toolkit
    assert set(graph.tool_nodes) == {"market", "social", "news", "fundamentals"}


def test_graph_constructor_accepts_per_role_llms(tmp_path):
    config = deepcopy(DEFAULT_CONFIG)
    config.update({
        "results_dir": str(tmp_path / "results"),
        "data_cache_dir": str(tmp_path / "cache"),
        "memory_log_path": str(tmp_path / "memory.md"),
    })
    fallback_client = MagicMock()
    fallback_client.get_llm.return_value = MagicMock()
    role_llms = {"market": MagicMock(), "portfolio_manager": MagicMock()}

    with patch("tradingagents.graph.trading_graph.create_llm_client", return_value=fallback_client):
        graph = TradingAgentsGraph(config=config, role_llms=role_llms)

    assert graph.role_llms == role_llms
    assert graph.graph_setup.role_llms == role_llms
