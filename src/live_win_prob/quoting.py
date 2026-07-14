from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Quote:
    home_bid: float
    home_ask: float
    away_bid: float
    away_ask: float


@dataclass(frozen=True)
class BinaryQuote:
    yes_bid: float
    yes_ask: float
    no_bid: float
    no_ask: float


def quote_binary_contract(yes_probability: float, edge_bps: float = 150.0) -> BinaryQuote:
    """Turn any binary event probability into complementary YES/NO quotes."""

    edge = edge_bps / 10_000.0
    p_yes = float(np.clip(yes_probability, 0.0, 1.0))
    p_no = 1.0 - p_yes
    return BinaryQuote(
        yes_bid=max(0.0, p_yes - edge),
        yes_ask=min(1.0, p_yes + edge),
        no_bid=max(0.0, p_no - edge),
        no_ask=min(1.0, p_no + edge),
    )


def quote_from_home_probability(home_probability: float, edge_bps: float = 150.0) -> Quote:
    """Convert fair probability into a simple two-sided contract quote.

    The edge is applied as an absolute probability half-spread. Production
    quoting would usually add inventory, latency, and risk-limit adjustments.
    """

    binary = quote_binary_contract(home_probability, edge_bps=edge_bps)
    return Quote(
        home_bid=binary.yes_bid,
        home_ask=binary.yes_ask,
        away_bid=binary.no_bid,
        away_ask=binary.no_ask,
    )


def add_quotes(frame: pd.DataFrame, probability_col: str = "home_win_probability", edge_bps: float = 150.0) -> pd.DataFrame:
    quoted = frame.copy()
    quotes = [quote_from_home_probability(prob, edge_bps=edge_bps) for prob in quoted[probability_col]]
    quoted["home_bid"] = [quote.home_bid for quote in quotes]
    quoted["home_ask"] = [quote.home_ask for quote in quotes]
    quoted["away_bid"] = [quote.away_bid for quote in quotes]
    quoted["away_ask"] = [quote.away_ask for quote in quotes]
    return quoted


def add_binary_quotes(
    frame: pd.DataFrame,
    probability_col: str,
    edge_bps: float = 150.0,
) -> pd.DataFrame:
    quoted = frame.copy()
    quotes = [quote_binary_contract(prob, edge_bps=edge_bps) for prob in quoted[probability_col]]
    quoted["yes_bid"] = [quote.yes_bid for quote in quotes]
    quoted["yes_ask"] = [quote.yes_ask for quote in quotes]
    quoted["no_bid"] = [quote.no_bid for quote in quotes]
    quoted["no_ask"] = [quote.no_ask for quote in quotes]
    return quoted
