"""Shared dashboard visual helpers."""

from __future__ import annotations


COLOURBLIND_PALETTE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#D55E00",
]


def percent(value: float, decimals: int = 1) -> str:
    """Format a fraction as a percentage."""
    return f"{value * 100:.{decimals}f}%"


def count_per_hundred(value: float) -> int:
    """Convert a fraction into a rounded count per 100."""
    return round(value * 100)
