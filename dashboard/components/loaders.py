"""Cached readers for dashboard assets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


@st.cache_data
def load_json(name: str) -> dict:
    """Load a JSON asset with a friendly missing-file result."""
    path = ASSETS_DIR / name
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    """Load a CSV asset and return an empty frame when missing."""
    path = ASSETS_DIR / name
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def asset_figure(name: str) -> Path | None:
    """Return a committed figure path when that figure exists."""
    path = ASSETS_DIR / "figures" / name
    return path if path.is_file() else None
