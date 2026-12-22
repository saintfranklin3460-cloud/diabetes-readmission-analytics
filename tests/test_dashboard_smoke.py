"""Streamlit AppTest coverage for the stakeholder dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "dashboard" / "app.py"


def test_app_shell_renders() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not app.exception


def test_each_view_renders() -> None:
    views = [
        "overview",
        "model_results",
        "drivers",
        "what_if",
        "examples",
        "fairness",
        "limitations",
        "technical_appendix",
    ]
    for view in views:
        code = (
            "import streamlit as st\n"
            f"from dashboard.views import {view}\n"
            f"{view}.render()\n"
        )
        app = AppTest.from_string(code, default_timeout=60).run()
        assert not app.exception, f"{view}: {[item.value for item in app.exception]}"


def test_what_if_view_renders_with_numeric_input() -> None:
    code = (
        "import streamlit as st\n"
        "from dashboard.views import what_if\n"
        "what_if.render()\n"
    )
    app = AppTest.from_string(code, default_timeout=60).run()
    assert not app.exception
    assert app.metric


def test_fairness_attribute_values_render() -> None:
    code = (
        "import streamlit as st\n"
        "from dashboard.views import fairness\n"
        "fairness.render()\n"
    )
    app = AppTest.from_string(code, default_timeout=60).run()
    assert not app.exception
    if app.selectbox:
        for label in ("race", "gender", "age", "race_x_gender"):
            rerun = app.selectbox[0].select(label).run()
            assert not rerun.exception


def test_views_handle_missing_optional_assets() -> None:
    import dashboard.views.examples as examples
    import dashboard.views.fairness as fairness
    import dashboard.views.limitations as limitations
    import dashboard.views.model_results as model_results
    import dashboard.views.technical_appendix as technical_appendix

    for module in (
        examples,
        fairness,
        limitations,
        model_results,
        technical_appendix,
    ):
        if hasattr(module, "load_json"):
            original = module.load_json
            module.load_json = lambda _name: {}
            try:
                code = (
                    "import streamlit as st\n"
                    f"from dashboard.views import {module.__name__.split('.')[-1]}\n"
                    f"{module.__name__.split('.')[-1]}.render()\n"
                )
                app = AppTest.from_string(code, default_timeout=60).run()
                assert not app.exception
            finally:
                module.load_json = original
