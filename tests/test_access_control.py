"""Tests for role-based access control."""

from __future__ import annotations

import pytest

from src.governance.access_control import AccessDeniedError, require_role


def test_require_role_denies_unauthorised_role():
    @require_role("anonymize", role_source=lambda: "viewer")
    def protected_action():
        return "should not run"

    with pytest.raises(AccessDeniedError):
        protected_action()


def test_require_role_allows_authorised_role():
    @require_role("anonymize", role_source=lambda: "data_engineer")
    def protected_action():
        return "executed"

    assert protected_action() == "executed"
