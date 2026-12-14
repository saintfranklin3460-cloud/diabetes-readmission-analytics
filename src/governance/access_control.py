"""Simple role-based access control for protected pipeline actions."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import yaml

from src.config import ACCESS_ROLES_FILE
from src.governance.audit_logger import utc_now, write_audit_entry

F = TypeVar("F", bound=Callable[..., object])


class AccessDeniedError(PermissionError):
    """Raised when a role may not execute a protected action."""


def load_role_matrix(path: str | Path = ACCESS_ROLES_FILE) -> dict[str, list[str]]:
    """Load the role-to-action matrix from YAML."""
    role_file = Path(path)
    if not role_file.is_file():
        raise FileNotFoundError(f"Access role matrix not found: {role_file}")
    with role_file.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    roles = data.get("roles")
    if not isinstance(roles, dict):
        raise TypeError("Access role matrix must contain a 'roles' mapping")
    return {str(role): list(actions) for role, actions in roles.items()}


def role_is_allowed(role: str, action: str, path: str | Path = ACCESS_ROLES_FILE) -> bool:
    """Return whether a role is allowed to perform an action."""
    return action in load_role_matrix(path).get(role, [])


def require_role(
    action: str,
    role_source: Callable[[], str] | None = None,
) -> Callable[[F], F]:
    """Require an allowed role and audit denial attempts."""

    def decorator(function: F) -> F:
        @functools.wraps(function)
        def wrapper(*args: object, **kwargs: object) -> object:
            role_getter = role_source or (
                lambda: os.getenv("BAN6800_ROLE", "viewer")
            )
            role = role_getter()
            if not role_is_allowed(role, action):
                write_audit_entry(
                    {
                        "timestamp_utc": utc_now(),
                        "run_id": os.getenv("BAN6800_RUN_ID", "unknown"),
                        "user": os.getenv("AIRFLOW_USER")
                        or os.getenv("USERNAME")
                        or os.getenv("USER")
                        or "unknown",
                        "role": role,
                        "action": "DENY",
                        "function": function.__module__ + "." + function.__name__,
                        "status": "DENIED",
                        "requested_action": action,
                    }
                )
                raise AccessDeniedError(
                    f"Role '{role}' is not allowed to perform '{action}'"
                )
            return function(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
