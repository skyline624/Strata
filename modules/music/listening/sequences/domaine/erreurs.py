"""Erreurs métier structurées : un code stable, un message lisible et une action proposée."""

from __future__ import annotations

from typing import Any


class ErreurMetier(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        action: str | None = None,
        reessayable: bool = False,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}
        self.action = action
        self.reessayable = reessayable

    def en_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
            "action": self.action,
            "reessayable": self.reessayable,
        }
