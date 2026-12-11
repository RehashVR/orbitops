"""OrbitOps Model Context Protocol (MCP) server package.

Exposes deterministic astrodynamics and mission-analysis workflows as MCP
tools over stdio transport. No aerospace calculations are performed inside
this adapter; all logic delegates to the shared service layer in
:mod:`orbitops.cli.services`.
"""

from __future__ import annotations

from .server import main, server

__all__ = ["main", "server"]
