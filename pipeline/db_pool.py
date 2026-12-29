"""Shared PostgreSQL connection pool for Tier-2 cache, RAG, and persistence."""

from __future__ import annotations

import atexit
import logging
import os
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

import psycopg
from psycopg_pool import ConnectionPool

logger = logging.getLogger("ScamShield.DBPool")

DEFAULT_DATABASE_URL = "postgresql://scamshield:scamshield@localhost:5432/scamshield_ai"

_POOLS_LOCK = threading.Lock()
_POOLS: Dict[str, ConnectionPool] = {}


def resolve_database_url(database_url: Optional[str] = None) -> str:
    return database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def get_pool(database_url: Optional[str] = None, *, connect_timeout: float = 5.0) -> ConnectionPool:
    """Return a shared, lazily opened ConnectionPool keyed by database_url."""
    url = resolve_database_url(database_url)
    with _POOLS_LOCK:
        pool = _POOLS.get(url)
        if pool is not None and not pool.closed:
            return pool
        max_size = max(2, int(os.getenv("DB_POOL_MAX_SIZE", "10")))
        pool = ConnectionPool(
            conninfo=url,
            min_size=0,
            max_size=max_size,
            timeout=max(1.0, float(connect_timeout)),
            max_idle=300.0,
            max_lifetime=1800.0,
            num_workers=2,
            check=ConnectionPool.check_connection,
            kwargs={"connect_timeout": max(1, int(connect_timeout))},
            open=True,
        )
        _POOLS[url] = pool
        return pool


@contextmanager
def get_connection(
    database_url: Optional[str] = None,
    *,
    connect_timeout: float = 5.0,
) -> Iterator[psycopg.Connection]:
    """Borrow a pooled PostgreSQL connection and return it cleanly on exit."""
    pool = get_pool(database_url, connect_timeout=connect_timeout)
    with pool.connection(timeout=max(0.5, float(connect_timeout))) as conn:
        yield conn


def close_all_pools() -> None:
    """Close all active connection pools cleanly (called on app shutdown / process exit)."""
    with _POOLS_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception as exc:
            logger.debug("Error closing DB pool: %s", exc)


atexit.register(close_all_pools)
