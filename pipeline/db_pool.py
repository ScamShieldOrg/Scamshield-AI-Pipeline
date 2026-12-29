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
_POOLS: Dict[tuple[int, str], ConnectionPool] = {}


def resolve_database_url(database_url: Optional[str] = None) -> str:
    return database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def get_pool(database_url: Optional[str] = None) -> ConnectionPool:
    """Return a shared, lazily opened ConnectionPool keyed by (pid, database_url)."""
    url = resolve_database_url(database_url)
    pool_key = (os.getpid(), url)
    with _POOLS_LOCK:
        pool = _POOLS.get(pool_key)
        if pool is not None and not pool.closed:
            return pool
        max_size = max(2, int(os.getenv("DB_POOL_MAX_SIZE", "10")))
        pool_connect_timeout = max(2, int(os.getenv("DB_POOL_CONNECT_TIMEOUT", "5")))
        pool = ConnectionPool(
            conninfo=url,
            min_size=0,
            max_size=max_size,
            timeout=float(pool_connect_timeout),
            max_idle=300.0,
            max_lifetime=1800.0,
            num_workers=2,
            check=ConnectionPool.check_connection,
            kwargs={"connect_timeout": pool_connect_timeout},
            open=True,
        )
        _POOLS[pool_key] = pool
        return pool


@contextmanager
def get_connection(
    database_url: Optional[str] = None,
    *,
    connect_timeout: float = 5.0,
) -> Iterator[psycopg.Connection]:
    """Borrow a pooled PostgreSQL connection with a per-call checkout timeout."""
    pool = get_pool(database_url)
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
