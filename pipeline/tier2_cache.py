"""
==============================================================================
ScamShield-VN: Tier 2 Forensic Analysis Cache Manager (Phase 5 / GĐ5)
==============================================================================
Author: ScamShield Core Engineering Team
Description:
    Manages caching of expensive Tier-2 Forensic Council and Cloud analyses.
    Follows strict security and precision invariants:
      1. Precision over recall: Exact HMAC-SHA256 text match + indicator set match.
      2. No error caching: Only successful Tier-2 executions are stored.
      3. TTL bounds: 30 days for SMS, 3 days for dynamic URLs.
      4. Single-flight lock preventing duplicate concurrent council calls.
==============================================================================
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import json
import logging
import os
import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

from .db_pool import get_connection

logger = logging.getLogger("ScamShield.Tier2Cache")

URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?:\+?84|0)(?:3|5|7|8|9)\d{8}\b")
ACCOUNT_RE = re.compile(r"\b\d{9,16}\b")


def nfc_normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalize_cache_url(text: str) -> str:
    """Canonicalize standalone URLs for deterministic cache matching (scheme/port/trailing-slash agnostic)."""
    raw = nfc_normalize(text).strip()
    if not raw:
        return ""
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").lower().rstrip(".")
        if not host:
            return raw.lower()
        scheme = (parsed.scheme or "https").lower()
        port = parsed.port
        default_port = port is None or (port == 80 and scheme == "http") or (port == 443 and scheme == "https")
        netloc = host if default_port else f"{host}:{port}"
        path = parsed.path or ""
        if path == "/" and not parsed.query:
            path = ""
        elif path.endswith("/") and len(path) > 1 and not parsed.query:
            path = path.rstrip("/")
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{netloc}{path}{query}"
    except ValueError:
        return raw.lower()


def normalize_cache_text(text: str, input_type: str = "MESSAGE") -> str:
    """Standardize text for deterministic cache hashing."""
    if input_type == "URL":
        return normalize_cache_url(text)
    s = nfc_normalize(text).lower()
    return re.sub(r"\s+", " ", s).strip()


def extract_indicators(text: str, input_type: str = "MESSAGE") -> List[str]:
    """Extract structural indicators (URLs, phone numbers, account numbers)."""
    if input_type == "URL":
        canonical = normalize_cache_url(text)
        return [canonical] if canonical else []
    urls = [u.lower() for u in URL_RE.findall(text)]
    phones = PHONE_RE.findall(text)
    accounts = ACCOUNT_RE.findall(text)
    combined = sorted(set(urls + phones + accounts))
    return combined


def _cache_hmac_secret(secret_key: Optional[str] = None) -> bytes:
    raw = secret_key if secret_key is not None else (os.getenv("CACHE_HMAC_SECRET", "").strip() or "scamshield-cache-salt-v1")
    return raw.encode("utf-8")


def compute_indicator_hash(
    text: str,
    input_type: str = "MESSAGE",
    secret_key: Optional[str] = None,
) -> str:
    """Compute keyed HMAC-SHA256 over sorted indicator set to prevent spoofing and phone rainbow tables."""
    indicators = extract_indicators(text, input_type=input_type)
    if not indicators:
        return ""
    joined = "|".join(indicators)
    return hmac.new(_cache_hmac_secret(secret_key), joined.encode("utf-8"), hashlib.sha256).hexdigest()


def compute_exact_hash(
    text: str,
    secret_key: Optional[str] = None,
    input_type: str = "MESSAGE",
) -> str:
    """HMAC-SHA256 of normalized text to protect against dictionary rainbow tables."""
    norm = normalize_cache_text(text, input_type=input_type)
    return hmac.new(_cache_hmac_secret(secret_key), norm.encode("utf-8"), hashlib.sha256).hexdigest()


DEFAULT_MODEL_VERSION = "ForensicCouncil-v2.0"
DEFAULT_PROMPT_VERSION = "v2"
DEFAULT_POLICY_VERSION = "v3"


def _resolve_verdict_and_label(raw_result: Dict[str, Any]) -> tuple[str, str]:
    """Preserve exact tri-state verdicts (SCAM_RISK / LOW_RISK / UNKNOWN)."""
    raw_label = str(raw_result.get("final_label") or "").strip().upper()
    if raw_label in {"SCAM-RISK", "SCAM_RISK", "DANGEROUS", "SCAM"} or raw_result.get("is_scam") is True:
        return "SCAM_RISK", "SCAM-RISK"
    if raw_label in {"UNKNOWN", "REVIEW", "SUSPICIOUS_REVIEW"} or raw_result.get("is_unknown") is True:
        return "UNKNOWN", "UNKNOWN"
    return "LOW_RISK", "LOW-RISK"


@dataclass
class _InflightSyncSlot:
    event: threading.Event = field(default_factory=threading.Event)
    result: Optional[Dict[str, Any]] = None
    error: Optional[BaseException] = None
    completed: bool = False

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self.event.wait(timeout=timeout)


@dataclass
class _InflightAsyncSlot:
    future: asyncio.Future


class Tier2CacheManager:
    """
    Tier-2 Analysis Cache with dual-mode storage (PostgreSQL when live, Memory fallback for dev/offline)
    and in-process single-flight deduplication for concurrent identical requests.
    """

    def __init__(
        self,
        database_url: Optional[str] = None,
        default_sms_ttl_days: int = 30,
        default_url_ttl_days: int = 3,
        default_unknown_ttl_hours: int = 24,
        max_memory_entries: int = 2048,
    ):
        self.database_url = database_url or os.getenv(
            "DATABASE_URL",
            "postgresql://scamshield:scamshield@localhost:5432/scamshield_ai",
        )
        self.default_sms_ttl_days = default_sms_ttl_days
        self.default_url_ttl_days = default_url_ttl_days
        self.default_unknown_ttl_hours = default_unknown_ttl_hours
        self.max_memory_entries = max(1, int(max_memory_entries))
        self._memory_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._inflight: Dict[str, _InflightSyncSlot] = {}
        self._async_inflight: Dict[tuple[int, str], _InflightAsyncSlot] = {}
        self._lock = threading.Lock()

    def _put_memory_locked(self, key: str, entry: Dict[str, Any], now: datetime) -> None:
        self._memory_cache[key] = entry
        self._memory_cache.move_to_end(key)
        if len(self._memory_cache) > self.max_memory_entries:
            expired_keys = [k for k, v in self._memory_cache.items() if v["expires_at"] <= now]
            for k in expired_keys:
                del self._memory_cache[k]
            while len(self._memory_cache) > self.max_memory_entries:
                self._memory_cache.popitem(last=False)

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    def _cache_key(self, input_type: str, exact_hash: str, model_version: str, prompt_version: str, policy_version: str) -> str:
        return f"{input_type}:{exact_hash}:{model_version}:{prompt_version}:{policy_version}"

    def build_key(
        self,
        input_type: str,
        content: str,
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> str:
        exact_h = compute_exact_hash(content, input_type=input_type)
        return self._cache_key(input_type, exact_h, model_version, prompt_version, policy_version)

    def acquire_inflight(
        self,
        input_type: str,
        content: str,
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> tuple[str, bool, _InflightSyncSlot]:
        """Single-flight coordinator: returns (key, is_leader, slot)."""
        key = self.build_key(input_type, content, model_version, prompt_version, policy_version)
        with self._lock:
            existing = self._inflight.get(key)
            if existing is not None:
                return key, False, existing
            slot = _InflightSyncSlot()
            self._inflight[key] = slot
            return key, True, slot

    def release_inflight(
        self,
        key: str,
        *,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        """Deliver leader outcome (result or error) to waiting followers and clear the in-flight slot."""
        with self._lock:
            slot = self._inflight.pop(key, None)
        if slot is not None:
            slot.result = copy.deepcopy(result) if result is not None else None
            slot.error = error
            slot.completed = True
            slot.event.set()

    def acquire_inflight_async(
        self,
        input_type: str,
        content: str,
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> tuple[tuple[int, str], bool, _InflightAsyncSlot]:
        """Event-loop-native single-flight coordinator sharing leader outcome via Future (0 worker threads)."""
        loop = asyncio.get_running_loop()
        key = self.build_key(input_type, content, model_version, prompt_version, policy_version)
        token = (id(loop), key)
        existing = self._async_inflight.get(token)
        if existing is not None:
            return token, False, existing
        future = loop.create_future()
        slot = _InflightAsyncSlot(future=future)
        self._async_inflight[token] = slot
        return token, True, slot

    def release_inflight_async(
        self,
        token: tuple[int, str],
        *,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        """Resolve the shared Future with leader outcome and prevent unhandled Future exception warnings."""
        slot = self._async_inflight.pop(token, None)
        if slot is None or slot.future.done():
            return
        if error is not None:
            slot.future.set_exception(error)
            # Mark exception as retrieved so Python never warns when there are zero followers.
            slot.future.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        else:
            slot.future.set_result(copy.deepcopy(result) if result is not None else None)

    def lookup_memory(
        self,
        input_type: str,
        content: str,
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> Optional[Dict[str, Any]]:
        """Check only the in-process L1 LRU/TTL cache without opening a Postgres connection."""
        import time
        started = time.perf_counter()
        exact_h = compute_exact_hash(content, input_type=input_type)
        indicator_h = compute_indicator_hash(content, input_type=input_type)
        key = self._cache_key(input_type, exact_h, model_version, prompt_version, policy_version)
        now = self._now()

        with self._lock:
            cached = self._memory_cache.get(key)
            if cached:
                if cached["expires_at"] > now:
                    if (cached.get("indicator_hash") or "").strip() == indicator_h:
                        cached["hit_count"] += 1
                        self._memory_cache.move_to_end(key)
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        logger.info(f"Tier-2 Cache Hit (Memory): exact_hash={exact_h[:12]}, hits={cached['hit_count']}")
                        return self._format_cache_hit(cached, lookup_latency_ms=elapsed_ms)
                else:
                    del self._memory_cache[key]
        return None

    def lookup_postgres(
        self,
        input_type: str,
        content: str,
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> Optional[Dict[str, Any]]:
        """Query only L2 PostgreSQL via the shared pool and backfill L1 RAM on hit."""
        import time
        started = time.perf_counter()
        exact_h = compute_exact_hash(content, input_type=input_type)
        indicator_h = compute_indicator_hash(content, input_type=input_type)
        key = self._cache_key(input_type, exact_h, model_version, prompt_version, policy_version)
        now = self._now()

        try:
            with get_connection(self.database_url, connect_timeout=1.0) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, verdict, risk_level, confidence, routing_path, ai_snapshot, indicator_hash, hit_count, created_at, expires_at
                        FROM ai_analysis_cache
                        WHERE input_type = %s AND exact_hash = %s
                          AND model_version = %s AND prompt_version = %s AND policy_version = %s
                          AND expires_at > %s
                        LIMIT 1
                        """,
                        (input_type, exact_h, model_version, prompt_version, policy_version, now),
                    )
                    row = cur.fetchone()
                    if row:
                        cid, verdict, risk_level, confidence, routing_path, ai_snapshot, stored_ind_h, hit_count, created_at, expires_at = row
                        if (stored_ind_h or "").strip() == indicator_h:
                            cur.execute("UPDATE ai_analysis_cache SET hit_count = hit_count + 1 WHERE id = %s", (cid,))
                            conn.commit()
                            elapsed_ms = (time.perf_counter() - started) * 1000.0
                            logger.info(f"Tier-2 Cache Hit (Postgres): id={cid}, hits={hit_count + 1}")
                            item = {
                                "input_type": input_type,
                                "exact_hash": exact_h,
                                "indicator_hash": indicator_h,
                                "verdict": verdict,
                                "risk_level": risk_level,
                                "confidence": float(confidence),
                                "routing_path": routing_path,
                                "snapshot": ai_snapshot or {},
                                "model_version": model_version,
                                "prompt_version": prompt_version,
                                "policy_version": policy_version,
                                "hit_count": hit_count + 1,
                                "created_at": created_at,
                                "expires_at": expires_at,
                            }
                            with self._lock:
                                self._put_memory_locked(key, item, now)
                            return self._format_cache_hit(item, lookup_latency_ms=elapsed_ms)
        except Exception as exc:
            logger.warning("Tier-2 Cache Postgres lookup failed (falling back to memory): %s", exc)

        return None

    def lookup(
        self,
        input_type: str,
        content: str,
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> Optional[Dict[str, Any]]:
        """
        Check if an authentic Tier-2 analysis exists in L1 memory or L2 PostgreSQL cache.
        Returns cached result dictionary if valid and unexpired; None otherwise.
        """
        memory_hit = self.lookup_memory(
            input_type=input_type,
            content=content,
            model_version=model_version,
            prompt_version=prompt_version,
            policy_version=policy_version,
        )
        if memory_hit is not None:
            return memory_hit
        return self.lookup_postgres(
            input_type=input_type,
            content=content,
            model_version=model_version,
            prompt_version=prompt_version,
            policy_version=policy_version,
        )

    def _build_store_record(
        self,
        input_type: str,
        content: str,
        raw_result: Dict[str, Any],
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> Optional[Dict[str, Any]]:
        routing_path = raw_result.get("routing_path", "")
        if routing_path not in ("TIER_2_FORENSIC_COUNCIL", "TIER_2_CLOUD_FALLBACK"):
            logger.debug(f"Skipping cache store for non-tier2 routing path: {routing_path}")
            return None

        exact_h = compute_exact_hash(content, input_type=input_type)
        indicator_h = compute_indicator_hash(content, input_type=input_type)
        key = self._cache_key(input_type, exact_h, model_version, prompt_version, policy_version)
        now = self._now()

        verdict, _ = _resolve_verdict_and_label(raw_result)
        if verdict == "UNKNOWN":
            expires_at = now + timedelta(hours=self.default_unknown_ttl_hours)
        else:
            # SMS containing URLs can turn malicious quickly; cap TTL to default_url_ttl_days (3d).
            has_url = input_type == "URL" or bool(URL_RE.search(content))
            ttl_days = self.default_url_ttl_days if has_url else self.default_sms_ttl_days
            expires_at = now + timedelta(days=ttl_days)

        default_risk = "HIGH" if verdict == "SCAM_RISK" else ("UNKNOWN" if verdict == "UNKNOWN" else "LOW")
        risk_level = raw_result.get("risk_level") or default_risk
        confidence = float(raw_result.get("final_confidence", 0.90))

        snapshot = {
            "scam_type": raw_result.get("scam_type"),
            "explanation": raw_result.get("explanation"),
            "scan_id": raw_result.get("scan_id"),
            "model_name": raw_result.get("model_name"),
            "scam_probability": raw_result.get("scam_probability"),
            "council_deliberation": raw_result.get("council_deliberation"),
            "tier1_telemetry": raw_result.get("tier1_telemetry"),
            "tier2_telemetry": raw_result.get("tier2_telemetry"),
        }

        return {
            "key": key,
            "input_type": input_type,
            "exact_hash": exact_h,
            "indicator_hash": indicator_h,
            "verdict": verdict,
            "risk_level": risk_level,
            "confidence": confidence,
            "routing_path": routing_path,
            "snapshot": snapshot,
            "model_version": model_version,
            "prompt_version": prompt_version,
            "policy_version": policy_version,
            "hit_count": 0,
            "created_at": now,
            "expires_at": expires_at,
        }

    def store_memory_record(self, record: Dict[str, Any]) -> None:
        """Persist a prepared cache record synchronously into the bounded L1 LRU cache."""
        with self._lock:
            self._put_memory_locked(record["key"], dict(record), record["created_at"])

    def store_postgres_record(self, record: Dict[str, Any]) -> None:
        """Persist a prepared cache record into L2 PostgreSQL via the shared connection pool."""
        try:
            from psycopg.types.json import Json
            with get_connection(self.database_url, connect_timeout=1.0) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO ai_analysis_cache (
                            input_type, exact_hash, indicator_hash, verdict, risk_level,
                            confidence, routing_path, ai_snapshot, model_version, prompt_version,
                            policy_version, created_at, expires_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (input_type, exact_hash, model_version, prompt_version, policy_version)
                        DO UPDATE SET
                            indicator_hash = EXCLUDED.indicator_hash,
                            verdict = EXCLUDED.verdict,
                            risk_level = EXCLUDED.risk_level,
                            confidence = EXCLUDED.confidence,
                            routing_path = EXCLUDED.routing_path,
                            ai_snapshot = EXCLUDED.ai_snapshot,
                            expires_at = EXCLUDED.expires_at
                        """,
                        (
                            record["input_type"], record["exact_hash"], record["indicator_hash"],
                            record["verdict"], record["risk_level"], record["confidence"],
                            record["routing_path"], Json(record["snapshot"]), record["model_version"],
                            record["prompt_version"], record["policy_version"], record["created_at"],
                            record["expires_at"],
                        ),
                    )
                    conn.commit()
                    logger.info(
                        f"Tier-2 Cache stored in Postgres: exact_hash={record['exact_hash'][:12]}, verdict={record['verdict']}"
                    )
        except Exception as exc:
            logger.warning("Tier-2 Cache Postgres store failed (retained in memory): %s", exc)

    def store_memory_and_prepare_l2(
        self,
        input_type: str,
        content: str,
        raw_result: Dict[str, Any],
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> Optional[Callable[[], None]]:
        """Write L1 RAM immediately and return a callable for background L2 Postgres persistence."""
        record = self._build_store_record(
            input_type=input_type,
            content=content,
            raw_result=raw_result,
            model_version=model_version,
            prompt_version=prompt_version,
            policy_version=policy_version,
        )
        if record is None:
            return None
        self.store_memory_record(record)
        return lambda: self.store_postgres_record(record)

    def store(
        self,
        input_type: str,
        content: str,
        raw_result: Dict[str, Any],
        model_version: str = DEFAULT_MODEL_VERSION,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> bool:
        """
        Store a successful Tier-2 analysis (including tri-state SCAM_RISK, LOW_RISK, UNKNOWN).
        Strict Invariant: NEVER store failures, degraded fallbacks, or Tier 1 direct exits.
        """
        l2_task = self.store_memory_and_prepare_l2(
            input_type=input_type,
            content=content,
            raw_result=raw_result,
            model_version=model_version,
            prompt_version=prompt_version,
            policy_version=policy_version,
        )
        if l2_task is None:
            return False
        l2_task()
        return True

    def _format_cache_hit(self, item: Dict[str, Any], lookup_latency_ms: float = 0.0) -> Dict[str, Any]:
        snapshot = item.get("snapshot") or {}
        verdict = item["verdict"]
        final_label = (
            "SCAM-RISK" if verdict == "SCAM_RISK"
            else "UNKNOWN" if verdict == "UNKNOWN"
            else "LOW-RISK"
        )
        cached_scam_prob = snapshot.get("scam_probability")
        if cached_scam_prob is None:
            t2_tel = snapshot.get("tier2_telemetry") or {}
            if isinstance(t2_tel, dict) and t2_tel.get("consensus_score") is not None:
                cached_scam_prob = t2_tel.get("consensus_score")
        return {
            "is_scam": (verdict == "SCAM_RISK"),
            "is_unknown": (verdict == "UNKNOWN"),
            "final_label": final_label,
            "final_confidence": float(item["confidence"]),
            "scam_probability": float(cached_scam_prob) if cached_scam_prob is not None else None,
            "risk_level": item["risk_level"],
            "scam_type": snapshot.get("scam_type") or "Tái sử dụng phân tích chuyên sâu",
            "explanation": snapshot.get("explanation") or "Kết quả tái sử dụng từ lần phân tích Tier-2 trước.",
            "model_name": snapshot.get("model_name") or item.get("model_version") or DEFAULT_MODEL_VERSION,
            "routing_path": "CACHE_HIT_TIER_2",
            "routing_reason": "Tái sử dụng kết quả phân tích chuyên sâu trước đó (không gọi lại Cloud LLM).",
            "decided_by": "CACHE",
            "tier_used": "Tier 2 (Cached Forensic Analysis)",
            "escalated": True,
            "total_cost_usd": 0.0,
            "total_latency_ms": round(lookup_latency_ms, 2),
            "cached_at": item["created_at"].isoformat(),
            "source_scan_id": snapshot.get("scan_id"),
            "council_deliberation": snapshot.get("council_deliberation"),
            "tier1_telemetry": snapshot.get("tier1_telemetry"),
            "tier2_telemetry": snapshot.get("tier2_telemetry"),
            "hit_count": item["hit_count"],
        }
