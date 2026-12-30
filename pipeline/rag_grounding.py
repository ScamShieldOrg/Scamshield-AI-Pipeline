"""RAG grounding verification and council deliberation highlight resolution."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .forensic_council import filter_cited_chunk_ids
from .sensitive_highlights import (
    extract_verified_sensitive_highlights,
    recalibrate_highlights_severity,
)


def has_strong_non_rag_consensus(
    council_res: Dict[str, Any],
    final_label: str,
    *,
    url_threat_match: bool = False,
) -> bool:
    """
    Allow UNGROUNDED_ADVISORY only for strong SCAM-RISK consensus or verified URL threat matches.
    LOW-RISK verdicts that ignore retrieved RAG evidence must fail closed to UNKNOWN.
    """
    if final_label != "SCAM-RISK" or council_res.get("degraded_fallback"):
        return False
    if url_threat_match:
        return True

    raw_votes = council_res.get("specialist_votes")
    if isinstance(raw_votes, dict):
        votes = [(k, v) for k, v in raw_votes.items() if isinstance(v, dict)]
    elif isinstance(raw_votes, list):
        votes = [(str(v.get("role_key") or i), v) for i, v in enumerate(raw_votes) if isinstance(v, dict)]
    else:
        return False

    live_votes = [(k, v) for k, v in votes if v.get("status") != "DEGRADED_FALLBACK"]
    # Full 3-agent unanimous live SCAM-RISK consensus
    if len(live_votes) >= 3 and all(v.get("vote") == "SCAM-RISK" for _, v in live_votes):
        return True

    # 2-investigator consensus requires explicit high scam probability (>= 0.75)
    investigators = [
        v for k, v in live_votes
        if k in {"cyber_financial_analyst", "psycholinguistic_slang_profiler"}
        or v.get("role_id") in {"ROLE_CYBER_BANK", "ROLE_PSYCHO_TEENCODE"}
    ]
    if len(investigators) == 2 and all(
        v.get("vote") == "SCAM-RISK" and float(v.get("scam_prob", 0.0)) >= 0.75
        for v in investigators
    ):
        return True
    return False


def enforce_rag_grounding(
    rag_chunks: List[Dict[str, Any]],
    rag_prompt: str,
    cited_chunk_ids: List[int],
    final_label: str,
    risk_level: str,
    explanation: str,
    specialist_votes: Optional[Dict[str, Any]] = None,
    *,
    strong_non_rag_consensus: bool = False,
) -> tuple[str, str, str, str]:
    """Verify RAG citations; preserve strong SCAM-RISK consensus as UNGROUNDED_ADVISORY."""
    if not rag_chunks:
        return final_label, risk_level, explanation, "NO_RAG_EVIDENCE"

    if not cited_chunk_ids and strong_non_rag_consensus and final_label == "SCAM-RISK":
        if isinstance(specialist_votes, dict):
            for vote in specialist_votes.values():
                if not isinstance(vote, dict):
                    continue
                vote["cited_chunk_ids"] = []
                vote["grounding_status"] = "UNGROUNDED_ADVISORY"
        return final_label, risk_level, explanation, "UNGROUNDED_ADVISORY"

    if isinstance(specialist_votes, dict):
        for vote in specialist_votes.values():
            if not isinstance(vote, dict):
                continue
            vote_cites = filter_cited_chunk_ids(vote.get("cited_chunk_ids"), rag_prompt)
            vote["cited_chunk_ids"] = vote_cites
            if not vote_cites:
                vote["grounding_status"] = "UNGROUNDED_REJECTED"
                vote["analysis"] = "Giải thích bị từ chối do thiếu trích dẫn bằng chứng RAG đã xác thực."
                if "rationale" in vote:
                    vote["rationale"] = vote["analysis"]
            else:
                vote["grounding_status"] = "VERIFIED"

    if not cited_chunk_ids:
        return (
            "UNKNOWN",
            "MEDIUM",
            "Giải thích của AI không có trích dẫn bằng chứng RAG đã xác thực nên đã bị gắn cờ và hạ về UNKNOWN để hậu kiểm.",
            "UNGROUNDED_DOWNGRADED",
        )
    return final_label, risk_level, explanation, "VERIFIED"


def resolve_council_deliberation(
    original_message: str,
    council_res: Dict[str, Any],
    final_label: str,
) -> Optional[Dict[str, Any]]:
    deliberation = council_res.get("council_deliberation")
    if not isinstance(deliberation, dict):
        return deliberation

    updated = dict(deliberation)
    raw_votes = council_res.get("specialist_votes")
    votes_list = (
        list(raw_votes.values())
        if isinstance(raw_votes, dict)
        else (raw_votes if isinstance(raw_votes, list) else [])
    )
    existing = updated.get("sensitive_highlights")
    has_explicit_vote_phrases = any(
        isinstance(vote, dict)
        and isinstance(vote.get("sensitive_phrases"), list)
        and len(vote["sensitive_phrases"]) > 0
        for vote in votes_list
    )

    if has_explicit_vote_phrases:
        updated["sensitive_highlights"] = extract_verified_sensitive_highlights(
            original_message, votes_list, final_label
        )
    elif isinstance(existing, list) and existing:
        recalibrated = (
            recalibrate_highlights_severity(existing, final_label)
            if final_label != council_res.get("final_label")
            else existing
        )
        updated["sensitive_highlights"] = extract_verified_sensitive_highlights(
            original_message,
            [
                {"role_id": item.get("source_role", "TIER2_CLOUD"), "sensitive_phrases": [item]}
                for item in recalibrated
                if isinstance(item, dict)
            ],
            final_label,
        )
    else:
        updated["sensitive_highlights"] = extract_verified_sensitive_highlights(
            original_message, votes_list, final_label
        )
    return updated
