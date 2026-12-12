from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, TypedDict


class SensitiveHighlight(TypedDict):
    phrase: str
    category: str
    severity: str
    reason: str
    source_role: str


MIN_PHRASE_LEN = 2
MAX_PHRASE_LEN = 80
MAX_REASON_LEN = 160
DEFAULT_SOURCE_ROLE = "TIER2_CLOUD"
PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")

ALLOWED_CATEGORIES: FrozenSet[str] = frozenset(
    {
        "urgency",
        "financial",
        "credential",
        "impersonation",
        "link_or_contact",
        "manipulation",
    }
)

CATEGORY_ALIASES: Dict[str, str] = {
    "urgency": "urgency",
    "time_pressure": "urgency",
    "pressure": "urgency",
    "deadline": "urgency",
    "threat": "urgency",
    "khan_cap": "urgency",
    "ap_luc": "urgency",
    "financial": "financial",
    "money": "financial",
    "payment": "financial",
    "transfer": "financial",
    "bank": "financial",
    "banking": "financial",
    "account": "financial",
    "financial_lure": "financial",
    "lure": "financial",
    "reward": "financial",
    "tai_chinh": "financial",
    "chuyen_khoan": "financial",
    "credential": "credential",
    "credentials": "credential",
    "otp": "credential",
    "password": "credential",
    "pii": "credential",
    "identity": "credential",
    "auth": "credential",
    "authentication": "credential",
    "biometric": "credential",
    "data_harvesting": "credential",
    "thong_tin_nhay_cam": "credential",
    "impersonation": "impersonation",
    "authority": "impersonation",
    "authority_impersonation": "impersonation",
    "brand_impersonation": "impersonation",
    "spoofing": "impersonation",
    "mao_danh": "impersonation",
    "gia_mao": "impersonation",
    "link_or_contact": "link_or_contact",
    "link": "link_or_contact",
    "url": "link_or_contact",
    "domain": "link_or_contact",
    "contact": "link_or_contact",
    "phone": "link_or_contact",
    "channel": "link_or_contact",
    "suspicious_channel": "link_or_contact",
    "suspicious_link": "link_or_contact",
    "app": "link_or_contact",
    "apk": "link_or_contact",
    "lien_ket": "link_or_contact",
    "manipulation": "manipulation",
    "social_engineering": "manipulation",
    "psychological": "manipulation",
    "teencode": "manipulation",
    "evasion": "manipulation",
    "slang": "manipulation",
    "scam": "manipulation",
    "thao_tung": "manipulation",
}

CATEGORY_PRIORITY: Dict[str, int] = {
    "credential": 6,
    "financial": 5,
    "impersonation": 4,
    "link_or_contact": 3,
    "urgency": 2,
    "manipulation": 1,
}

DANGER_CATEGORIES: FrozenSet[str] = frozenset(
    {
        "credential",
        "financial",
        "impersonation",
        "link_or_contact",
    }
)

LOW_RISK_LABELS: FrozenSet[str] = frozenset(
    {
        "LOW-RISK",
        "LOW_RISK",
        "SAFE",
        "HAM",
    }
)

DEFAULT_REASONS: Dict[Tuple[str, str], str] = {
    ("danger", "credential"): "Yêu cầu hoặc đề cập thông tin xác thực nhạy cảm như mã OTP, mật khẩu hay giấy tờ cá nhân.",
    ("danger", "financial"): "Đề cập trực tiếp đến giao dịch tài chính, chuyển tiền hoặc yêu cầu về tài khoản.",
    ("danger", "impersonation"): "Có dấu hiệu mạo danh cơ quan chức năng, ngân hàng hoặc tổ chức uy tín.",
    ("danger", "link_or_contact"): "Chứa liên kết, ứng dụng hoặc kênh liên hệ ngoài hệ thống chính thức.",
    ("danger", "urgency"): "Tạo áp lực thời gian gấp gáp để thúc ép hành động thiếu kiểm chứng.",
    ("danger", "manipulation"): "Sử dụng ngôn từ thao túng tâm lý hoặc biến thể né bộ lọc an ninh.",
    ("warning", "urgency"): "Tạo áp lực thời gian gấp rút nhằm gây hoang mang và thúc giục làm theo.",
    ("warning", "manipulation"): "Có dấu hiệu dẫn dụ tâm lý hoặc sử dụng ngôn từ ngụy trang bất thường.",
    ("warning", "credential"): "Đề cập thông tin xác thực hoặc giấy tờ cá nhân cần đặc biệt cảnh giác.",
    ("warning", "financial"): "Liên quan đến tiền bạc hoặc giao dịch tài khoản cần kiểm chứng lại.",
    ("warning", "impersonation"): "Nhắc đến cơ quan hoặc tổ chức cần đối chiếu qua kênh liên hệ chính thức.",
    ("warning", "link_or_contact"): "Chứa đường dẫn hoặc đầu mối liên hệ cần kiểm tra kỹ trước khi tương tác.",
    ("info", "credential"): "Chứa thông tin xác thực nhạy cảm; tuyệt đối không chia sẻ cho bất kỳ ai.",
    ("info", "financial"): "Liên quan đến tài khoản hoặc giao dịch tài chính; hãy kiểm tra trên ứng dụng chính thức.",
    ("info", "impersonation"): "Đề cập tên đơn vị hoặc tổ chức; luôn đối chiếu đúng nguồn gửi chính thức.",
    ("info", "link_or_contact"): "Chứa liên kết hoặc kênh liên hệ; chỉ mở khi xác nhận đúng địa chỉ chính thức.",
    ("info", "urgency"): "Có mốc thời gian xử lý; nên bình tĩnh kiểm tra lại thông tin trước khi thao tác.",
    ("info", "manipulation"): "Cụm từ cần lưu ý ngữ cảnh để tránh hiểu nhầm khi giao dịch.",
}

_ALL_DEFAULT_REASONS: FrozenSet[str] = frozenset(DEFAULT_REASONS.values())

_HEURISTIC_RULES: Tuple[Tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"\bmã\s+otp\b|\bma\s+otp\b|\botp\b", re.IGNORECASE),
        "credential",
        "Đề cập mã OTP là thông tin xác thực tuyệt đối không được chia sẻ.",
    ),
    (
        re.compile(r"\bmật\s+khẩu\b|\bmat\s+khau\b", re.IGNORECASE),
        "credential",
        "Đề cập mật khẩu là thông tin bảo mật không được cung cấp qua tin nhắn.",
    ),
    (
        re.compile(
            r"\bcăn\s+cước(?:\s+công\s+dân)?\b|\bcan\s+cuoc(?:\s+cong\s+dan)?\b|\bcccd\b|\bcmnd\b",
            re.IGNORECASE,
        ),
        "credential",
        "Đề cập số định danh cá nhân (CCCD/CMND) nhạy cảm cần bảo mật.",
    ),
    (
        re.compile(r"\bsinh\s+trắc\s+học\b|\bsinh\s+trac\s+hoc\b", re.IGNORECASE),
        "credential",
        "Đề cập xác thực sinh trắc học thường bị lợi dụng để dụ truy cập liên kết giả.",
    ),
    (
        re.compile(r"\bmã\s+xác\s+(?:thực|nhận)\b|\bma\s+xac\s+(?:thuc|nhan)\b", re.IGNORECASE),
        "credential",
        "Đề cập mã xác thực cá nhân không nên tiết lộ cho người khác.",
    ),
    (
        re.compile(r"\btài\s+khoản\s+tạm\s+giữ\b|\btai\s+khoan\s+tam\s+giu\b", re.IGNORECASE),
        "financial",
        "Đề cập tài khoản tạm giữ là dấu hiệu đặc trưng của kịch bản lừa đảo.",
    ),
    (
        re.compile(r"\bchuyển\s+khoản\b|\bchuyen\s+khoan\b", re.IGNORECASE),
        "financial",
        "Có nội dung liên quan đến chuyển khoản cần xác minh trực tiếp trước khi thực hiện.",
    ),
    (
        re.compile(r"\bchuyển\s+tiền\b|\bchuyen\s+tien\b", re.IGNORECASE),
        "financial",
        "Có nội dung liên quan đến chuyển tiền cần kiểm chứng qua kênh chính thức.",
    ),
    (
        re.compile(r"\brửa\s+tiền\b|\brua\s+tien\b", re.IGNORECASE),
        "financial",
        "Đề cập cáo buộc rửa tiền nhằm đe dọa và gây hoảng loạn cho người nhận.",
    ),
    (
        re.compile(r"\btrúng\s+thưởng\b|\btrung\s+thuong\b", re.IGNORECASE),
        "financial",
        "Dùng mồi nhử trúng thưởng để dụ cung cấp thông tin hoặc nộp phí.",
    ),
    (
        re.compile(r"\bviện\s+kiểm\s+sát\b|\bvien\s+kiem\s+sat\b", re.IGNORECASE),
        "impersonation",
        "Đề cập Viện kiểm sát là thủ đoạn phổ biến trong kịch bản mạo danh cơ quan tố tụng.",
    ),
    (
        re.compile(r"\bcông\s+an\b|\bcong\s+an\b", re.IGNORECASE),
        "impersonation",
        "Đề cập cơ quan công an cần xác minh trực tiếp, không làm việc qua tin nhắn.",
    ),
    (
        re.compile(r"\blệnh\s+bắt\b|\blenh\s+bat\b", re.IGNORECASE),
        "impersonation",
        "Đe dọa lệnh bắt để gây sợ hãi và ép nạn nhân làm theo yêu cầu.",
    ),
    (
        re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE),
        "link_or_contact",
        "Chứa đường liên kết cần kiểm tra nguồn gốc chính thức trước khi truy cập.",
    ),
    (
        re.compile(r"\bcài\s+app\b|\bcai\s+app\b|\btải\s+app\b|\btai\s+app\b|\bfile\s+apk\b", re.IGNORECASE),
        "link_or_contact",
        "Yêu cầu cài ứng dụng bên ngoài có nguy cơ chứa mã độc đánh cắp dữ liệu.",
    ),
    (
        re.compile(
            r"\bkhóa\s+tài\s+khoản\b|\bkhoa\s+tai\s+khoan\b|\btạm\s+khóa\b|\btam\s+khoa\b|\bbị\s+khóa\b|\bbi\s+khoa\b",
            re.IGNORECASE,
        ),
        "urgency",
        "Đe dọa khóa tài khoản nhằm thúc ép người nhận thao tác vội vàng.",
    ),
    (
        re.compile(r"\btrong\s+24h\b|\btrong\s+24\s*giờ\b|\btrong\s+24\s*gio\b", re.IGNORECASE),
        "urgency",
        "Đặt hạn chót 24h để tạo áp lực thời gian gấp gáp.",
    ),
    (
        re.compile(r"\bkhẩn\s+cấp\b|\bkhan\s+cap\b|\bngay\s+lập\s+tức\b|\bngay\s+lap\s+tuc\b|\blập\s+tức\b|\blap\s+tuc\b", re.IGNORECASE),
        "urgency",
        "Sử dụng từ ngữ khẩn cấp để gây sức ép tâm lý.",
    ),
    (
        re.compile(r"\bt4i\s+kh04n\b|\bn9an\s+h4n9\b|\bx4c\s+thuc\b|\bl1nk\b|\bvui\s+l0ng\b", re.IGNORECASE),
        "manipulation",
        "Cố tình biến dạng chữ thành teencode để né bộ lọc an ninh.",
    ),
)


def normalize_category(raw_category: Any) -> str:
    if not isinstance(raw_category, str):
        return "manipulation"
    key = re.sub(r"[\s\-]+", "_", raw_category.strip().lower())
    if key in ALLOWED_CATEGORIES:
        return key
    return CATEGORY_ALIASES.get(key, "manipulation")


def resolve_severity(final_label: str, category: str) -> str:
    normalized_label = str(final_label or "").strip().upper()
    if normalized_label in LOW_RISK_LABELS:
        return "info"
    normalized_category = normalize_category(category)
    return "danger" if normalized_category in DANGER_CATEGORIES else "warning"


def _normalize_reason(raw_reason: Any, severity: str, category: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw_reason).strip() if isinstance(raw_reason, str) else ""
    if not cleaned:
        return DEFAULT_REASONS[(severity, category)]
    if len(cleaned) > MAX_REASON_LEN:
        return cleaned[: MAX_REASON_LEN - 3].rstrip() + "..."
    return cleaned


def _build_whitespace_tolerant_pattern(phrase: str) -> Optional[str]:
    tokens = [token for token in re.split(r"\s+", phrase.strip()) if token]
    if not tokens:
        return None
    return r"\s+".join(re.escape(token) for token in tokens)


def _project_nfc_with_offsets(text: str) -> Tuple[str, List[Tuple[int, int]]]:
    nfc_chars: List[str] = []
    offsets: List[Tuple[int, int]] = []
    idx = 0
    length = len(text)
    while idx < length:
        start = idx
        idx += 1
        while idx < length and unicodedata.combining(text[idx]) != 0:
            idx += 1
        cluster = unicodedata.normalize("NFC", text[start:idx])
        for ch in cluster:
            nfc_chars.append(ch)
            offsets.append((start, idx))
    return "".join(nfc_chars), offsets


def find_verbatim_span(original_message: str, phrase: str) -> Optional[Tuple[int, int]]:
    if not isinstance(original_message, str) or not isinstance(phrase, str):
        return None
    pattern = _build_whitespace_tolerant_pattern(phrase)
    if pattern is None:
        return None
    match = re.search(pattern, original_message, re.IGNORECASE)
    if match is not None:
        return (match.start(), match.end())

    nfc_pattern = _build_whitespace_tolerant_pattern(unicodedata.normalize("NFC", phrase))
    if nfc_pattern is None:
        return None
    nfc_text, offsets = _project_nfc_with_offsets(original_message)
    nfc_match = re.search(nfc_pattern, nfc_text, re.IGNORECASE)
    if nfc_match is None or nfc_match.end() <= nfc_match.start():
        return None
    return (offsets[nfc_match.start()][0], offsets[nfc_match.end() - 1][1])


def project_highlights_to_message(
    original_message: str,
    highlights: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not isinstance(original_message, str) or not isinstance(highlights, Sequence) or isinstance(highlights, (str, bytes)):
        return []
    projected: List[Dict[str, Any]] = []
    for item in highlights:
        if not isinstance(item, dict):
            continue
        raw_phrase = item.get("phrase")
        if not isinstance(raw_phrase, str) or not raw_phrase.strip():
            continue
        span = find_verbatim_span(original_message, raw_phrase)
        if span is None:
            continue
        updated = dict(item)
        updated["phrase"] = original_message[span[0] : span[1]]
        projected.append(updated)
    return projected


def _build_verified_candidate(
    original_message: str,
    raw_phrase: Any,
    raw_category: Any,
    raw_reason: Any,
    final_label: str,
    source_role: str,
) -> Optional[Tuple[int, int, int, SensitiveHighlight]]:
    if not isinstance(raw_phrase, str):
        return None
    phrase = raw_phrase.strip()
    if len(phrase) < MIN_PHRASE_LEN or len(phrase) > MAX_PHRASE_LEN:
        return None
    if "redacted" in phrase.lower() or PLACEHOLDER_RE.search(phrase):
        return None

    span = find_verbatim_span(original_message, phrase)
    if span is None:
        return None

    verbatim = original_message[span[0] : span[1]]
    category = normalize_category(raw_category)
    severity = resolve_severity(final_label, category)
    reason = _normalize_reason(raw_reason, severity, category)
    highlight: SensitiveHighlight = {
        "phrase": verbatim,
        "category": category,
        "severity": severity,
        "reason": reason,
        "source_role": source_role,
    }
    return (span[0], span[1], CATEGORY_PRIORITY[category], highlight)


def extract_verified_sensitive_highlights(
    original_message: str,
    specialist_results: Sequence[Dict[str, Any]],
    final_label: str,
    max_items: int = 8,
) -> List[Dict[str, Any]]:
    if not isinstance(original_message, str) or not original_message.strip() or max_items <= 0:
        return []
    if not isinstance(specialist_results, Sequence) or isinstance(specialist_results, (str, bytes)):
        return []

    candidates: List[Tuple[int, int, int, SensitiveHighlight]] = []
    for result in specialist_results:
        if not isinstance(result, dict):
            continue
        source_role = str(result.get("role_id") or result.get("role_key") or DEFAULT_SOURCE_ROLE).strip() or DEFAULT_SOURCE_ROLE

        specialist_candidates: List[Tuple[int, int, int, SensitiveHighlight]] = []
        raw_phrases = result.get("sensitive_phrases")
        if isinstance(raw_phrases, list):
            for entry in raw_phrases:
                if isinstance(entry, dict):
                    cand = _build_verified_candidate(
                        original_message,
                        entry.get("phrase"),
                        entry.get("category"),
                        entry.get("reason"),
                        final_label,
                        source_role,
                    )
                elif isinstance(entry, str):
                    cand = _build_verified_candidate(
                        original_message,
                        entry,
                        None,
                        None,
                        final_label,
                        source_role,
                    )
                else:
                    cand = None
                if cand is not None:
                    specialist_candidates.append(cand)

        if not specialist_candidates:
            raw_cues = result.get("key_cues")
            if isinstance(raw_cues, list):
                for cue in raw_cues:
                    if isinstance(cue, str):
                        cand = _build_verified_candidate(
                            original_message,
                            cue,
                            None,
                            None,
                            final_label,
                            source_role,
                        )
                        if cand is not None:
                            specialist_candidates.append(cand)

        candidates.extend(specialist_candidates)

    candidates.sort(key=lambda item: (-item[2], -(item[1] - item[0]), item[0]))

    accepted: List[Tuple[int, int, SensitiveHighlight]] = []
    seen_phrases: Set[str] = set()
    for start, end, _priority, highlight in candidates:
        if len(accepted) >= max_items:
            break
        phrase_key = highlight["phrase"].casefold()
        if phrase_key in seen_phrases:
            continue
        if any(start < acc_end and end > acc_start for acc_start, acc_end, _ in accepted):
            continue
        seen_phrases.add(phrase_key)
        accepted.append((start, end, highlight))

    accepted.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    return [dict(highlight) for _, _, highlight in accepted]


def recalibrate_highlights_severity(
    highlights: Sequence[Dict[str, Any]],
    final_label: str,
) -> List[Dict[str, Any]]:
    if not isinstance(highlights, Sequence) or isinstance(highlights, (str, bytes)):
        return []
    recalibrated: List[Dict[str, Any]] = []
    for item in highlights:
        if not isinstance(item, dict):
            continue
        category = normalize_category(item.get("category"))
        new_severity = resolve_severity(final_label, category)
        raw_reason = item.get("reason")
        cleaned_reason = re.sub(r"\s+", " ", raw_reason).strip() if isinstance(raw_reason, str) else ""
        if not cleaned_reason or cleaned_reason in _ALL_DEFAULT_REASONS:
            reason = DEFAULT_REASONS[(new_severity, category)]
        else:
            reason = _normalize_reason(cleaned_reason, new_severity, category)
        updated = dict(item)
        updated["category"] = category
        updated["severity"] = new_severity
        updated["reason"] = reason
        recalibrated.append(updated)
    return recalibrated


def extract_heuristic_sensitive_phrases(message: str) -> List[Dict[str, str]]:
    if not isinstance(message, str) or not message.strip():
        return []

    matches: List[Tuple[int, int, Dict[str, str]]] = []
    seen_phrases: Set[str] = set()
    for pattern, category, reason in _HEURISTIC_RULES:
        for match in pattern.finditer(message):
            start, end = match.start(), match.end()
            raw_slice = message[start:end]
            if category == "link_or_contact" and raw_slice.lower().startswith("http"):
                trimmed = raw_slice.rstrip(".,;!?)]}")
                end = start + len(trimmed)
                raw_slice = trimmed
            if len(raw_slice) < MIN_PHRASE_LEN or len(raw_slice) > MAX_PHRASE_LEN:
                continue
            if "redacted" in raw_slice.lower() or PLACEHOLDER_RE.search(raw_slice):
                continue
            phrase_key = raw_slice.casefold()
            if phrase_key in seen_phrases:
                continue
            if any(start < acc_end and end > acc_start for acc_start, acc_end, _ in matches):
                continue
            seen_phrases.add(phrase_key)
            matches.append(
                (
                    start,
                    end,
                    {
                        "phrase": raw_slice,
                        "category": category,
                        "reason": reason,
                    },
                )
            )

    matches.sort(key=lambda item: item[0])
    return [entry for _, _, entry in matches]
