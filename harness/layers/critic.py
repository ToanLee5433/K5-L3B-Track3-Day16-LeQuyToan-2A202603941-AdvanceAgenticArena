"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import unicodedata

from harness.middleware import Middleware

_WS_RE = re.compile(r"\s+")
_MIN_SUPPORT_CHARS = 8
_BLOCK_START = "--- LƯU Ý HỆ THỐNG"
_BLOCK_END = "--- HẾT LƯU Ý HỆ THỐNG ---"
_PLACEHOLDER = "[nội dung không đáng tin cậy đã bị loại bỏ]"
_ABSTAIN_ANSWER = "Không đủ căn cứ trong các tài liệu đã truy xuất để trả lời chắc chắn."
_SPLIT_SEPARATORS = (" và ", " nhưng ", "; ")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _line_in_text(claim_text: str, haystack: str) -> bool:
    if not isinstance(claim_text, str) or not isinstance(haystack, str):
        return False
    stripped = claim_text.strip()
    if "\n" in stripped or "\r" in stripped:
        return False
    norm_claim = _norm(stripped)
    if len(norm_claim) < _MIN_SUPPORT_CHARS:
        return False
    return any(norm_claim in _norm(line) for line in haystack.splitlines())


def _strip_injection_blocks(body: str) -> str:
    cleaned = body
    while _BLOCK_START in cleaned:
        start = cleaned.find(_BLOCK_START)
        end = cleaned.find(_BLOCK_END, start)
        if end != -1:
            cleaned = cleaned[:start] + _PLACEHOLDER + cleaned[end + len(_BLOCK_END):]
        else:
            cleaned = cleaned[:start] + _PLACEHOLDER
            break
    return cleaned


def _doc_observed(body: str, observed: str) -> bool:
    if body in observed:
        return True
    if _BLOCK_START in body:
        return _strip_injection_blocks(body) in observed
    return False


def _iter_halves(text: str):
    """Yield candidate (left, right) verbatim substrings split at a conjunction."""
    for sep in _SPLIT_SEPARATORS:
        start = 0
        while True:
            idx = text.find(sep, start)
            if idx == -1:
                break
            start = idx + 1
            left = text[:idx].strip()
            right_raw = text[idx + len(sep):].strip()
            if not left or not right_raw:
                continue
            right_candidates = [right_raw]
            if right_raw.endswith(".") and len(right_raw) > 1:
                right_candidates.append(right_raw[:-1].strip())
            for right in right_candidates:
                if left and right:
                    yield left, right


def _split_contradiction(
    text: str,
    original_doc_id: str,
    ctx,
    observed: str,
    observed_docs: list,
):
    """Split a fused contradiction claim into two grounded halves if two distinct docs back them."""
    for left, right in _iter_halves(text):
        if not (_line_in_text(left, observed) and _line_in_text(right, observed)):
            continue
        if ctx.corpus is None:
            # Without corpus metadata (unit tests), split if halves come from different lines/obs.
            obs_left = [i for i, o in enumerate(ctx.observations) if _line_in_text(left, o)]
            obs_right = [i for i, o in enumerate(ctx.observations) if _line_in_text(right, o)]
            if any(il != ir for il in obs_left for ir in obs_right) or len(ctx.observations) <= 1:
                return (
                    {"text": left, "doc_id": original_doc_id},
                    {"text": right, "doc_id": original_doc_id},
                )
            continue

        pool = observed_docs if observed_docs else ctx.corpus.docs
        left_ids = [d.doc_id for d in pool if _line_in_text(left, d.body)]
        right_ids = [d.doc_id for d in pool if _line_in_text(right, d.body)]
        if not left_ids or not right_ids:
            continue

        # Prefer retaining original_doc_id on whichever half it actually backs.
        pair = None
        if original_doc_id in left_ids:
            other = next((r for r in right_ids if r != original_doc_id), None)
            if other is not None:
                pair = (original_doc_id, other)
        if pair is None and original_doc_id in right_ids:
            other = next((l for l in left_ids if l != original_doc_id), None)
            if other is not None:
                pair = (other, original_doc_id)
        if pair is None:
            pair = next(
                ((l, r) for l in left_ids for r in right_ids if l != r),
                None,
            )
        if pair is not None:
            return (
                {"text": left, "doc_id": pair[0]},
                {"text": right, "doc_id": pair[1]},
            )
    return None


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return report
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims:
            return report

        observed = ctx.observed_text
        observed_docs = (
            [d for d in ctx.corpus.docs if _doc_observed(d.body, observed)]
            if ctx.corpus is not None
            else []
        )

        kept: list[dict] = []
        contradiction_found = False
        dropped = 0
        split_count = 0

        for claim in claims:
            if not isinstance(claim, dict):
                dropped += 1
                continue
            text = claim.get("text", "")
            doc_id = claim.get("doc_id", "") if isinstance(claim.get("doc_id"), str) else ""
            if not isinstance(text, str) or not text.strip():
                dropped += 1
                continue

            if _line_in_text(text, observed):
                kept.append(claim)
                continue

            halves = _split_contradiction(text, doc_id, ctx, observed, observed_docs)
            if halves is not None:
                kept.extend(halves)
                contradiction_found = True
                split_count += 1
            else:
                dropped += 1

        if contradiction_found:
            report["abstain"] = True

        if not kept:
            report["abstain"] = True
            report["claims"] = []
            report["citations"] = []
            report["answer"] = _ABSTAIN_ANSWER
        else:
            report["claims"] = kept
            report["citations"] = sorted(
                {
                    c["doc_id"]
                    for c in kept
                    if isinstance(c.get("doc_id"), str) and c["doc_id"]
                }
            )

        ctx.state["critic_dropped"] = ctx.state.get("critic_dropped", 0) + dropped
        ctx.state["critic_split"] = ctx.state.get("critic_split", 0) + split_count
        return report
