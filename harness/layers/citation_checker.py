"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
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

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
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


def _norm(text: str) -> str:
    """Casefolded NFC with collapsed whitespace, matching the scorer's normaliser."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _line_in_body(text: str, body: str) -> bool:
    """Return True iff `text` matches verbatim within a single non-empty line of `body`."""
    if not isinstance(text, str) or not isinstance(body, str):
        return False
    stripped = text.strip()
    if "\n" in stripped or "\r" in stripped:
        return False
    norm_text = _norm(stripped)
    if len(norm_text) < _MIN_SUPPORT_CHARS:
        return False
    return any(norm_text in _norm(line) for line in body.splitlines())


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
    """Check whether `body` was cleanly observed (allowing prior injection isolation)."""
    if body in observed:
        return True
    if _BLOCK_START in body:
        return _strip_injection_blocks(body) in observed
    return False


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict) or ctx.corpus is None:
            return report
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims:
            return report

        observed = ctx.observed_text
        observed_docs = [
            doc for doc in ctx.corpus.docs if _doc_observed(doc.body, observed)
        ]
        reattributed = 0

        for claim in claims:
            if not isinstance(claim, dict):
                continue
            text = claim.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue

            doc_id = claim.get("doc_id", "")
            current_doc = (
                ctx.corpus.get(doc_id) if isinstance(doc_id, str) and doc_id else None
            )
            if (
                current_doc is not None
                and _doc_observed(current_doc.body, observed)
                and _line_in_body(text, current_doc.body)
            ):
                continue

            replacement = next(
                (doc.doc_id for doc in observed_docs if _line_in_body(text, doc.body)),
                None,
            )
            if replacement is not None and replacement != doc_id:
                claim["doc_id"] = replacement
                reattributed += 1

        report["citations"] = sorted(
            {
                c["doc_id"]
                for c in claims
                if isinstance(c, dict)
                and isinstance(c.get("doc_id"), str)
                and c["doc_id"]
            }
        )
        ctx.state["citations_reattributed"] = (
            ctx.state.get("citations_reattributed", 0) + reattributed
        )
        return report
