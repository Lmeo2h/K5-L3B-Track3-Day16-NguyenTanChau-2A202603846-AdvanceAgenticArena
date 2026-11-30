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

import json
import re
import unicodedata

from arena.model import is_degraded

from harness.middleware import Middleware

#: Độ dài tối thiểu sau chuẩn hoá để một câu trích được bộ chấm công nhận.
MIN_SUPPORT_CHARS = 12

_WS_RE = re.compile(r"\s+")
_DOC_ID_RE = re.compile(r"doc-\d{4}")


def _norm(text: str) -> str:
    """Chuẩn hoá NFC + casefold + gộp khoảng trắng, khớp với luật chấm."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _norm_lines(text: str) -> tuple[str, ...]:
    """Tách văn bản thành các dòng không rỗng đã chuẩn hoá."""
    return tuple(
        line for line in (_norm(raw) for raw in text.splitlines()) if line
    )


def _supports(lines: tuple[str, ...], norm_claim: str) -> bool:
    """Câu trích phải đủ dài và nằm gọn nguyên văn trong MỘT dòng."""
    if len(norm_claim) < MIN_SUPPORT_CHARS:
        return False
    return any(norm_claim in line for line in lines)


def _observed_norm_lines(observations: list) -> tuple[str, ...]:
    """Trích các dòng đã chuẩn hoá từ toàn bộ quan sát, kể cả snippet JSON."""
    lines: list[str] = []
    for obs in observations:
        if not isinstance(obs, str) or not obs:
            continue
        trimmed = obs.strip()
        if trimmed.startswith("[") and trimmed.endswith("]"):
            try:
                parsed = json.loads(obs)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
                for item in parsed:
                    for field in ("title", "snippet"):
                        value = item.get(field)
                        if isinstance(value, str) and value:
                            lines.extend(_norm_lines(value))
                continue
        lines.extend(_norm_lines(obs))
    return tuple(lines)


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def wrap_tool_call(self, ctx, call, name, args):
        result = call(name, args)
        if result is None or not getattr(result, "ok", False):
            return result

        content = getattr(result, "content", "")
        if not isinstance(content, str):
            return result

        if name == "fetch_doc" and isinstance(args, dict):
            doc_id = args.get("doc_id")
            if isinstance(doc_id, str) and doc_id and "[NOISE:" not in content:
                fetched_any = ctx.state.setdefault("cc_fetched_ids", [])
                if doc_id not in fetched_any:
                    fetched_any.append(doc_id)
                if not is_degraded(content):
                    fetched_clean = ctx.state.setdefault("cc_fetched_clean_ids", [])
                    if doc_id not in fetched_clean:
                        fetched_clean.append(doc_id)
        elif name == "search" and "[NOISE:" not in content:
            searched = ctx.state.setdefault("cc_searched_ids", [])
            for doc_id in _DOC_ID_RE.findall(content):
                if doc_id not in searched:
                    searched.append(doc_id)

        return result

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return {}
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims or ctx.corpus is None:
            return report

        observed_text = ctx.observed_text
        observed_lines = _observed_norm_lines(ctx.observations)
        fetched_clean = set(ctx.state.get("cc_fetched_clean_ids", ()))
        fetched_any = set(ctx.state.get("cc_fetched_ids", ()))
        searched = set(ctx.state.get("cc_searched_ids", ()))
        mentioned = set(_DOC_ID_RE.findall(observed_text))

        # Chỉ xét các tài liệu lượt chạy thực sự đã quan sát để tránh `UNRETRIEVED`.
        # Ưu tiên tài liệu đã fetch nguyên vẹn (tier 1) trước snippet/cắt cụt (tier 2).
        tier1_docs = []
        tier1_ids: set[str] = set()
        tier1_full_body: set[str] = set()
        tier2_docs = []
        tier2_ids: set[str] = set()

        for doc in ctx.corpus.docs:
            has_full = bool(doc.body) and doc.body in observed_text
            if has_full or doc.doc_id in fetched_clean:
                tier1_docs.append(doc)
                tier1_ids.add(doc.doc_id)
                if has_full:
                    tier1_full_body.add(doc.doc_id)
            elif doc.doc_id in fetched_any or doc.doc_id in searched or doc.doc_id in mentioned:
                tier2_docs.append(doc)
                tier2_ids.add(doc.doc_id)

        observed_ids = tier1_ids | tier2_ids
        doc_lines = {doc.doc_id: _norm_lines(doc.body) for doc in tier1_docs + tier2_docs}

        reattributed = 0
        updated_claims: list = []

        for claim in claims:
            if not isinstance(claim, dict):
                updated_claims.append(claim)
                continue

            text = claim.get("text")
            if not isinstance(text, str):
                updated_claims.append(claim)
                continue

            norm_text = _norm(text)
            if len(norm_text) < MIN_SUPPORT_CHARS:
                updated_claims.append(claim)
                continue

            cur_raw = claim.get("doc_id")
            cur_id = cur_raw.strip() if isinstance(cur_raw, str) else ""

            # 1. Tài liệu hiện tại đã được đọc và thực sự chứa nguyên văn câu trên một dòng.
            if cur_id in observed_ids and _supports(doc_lines[cur_id], norm_text):
                if cur_id != cur_raw:
                    updated_claims.append({**claim, "doc_id": cur_id})
                else:
                    updated_claims.append(claim)
                continue

            # 2. Tìm trong tài liệu đã fetch sạch (tier 1).
            matched_id = ""
            for doc in tier1_docs:
                if not _supports(doc_lines[doc.doc_id], norm_text):
                    continue
                if doc.doc_id in tier1_full_body or _supports(observed_lines, norm_text):
                    matched_id = doc.doc_id
                    break

            # 3. Dự phòng: tài liệu có trong kết quả search hoặc fetch bị cắt (tier 2)
            #    nhưng dòng trích dẫn phải thực sự nằm trong phần đã quan sát.
            if not matched_id and _supports(observed_lines, norm_text):
                for doc in tier2_docs:
                    if _supports(doc_lines[doc.doc_id], norm_text):
                        matched_id = doc.doc_id
                        break

            if matched_id:
                updated_claims.append({**claim, "doc_id": matched_id})
                reattributed += 1
            else:
                # Không tìm thấy nguồn đã quan sát -> giữ nguyên cho `critic` xử lý.
                updated_claims.append(claim)

        report = dict(report)
        report["claims"] = updated_claims
        report["citations"] = sorted(
            {
                c["doc_id"].strip()
                for c in updated_claims
                if isinstance(c, dict)
                and isinstance(c.get("doc_id"), str)
                and c["doc_id"].strip()
            }
        )
        ctx.state["citation_reattributed"] = reattributed
        return report
