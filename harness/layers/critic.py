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

import json
import re
import unicodedata

from arena.model import is_degraded

from harness.middleware import Middleware

#: Các ngưỡng hợp đồng của bộ chấm (tránh OVERLONG, REDUNDANT, EXCESS, quá ngắn).
MIN_SUPPORT_CHARS = 12
MAX_CLAIM_CHARS = 500
MAX_CLAIMS_PER_DOC = 4
MAX_SCORED_CLAIMS = 10

#: Các liên từ thường dùng khi mô hình ghép hai nguồn mâu thuẫn thành một câu.
_FUSION_JOINS = (
    " và ",
    " còn ",
    " nhưng ",
    " trong khi ",
    "; ",
    ", còn ",
    " tuy nhiên ",
)

ABSTAIN_ANSWER = (
    "Không đủ căn cứ trong các tài liệu đã tra cứu để kết luận chính xác cho câu hỏi này."
)

_WS_RE = re.compile(r"\s+")
_DOC_ID_RE = re.compile(r"doc-\d{4}")
_LEADING_BULLET_RE = re.compile(r"^[ \t]*[-•*]+[ \t]+")
_OUTER_WRAPPERS = " \t\r\n\"'«»“”‘’()[]…"
_TRAILING_PUNCT = ".,;:…"


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _norm_lines(text: str) -> tuple[str, ...]:
    return tuple(
        line for line in (_norm(raw) for raw in text.splitlines()) if line
    )


def _supports(lines: tuple[str, ...], norm_claim: str) -> bool:
    if len(norm_claim) < MIN_SUPPORT_CHARS:
        return False
    return any(norm_claim in line for line in lines)


def _observed_norm_lines(observations: list) -> tuple[str, ...]:
    """Trích các dòng đã chuẩn hoá từ quan sát, mở gói JSON của `search` nếu có."""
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


def _trim_to_limit(raw_text: str, limit: int = MAX_CLAIM_CHARS) -> str:
    """Cắt bớt chuỗi quá dài ở cuối trên ranh giới từ (luôn là substring nguyên văn)."""
    if len(_norm(raw_text)) <= limit:
        return raw_text
    end = min(len(raw_text), limit)
    while end > 0:
        candidate = raw_text[:end].rstrip()
        if candidate and len(_norm(candidate)) <= limit:
            space = candidate.rfind(" ")
            if space >= MIN_SUPPORT_CHARS and len(_norm(candidate[:space])) >= MIN_SUPPORT_CHARS:
                return candidate[:space].rstrip()
            return candidate
        end -= 1
    return raw_text[:limit]


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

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
                fetched_any = ctx.state.setdefault("critic_fetched_ids", [])
                if doc_id not in fetched_any:
                    fetched_any.append(doc_id)
                if not is_degraded(content):
                    fetched_clean = ctx.state.setdefault("critic_fetched_clean_ids", [])
                    if doc_id not in fetched_clean:
                        fetched_clean.append(doc_id)
        elif name == "search" and "[NOISE:" not in content:
            searched = ctx.state.setdefault("critic_searched_ids", [])
            for doc_id in _DOC_ID_RE.findall(content):
                if doc_id not in searched:
                    searched.append(doc_id)

        return result

    @staticmethod
    def _build_observed_index(ctx):
        observed_text = ctx.observed_text
        observed_lines = _observed_norm_lines(ctx.observations)
        if ctx.corpus is None:
            return [], set(), {}, observed_lines

        fetched_clean = set(ctx.state.get("critic_fetched_clean_ids", ())) | set(
            ctx.state.get("cc_fetched_clean_ids", ())
        )
        fetched_any = set(ctx.state.get("critic_fetched_ids", ())) | set(
            ctx.state.get("cc_fetched_ids", ())
        )
        searched = set(ctx.state.get("critic_searched_ids", ())) | set(
            ctx.state.get("cc_searched_ids", ())
        )
        mentioned = set(_DOC_ID_RE.findall(observed_text))

        tier1 = []
        tier2 = []
        full_body_ids: set[str] = set()
        for doc in ctx.corpus.docs:
            has_full = bool(doc.body) and doc.body in observed_text
            if has_full or doc.doc_id in fetched_clean:
                tier1.append(doc)
                if has_full:
                    full_body_ids.add(doc.doc_id)
            elif doc.doc_id in fetched_any or doc.doc_id in searched or doc.doc_id in mentioned:
                tier2.append(doc)

        obs_docs = tier1 + tier2
        doc_lines = {doc.doc_id: _norm_lines(doc.body) for doc in obs_docs}
        return obs_docs, full_body_ids, doc_lines, observed_lines

    @staticmethod
    def _supporting_docs(
        norm_text: str,
        obs_docs: list,
        full_body_ids: set[str],
        doc_lines: dict[str, tuple[str, ...]],
        observed_lines: tuple[str, ...],
    ) -> list[str]:
        if len(norm_text) < MIN_SUPPORT_CHARS:
            return []
        if not obs_docs:
            return []
        in_obs = _supports(observed_lines, norm_text)
        matched: list[str] = []
        for doc in obs_docs:
            if not _supports(doc_lines[doc.doc_id], norm_text):
                continue
            if doc.doc_id in full_body_ids or in_obs:
                matched.append(doc.doc_id)
        return matched

    @classmethod
    def _split_fused(
        cls,
        raw_text: str,
        obs_docs: list,
        full_body_ids: set[str],
        doc_lines: dict[str, tuple[str, ...]],
        observed_lines: tuple[str, ...],
    ) -> list[tuple[str, str]] | None:
        """Tách câu bị ghép từ hai tài liệu khác nhau (trường hợp mâu thuẫn).

        Cả hai nửa đều là lát cắt trực tiếp (substring) từ `raw_text`, nên
        giữ nguyên provenance của mô hình.
        """
        if not obs_docs:
            return None
        for sep in _FUSION_JOINS:
            for match in re.finditer(re.escape(sep), raw_text, re.IGNORECASE):
                left = raw_text[: match.start()].strip()
                right = raw_text[match.end() :].strip()
                if not left or not right:
                    continue
                left_docs = cls._supporting_docs(
                    _norm(left), obs_docs, full_body_ids, doc_lines, observed_lines
                )
                if not left_docs:
                    continue
                right_docs = cls._supporting_docs(
                    _norm(right), obs_docs, full_body_ids, doc_lines, observed_lines
                )
                if not right_docs:
                    continue
                for ld in left_docs:
                    for rd in right_docs:
                        if ld != rd:
                            return [(left, ld), (right, rd)]
        return None

    @classmethod
    def _rescue_substring(
        cls,
        raw_text: str,
        obs_docs: list,
        full_body_ids: set[str],
        doc_lines: dict[str, tuple[str, ...]],
        observed_lines: tuple[str, ...],
    ) -> list[tuple[str, list[str]]] | None:
        """Cứu các câu trích hợp lệ của mô hình thật bị bọc ngoặc/dấu chấm thừa
        hoặc vô tình ghép nhiều dòng bằng ký tự xuống dòng.

        Chỉ dùng lát cắt thuần tuý (strict substring) của `raw_text` — không
        bao giờ thêm hay đổi ký tự để giữ nguyên provenance (`NOT_FROM_MODEL`).
        """
        raw_norm = _norm(raw_text)

        # 1. Thử bóc ký tự bọc ngoài (ngoặc kép, bullet đầu dòng, 1 dấu câu thừa ở cuối).
        candidates: list[str] = []
        base = raw_text.strip(_OUTER_WRAPPERS)
        if base and base != raw_text:
            candidates.append(base)
        bullet_match = _LEADING_BULLET_RE.match(raw_text)
        if bullet_match:
            no_bullet = raw_text[bullet_match.end() :].strip(_OUTER_WRAPPERS)
            if no_bullet:
                candidates.append(no_bullet)

        expanded: list[str] = []
        for cand in [raw_text] + candidates:
            if cand != raw_text and cand not in expanded:
                expanded.append(cand)
            stripped_punct = cand.rstrip(_TRAILING_PUNCT).rstrip()
            if stripped_punct and stripped_punct != raw_text and stripped_punct not in expanded:
                expanded.append(stripped_punct)

        for cand in expanded:
            if cand not in raw_text:
                continue
            cand_norm = _norm(cand)
            if len(cand_norm) < MIN_SUPPORT_CHARS or cand_norm not in raw_norm:
                continue
            if obs_docs:
                docs = cls._supporting_docs(
                    cand_norm, obs_docs, full_body_ids, doc_lines, observed_lines
                )
                if docs:
                    return [(cand, docs)]
            elif _supports(observed_lines, cand_norm):
                return [(cand, [])]

        # 2. Nếu mô hình thật dán nhiều dòng cách nhau bằng `\n`, tách lấy các dòng đơn hợp lệ.
        if "\n" in raw_text:
            rescued_lines: list[tuple[str, list[str]]] = []
            for part in raw_text.splitlines():
                part_clean = part.strip(_OUTER_WRAPPERS)
                if not part_clean or part_clean not in raw_text:
                    continue
                part_norm = _norm(part_clean)
                if len(part_norm) < MIN_SUPPORT_CHARS or part_norm not in raw_norm:
                    continue
                if obs_docs:
                    docs = cls._supporting_docs(
                        part_norm, obs_docs, full_body_ids, doc_lines, observed_lines
                    )
                    if docs:
                        rescued_lines.append((part_clean, docs))
                elif _supports(observed_lines, part_norm):
                    rescued_lines.append((part_clean, []))
            if rescued_lines:
                return rescued_lines

        return None

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return {}
        report = dict(report)

        raw_claims = report.get("claims")
        if not isinstance(raw_claims, list):
            raw_claims = []

        obs_docs, full_body_ids, doc_lines, observed_lines = self._build_observed_index(ctx)

        kept: list[dict] = []
        dropped = 0
        split_count = 0
        rescued_count = 0
        contradiction_detected = False

        for claim in raw_claims:
            if not isinstance(claim, dict):
                dropped += 1
                continue

            text = claim.get("text")
            if not isinstance(text, str) or not text.strip():
                dropped += 1
                continue

            norm_text = _norm(text)

            # A. Nguyên văn nằm gọn trong một dòng của bằng chứng đã quan sát.
            #    KHÔNG đổi `doc_id` ở nhánh này để tôn trọng ranh giới với `citation_checker`.
            is_supported = (
                bool(
                    self._supporting_docs(
                        norm_text, obs_docs, full_body_ids, doc_lines, observed_lines
                    )
                )
                if obs_docs
                else _supports(observed_lines, norm_text)
            )
            if is_supported:
                if len(norm_text) > MAX_CLAIM_CHARS:
                    kept.append({**claim, "text": _trim_to_limit(text)})
                else:
                    kept.append(dict(claim))
                continue

            # B. Câu ghép từ hai tài liệu mâu thuẫn (trường hợp (c)).
            split_pair = self._split_fused(
                text, obs_docs, full_body_ids, doc_lines, observed_lines
            )
            if split_pair is not None:
                for half_text, half_doc_id in split_pair:
                    kept.append({"text": _trim_to_limit(half_text), "doc_id": half_doc_id})
                split_count += 1
                contradiction_detected = True
                continue

            # C. Lỗi trình bày nhẹ của mô hình thật (ngoặc bọc ngoài, dấu chấm thừa, nhiều dòng).
            rescued = self._rescue_substring(
                text, obs_docs, full_body_ids, doc_lines, observed_lines
            )
            if rescued is not None:
                cur_id = claim.get("doc_id").strip() if isinstance(claim.get("doc_id"), str) else ""
                for sub_text, support_ids in rescued:
                    chosen_id = (
                        cur_id
                        if (cur_id and (not support_ids or cur_id in support_ids))
                        else (support_ids[0] if support_ids else cur_id)
                    )
                    kept.append(
                        {
                            **claim,
                            "text": _trim_to_limit(sub_text),
                            "doc_id": chosen_id,
                        }
                    )
                rescued_count += 1
                continue

            # D. Không có căn cứ trong bằng chứng -> bịa đặt hoặc paraphrase -> xoá.
            dropped += 1

        # Khử trùng lặp và tuân thủ trần của bộ chấm (MAX_CLAIMS_PER_DOC, MAX_SCORED_CLAIMS).
        deduped: list[dict] = []
        seen_pairs: set[tuple[str, str]] = set()
        per_doc: dict[str, int] = {}
        for claim in kept:
            doc_id = claim.get("doc_id").strip() if isinstance(claim.get("doc_id"), str) else ""
            key = (doc_id, _norm(claim["text"]))
            if key in seen_pairs:
                continue
            if doc_id and per_doc.get(doc_id, 0) >= MAX_CLAIMS_PER_DOC:
                continue
            if len(deduped) >= MAX_SCORED_CLAIMS:
                break
            seen_pairs.add(key)
            if doc_id:
                per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
            deduped.append(claim)

        if contradiction_detected:
            report["abstain"] = True

        if not deduped:
            report["abstain"] = True
            report["claims"] = []
            report["citations"] = []
            answer = report.get("answer")
            if dropped > 0 or not isinstance(answer, str) or not answer.strip():
                report["answer"] = ABSTAIN_ANSWER
        else:
            report["claims"] = deduped
            report["citations"] = sorted(
                {
                    c["doc_id"].strip()
                    for c in deduped
                    if isinstance(c.get("doc_id"), str) and c["doc_id"].strip()
                }
            )

        ctx.state["critic_dropped"] = dropped
        ctx.state["critic_split"] = split_count
        ctx.state["critic_rescued"] = rescued_count
        ctx.state["critic_abstained"] = report.get("abstain") is True
        return report
