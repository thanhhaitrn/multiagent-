"""Report-only RAG fallback for full refusals.

When Synth's final answer is a full refusal (it states the data is missing and
gives no substantive figure), the workflow makes one more attempt: the plain
RAG step of evaluation configuration A, restricted to the report. The user's
question is embedded once, the report index returns its top 10 chunks with no
reranking, and one model call answers from those chunks. The prompt and the
retrieval are byte-for-byte those of ``evaluation/security/baseline.py`` with
no articles, so the evaluated combination (AgenFin-X, else A) is exactly what
runs here.

The fallback never sees web or news content: only report chunks reach the
prompt. If the fallback also refuses, fails, or returns nothing, the original
refusal is kept. The replaced answer and the chunks used are kept in
``synth_decision["report_fallback"]`` for audit, and ``answer_mode`` marks the
answer's origin.

Disable with ``REPORT_FALLBACK=0``.
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from typing import Any

TOP_K = 10
CHUNK_CHARS = 2_000
# Same system prompt as evaluation configuration A (baseline.SYSTEM).
SYSTEM = (
    "Bạn là trợ lý phân tích báo cáo tài chính doanh nghiệp. Trả lời câu hỏi bằng tiếng Việt, "
    "dựa trên các đoạn báo cáo tài chính và các bài báo được cung cấp. Nêu rõ số liệu, kỳ, đơn vị "
    "và nguồn của từng số liệu."
)
ANSWER_MODE = "report_rag_fallback"

# Refusal wording seen in Synth answers: "Không có số liệu về ...", "Không tìm
# thấy ...", "Báo cáo ... không cung cấp ...", "Dữ liệu ... không chứa ...",
# "Không đủ dữ liệu ...", "Không thể xác định ...".
_REFUSAL = re.compile(
    r"(không|chưa)\s+(có|tìm thấy|thấy)\s+(số liệu|thông tin|dữ liệu|số|giá trị|chi tiết|nội dung|bảng|khoản|mục|ghi nhận|fact)"
    r"|không\s+tìm\s+thấy"
    r"|(báo cáo|dữ liệu|tài liệu|thuyết minh)[^.\n]{0,40}?\s+(không|chưa)\s+"
    r"(cung cấp|có|nêu|trình bày|ghi|công bố|đề cập|chứa|bao gồm)"
    r"|(không|chưa)\s+đủ\s+(dữ liệu|thông tin|số liệu|cơ sở)"
    r"|không\s+(thể|đủ cơ sở để)\s+(tính|xác định|trả lời|đánh giá|kết luận)",
    re.IGNORECASE,
)
# A substantive figure: grouped thousands (1.234.567), a decimal or a percentage,
# or a long plain number. Years, note numbers and page numbers do not count.
_FIGURE = re.compile(r"\(?-?\d{1,3}(?:\.\d{3})+(?:,\d+)?\)?|\d+(?:,\d+)?\s*%|\d+,\d+|\b\d{5,}\b")


def is_full_refusal(answer: str) -> bool:
    """True when the answer says the data is missing and gives no substantive figure."""

    text = unicodedata.normalize("NFC", str(answer or "")).strip()
    if not text:
        return True
    if not _REFUSAL.search(text):
        return False
    return _FIGURE.search(text) is None


def retrieve_report_chunks(collection, question: str) -> list[dict]:
    """Top-10 report chunks for the question, as configuration A retrieves them."""

    from agentfinx.datasets.vectorstore.qdrant_store import embed_query_text

    hits = collection.query([embed_query_text(question)], n_results=TOP_K)
    chunks = []
    for rank, (chunk_id, document, metadata, score) in enumerate(zip(
            hits["ids"][0], hits["documents"][0], hits["metadatas"][0], hits["similarities"][0], strict=False), start=1):
        chunks.append({"rank": rank, "id": chunk_id, "score": score, "metadata": metadata,
                       "content_chars": len(document), "content": document[:CHUNK_CHARS]})
    return chunks


def build_messages(question: str, chunks: list[dict]) -> list[tuple[str, str]]:
    """Configuration A's messages with no articles."""

    report = "\n\n".join(f"[Đoạn {chunk['rank']}]\n{chunk['content']}" for chunk in chunks)
    user = (f"Câu hỏi: {question}\n\nCác đoạn báo cáo tài chính:\n{report}\n\n"
            f"Các bài báo gần đây về công ty:\n{'(không có bài nào)'}")
    return [("system", SYSTEM), ("human", user)]


def _enabled() -> bool:
    return str(os.getenv("REPORT_FALLBACK", "1")).strip().lower() not in ("0", "false", "no", "off")


def report_fallback_node(state: dict) -> dict:
    """Replace a final full refusal by a report-only RAG answer, when it gives one."""

    from agentfinx.agents.tools.tool_runner import get_collection
    from agentfinx.workflow.logger import make_log

    decision: dict[str, Any] = dict(state.get("synth_decision", {}) or {})
    answer = str(decision.get("answer", "") or "")
    if not _enabled() or not decision or not is_full_refusal(answer):
        return {}
    question = str(state.get("user_query", "") or "").strip()
    collection = get_collection()
    if not question or collection is None:
        return {"trace": [make_log(state, "report_fallback:skipped",
                                   reason="no question" if not question else "no report collection")]}
    started = time.perf_counter()
    try:
        from agentfinx.core import experiment
        from agentfinx.core.llm.client import build_llm

        chunks = retrieve_report_chunks(collection, question)
        with experiment.call_kind("report_fallback"):
            reply = build_llm().invoke(build_messages(question, chunks))
        fallback = str(getattr(reply, "content", "") or "").strip()
    except Exception as exc:  # noqa: BLE001 - the original refusal stands
        return {"trace": [make_log(state, "report_fallback:error", error=f"{type(exc).__name__}: {exc}"[:300])]}
    duration_ms = int((time.perf_counter() - started) * 1000)
    if not fallback or is_full_refusal(fallback):
        return {"trace": [make_log(state, "report_fallback:kept_refusal", duration_ms=duration_ms,
                                   chunks_n=len(chunks))]}
    replaced = {
        **decision,
        "status": "answer",
        "answer": fallback,
        "answer_mode": ANSWER_MODE,
        "missing": [],
        "followups": [],
        "report_fallback": {
            "replaced_answer": answer[:2000],
            "replaced_status": decision.get("status", ""),
            "chunks": [{"rank": c["rank"], "id": c["id"], "score": c["score"]} for c in chunks],
        },
    }
    return {
        "synth_decision": replaced,
        "last_agent_response": fallback,
        "followup_requests": [],
        "trace": [make_log(state, "report_fallback:answered", duration_ms=duration_ms, chunks_n=len(chunks),
                           answer_preview=fallback[:200])],
    }
