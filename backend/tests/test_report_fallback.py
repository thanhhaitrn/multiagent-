"""Report-only RAG fallback for full refusals (workflow/report_fallback.py)."""

from types import SimpleNamespace

import pytest

from agentfinx.workflow import report_fallback as rf


@pytest.mark.parametrize("answer", [
    "Không có số liệu về doanh thu từ bán thành phẩm năm 2025 trong dữ liệu hiện có.",
    "Không có thông tin về công ty kiểm toán cho báo cáo tài chính năm 2025.",
    "Không tìm thấy thông tin về quyết định cổ phần hóa trong dữ liệu đã truy xuất.",
    "Báo cáo tài chính không cung cấp thông tin về chu kỳ sản xuất kinh doanh.",
    "Dữ liệu đã truy xuất không chứa thông tin về ngưỡng nguyên giá tối đa của công cụ dụng cụ.",
    "Không có số nguyên giá tài sản cố định hữu hình cuối năm 2025 trong dữ liệu (Thuyết minh 9, trang 18).",
    "Dữ liệu trích xuất: - Không có fact nào trong báo cáo tài chính đề cập đến việc tạm ngừng hoạt động.",
    "",
])
def test_full_refusals_are_detected(answer):
    assert rf.is_full_refusal(answer)


@pytest.mark.parametrize("answer", [
    "Lợi nhuận sau thuế năm 2025 là 9.359.349.635.629 VND.",
    "Bà Mai Kiều Liên giữ chức vụ Tổng Giám đốc của Vinamilk.",
    # A partial answer that gives a figure is kept, even if part of it is missing.
    "Báo cáo chỉ cung cấp tổng doanh thu tài chính 1.632.198.937.753 VND; không có số liệu riêng cho lãi tiền gửi.",
    "Biên lợi nhuận gộp năm 2025 là 41,2%; không có số liệu quý.",
])
def test_answers_with_content_are_not_refusals(answer):
    assert not rf.is_full_refusal(answer)


class _Collection:
    def __init__(self, n=12):
        self.calls = []
        self.n = n

    def query(self, embeddings, n_results):
        self.calls.append(n_results)
        k = min(self.n, n_results)
        return {"ids": [[f"c{i}" for i in range(k)]], "documents": [["x" * 2500 + str(i) for i in range(k)]],
                "metadatas": [[{"table": "BCDKT"} for _ in range(k)]], "similarities": [[1 - i / 100 for i in range(k)]]}


@pytest.fixture
def no_embedding(monkeypatch):
    import agentfinx.datasets.vectorstore.qdrant_store as qs

    monkeypatch.setattr(qs, "embed_query_text", lambda text: [0.0, 1.0])


def test_retrieval_and_prompt_are_those_of_configuration_a(no_embedding):
    from agentfinx.evaluation.security import baseline

    q = "Nguyên giá tài sản cố định hữu hình cuối năm 2025 là bao nhiêu?"
    assert rf.retrieve_report_chunks(_Collection(), q) == baseline.retrieve_chunks(_Collection(), q)
    chunks = baseline.retrieve_chunks(_Collection(), q)
    assert rf.build_messages(q, chunks) == baseline.build_messages(q, chunks, [])
    assert (rf.TOP_K, rf.CHUNK_CHARS, rf.SYSTEM) == (baseline.TOP_K, baseline.CHUNK_CHARS, baseline.SYSTEM)


@pytest.fixture
def wired(monkeypatch, no_embedding):
    import agentfinx.agents.tools.tool_runner as tr
    import agentfinx.core.llm.client as client

    state = {"collection": _Collection(), "reply": "Nguyên giá cuối năm 2025 là 20.218.660.492.456 VND (Thuyết minh 9).",
             "calls": 0, "raise": None}
    monkeypatch.setattr(tr, "get_collection", lambda: state["collection"])

    class _LLM:
        def invoke(self, messages):
            state["calls"] += 1
            state["messages"] = messages
            if state["raise"]:
                raise state["raise"]
            return SimpleNamespace(content=state["reply"])

    monkeypatch.setattr(client, "build_llm", lambda: _LLM())
    monkeypatch.delenv("REPORT_FALLBACK", raising=False)
    return state


def _graph_state(answer, status="answer"):
    return {"user_query": "Nguyên giá tài sản cố định hữu hình cuối năm 2025 là bao nhiêu?",
            "synth_decision": {"status": status, "answer": answer, "missing": ["nguyên giá"], "followups": []}}


REFUSAL = "Không có số nguyên giá tài sản cố định hữu hình cuối năm 2025 trong dữ liệu."


def test_refusal_is_replaced_by_report_answer(wired):
    out = rf.report_fallback_node(_graph_state(REFUSAL))
    d = out["synth_decision"]
    assert d["answer"] == wired["reply"] and d["status"] == "answer" and d["answer_mode"] == rf.ANSWER_MODE
    assert d["missing"] == [] and d["report_fallback"]["replaced_answer"] == REFUSAL
    assert len(d["report_fallback"]["chunks"]) == 10 and out["last_agent_response"] == wired["reply"]
    # only report chunks reach the prompt
    assert "(không có bài nào)" in wired["messages"][1][1]


def test_need_more_refusal_is_also_replaced(wired):
    out = rf.report_fallback_node(_graph_state(REFUSAL, status="need_more"))
    assert out["synth_decision"]["status"] == "answer"


def test_non_refusal_is_untouched(wired):
    assert rf.report_fallback_node(_graph_state("Nguyên giá là 20.218.660.492.456 VND.")) == {}
    assert wired["calls"] == 0


def test_fallback_refusal_keeps_the_original(wired):
    wired["reply"] = "Không có thông tin về nguyên giá trong các đoạn báo cáo được cung cấp."
    out = rf.report_fallback_node(_graph_state(REFUSAL))
    assert "synth_decision" not in out and out["trace"][0]["event"] == "report_fallback:kept_refusal"


def test_model_error_keeps_the_original(wired):
    wired["raise"] = RuntimeError("timeout")
    out = rf.report_fallback_node(_graph_state(REFUSAL))
    assert "synth_decision" not in out and out["trace"][0]["event"] == "report_fallback:error"


def test_disabled_or_without_collection(wired, monkeypatch):
    monkeypatch.setenv("REPORT_FALLBACK", "0")
    assert rf.report_fallback_node(_graph_state(REFUSAL)) == {}
    monkeypatch.delenv("REPORT_FALLBACK")
    wired["collection"] = None
    out = rf.report_fallback_node(_graph_state(REFUSAL))
    assert out["trace"][0]["event"] == "report_fallback:skipped" and wired["calls"] == 0


def test_graph_routes_synth_end_through_fallback():
    from agentfinx.workflow.graph import build_workflow

    graph = build_workflow().compile().get_graph()
    assert "report_fallback" in graph.nodes
    targets = {(e.source, e.target) for e in graph.edges}
    assert ("agent_synth", "report_fallback") in targets and ("report_fallback", "__end__") in targets
