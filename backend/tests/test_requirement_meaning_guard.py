"""A requirement must not name a direction, term or measure the question excludes.

Cases come from the 07/12/2026 APEC q211-250 run on v1.1-kiemtra, where the
planner retrieved receivables for a payables question (211), loans given for
borrowings (212) and gross profit for gross revenue (220).
"""

import pytest

from agentfinx.core.schemas.requirements import (
    normalize_requirement_text,
    requirement_contradicts_text,
)
from agentfinx.evaluation.recall import answer_value_recall
from agentfinx.workflow.evidence import (
    _lookup_requirement_guard,
    _question_lookup_phrase,
)

BS = "BẢNG CÂN ĐỐI KẾ TOÁN"


@pytest.mark.parametrize(
    ("requirement", "text", "axes"),
    [
        ("phải thu dài hạn khác", "phải trả dài hạn khác", ["balance_direction"]),
        ("phải thu về cho vay ngắn hạn", "vay ngắn hạn", ["loan_direction"]),
        ("phải trả ngắn hạn khác", "phải trả dài hạn khác", ["term"]),
        ("lợi nhuận gộp", "doanh thu gộp", ["measure"]),
        # A text silent on an axis excludes neither value.
        ("phải thu ngắn hạn khác", "tài sản ngắn hạn khác", []),
        # A text naming both values excludes neither.
        ("phải trả người bán ngắn hạn", "phải thu và phải trả ngắn hạn", []),
        ("vay và nợ thuê tài chính ngắn hạn", "vay ngắn hạn", []),
        ("chi phí lãi vay", "chi phí lãi vay năm 2025", []),
    ],
)
def test_requirement_contradicts_text(requirement, text, axes):
    assert requirement_contradicts_text(requirement, text) == axes


def test_substring_normalization_keeps_loan_direction():
    # Before: "vay ngắn hạn" is a substring of the only candidate
    # "phải thu về cho vay ngắn hạn" and was snapped to it.
    assert normalize_requirement_text("vay ngắn hạn", BS) == "vay ngắn hạn"
    assert normalize_requirement_text("phải thu về cho vay", BS) == "phải thu về cho vay"


@pytest.mark.parametrize(
    ("requirement", "question", "metric_contains", "axes"),
    [
        (
            "phải thu dài hạn khác",
            "Tổng phải trả dài hạn khác cuối kỳ là bao nhiêu VND?",
            "phải trả dài hạn khác",
            ["balance_direction"],
        ),
        (
            "phải thu về cho vay ngắn hạn",
            "Tổng vay ngắn hạn cuối kỳ là bao nhiêu VND?",
            "vay ngan han",
            ["loan_direction"],
        ),
        (
            "lợi nhuận gộp",
            "Doanh thu gộp từ bất động sản giữ để bán trong năm hiện tại là bao nhiêu VND?",
            "doanh thu",
            ["measure"],
        ),
    ],
)
def test_lookup_guard_replaces_contradicting_requirement(
    requirement, question, metric_contains, axes
):
    guard = _lookup_requirement_guard(requirement, question)
    assert guard["original_requirement"] == requirement
    assert guard["contradicted_axes"] == axes
    folded = guard["question_metric"]
    assert metric_contains in folded or metric_contains in _fold(folded)


def _fold(value):
    import unicodedata

    text = unicodedata.normalize("NFKD", value.replace("đ", "d"))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


@pytest.mark.parametrize(
    ("requirement", "question"),
    [
        # Consistent requirement.
        ("vay và nợ thuê tài chính ngắn hạn", "Tổng vay ngắn hạn cuối kỳ là bao nhiêu VND?"),
        ("tổng cộng tài sản", "Tổng tài sản cuối năm 2025 là bao nhiêu?"),
        ("tổng lợi nhuận kế toán trước thuế", "Lợi nhuận kế toán trước thuế năm 2025 là bao nhiêu?"),
        # Analytical questions legitimately need other operands.
        ("giá vốn hàng bán", "Phân tích doanh thu và lợi nhuận năm 2025"),
        ("doanh thu thuần về bán hàng và cung cấp dịch vụ", "Biên lợi nhuận gộp năm 2025 là bao nhiêu?"),
        ("doanh thu bán hàng và cung cấp dịch vụ", "So sánh doanh thu từ bán hàng hóa năm hiện tại và năm trước."),
        # A question naming both directions.
        ("phải trả người bán ngắn hạn", "Phải thu và phải trả ngắn hạn cuối kỳ là bao nhiêu?"),
    ],
)
def test_lookup_guard_leaves_other_requirements(requirement, question):
    assert _lookup_requirement_guard(requirement, question) == {}


def test_question_lookup_phrase():
    assert _question_lookup_phrase("Tổng phải trả dài hạn khác cuối kỳ là bao nhiêu VND?") == (
        "tổng phải trả dài hạn khác"
    )
    assert _question_lookup_phrase("Tổng tài sản tại ngày 31/12/2025 là bao nhiêu?") == "tổng tài sản"


def test_answer_value_recall_counts_only_exact_values_in_answer():
    records = [
        {
            "id": 1,
            "question": "q1",
            "expected_facts": [{"value": "156.502.422.354", "unit": "VND"}],
        },
        {
            "id": 2,
            "question": "q2",
            "expected_facts": [
                {"value": "16.668.489.482", "unit": "VND"},
                {"value": "10.481.414.367", "unit": "VND"},
            ],
        },
        {"id": 3, "question": "q3", "expected_facts": [{"value": "46.440.397.112", "unit": "VND"}]},
    ]
    predictions = [
        {"id": 1, "answer": "Vay ngắn hạn cuối kỳ là 156.502.422.354 VND."},
        # Rounded value is a miss; the exact one counts.
        {"id": 2, "answer": "Năm nay 16.668.489.482 VND, năm trước khoảng 10,5 tỷ."},
    ]
    result = answer_value_recall(records, predictions)
    assert result["stated_facts_n"] == 2
    assert result["expected_facts_n"] == 4
    assert result["records_fully_stated_n"] == 1
    assert result["records_without_answer_n"] == 1
    assert result["rows"][1]["missing_values"] == ["10.481.414.367"]


def test_text_rows_sharing_a_label_are_a_list_not_a_conflict():
    from agentfinx.core.schemas.requirements import (
        REQUIREMENT_AMBIGUOUS,
        REQUIREMENT_MATCHED,
        requirement_evidence_state,
    )

    def row(value, kind):
        return {
            "table": "PHẦN ĐẦU BÁO CÁO TÀI CHÍNH",
            "company": "VNM",
            "item_name": "Ban Điều hành: | Vai trò nhân sự",
            "row_label": "Vai trò nhân sự",
            "column_label": "Vai trò nhân sự",
            "metric_label": "tổng giám đốc",
            "value_kind": kind,
            "value": value,
            "parsed_value": value,
            "status": "found",
            "block_id": "front-atom-000023",
        }

    people = [
        row("Bà Mai Kiều Liên: Tổng Giám đốc", "text"),
        row("Ông Lê Thành Liêm: Giám đốc Điều hành Tài chính", "text"),
    ]
    assert requirement_evidence_state("tổng giám đốc", people) == REQUIREMENT_MATCHED
    # Two different numbers for one numeric cell remain a conflict.
    numbers = [row("100", "number"), row("200", "number")]
    assert requirement_evidence_state("tổng giám đốc", numbers) == REQUIREMENT_AMBIGUOUS


def test_in_year_change_of_a_balance_keeps_balance_sheet_positions():
    from agentfinx.agents.tools.query_routing import (
        _stock_change_basis_compatible,
        parse_query_slots,
    )

    equity = parse_query_slots("Vốn chủ sở hữu giảm bao nhiêu VND trong năm 2025?")
    assert equity.reporting_basis == "full_period"
    bs_row = {"heading": "BẢNG CÂN ĐỐI KẾ TOÁN", "period_label": "31/12/2025 VND"}
    assert _stock_change_basis_compatible(equity, bs_row)
    # A flow metric outside the balance sheet keeps the guard.
    revenue = parse_query_slots("Doanh thu năm 2025 tăng bao nhiêu so với năm 2024?")
    note_balance = {"heading": "THUYẾT MINH BÁO CÁO TÀI CHÍNH", "period_label": "31/12/2025"}
    assert not _stock_change_basis_compatible(revenue, note_balance)


def test_text_fact_value_counts_for_matching_but_numbers_do_not():
    from agentfinx.core.schemas.requirements import requirement_name_matches_fact

    chair = {
        "table": "PHẦN ĐẦU BÁO CÁO TÀI CHÍNH",
        "item_name": "Hội đồng Quản trị: | Vai trò nhân sự",
        "row_label": "Vai trò nhân sự",
        "value_kind": "text",
        "value": "Ông Nguyễn Hạnh Phúc: Chủ tịch",
    }
    assert requirement_name_matches_fact("chủ tịch hội đồng quản trị", chair)
    number = dict(chair, value_kind="number", value="Chủ tịch")
    assert not requirement_name_matches_fact("chủ tịch hội đồng quản trị", number)


def _bs_fact(item, value, period_label):
    return {
        "table": "BẢNG CÂN ĐỐI KẾ TOÁN",
        "item_name": f"{item} | {period_label}",
        "row_label": item,
        "column_label": period_label,
        "period_label": period_label,
        "value": value,
        "status": "found",
        "fact_id": f"{item}-{period_label}",
    }


def test_question_fallback_is_adopted_only_when_it_matches(monkeypatch):
    import agentfinx.workflow.evidence as ev

    rows = [_bs_fact("Tổng vốn chủ sở hữu", "29.264.932.288.220", "31/12/2025 VND")]
    calls = []
    monkeypatch.setattr(ev, "get_related_info", lambda **kw: calls.append(kw) or {"source": "s"})
    monkeypatch.setattr(ev, "result_to_facts", lambda raw, **kw: list(rows))
    kwargs = dict(
        table="BẢNG CÂN ĐỐI KẾ TOÁN",
        matching_query="vốn chủ sở hữu",
        search_query="vốn chủ sở hữu",
        semantic_requirement="",
        premise_scoped=False,
        retrieval_limit=12,
        cache_facts=[],
    )
    state = {"user_query": "Vốn chủ sở hữu cuối năm 2025 là bao nhiêu?"}
    out = ev._question_fallback_retrieval(state, {}, object(), requirement_state="unmatched_topk", **kwargs)
    assert out["performed"] and out["adopted"]
    assert calls[0]["query"] == state["user_query"]

    # A question row that does not match the requirement is not adopted.
    rows[:] = [_bs_fact("Hàng tồn kho", "1", "31/12/2025 VND")]
    out = ev._question_fallback_retrieval(state, {}, object(), requirement_state="unmatched_topk", **kwargs)
    assert out["performed"] and not out["adopted"] and "facts" not in out

    # Matched requirements and evaluative questions do not trigger it.
    assert ev._question_fallback_retrieval(state, {}, object(), requirement_state="matched", **kwargs) == {}
    evaluative = {"user_query": "Đánh giá vốn chủ sở hữu năm 2025"}
    assert ev._question_fallback_retrieval(evaluative, {}, object(), requirement_state="unmatched_topk", **kwargs) == {}


def test_matched_lookup_requirements_feed_the_false_missing_check():
    from agentfinx.agents.synth_runner import _matched_evidence_requirements

    state = {
        "evidence_ledger": {
            "entries": [
                {"kind": "retrieval_requirement", "requirement": "tỷ lệ sở hữu",
                 "requirement_state": {"after_retry": "matched"}},
                {"kind": "retrieval_requirement", "requirement": "hàng tồn kho",
                 "requirement_state": {"after_retry": "unmatched_topk"}},
                {"kind": "calculation", "requirement": "x"},
                {"kind": "retrieval_requirement", "requirement": "tỷ lệ sở hữu",
                 "requirement_state": {"after_retry": "matched"}},
            ]
        }
    }
    assert _matched_evidence_requirements(state) == ["tỷ lệ sở hữu"]
    assert _matched_evidence_requirements({}) == []
