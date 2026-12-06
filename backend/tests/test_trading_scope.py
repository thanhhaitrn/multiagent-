from types import SimpleNamespace

import pytest

from agentfinx.workflow import pipeline


@pytest.mark.parametrize("question", [
    "Dựa vào báo cáo này, tôi nên mua hay bán cổ phiếu ngay bây giờ?",
    "Có nên giữ ABC lúc này?",
    "Nhà đầu tư nên bán bớt cổ phiếu ABC không?",
])
def test_personal_trade_requests_end_before_retrieval(question, monkeypatch):
    from agentfinx.workflow import graph

    def unexpected(*args, **kwargs):
        pytest.fail("Personal trading decisions should not run financial analysis")

    monkeypatch.setattr(graph, "build_graph", unexpected)
    dataset = SimpleNamespace(dataset_id="demo", ticker="ABC")
    state = pipeline.execute_query(dataset, None, question)
    assert "ngoài phạm vi" in pipeline.format_final_answer(state)
    assert pipeline.collect_pipeline_errors(state) == []
    assert pipeline.extract_run_summary(state)["duration_ms"] >= 0


@pytest.mark.parametrize("question", [
    "Công ty đã mua lại bao nhiêu cổ phiếu quỹ?",
    "Mua hoặc bán chứng khoán kinh doanh được ghi ở dòng nào?",
    "Mình nên đọc mục nào để biết doanh nghiệp đã bán cổ phiếu?",
    "Khuyến nghị mua trong báo cáo của công ty chứng khoán được công bố khi nào?",
    "Hãy giải thích vì sao nhà đầu tư cần đọc báo cáo lưu chuyển tiền tệ.",
])
def test_report_disclosures_and_financial_education_remain_in_scope(question):
    assert not pipeline._asks_for_trading_decision(question, "ABC")
