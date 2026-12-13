"""Tests of the interface without Gradio: the recorded answers and the panel."""

import pytest

from crypto_regime_copilot.app.backends import ASSETS, LANGUAGES, RecordedBackend, get_example_questions
from crypto_regime_copilot.app.panel import render_panel


@pytest.fixture(scope="module")
def backend():
    return RecordedBackend()


def make_result(**entry):
    return {
        "as_of_cap": "2025-03-01",
        "stop_reason": "end_turn",
        "input_tokens": 1000,
        "output_tokens": 50,
        "cost_usd": 0.001,
        "call_log": [{"tool": "get_indicators", "arguments": {"asset": "BTC-USD"}} | entry],
    }


# Demo mode


def test_demo_has_an_answer_for_everything_on_the_screen(backend):
    assert backend.examples == get_example_questions()
    for as_of in backend.dates:
        results = [backend.ask(question, as_of, None) for question in backend.examples]
        results += [backend.analyze(asset, language, as_of) for asset in ASSETS for language in LANGUAGES]

        for result in results:
            assert result["as_of_cap"] == as_of
            assert result["stop_reason"] == "end_turn"
            assert result["answer"]
            assert "tool" in result["call_log"][0]


def test_every_recorded_answer_can_be_rendered(backend):
    for result in backend.answers.values():
        assert "get_" in render_panel(result) or "search_kb" in render_panel(result)


# Panel


def test_panel_shows_when_the_date_limit_acted():
    indicators = {"return_1d": "1.97%", "return_7d": "-10.92%", "return_30d": "-17.86%", "drawdown_30d": "-15.99%"}
    values = {"status": "success", "date": "2025-03-01", "momentum_30d": "negative", "values": indicators}

    capped = render_panel(make_result(result={**values, "as_of_requested": "2026-01-01", "as_of_used": "2025-03-01"}))
    free = render_panel(make_result(result={**values, "as_of_requested": None, "as_of_used": "2025-03-01"}))

    assert "Asked for 2026-01-01, limited to 2025-03-01" in capped
    assert "limited to" not in free


def test_panel_shows_the_errors_of_a_refused_call():
    errors = [{"field": ["asset"], "message": "Input should be 'BTC-USD'"}]

    html = render_panel(make_result(result={"status": "invalid_arguments", "errors": errors}))

    assert "invalid_arguments" in html
    assert "Input should be" in html


def test_panel_escapes_what_comes_from_the_llm():
    html = render_panel(make_result(arguments="<script>alert(1)</script>", result={"status": "invalid_arguments"}))

    assert "<script>" not in html
