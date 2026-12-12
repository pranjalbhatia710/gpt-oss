import pytest

pytest.importorskip("jinja2")
pytest.importorskip("numpy")
pytest.importorskip("tqdm")

from gpt_oss.evals.report import aggregate_results, make_report
from gpt_oss.evals.types import EvalResult, SingleEvalResult


@pytest.mark.parametrize("score", [0.0, 0.75])
def test_score_without_other_metrics_is_displayed(score):
    result = aggregate_results([SingleEvalResult(score=score)], default_stats=("mean",))
    html = make_report(result)
    assert "<b>Score</b>" in html
    assert f"<td>{score}</td>" in html


def test_metrics_without_a_score_do_not_imply_zero():
    result = aggregate_results([SingleEvalResult(score=None, metrics={"chars": 12})])
    html = make_report(result)
    assert "<td>chars</td>" in html
    assert "<b>Score</b>" not in html


def test_empty_results_have_no_metrics_table():
    assert "<table>" not in make_report(aggregate_results([]))


def test_score_with_absent_metrics_is_displayed():
    result = EvalResult(score=0.5, metrics=None, htmls=[], convos=[], metadata=None)
    assert "<td>0.5</td>" in make_report(result)


def test_score_and_metrics_are_both_displayed():
    result = aggregate_results(
        [SingleEvalResult(score=0.123456, metrics={"chars": 12})]
    )
    html = make_report(result)
    assert "<td>0.123</td>" in html
    assert "<td>chars</td>" in html
