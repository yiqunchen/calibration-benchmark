"""Hand-calculated denominators, estimand handling, and paired MCSE checks."""

import numpy as np
import pandas as pd
import pytest

from calibration_benchmark._result import BenchmarkResult
from calibration_benchmark.evaluation import compare_methods, summarize_performance, summarize_sampler_diagnostics


def records():
    return pd.DataFrame({
        "dataset_id": ["a", "b", "c", "d"],
        "scenario": ["reference"] * 4, "n_target": [500] * 4, "n_calibration": [100] * 4,
        "class_id": [1] * 4, "method": ["corrected_count"] * 4,
        "estimand": ["prevalence"] * 4, "pi_true": [.2] * 4, "q_true": [.4] * 4,
        "estimate": [.1, .4, np.nan, 1.2],
        "ci_lower": [0., .3, np.nan, 0.], "ci_upper": [.3, .6, np.nan, 1.3],
        "interval_kind": ["wald"] * 4, "confidence_level": [.95] * 4,
        "status": ["ok", "sampler_diagnostic_flag", "nonidentifiable", "ok"],
    })


def test_metrics_match_hand_calculation_and_keep_flagged_fits():
    summary = summarize_performance(records()).iloc[0]
    error = np.array([-.1, .2, 1.])
    assert summary.n_total == 4
    assert summary.n_point == 3
    assert summary.n_interval == 3
    assert summary.n_interval_requested == 4
    assert summary.n_covered == 2
    assert summary.point_failure_rate == .25
    assert summary.interval_failure_rate == .25
    assert summary.flag_rate == .25
    assert summary.status_failure_rate == .25
    assert summary.bias == pytest.approx(error.mean())
    assert summary.mae == pytest.approx(np.abs(error).mean())
    assert summary.mse == pytest.approx((error**2).mean())
    assert summary.rmse == pytest.approx(np.sqrt((error**2).mean()))
    assert summary.bias_mcse == pytest.approx(error.std(ddof=1) / np.sqrt(3))
    assert summary.rmse_mcse == pytest.approx((error**2).std(ddof=1) / np.sqrt(3) / (2 * summary.rmse))
    assert summary.out_of_bounds_rate == pytest.approx(1 / 3)
    assert summary.coverage == pytest.approx(2 / 3)
    assert summary.coverage_conditional == summary.coverage
    assert summary.coverage_unconditional == .5
    assert summary.coverage_mcse == pytest.approx(np.std([1., 0., 1.], ddof=1) / np.sqrt(3))
    assert summary.mean_width == pytest.approx(np.mean([.3, .3, 1.3]))


def test_partial_bootstrap_interval_contributes_to_coverage_and_is_counted_separately():
    frame = records().iloc[:2].assign(status=["bootstrap_partial", "bootstrap_incomplete"],
                                      ci_lower=[0., np.nan], ci_upper=[.3, np.nan])
    summary = summarize_performance(frame).iloc[0]
    assert summary.n_bootstrap_partial == 1
    assert summary.n_interval == 1
    assert summary.coverage_conditional == 1.
    assert summary.coverage_unconditional == .5
    assert summary.status_failure_rate == .5
    assert summary.flag_rate == 0.


def test_predicted_prevalence_uses_q_and_custom_groups_never_mix_estimands():
    frame = records().iloc[:1].copy()
    frame["estimate"] = .4
    frame["ci_lower"] = .35
    frame["ci_upper"] = .45
    predicted = frame.assign(method="classify_count", estimand="predicted_prevalence")
    result = summarize_performance(pd.concat([frame, predicted]), groupby=[])
    assert len(result) == 2
    q_summary = result[result.estimand.eq("predicted_prevalence")].iloc[0]
    p_summary = result[result.estimand.eq("prevalence")].iloc[0]
    assert q_summary.bias == 0
    assert q_summary.coverage == 1
    assert p_summary.bias == pytest.approx(.2)
    assert p_summary.coverage == 0


def test_absent_interval_is_not_an_interval_failure():
    frame = records().assign(ci_lower=None, ci_upper=None, interval_kind="none")
    summary = summarize_performance(frame).iloc[0]
    assert summary.n_interval_requested == 0
    assert summary.n_interval == 0
    assert np.isnan(summary.interval_failure_rate)
    assert np.isnan(summary.coverage)
    assert np.isnan(summary.coverage_unconditional)
    assert np.isnan(summary.mean_width)


def test_point_and_interval_availability_are_independent():
    frame = records().iloc[:1].assign(estimate=np.nan)
    summary = summarize_performance(frame).iloc[0]
    assert summary.n_point == 0
    assert summary.n_interval == 1
    assert np.isnan(summary.bias)
    assert summary.coverage == 1
    assert np.isnan(summary.coverage_mcse)


def test_nonfinite_and_reversed_intervals_fail_but_untruncated_values_remain():
    frame = records()
    frame["estimate"] = [np.inf, -np.inf, -.4, 1.4]
    frame["ci_lower"] = [np.inf, 0, .8, -.6]
    frame["ci_upper"] = [np.inf, np.inf, .2, 1.4]
    summary = summarize_performance(frame).iloc[0]
    assert summary.n_point == 2
    assert summary.n_interval == 1
    assert summary.out_of_bounds_rate == 1
    assert summary.coverage_conditional == 1
    assert summary.coverage_unconditional == .25


def test_zero_error_rmse_mcse_and_boundary_rate():
    frame = records().iloc[:2].assign(estimate=0., pi_true=0.)
    summary = summarize_performance(frame).iloc[0]
    assert summary.rmse == 0
    assert summary.rmse_mcse == 0
    assert summary.boundary_rate == 1


def test_empty_and_container_inputs():
    frame = records().iloc[:0]
    result = BenchmarkResult(frame, pd.DataFrame(), pd.DataFrame(), {})
    assert summarize_performance(result).empty
    assert summarize_performance(frame, groupby=[]).empty


@pytest.mark.parametrize("change", [
    lambda frame: frame.drop(columns="estimate"),
    lambda frame: frame.assign(estimand="unknown"),
    lambda frame: frame.assign(pi_true=np.nan),
    lambda frame: frame.assign(pi_true=-1),
    lambda frame: frame.assign(estimate="invalid"),
])
def test_invalid_performance_inputs(change):
    with pytest.raises(ValueError):
        summarize_performance(change(records()))


@pytest.mark.parametrize("groups", ["method", ["method", "method"], ["absent"]])
def test_invalid_group_columns(groups):
    with pytest.raises(ValueError):
        summarize_performance(records(), groupby=groups)


def test_invalid_table_type():
    with pytest.raises(TypeError):
        summarize_performance({})


def paired_records():
    first = records().assign(method="a", estimate=[.1, .4, np.nan, .5])
    second = records().assign(method="b", estimate=[.25, .3, .2, .4])
    return pd.concat([first, second], ignore_index=True)


def test_paired_mse_difference_and_mcse_use_within_dataset_differences():
    result = compare_methods(paired_records(), "a", "b").iloc[0]
    error_a = np.array([-.1, .2, .3])
    error_b = np.array([.05, .1, .2])
    differences = error_a**2 - error_b**2
    assert result.n_matched == 4
    assert result.n_pairs == 3
    assert result.paired_failure_rate == .25
    assert result.mse_difference == pytest.approx(differences.mean())
    assert result.mse_difference_mcse == pytest.approx(differences.std(ddof=1) / np.sqrt(3))
    assert result.mse_a == pytest.approx((error_a**2).mean())
    assert result.rmse_b == pytest.approx(np.sqrt((error_b**2).mean()))
    reverse = compare_methods(paired_records(), "b", "a").iloc[0]
    assert reverse.mse_difference == pytest.approx(-result.mse_difference)
    assert reverse.mse_difference_mcse == pytest.approx(result.mse_difference_mcse)


def test_pairing_is_by_identity_not_row_order_and_counts_unmatched():
    frame = paired_records()
    frame = frame[~((frame.dataset_id == "a") & (frame.method == "b"))]
    frame = pd.concat([frame, frame[(frame.dataset_id == "b") & (frame.method == "b")].assign(dataset_id="extra")])
    summary = compare_methods(frame.sample(frac=1, random_state=12), "a", "b").iloc[0]
    assert summary.n_matched == 3
    assert summary.n_pairs == 2
    assert summary.n_unmatched_a == 1
    assert summary.n_unmatched_b == 1
    assert summary.n_method_a == 4
    assert summary.n_method_b == 4


def test_pairing_with_no_matched_datasets_is_visible():
    frame = paired_records()
    frame.loc[frame.method.eq("b"), "dataset_id"] += "different"
    summary = compare_methods(frame, "a", "b").iloc[0]
    assert summary.n_matched == 0
    assert summary.n_pairs == 0
    assert np.isnan(summary.mse_difference)
    assert np.isnan(summary.paired_failure_rate)


def test_compare_supports_container_and_explicit_keys():
    frame = paired_records()
    result = BenchmarkResult(frame, pd.DataFrame(), pd.DataFrame(), {})
    assert compare_methods(result, "a", "b", dataset_keys=["dataset_id", "class_id"], groupby=[]).iloc[0].n_pairs == 3


@pytest.mark.parametrize("arguments", [
    {"method_a": "a", "method_b": "a"},
    {"method_a": "a", "method_b": "missing"},
    {"method_a": 1, "method_b": "a"},
    {"method_a": "a", "method_b": "b", "dataset_keys": "dataset_id"},
    {"method_a": "a", "method_b": "b", "dataset_keys": []},
    {"method_a": "a", "method_b": "b", "dataset_keys": ["method"]},
    {"method_a": "a", "method_b": "b", "groupby": ["method"]},
])
def test_invalid_comparison_options(arguments):
    with pytest.raises(ValueError):
        compare_methods(paired_records(), **arguments)


def test_pairing_rejects_duplicates_missing_keys_and_different_estimands():
    frame = paired_records()
    with pytest.raises(ValueError, match="duplicate"):
        compare_methods(pd.concat([frame, frame.iloc[:1]]), "a", "b")
    with pytest.raises(ValueError, match="missing"):
        compare_methods(frame.assign(dataset_id=None), "a", "b")
    frame.loc[frame.method.eq("b"), "estimand"] = "predicted_prevalence"
    with pytest.raises(ValueError, match="estimands"):
        compare_methods(frame, "a", "b")


@pytest.mark.parametrize("column,value", [("pi_true", .3), ("q_true", .9), ("scenario", "other"), ("n_target", 10)])
def test_pairing_rejects_disagreeing_truth_or_metadata(column, value):
    frame = paired_records()
    frame.loc[(frame.method == "b") & (frame.dataset_id == "a"), column] = value
    with pytest.raises(ValueError, match="disagree"):
        compare_methods(frame, "a", "b")


def test_diagnostic_summary_counts_nonfinite_values_and_flags_separately():
    frame = pd.DataFrame({
        "method": ["bayes_weak"] * 3 + ["ppi"],
        "scenario": ["reference"] * 4,
        "status": ["ok", "sampler_diagnostic_flag", "failed", "ok"],
        "rhat": [1.01, 1.12, np.inf, 999],
        "ess_bulk": [100., 10., np.nan, 999],
        "data_seed": [1, 2, 3, 4],
        "parameters": ['{"pi": {"rhat": 1.01}}'] * 4,
    })
    result = BenchmarkResult(pd.DataFrame(), pd.DataFrame(), frame, {})
    row = summarize_sampler_diagnostics(result).iloc[0]
    assert row.n_total == 3
    assert row.flag_rate == pytest.approx(1 / 3)
    assert row.status_failure_rate == pytest.approx(1 / 3)
    assert row.rhat_n_finite == 2
    assert row.rhat_mean == pytest.approx(1.065)
    assert row.ess_bulk_min == 10
    assert row.ess_bulk_max == 100
    assert "data_seed_mean" not in row
    assert "parameters_mean" not in row


def test_diagnostic_summary_without_method_and_with_all_failed():
    frame = pd.DataFrame({"status": ["failed", "failed"], "rhat": [np.nan, np.inf]})
    row = summarize_sampler_diagnostics(frame, groupby=[]).iloc[0]
    assert row.rhat_n_finite == 0
    assert np.isnan(row.rhat_mean)
    assert np.isnan(row.rhat_min)
    assert row.status_failure_rate == 1
    assert summarize_sampler_diagnostics(frame.iloc[:0]).iloc[0].n_total == 0
