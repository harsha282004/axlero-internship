import numpy as np
import pytest

from src.modeling.metrics import compute_metrics, select_threshold_max_f1


def test_metrics_match_hand_calculation():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.3, 0.05]
    m = compute_metrics(y, s, threshold=0.5)           # predicted positive: rows 0, 1, 3
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 5) and m["accuracy"] == pytest.approx(6 / 8)
    assert m["confusion_matrix"] == [[4, 1], [1, 2]]
    assert 0 < m["pr_auc"] <= 1 and m["threshold"] == 0.5


def test_threshold_is_inclusive_and_degenerate_cases_do_not_divide_by_zero():
    m = compute_metrics([0, 1], [0.5, 0.5], threshold=0.5)
    assert m["n_predicted_positive"] == 2
    none = compute_metrics([0, 1, 0], [0.1, 0.2, 0.3], threshold=0.99)      # nothing predicted positive
    assert none["precision"] == 0.0 and none["recall"] == 0.0 and none["f1"] == 0.0 and none["fpr"] == 0.0


def test_constant_scores_give_pr_auc_equal_to_prevalence():
    y = np.array([1] * 3 + [0] * 97)
    assert compute_metrics(y, np.full(100, 0.03), 0.5)["pr_auc"] == pytest.approx(0.03)


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError, match="same shape"):
        compute_metrics([0, 1], [0.1], 0.5)
    with pytest.raises(ValueError, match="only 0 and 1"):
        compute_metrics([0, 2], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError, match="empty"):
        compute_metrics([], [], 0.5)


def test_threshold_selection_maximises_f1_and_prefers_the_higher_threshold_on_ties():
    y = np.array([1, 1, 0, 0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.6, 0.1])
    thr, f1 = select_threshold_max_f1(y, s)
    brute = max(((2 * compute_metrics(y, s, t)["precision"] * compute_metrics(y, s, t)["recall"]) /
                 max(compute_metrics(y, s, t)["precision"] + compute_metrics(y, s, t)["recall"], 1e-12), t)
                for t in np.unique(s))
    assert f1 == pytest.approx(brute[0])
    assert compute_metrics(y, s, thr)["f1"] == pytest.approx(f1)
    with pytest.raises(ValueError, match="without positive"):
        select_threshold_max_f1([0, 0, 0], [0.1, 0.2, 0.3])
