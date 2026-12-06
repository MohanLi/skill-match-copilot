import numpy as np
import pytest

from scripts.p3_verifier_test_analysis import agreement, estimate


def test_weighted_paired_statistics_include_unreturned_true_claims():
    # Unequal inclusion probabilities and a true claim rejected by the baseline.
    weights = np.array([3., 1., 2., 1.])
    cv = np.array([0, 0, 1, 1])
    truth = np.array([True, False, True, False])
    keep = {"current": np.array([True, True, False, True]),
            "semantic": np.array([True, False, False, True])}
    draws = np.array([[1,1], [2,0], [0,2]])
    score = estimate(keep, truth, weights, cv, draws)
    result = score["semantic"]
    assert result["precision"] == pytest.approx(3/4)
    assert result["diff"] == pytest.approx(3/4 - 3/5)
    assert result["absolute_recall"] == pytest.approx(3/5)
    assert result["retention"] == 1
    assert result["retention_interval"]["undefined"] == 1
    assert score["current"]["diff_interval"]["ci95"] == [0.0, 0.0]


def test_confusion_orientation_and_undefined_kappa():
    r = agreement(["yes","partial"], ["no","partial"], np.array([4.,1.]))
    assert r["matrix"] == [[0.,0.,4.],[0.,1.,0.],[0.,0.,0.]]
    assert r["agreement"] == .2
    assert agreement(["yes"], ["yes"], [1.])["kappa"] is None
