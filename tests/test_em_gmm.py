"""Tests for hand-written EM Gaussian Mixture Model."""

import pytest
import numpy as np
from src.em_gmm import GaussianMixtureEM, verify_against_sklearn


def test_em_monotonic_log_likelihood():
    """Verify that EM log-likelihood monotonically increases (or remains constant)."""
    rng = np.random.default_rng(42)
    # Generate 2 clusters of points
    c1 = rng.normal(loc=[-2.0, -2.0], scale=0.5, size=(100, 2))
    c2 = rng.normal(loc=[2.0, 2.0], scale=0.5, size=(100, 2))
    X = np.vstack([c1, c2])

    gmm = GaussianMixtureEM(n_components=2, max_iter=25, random_state=42)
    gmm.fit(X)

    history = gmm.log_likelihood_history_
    assert len(history) > 1
    # Check that log-likelihood does not substantially decrease
    diffs = np.diff(history)
    assert np.all(diffs >= -1e-2), f"Log-likelihood decreased during EM: {diffs}"


def test_em_scores_shape_and_finite():
    """Verify score_samples returns 1D finite array of correct length."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 4))
    gmm = GaussianMixtureEM(n_components=3, max_iter=10, random_state=42)
    gmm.fit(X)
    scores = gmm.score_samples(X)
    assert scores.shape == (50,)
    assert np.all(np.isfinite(scores))


def test_em_verify_against_sklearn():
    """Verify that hand-written EM produces likelihood comparable to sklearn."""
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[-3.0, 0.0, 1.0], scale=0.8, size=(150, 3))
    c2 = rng.normal(loc=[3.0, 0.0, -1.0], scale=0.8, size=(150, 3))
    X = np.vstack([c1, c2])

    is_close, hand_ll, sk_ll = verify_against_sklearn(X, n_components=2)
    assert is_close, f"Hand EM ll {hand_ll} diverged from sklearn {sk_ll}"
