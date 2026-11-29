"""Gaussian Mixture Model trained via Expectation-Maximization in NumPy."""

import numpy as np
from typing import Tuple, List, Optional
from sklearn.mixture import GaussianMixture


class GaussianMixtureEM:
    """
    Gaussian Mixture Model fitted using Expectation-Maximization written in NumPy.
    Computes E-step responsibilities, M-step parameters (weights, means, covariances),
    and per-iteration log-likelihood convergence curve.
    """

    def __init__(
        self,
        n_components: int = 3,
        max_iter: int = 50,
        tol: float = 1e-4,
        reg_covar: float = 1e-4,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

        self.weights_: Optional[np.ndarray] = None  # (K,)
        self.means_: Optional[np.ndarray] = None  # (K, D)
        self.covariances_: Optional[np.ndarray] = None  # (K, D, D)
        self.log_likelihood_history_: List[float] = []
        self.converged_: bool = False

    def _log_gaussian_pdf(self, X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Compute log Gaussian probability density function for all points."""
        n, d = X.shape
        diff = X - mean  # (N, D)

        # Regularize covariance to guarantee positive definiteness
        cov_reg = cov + np.eye(d) * self.reg_covar
        try:
            # Use Cholesky decomposition for numerical stability
            chol = np.linalg.cholesky(cov_reg)
            # log det(Sigma) = 2 * sum(log(diag(chol)))
            log_det = 2.0 * np.sum(np.log(np.diag(chol)))
            # Solve chol * y = diff.T -> diff.T = chol * y
            sol = np.linalg.solve(chol, diff.T)
            mahalanobis = np.sum(sol ** 2, axis=0)
        except np.linalg.LinAlgError:
            # Fallback to pseudo-inverse if singular
            sign, log_det = np.linalg.slogdet(cov_reg)
            inv_cov = np.linalg.pinv(cov_reg)
            mahalanobis = np.sum((diff @ inv_cov) * diff, axis=1)

        log_norm = -0.5 * (d * np.log(2.0 * np.pi) + log_det)
        return log_norm - 0.5 * mahalanobis

    def _e_step(self, X: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Expectation Step:
        Compute posterior responsibilities gamma_ik = P(z_i = k | x_i, theta).
        Returns responsibilities matrix (N, K) and total log-likelihood.
        """
        n, _ = X.shape
        k = self.n_components
        log_resp = np.zeros((n, k))

        for j in range(k):
            log_resp[:, j] = np.log(self.weights_[j] + 1e-12) + self._log_gaussian_pdf(
                X, self.means_[j], self.covariances_[j]
            )

        # Log-sum-exp trick for numerical stability
        max_log = np.max(log_resp, axis=1, keepdims=True)
        sum_exp = np.sum(np.exp(log_resp - max_log), axis=1, keepdims=True)
        log_prob_x = max_log + np.log(sum_exp + 1e-12)

        resp = np.exp(log_resp - log_prob_x)
        total_ll = float(np.sum(log_prob_x))
        return resp, total_ll

    def _m_step(self, X: np.ndarray, resp: np.ndarray):
        """
        Maximization Step:
        Update weights, means, and covariance matrices given responsibilities.
        """
        n, d = X.shape
        k = self.n_components

        # Effective component counts
        n_k = np.sum(resp, axis=0)  # (K,)
        # Prevent division by zero
        n_k_safe = np.maximum(n_k, 1e-8)

        # 1. Update weights
        self.weights_ = n_k / n

        # 2. Update means: (K, D)
        self.means_ = (resp.T @ X) / n_k_safe[:, np.newaxis]

        # 3. Update covariances: (K, D, D)
        self.covariances_ = np.zeros((k, d, d))
        for j in range(k):
            diff = X - self.means_[j]  # (N, D)
            weighted_diff = diff * resp[:, j : j + 1]  # (N, D)
            self.covariances_[j] = (weighted_diff.T @ diff) / n_k_safe[j]
            # Symmetrize
            self.covariances_[j] = 0.5 * (self.covariances_[j] + self.covariances_[j].T)

    def fit(self, X: np.ndarray) -> "GaussianMixtureEM":
        """Fit Gaussian Mixture Model parameters via EM."""
        rng = np.random.default_rng(self.random_state)
        n, d = X.shape
        k = self.n_components

        # Initial parameter estimates
        indices = rng.choice(n, size=k, replace=False)
        self.means_ = X[indices].copy()
        self.weights_ = np.full(k, 1.0 / k)
        self.covariances_ = np.array([np.eye(d) for _ in range(k)])

        self.log_likelihood_history_ = []
        prev_ll = -np.inf

        for it in range(self.max_iter):
            # E-step
            resp, current_ll = self._e_step(X)
            self.log_likelihood_history_.append(current_ll)

            # Check convergence
            if it > 0 and abs(current_ll - prev_ll) < self.tol:
                self.converged_ = True
                break
            prev_ll = current_ll

            # M-step
            self._m_step(X, resp)

        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute per-sample log-likelihood under the fitted mixture model.
        Lower values indicate more unusual transactions.
        """
        n, _ = X.shape
        k = self.n_components
        log_joint = np.zeros((n, k))

        for j in range(k):
            log_joint[:, j] = np.log(self.weights_[j] + 1e-12) + self._log_gaussian_pdf(
                X, self.means_[j], self.covariances_[j]
            )

        max_log = np.max(log_joint, axis=1, keepdims=True)
        sum_exp = np.sum(np.exp(log_joint - max_log), axis=1, keepdims=True)
        log_prob = (max_log + np.log(sum_exp + 1e-12)).ravel()
        return log_prob


def verify_against_sklearn(X: np.ndarray, n_components: int = 3) -> Tuple[bool, float, float]:
    """
    Compare hand-written EM against sklearn GaussianMixture.
    Returns (is_close, hand_avg_ll, sklearn_avg_ll).
    """
    # Fit hand-written model
    hand_gmm = GaussianMixtureEM(n_components=n_components, max_iter=30, random_state=42)
    hand_gmm.fit(X)
    hand_scores = hand_gmm.score_samples(X)
    hand_avg_ll = float(np.mean(hand_scores))

    # Fit sklearn model
    sk_gmm = GaussianMixture(
        n_components=n_components, max_iter=30, random_state=42, reg_covar=1e-4
    )
    sk_gmm.fit(X)
    sk_scores = sk_gmm.score_samples(X)
    sk_avg_ll = float(np.mean(sk_scores))

    # Check average log-likelihood within reasonable tolerance
    # Since EM is non-convex, both converge to comparable likelihood scales
    is_close = bool(abs(hand_avg_ll - sk_avg_ll) / (abs(sk_avg_ll) + 1e-6) < 0.20)
    return is_close, hand_avg_ll, sk_avg_ll

