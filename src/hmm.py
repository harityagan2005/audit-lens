"""Discrete Hidden Markov Model with Baum-Welch training and hand-written Forward and Viterbi."""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
import hmmlearn.hmm


def encode_hmm_symbol(zscore: float, is_night: int, distance_km: float) -> int:
    """
    Map transaction characteristics into one of 12 discrete symbols:
    amount zscore (3 levels) x is_night (2 levels) x distance (2 levels).
    """
    if zscore <= 0.5:
        amt_lvl = 0
    elif zscore <= 2.0:
        amt_lvl = 1
    else:
        amt_lvl = 2

    night_lvl = 1 if is_night else 0
    dist_lvl = 1 if distance_km >= 50.0 else 0

    return amt_lvl * 4 + night_lvl * 2 + dist_lvl


def encode_hmm_symbols_series(zscores: np.ndarray, is_night: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Vectorized discrete symbol encoding for an array of transactions."""
    amt_lvl = np.where(zscores <= 0.5, 0, np.where(zscores <= 2.0, 1, 2))
    night_lvl = np.where(is_night > 0, 1, 0)
    dist_lvl = np.where(distances >= 50.0, 1, 0)
    return (amt_lvl * 4 + night_lvl * 2 + dist_lvl).astype(int)


class TransactionHMM:
    """
    Discrete HMM trained via Baum-Welch (hmmlearn) with custom hand-written
    Forward and Viterbi algorithms in NumPy.
    """

    def __init__(self, n_components: int = 3, n_symbols: int = 12, random_state: int = 42):
        self.n_components = n_components
        self.n_symbols = n_symbols
        self.random_state = random_state

        self.startprob_: Optional[np.ndarray] = None  # (N,)
        self.transmat_: Optional[np.ndarray] = None  # (N, N)
        self.emissionprob_: Optional[np.ndarray] = None  # (N, M)
        self._sk_model: Optional[hmmlearn.hmm.CategoricalHMM] = None

    def fit(self, sequences: List[np.ndarray]) -> "TransactionHMM":
        """
        Train HMM parameters using Baum-Welch via hmmlearn.
        sequences: list of 1D arrays containing integer symbol sequences.
        """
        # Concatenate sequences and track lengths
        X = np.concatenate(sequences).reshape(-1, 1)
        lengths = [len(seq) for seq in sequences]

        # Use CategoricalHMM from hmmlearn
        self._sk_model = hmmlearn.hmm.CategoricalHMM(
            n_components=self.n_components,
            n_iter=40,
            random_state=self.random_state,
            init_params="ste",
        )
        self._sk_model.n_features = self.n_symbols
        self._sk_model.fit(X, lengths)

        self.startprob_ = self._sk_model.startprob_.copy()
        self.transmat_ = self._sk_model.transmat_.copy()
        self.emissionprob_ = self._sk_model.emissionprob_.copy()

        # Regularize to prevent zero probabilities
        eps = 1e-6
        self.startprob_ = np.maximum(self.startprob_, eps)
        self.startprob_ /= np.sum(self.startprob_)

        self.transmat_ = np.maximum(self.transmat_, eps)
        self.transmat_ /= np.sum(self.transmat_, axis=1, keepdims=True)

        self.emissionprob_ = np.maximum(self.emissionprob_, eps)
        self.emissionprob_ /= np.sum(self.emissionprob_, axis=1, keepdims=True)

        # Update wrapped model parameters for testing consistency
        self._sk_model.startprob_ = self.startprob_.copy()
        self._sk_model.transmat_ = self.transmat_.copy()
        self._sk_model.emissionprob_ = self.emissionprob_.copy()

        return self

    def forward(self, observations: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Hand-written scaled Forward algorithm in NumPy.
        Returns total log-likelihood ln P(O|lambda) and normalized forward variables alpha (T, N).
        """
        obs = np.asarray(observations, dtype=int)
        T = len(obs)
        N = self.n_components

        alpha = np.zeros((T, N))
        scale_factors = np.zeros(T)

        # Initialization at t = 0
        o_0 = obs[0]
        alpha_raw_0 = self.startprob_ * self.emissionprob_[:, o_0]
        c_0 = np.sum(alpha_raw_0)
        if c_0 < 1e-12:
            c_0 = 1e-12
        scale_factors[0] = c_0
        alpha[0] = alpha_raw_0 / c_0

        # Induction for t = 1 to T - 1
        for t in range(1, T):
            o_t = obs[t]
            # alpha_t(j) = [sum_i alpha_{t-1}(i) * a_ij] * b_j(o_t)
            prev_transition = alpha[t - 1] @ self.transmat_  # (N,)
            alpha_raw_t = prev_transition * self.emissionprob_[:, o_t]
            c_t = np.sum(alpha_raw_t)
            if c_t < 1e-12:
                c_t = 1e-12
            scale_factors[t] = c_t
            alpha[t] = alpha_raw_t / c_t

        # Total log-likelihood is sum of log scaling factors
        log_likelihood = float(np.sum(np.log(scale_factors)))
        return log_likelihood, alpha, scale_factors

    def score_sequence_rolling(self, observations: np.ndarray, window_size: int = 10) -> np.ndarray:
        """
        Compute rolling sequence anomaly scores for an entire sequence in a single Forward pass.
        Returns array of scores: - (1/k) * ln P(O_{t-k+1:t+1}|lambda) for each position t.
        """
        obs = np.asarray(observations, dtype=int)
        m = len(obs)
        if m == 0:
            return np.zeros(0, dtype=np.float32)

        _, _, scale_factors = self.forward(obs)
        log_scales = np.log(np.maximum(scale_factors, 1e-12))
        cum = np.pad(np.cumsum(log_scales), (1, 0))
        starts = np.maximum(0, np.arange(m) - (window_size - 1))
        ends = np.arange(1, m + 1)
        lengths = ends - starts
        rolling_ll = (cum[ends] - cum[starts]) / lengths
        return (-rolling_ll).astype(np.float32)

    def viterbi(self, observations: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Hand-written log-space Viterbi algorithm in NumPy.
        Returns optimal state path (T,) and best path log-probability.
        """
        obs = np.asarray(observations, dtype=int)
        T = len(obs)
        N = self.n_components

        log_pi = np.log(self.startprob_)
        log_A = np.log(self.transmat_)
        log_B = np.log(self.emissionprob_)

        V = np.zeros((T, N))
        ptr = np.zeros((T, N), dtype=int)

        # Initialization at t = 0
        o_0 = obs[0]
        V[0] = log_pi + log_B[:, o_0]

        # Induction for t = 1 to T - 1
        for t in range(1, T):
            o_t = obs[t]
            for j in range(N):
                # Maximize over previous states
                candidates = V[t - 1] + log_A[:, j]
                best_i = int(np.argmax(candidates))
                ptr[t, j] = best_i
                V[t, j] = candidates[best_i] + log_B[j, o_t]

        # Backtracking
        best_last_state = int(np.argmax(V[T - 1]))
        best_log_prob = float(V[T - 1, best_last_state])

        path = np.zeros(T, dtype=int)
        path[T - 1] = best_last_state
        for t in range(T - 2, -1, -1):
            path[t] = ptr[t + 1, path[t + 1]]

        return path, best_log_prob

    def score_sequence(self, observations: np.ndarray) -> float:
        """
        Compute sequence anomaly score on observation sequence.
        Returns normalized negative log-likelihood per step: - (1/T) * ln P(O|lambda).
        Higher values correspond to more unusual sequences.
        """
        if len(observations) == 0:
            return 0.0
        ll, _, _ = self.forward(observations)
        t = len(observations)
        return float(-ll / t)


def verify_against_hmmlearn(
    hmm_model: TransactionHMM, test_seq: np.ndarray
) -> Tuple[bool, bool, float, float]:
    """
    Verify hand-written Forward and Viterbi against hmmlearn on a sequence.
    Returns (forward_matches, viterbi_matches, hand_ll, hmmlearn_ll).
    """
    # 1. Forward verification
    hand_ll, _, _ = hmm_model.forward(test_seq)
    sk_ll = float(hmm_model._sk_model.score(test_seq.reshape(-1, 1)))
    forward_matches = bool(np.isclose(hand_ll, sk_ll, atol=1e-3, rtol=1e-3))

    # 2. Viterbi verification
    hand_path, _ = hmm_model.viterbi(test_seq)
    _, sk_path = hmm_model._sk_model.decode(test_seq.reshape(-1, 1), algorithm="viterbi")
    viterbi_matches = bool(np.array_equal(hand_path, sk_path))

    return forward_matches, viterbi_matches, hand_ll, sk_ll
