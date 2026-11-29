"""Tests for Hidden Markov Model Forward and Viterbi algorithms vs hmmlearn."""

import pytest
import numpy as np
from src.hmm import (
    TransactionHMM,
    encode_hmm_symbol,
    encode_hmm_symbols_series,
    verify_against_hmmlearn,
)


def test_symbol_encoding():
    """Verify symbol encoding produces expected integers in [0, 11]."""
    # Low amt, day, near -> 0*4 + 0*2 + 0 = 0
    assert encode_hmm_symbol(zscore=0.2, is_night=0, distance_km=10.0) == 0
    # High amt, night, far -> 2*4 + 1*2 + 1 = 11
    assert encode_hmm_symbol(zscore=3.5, is_night=1, distance_km=80.0) == 11
    # Med amt, night, near -> 1*4 + 1*2 + 0 = 6
    assert encode_hmm_symbol(zscore=1.5, is_night=1, distance_km=20.0) == 6


def test_forward_and_viterbi_match_hmmlearn():
    """Verify hand-written Forward and Viterbi implementations match hmmlearn exactly."""
    rng = np.random.default_rng(42)

    # Generate synthetic training sequences
    train_seqs = [rng.integers(0, 12, size=rng.integers(15, 30)) for _ in range(20)]

    hmm = TransactionHMM(n_components=3, n_symbols=12, random_state=42)
    hmm.fit(train_seqs)

    # Test sequence
    test_seq = rng.integers(0, 12, size=15)

    forward_matches, viterbi_matches, hand_ll, sk_ll = verify_against_hmmlearn(hmm, test_seq)

    assert forward_matches, f"Forward log-likelihood mismatch: hand {hand_ll} vs hmmlearn {sk_ll}"
    assert viterbi_matches, "Viterbi state path mismatch vs hmmlearn decode"

