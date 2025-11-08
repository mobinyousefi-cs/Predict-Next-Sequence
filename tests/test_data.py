#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: test_data.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Unit tests for data generation and preprocessing utilities.
"""

from __future__ import annotations

import numpy as np

from next_sequence.data import create_supervised_dataset, generate_odd_sequence


def test_generate_odd_sequence_basic():
    length = 5
    seq = generate_odd_sequence(length=length, start=1, step=2)
    assert seq.shape == (length,)
    assert np.array_equal(seq, np.array([1, 3, 5, 7, 9]))


def test_create_supervised_dataset_shapes():
    seq = np.array([1, 3, 5, 7, 9, 11], dtype=np.float32)
    window_size = 3
    scale_factor = 100.0

    X, y = create_supervised_dataset(seq, window_size=window_size, scale_factor=scale_factor)

    # For sequence of length 6 and window_size=3 -> 3 samples
    assert X.shape == (3, window_size)
    assert y.shape == (3,)

    # Check scaling is applied
    assert np.allclose(X[0] * scale_factor, np.array([1.0, 3.0, 5.0]))
    assert np.isclose(y[0] * scale_factor, 7.0)
