#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: data.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Data generation and preprocessing utilities for sequence prediction.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split


def generate_odd_sequence(length: int, start: int = 1, step: int = 2) -> np.ndarray:
    """
    Generate an arithmetic sequence of odd numbers.

    Parameters
    ----------
    length:
        Total number of elements to generate.
    start:
        First element of the sequence (default is 1).
    step:
        Difference between consecutive elements (default is 2).

    Returns
    -------
    numpy.ndarray
        Array of shape (length,) containing the sequence.
    """
    if length <= 0:
        raise ValueError("length must be a positive integer.")

    return start + step * np.arange(length, dtype=np.int64)


def create_supervised_dataset(
    sequence: np.ndarray,
    window_size: int,
    scale_factor: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a supervised learning dataset from a 1D numeric sequence.

    Given a sequence [x0, x1, ..., xN], this function creates samples:
    X[i] = [x_i, ..., x_{i+window_size-1}], y[i] = x_{i+window_size}.

    Parameters
    ----------
    sequence:
        1D numpy array of numeric values.
    window_size:
        Number of past elements used to predict the next.
    scale_factor:
        Constant used to scale both inputs and targets.

    Returns
    -------
    (X, y):
        X: numpy.ndarray of shape (num_samples, window_size)
        y: numpy.ndarray of shape (num_samples,)
    """
    if window_size <= 0:
        raise ValueError("window_size must be a positive integer.")

    if sequence.ndim != 1:
        raise ValueError("sequence must be a 1D array.")

    values = np.asarray(sequence, dtype=np.float32)
    num_samples = len(values) - window_size
    if num_samples <= 0:
        raise ValueError("Sequence is too short for the given window_size.")

    X = []
    y = []

    for i in range(num_samples):
        window = values[i : i + window_size]
        target = values[i + window_size]
        X.append(window / scale_factor)
        y.append(target / scale_factor)

    X_arr = np.stack(X, axis=0)
    y_arr = np.array(y, dtype=np.float32)

    return X_arr, y_arr


def train_test_split_sequence(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int | None = None,
):
    """
    Split dataset into train and test subsets.

    This is a thin wrapper around ``sklearn.model_selection.train_test_split``.

    Parameters
    ----------
    X:
        Feature array of shape (num_samples, window_size).
    y:
        Target array of shape (num_samples,).
    test_size:
        Fraction of the dataset to include in the test split.
    random_state:
        Seed for shuffling.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
