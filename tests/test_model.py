#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: test_model.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Unit tests for the MLP model definition.
"""

from __future__ import annotations

import numpy as np
from tensorflow import keras  # type: ignore[import]

from next_sequence.config import TrainingConfig
from next_sequence.model import build_mlp_model


def test_build_mlp_model_output_shape():
    config = TrainingConfig(window_size=4, hidden_units=16)
    model = build_mlp_model(config)

    # Prepare a dummy batch: 2 samples, window_size features
    x_dummy = np.random.randn(2, config.window_size).astype("float32")
    y_pred = model.predict(x_dummy, verbose=0)

    assert isinstance(model, keras.Model)
    assert y_pred.shape == (2, 1)
