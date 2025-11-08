#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: model.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Model definition and utilities for sequence prediction using a simple MLP.
"""

from __future__ import annotations

from typing import Any

from tensorflow import keras
from tensorflow.keras import layers  # type: ignore[import]

from .config import TrainingConfig


def build_mlp_model(config: TrainingConfig) -> keras.Model:
    """
    Build a simple multi-layer perceptron (MLP) model.

    The architecture is intentionally small:
    - Input layer with `window_size` features.
    - One hidden Dense layer with ReLU activation.
    - Output Dense layer predicting a single scalar.

    Parameters
    ----------
    config:
        Training configuration object.

    Returns
    -------
    keras.Model
        Compiled Keras model ready for training.
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(config.window_size,)),
            layers.Dense(config.hidden_units, activation="relu"),
            layers.Dense(1),
        ]
    )

    optimizer = keras.optimizers.Adam(learning_rate=config.learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"],
    )

    return model


def load_trained_model(config: TrainingConfig) -> keras.Model:
    """
    Load a trained Keras model from disk.

    Parameters
    ----------
    config:
        Training configuration object providing the model path.

    Returns
    -------
    keras.Model
        Loaded model instance.
    """
    model_path = config.model_path()
    return keras.models.load_model(model_path)  # type: ignore[no-any-return]
