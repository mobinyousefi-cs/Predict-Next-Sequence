#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: config.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Configuration objects and utilities for the Predict Next Sequence project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingConfig:
    """
    Dataclass holding hyperparameters and paths for training.

    Attributes
    ----------
    window_size:
        Number of previous elements used to predict the next one.
    sequence_length:
        Total number of elements in the synthetic sequence.
    start:
        Starting value of the sequence.
    step:
        Step size between consecutive elements in the sequence.
    test_size:
        Proportion of samples held out for testing.
    random_seed:
        Seed for reproducibility.
    batch_size:
        Mini-batch size.
    epochs:
        Number of training epochs.
    learning_rate:
        Learning rate for the optimizer.
    hidden_units:
        Number of neurons in the hidden dense layer.
    scale_factor:
        Constant used to scale input and target values.
    model_dir:
        Directory where the trained model is saved.
    model_name:
        Filename of the trained model.
    """

    window_size: int = 5
    sequence_length: int = 500
    start: int = 1
    step: int = 2
    test_size: float = 0.2
    random_seed: int = 42
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-3
    hidden_units: int = 64
    scale_factor: float = 100.0
    model_dir: str = "models"
    model_name: str = "next_sequence_mlp.keras"

    def model_path(self) -> Path:
        """
        Compute and ensure the directory for the model path exists.

        Returns
        -------
        pathlib.Path
            Full path to the model file.
        """
        model_dir_path = Path(self.model_dir)
        model_dir_path.mkdir(parents=True, exist_ok=True)
        return model_dir_path / self.model_name
