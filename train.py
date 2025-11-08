#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: train.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Train a simple neural network model to predict the next value in a numeric sequence.
By default, the script generates a synthetic sequence of odd numbers.

Usage:
python -m next_sequence.train --epochs 50 --batch-size 32

Notes:
- This module is designed to be run as a script (via "python -m next_sequence.train").
- Hyperparameters can be configured via CLI flags or by modifying the TrainingConfig defaults.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np

from .config import TrainingConfig
from .data import create_supervised_dataset, generate_odd_sequence, train_test_split_sequence
from .model import build_mlp_model


LOGGER = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    """Configure root logger.

    Parameters
    ----------
    verbose:
        If True, set log level to DEBUG; otherwise INFO.
    """

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(name)s - %(message)s",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Parameters
    ----------
    argv:
        Optional list of arguments. If None, ``sys.argv`` is used.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Train a simple neural network to predict the next value in an "
            "odd-number sequence."
        )
    )

    parser.add_argument("--sequence-length", type=int, default=500, help="Total length of the generated sequence.")
    parser.add_argument("--window-size", type=int, default=5, help="Number of past elements used to predict the next one.")
    parser.add_argument("--start", type=int, default=1, help="Starting value of the odd-number sequence.")
    parser.add_argument("--step", type=int, default=2, help="Step size between consecutive elements of the sequence.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of samples reserved for testing (0, 1).")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size used for training.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for the optimizer.")
    parser.add_argument("--hidden-units", type=int, default=64, help="Number of units in the hidden Dense layer.")
    parser.add_argument("--scale-factor", type=float, default=100.0, help="Factor used to scale numeric values.")
    parser.add_argument("--model-dir", type=str, default="models", help="Directory to save the trained model.")
    parser.add_argument("--model-name", type=str, default="next_sequence_mlp.keras", help="Filename for the trained model.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for training script.

    Parameters
    ----------
    argv:
        Optional list of command-line arguments.

    Returns
    -------
    int
        Exit status code (0 for success).
    """

    args = parse_args(argv)
    _configure_logging(verbose=args.verbose)

    config = TrainingConfig(
        window_size=args.window_size,
        sequence_length=args.sequence_length,
        start=args.start,
        step=args.step,
        test_size=args.test_size,
        random_seed=42,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        hidden_units=args.hidden_units,
        scale_factor=args.scale_factor,
        model_dir=args.model_dir,
        model_name=args.model_name,
    )

    LOGGER.info("Training configuration: %s", config)

    # ------------------------------------------------------------------
    # Data generation & preprocessing
    # ------------------------------------------------------------------
    LOGGER.info("Generating synthetic odd-number sequence (length=%d)...", config.sequence_length)
    sequence = generate_odd_sequence(
        length=config.sequence_length,
        start=config.start,
        step=config.step,
    )

    LOGGER.debug("Raw sequence head: %s", sequence[:10])

    X, y = create_supervised_dataset(
        sequence=sequence,
        window_size=config.window_size,
        scale_factor=config.scale_factor,
    )

    LOGGER.info("Created supervised dataset with %d samples.", X.shape[0])

    X_train, X_test, y_train, y_test = train_test_split_sequence(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_seed,
    )

    LOGGER.info("Train samples: %d | Test samples: %d", X_train.shape[0], X_test.shape[0])

    # ------------------------------------------------------------------
    # Model creation & training
    # ------------------------------------------------------------------
    model = build_mlp_model(config)
    model.summary(print_fn=LOGGER.info)

    LOGGER.info("Starting training for %d epochs...", config.epochs)
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        batch_size=config.batch_size,
        epochs=config.epochs,
        verbose=1,
    )

    final_val_loss = float(history.history["val_loss"][-1])
    LOGGER.info("Final validation loss: %.6f", final_val_loss)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    eval_loss, eval_mae = model.evaluate(X_test, y_test, verbose=0)
    LOGGER.info("Test loss: %.6f | Test MAE: %.6f", float(eval_loss), float(eval_mae))

    # ------------------------------------------------------------------
    # Save trained model
    # ------------------------------------------------------------------
    model_path = config.model_path()
    model.save(model_path)
    LOGGER.info("Saved trained model to: %s", model_path)

    # ------------------------------------------------------------------
    # Demonstration: predict a single example from the test set
    # ------------------------------------------------------------------
    example_idx = 0
    example_input = X_test[example_idx : example_idx + 1]
    true_value = y_test[example_idx] * config.scale_factor
    predicted_value = float(model.predict(example_input, verbose=0)[0][0] * config.scale_factor)

    LOGGER.info(
        "Demo prediction -> true: %.2f | predicted: %.2f",
        float(true_value),
        predicted_value,
    )

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
