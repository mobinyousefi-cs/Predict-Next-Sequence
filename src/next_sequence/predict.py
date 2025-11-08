#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: predict.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Command-line utility to load a trained model and predict the next value
for a given input sequence.
"""

from __future__ import annotations

import argparse
import logging
from typing import List

import numpy as np

from .config import TrainingConfig
from .model import load_trained_model

LOGGER = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    """Configure logging for the prediction script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(name)s - %(message)s",
    )


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """
    Parse CLI arguments for prediction.

    Returns
    -------
    argparse.Namespace
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Predict the next value in a numeric sequence using a trained model."
    )

    parser.add_argument(
        "--sequence",
        nargs="+",
        type=float,
        required=True,
        help="Input sequence values (space-separated). Length must match the window_size used in training.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=5,
        help="Window size used during training (must equal the length of --sequence).",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=100.0,
        help="Scale factor used during training.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory containing the trained model.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="next_sequence_mlp.keras",
        help="Filename of the trained model.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Main entry point for the prediction script."""
    args = parse_args(argv)
    _configure_logging(verbose=args.verbose)

    sequence = np.array(args.sequence, dtype=np.float32)

    if sequence.size != args.window_size:
        raise ValueError(
            f"Length of --sequence ({sequence.size}) must match --window-size "
            f"({args.window_size})."
        )

    config = TrainingConfig(
        window_size=args.window_size,
        scale_factor=args.scale_factor,
        model_dir=args.model_dir,
        model_name=args.model_name,
    )

    LOGGER.info("Loading trained model from %s", config.model_path())
    model = load_trained_model(config)

    scaled_input = sequence / config.scale_factor
    input_batch = scaled_input.reshape(1, -1)

    prediction_scaled = float(model.predict(input_batch, verbose=0)[0][0])
    prediction = prediction_scaled * config.scale_factor

    print(f"Input window: {sequence}")
    print(f"Predicted next value: {prediction:.2f}")

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
