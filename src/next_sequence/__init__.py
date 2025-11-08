#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Predict Next Sequence
File: __init__.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-10-02
Updated: 2025-10-02
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Package initialization for the `next_sequence` project. Exposes core public APIs.
"""

from .config import TrainingConfig  # noqa: F401
from .data import (  # noqa: F401
    create_supervised_dataset,
    generate_odd_sequence,
    train_test_split_sequence,
)
from .model import build_mlp_model  # noqa: F401
