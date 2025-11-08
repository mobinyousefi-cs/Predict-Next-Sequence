# Predict Next Sequence 🔢

A clean, minimal deep learning project that learns to **predict the next value in a numeric sequence** (e.g. odd numbers) using a small neural network in Keras/TensorFlow.

The core idea:

> Given a window of previous values in a sequence, the model predicts the next value.

This repository is structured as a professional Python package with tests, CI, and a clear API – ready to sit on your GitHub:
`https://github.com/mobinyousefi-cs`

---

## Features

* Synthetic **odd-number sequence** generator by default.
* Simple **fully-connected neural network** (2 layers).
* Configurable via a `TrainingConfig` dataclass and CLI flags.
* Clean `src/` layout, MIT license, tests, and GitHub Actions CI.
* Ready for extension to other numeric sequences.

---

## Project Structure

```text
predict-next-sequence/
├── pyproject.toml          # Project metadata & dependencies
├── README.md               # This file
├── LICENSE                 # MIT license
├── .gitignore
├── .editorconfig
├── .github/
│   └── workflows/
│       └── ci.yml          # CI: Ruff, Black, Pytest
├── src/
│   └── next_sequence/
│       ├── __init__.py
│       ├── config.py       # Training configuration (dataclass)
│       ├── data.py         # Sequence generation & dataset creation
│       ├── model.py        # Keras model definition & helpers
│       └── predict.py      # CLI for interactive predictions
└── tests/
    ├── test_data.py
    └── test_model.py
```

---

## Installation

```bash
git clone https://github.com/mobinyousefi-cs/predict-next-sequence.git
cd predict-next-sequence

# (Optional) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in editable mode with dev dependencies
pip install -e ".[dev]"
```

---

## Usage

### 1. Train the model

From the project root:

```bash
python -m next_sequence.train
```

Common options:

```bash
python -m next_sequence.train \
  --sequence-length 500 \
  --window-size 5 \
  --epochs 50 \
  --batch-size 32 \
  --learning-rate 1e-3 \
  --start 1 \
  --step 2 \
  --test-size 0.2
```

This will:

* Generate an odd-number sequence: `1, 3, 5, 7, ...`
* Build a supervised dataset `(window -> next_value)`
* Train a small MLP on the data
* Save the trained model to `models/next_sequence_mlp.keras`

---

### 2. Predict the next value in a sequence

Once trained, you can use the `predict.py` CLI:

```bash
python -m next_sequence.predict --sequence 1 3 5 7 9
```

Output example:

```text
Input window: [1. 3. 5. 7. 9.]
Predicted next value: 11.02
```

(Values may differ slightly due to training randomness.)

---

## Running Tests

```bash
pytest
```

---

## Extending the Project

Some ideas:

* Change the sequence (e.g. even numbers, Fibonacci-like sequences).
* Replace the MLP with LSTM/GRU for more complex temporal patterns.
* Add experiment logging and comparison.
* Export the model and wrap it in a small REST API (FastAPI / Flask).

---

## License

This project is licensed under the **MIT License** – see the `LICENSE` file for details.
