# Random-instance stabilizer-learning simulation

This repository contains a compact serial implementation of the random-instance simulation used to study stabilizer-learning recovery with block-Clifford measurement bases.

For each trial, the code samples an isotropic target subspace \(S \subset \mathbb F_2^{2n}\) with dimension \(n-t\), samples measurement subspaces distributed as \(C_i^\dagger(\mathcal Z)\) for \(\mathcal C_k=\mathrm{Cl}(k)^{\otimes n/k}\), accumulates
\[
S_i = S \cap C_i^\dagger(\mathcal Z),
\]
and records the smallest \(m\) such that \(\sum_{i=1}^m S_i=S\).

The default parameters use a small demonstration size `n=20`. The large-scale simulations used to generate the paper figures were parallelized with Ray; this release uses a standard serial loop for transparency and ease of execution.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The core simulation uses only the Python standard library. `matplotlib` is required only for plotting.

## Run

```bash
python stabilizer_learning_random_instance_demo.py
```

Default command-line parameters:

```bash
python stabilizer_learning_random_instance_demo.py \
  --n 20 \
  --t-values 0,1,2,3,4,5 \
  --k-values 1,n \
  --trials 50 \
  --max-iter 2000 \
  --seed 12345 \
  --output-dir results
```

The script writes:

- `results/raw_recovery_steps.csv`
- `results/summary_recovery_steps.csv`
- `results/recovery_steps_log2.png`

To run without plotting:

```bash
python stabilizer_learning_random_instance_demo.py --no-plot
```

## Code availability statement

Code for the random-instance stabilizer-learning simulations is available at [GitHub URL]. The repository provides a serial Python implementation with default demonstration parameters `n=20`; the large-scale simulations used to generate the paper figures were parallelized with the Ray package.
