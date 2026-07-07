"""Serial random-instance stabilizer-learning simulation over GF(2).

Large-scale simulations used to generate the paper figures were parallelized with Ray; this release uses a standard serial loop.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import time
from pathlib import Path
from typing import Iterable


RowSet = list[int]


def rref(rows: Iterable[int], width: int) -> tuple[RowSet, list[int]]:
    rows = [int(row) for row in rows if row]
    pivots: list[int] = []
    row_index = 0

    for col in range(width):
        bit = 1 << col
        pivot = None
        for i in range(row_index, len(rows)):
            if rows[i] & bit:
                pivot = i
                break
        if pivot is None:
            continue

        rows[row_index], rows[pivot] = rows[pivot], rows[row_index]
        for i in range(len(rows)):
            if i != row_index and (rows[i] & bit):
                rows[i] ^= rows[row_index]

        pivots.append(col)
        row_index += 1
        if row_index == len(rows):
            break

    return rows[:row_index], pivots


def rank(rows: Iterable[int], width: int) -> int:
    return len(rref(rows, width)[1])


def nullspace_basis(rows: Iterable[int], width: int) -> RowSet:
    reduced, pivots = rref(rows, width)
    pivot_set = set(pivots)
    free_cols = [col for col in range(width) if col not in pivot_set]
    pivot_row = {pivot: i for i, pivot in enumerate(pivots)}
    basis: RowSet = []

    for free in free_cols:
        vector = 1 << free
        bit = 1 << free
        for pivot in pivots:
            if reduced[pivot_row[pivot]] & bit:
                vector |= 1 << pivot
        basis.append(vector)

    return basis


def rowspace_basis(rows: Iterable[int], width: int) -> RowSet:
    return rref(rows, width)[0]


def intersection_basis(rows_a: Iterable[int], rows_b: Iterable[int], width: int) -> RowSet:
    perp_a = nullspace_basis(rows_a, width)
    perp_b = nullspace_basis(rows_b, width)
    return rowspace_basis(nullspace_basis(rowspace_basis(perp_a + perp_b, width), width), width)


def random_linear_combination(basis: RowSet, rng: random.Random) -> int:
    vector = 0
    for row in basis:
        if rng.getrandbits(1):
            vector ^= row
    return vector


def symplectic_dual(row: int, n: int) -> int:
    mask = (1 << n) - 1
    x = row & mask
    z = (row >> n) & mask
    return z | (x << n)


def symplectic_inner(row_a: int, row_b: int, n: int) -> int:
    mask = (1 << n) - 1
    ax = row_a & mask
    az = (row_a >> n) & mask
    bx = row_b & mask
    bz = (row_b >> n) & mask
    return (((ax & bz) ^ (az & bx)).bit_count()) & 1


def random_isotropic_subspace(n: int, dimension: int, rng: random.Random) -> RowSet:
    if not 0 <= dimension <= n:
        raise ValueError("dimension must satisfy 0 <= dimension <= n")

    width = 2 * n
    rows: RowSet = []

    while len(rows) < dimension:
        if not rows:
            vector = 0
            while vector == 0:
                vector = rng.getrandbits(width)
        else:
            constraints = [symplectic_dual(row, n) for row in rows]
            vector = random_linear_combination(nullspace_basis(constraints, width), rng)
            if vector == 0:
                continue

        candidate = rowspace_basis(rows + [vector], width)
        if len(candidate) == len(rows) + 1:
            rows = candidate

    for i, row_i in enumerate(rows):
        for row_j in rows[i:]:
            if symplectic_inner(row_i, row_j, n):
                raise RuntimeError("generated subspace is not isotropic")

    return rows


def embed_block_row(local_row: int, n: int, k: int, block_index: int) -> int:
    mask = (1 << k) - 1
    local_x = local_row & mask
    local_z = (local_row >> k) & mask
    offset = block_index * k
    return (local_x << offset) | (local_z << (n + offset))


def random_block_clifford_measurement_subspace(n: int, k: int, rng: random.Random) -> RowSet:
    if n % k != 0:
        raise ValueError("k must divide n")

    rows: RowSet = []
    for block in range(n // k):
        local_rows = random_isotropic_subspace(k, k, rng)
        rows.extend(embed_block_row(row, n, k, block) for row in local_rows)
    return rowspace_basis(rows, 2 * n)


def recovery_steps(n: int, k: int, t: int, max_iter: int, rng: random.Random) -> int | None:
    width = 2 * n
    target = random_isotropic_subspace(n, n - t, rng)
    accumulated: RowSet = []

    for step in range(1, max_iter + 1):
        measurement_subspace = random_block_clifford_measurement_subspace(n, k, rng)
        visible = intersection_basis(target, measurement_subspace, width)
        accumulated = rowspace_basis(accumulated + visible, width)
        if len(accumulated) == n - t:
            return step

    return None


def parse_int_list(value: str, n: int) -> list[int]:
    out: list[int] = []
    for item in value.split(","):
        token = item.strip().lower()
        if token == "n":
            out.append(n)
        elif token:
            out.append(int(token))
    return out


def summarize(values: list[int | None]) -> tuple[int, float, float, float]:
    valid = [value for value in values if value is not None]
    success_rate = len(valid) / len(values) if values else float("nan")
    if not valid:
        return 0, float("nan"), float("nan"), success_rate
    return len(valid), statistics.mean(valid), statistics.pstdev(valid), success_rate


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(raw_rows: list[dict[str, object]], n: int, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    groups: dict[tuple[int, int], list[int]] = {}
    for row in raw_rows:
        value = row["recovery_steps"]
        if value == "":
            continue
        key = (int(row["t"]), int(row["k"]))
        groups.setdefault(key, []).append(int(value))

    t_values = sorted({key[0] for key in groups})
    k_values = sorted({key[1] for key in groups})
    if not t_values or not k_values:
        return

    offset_scale = 0.12
    for idx, k in enumerate(k_values):
        xs: list[float] = []
        means: list[float] = []
        stds: list[float] = []
        offset = offset_scale * (idx - (len(k_values) - 1) / 2)
        for t in t_values:
            values = groups.get((t, k), [])
            if not values:
                continue
            logs = [math.log2(value) for value in values]
            xs.append(t + offset)
            means.append(statistics.mean(logs))
            stds.append(statistics.pstdev(logs))
        plt.errorbar(xs, means, yerr=stds, fmt="o", capsize=4, label=f"k={k}")

    plt.xlabel("t")
    plt.ylabel("mean log2(m)")
    plt.title(f"Random-instance stabilizer learning, n={n}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_experiment(
    n: int,
    t_values: list[int],
    k_values: list[int],
    trials: int,
    max_iter: int,
    seed: int,
    output_dir: Path,
    make_plot: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for t in t_values:
        if not 0 <= t <= n:
            raise ValueError("all t values must satisfy 0 <= t <= n")
        for k in k_values:
            start = time.time()
            values: list[int | None] = []
            for trial in range(trials):
                steps = recovery_steps(n, k, t, max_iter, rng)
                values.append(steps)
                raw_rows.append(
                    {
                        "n": n,
                        "t": t,
                        "k": k,
                        "trial": trial,
                        "recovery_steps": "" if steps is None else steps,
                    }
                )

            success_count, mean_value, std_value, success_rate = summarize(values)
            elapsed = time.time() - start
            summary = {
                "n": n,
                "t": t,
                "k": k,
                "trials": trials,
                "success_count": success_count,
                "success_rate": success_rate,
                "mean_recovery_steps": mean_value,
                "std_recovery_steps": std_value,
                "elapsed_seconds": elapsed,
            }
            summary_rows.append(summary)
            print(
                f"n={n}, t={t}, k={k}: "
                f"success={success_count}/{trials}, "
                f"mean={mean_value:.4g}, std={std_value:.4g}, "
                f"time={elapsed:.2f}s"
            )

    write_csv(
        output_dir / "raw_recovery_steps.csv",
        raw_rows,
        ["n", "t", "k", "trial", "recovery_steps"],
    )
    write_csv(
        output_dir / "summary_recovery_steps.csv",
        summary_rows,
        [
            "n",
            "t",
            "k",
            "trials",
            "success_count",
            "success_rate",
            "mean_recovery_steps",
            "std_recovery_steps",
            "elapsed_seconds",
        ],
    )
    if make_plot:
        plot_results(raw_rows, n, output_dir / "recovery_steps_log2.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serial random-instance simulation for stabilizer learning over GF(2)."
    )
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--t-values", type=str, default="0,1,2,3,4,5")
    parser.add_argument("--k-values", type=str, default="1,n")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    t_values = parse_int_list(args.t_values, args.n)
    k_values = parse_int_list(args.k_values, args.n)
    run_experiment(
        n=args.n,
        t_values=t_values,
        k_values=k_values,
        trials=args.trials,
        max_iter=args.max_iter,
        seed=args.seed,
        output_dir=args.output_dir,
        make_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
