"""
Scaling Benchmark: Sequential vs Ray across dataset sizes.

Runs the same preprocessing pipeline at 40k, 200k, 500k, 1M, and 2M rows,
records wall-clock time for each approach, and saves a comparison chart.

Data generation uses numpy for speed; all preprocessing is pure Python/pandas.
"""

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ray

N_PARTITIONS = 4
SIZES = [40_000, 200_000, 500_000, 1_000_000, 2_000_000]


# ── data generation (numpy for speed) ────────────────────────────────────────

def make_dummy_data(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    categories = ["electronics", "clothing", "food", "furniture", "sports"]
    regions    = ["north", "south", "east", "west"]
    return pd.DataFrame({
        "order_id":    np.arange(n),
        "customer_id": rng.integers(1000, 9999, n),
        "product":     rng.choice(categories, n),
        "region":      rng.choice(regions, n),
        "price":       rng.uniform(5, 500, n).round(2),
        "quantity":    rng.integers(1, 20, n),
        "discount":    rng.uniform(0, 0.4, n).round(2),
        "rating":      rng.integers(1, 6, n),
        "returned":    rng.choice([True, False], n),
    })


# ── pure-Python row scoring (the slow, parallelisable step) ──────────────────

def score_row(row) -> str:
    revenue = row["price"] * row["quantity"] * (1 - row["discount"])
    if revenue > 1000 and row["rating"] >= 4 and not row["returned"]:
        tier = "platinum"
    elif revenue > 500 and row["rating"] >= 3:
        tier = "gold"
    elif revenue > 200:
        tier = "silver"
    else:
        tier = "bronze"
    return f"{row['region'].upper()}_{row['product'][:3].upper()}_{tier}"


def preprocess_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk["price"]    = chunk["price"].clip(lower=1.0)
    chunk["discount"] = chunk["discount"].clip(0.0, 0.5)
    chunk["revenue"]  = chunk["price"] * chunk["quantity"] * (1 - chunk["discount"])
    chunk["returned"] = chunk["returned"].fillna(False)
    agg = (
        chunk.groupby("product")["revenue"]
        .agg(cat_avg="mean", cat_max="max")
        .reset_index()
    )
    chunk = chunk.merge(agg, on="product", how="left")
    chunk["vs_avg"] = ((chunk["revenue"] - chunk["cat_avg"]) / chunk["cat_avg"]).round(3)
    chunk["label"]  = chunk.apply(score_row, axis=1)
    return chunk.reset_index(drop=True)


# ── runners ───────────────────────────────────────────────────────────────────

def run_sequential(df: pd.DataFrame) -> float:
    chunks = [df.iloc[i::N_PARTITIONS] for i in range(N_PARTITIONS)]
    t0 = time.perf_counter()
    pd.concat([preprocess_chunk(c) for c in chunks], ignore_index=True)
    return time.perf_counter() - t0


@ray.remote
def _ray_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    return preprocess_chunk(chunk)


def run_ray(df: pd.DataFrame) -> float:
    chunks = [df.iloc[i::N_PARTITIONS] for i in range(N_PARTITIONS)]
    t0 = time.perf_counter()
    pd.concat(ray.get([_ray_chunk.remote(c) for c in chunks]), ignore_index=True)
    return time.perf_counter() - t0


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ray.init(ignore_reinit_error=True, logging_level="error")

    times_seq, times_ray, speedups = [], [], []

    for n in SIZES:
        label = f"{n // 1000}k" if n < 1_000_000 else f"{n // 1_000_000}M"
        print(f"\n── {label} rows ──")

        df = make_dummy_data(n)

        t_seq = run_sequential(df)
        print(f"  Sequential : {t_seq:.2f} s")

        t_ray = run_ray(df)
        print(f"  Ray        : {t_ray:.2f} s  (speedup {t_seq/t_ray:.2f}x)")

        times_seq.append(t_seq)
        times_ray.append(t_ray)
        speedups.append(t_seq / t_ray)

    ray.shutdown()

    # ── plot ──────────────────────────────────────────────────────────────────
    labels = [
        f"{n // 1000}k" if n < 1_000_000 else f"{n // 1_000_000}M"
        for n in SIZES
    ]
    x = range(len(SIZES))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Ray vs Sequential Preprocessing — Scaling Benchmark", fontsize=14, fontweight="bold")

    # left: time comparison
    width = 0.35
    bars_seq = ax1.bar([i - width / 2 for i in x], times_seq, width,
                       label="Sequential", color="#e05c5c", zorder=3)
    bars_ray = ax1.bar([i + width / 2 for i in x], times_ray, width,
                       label=f"Ray ({N_PARTITIONS} workers)", color="#4a90d9", zorder=3)

    ax1.set_xlabel("Dataset size")
    ax1.set_ylabel("Time (seconds)")
    ax1.set_title("Wall-clock time by dataset size")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    for bar in bars_seq:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f"{bar.get_height():.1f}s", ha="center", va="bottom", fontsize=8)
    for bar in bars_ray:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f"{bar.get_height():.1f}s", ha="center", va="bottom", fontsize=8)

    # right: speedup line
    ax2.plot(labels, speedups, marker="o", linewidth=2.5, color="#27ae60", zorder=3)
    ax2.axhline(y=1.0, color="grey", linestyle="--", linewidth=1, label="break-even (1x)")
    for i, (lbl, sp) in enumerate(zip(labels, speedups)):
        ax2.annotate(f"{sp:.2f}x", (lbl, sp),
                     textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=9, color="#27ae60", fontweight="bold")

    ax2.set_xlabel("Dataset size")
    ax2.set_ylabel("Speedup (sequential / Ray)")
    ax2.set_title("Speedup factor as data grows")
    ax2.legend()
    ax2.grid(linestyle="--", alpha=0.5, zorder=0)
    ax2.set_ylim(bottom=0)

    plt.tight_layout()
    out = "scaling_benchmark.png"
    plt.savefig(out, dpi=150)
    print(f"\nChart saved → {out}")


if __name__ == "__main__":
    main()
