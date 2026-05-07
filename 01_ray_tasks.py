"""
╔══════════════════════════════════════════════════════════════╗
║  Tutorial 01 — Ray Remote Functions & Task Parallelism       ║
╚══════════════════════════════════════════════════════════════╝

Concept
───────
The simplest Ray primitive: @ray.remote turns a plain Python function
into a task that runs in a separate worker process.

  result = my_function(arg)           # normal: blocks until done
  future = my_function.remote(arg)    # Ray: returns immediately
  result = ray.get(future)            # wait for result when you need it

Because each .remote() call runs in its own process, multiple calls
execute simultaneously — bypassing Python's GIL.

What this script shows
──────────────────────
1. How to define and call a remote function
2. How ray.get() works (blocking vs non-blocking)
3. Parallel preprocessing across dataset partitions
4. Benchmark: sequential vs Ray across 5 dataset sizes
"""

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ray

# ── config ────────────────────────────────────────────────────────────────────
N_PARTITIONS = 4


# ── shared helpers ────────────────────────────────────────────────────────────

def make_dummy_data(n: int) -> pd.DataFrame:
    """Generate n rows of synthetic e-commerce order data."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "order_id":    np.arange(n),
        "customer_id": rng.integers(1000, 9999, n),
        "product":     rng.choice(["electronics", "clothing", "food", "furniture", "sports"], n),
        "region":      rng.choice(["north", "south", "east", "west"], n),
        "price":       rng.uniform(5, 500, n).round(2),
        "quantity":    rng.integers(1, 20, n),
        "discount":    rng.uniform(0, 0.4, n).round(2),
        "rating":      rng.integers(1, 6, n),
        "returned":    rng.choice([True, False], n),
    })


def score_row(row) -> str:
    """Pure-Python row-level business rule — intentionally slow so parallelism helps."""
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


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Simple remote function demo
# ══════════════════════════════════════════════════════════════════════════════

# Decorate any function with @ray.remote to make it a distributed task.
@ray.remote
def greet(name: str) -> str:
    return f"Hello from a Ray worker, {name}!"


def demo_basic_remote():
    print("─" * 55)
    print("PART 1 — Basic @ray.remote usage")
    print("─" * 55)

    # .remote() returns a future (ObjectRef), NOT the value
    future = greet.remote("student")
    print(f"  Type of future : {type(future)}")     # ObjectRef
    print(f"  ray.get(future): {ray.get(future)}")  # actual string

    # Fire multiple tasks at once — all run in parallel
    names   = ["Alice", "Bob", "Carol", "Dave"]
    futures = [greet.remote(n) for n in names]      # dispatched simultaneously
    results = ray.get(futures)                       # wait for all
    print(f"\n  Parallel greetings:")
    for r in results:
        print(f"    {r}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — Parallel preprocessing
# ══════════════════════════════════════════════════════════════════════════════

@ray.remote
def ray_preprocess_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    return preprocess_chunk(chunk)


def run_sequential(df: pd.DataFrame) -> float:
    chunks = [df.iloc[i::N_PARTITIONS] for i in range(N_PARTITIONS)]
    t0 = time.perf_counter()
    pd.concat([preprocess_chunk(c) for c in chunks], ignore_index=True)
    return time.perf_counter() - t0


def run_ray(df: pd.DataFrame) -> float:
    chunks  = [df.iloc[i::N_PARTITIONS] for i in range(N_PARTITIONS)]
    t0      = time.perf_counter()
    futures = [ray_preprocess_chunk.remote(c) for c in chunks]
    pd.concat(ray.get(futures), ignore_index=True)
    return time.perf_counter() - t0


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — Scaling benchmark + chart
# ══════════════════════════════════════════════════════════════════════════════

def run_benchmark():
    print("─" * 55)
    print("PART 2 — Scaling benchmark (sequential vs Ray)")
    print("─" * 55)

    sizes = [40_000, 200_000, 500_000, 1_000_000, 2_000_000]
    times_seq, times_ray, speedups = [], [], []

    for n in sizes:
        label = f"{n // 1000}k" if n < 1_000_000 else f"{n // 1_000_000}M"
        df    = make_dummy_data(n)
        t_seq = run_sequential(df)
        t_ray = run_ray(df)
        sp    = t_seq / t_ray
        times_seq.append(t_seq)
        times_ray.append(t_ray)
        speedups.append(sp)
        print(f"  {label:<5}  seq={t_seq:.2f}s  ray={t_ray:.2f}s  speedup={sp:.2f}x")

    # chart
    labels = [
        f"{n // 1000}k" if n < 1_000_000 else f"{n // 1_000_000}M"
        for n in sizes
    ]
    x     = range(len(sizes))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Tutorial 01 — Ray Remote Functions: Scaling Benchmark",
                 fontsize=13, fontweight="bold")

    ax1.bar([i - width/2 for i in x], times_seq, width, label="Sequential", color="#e05c5c", zorder=3)
    ax1.bar([i + width/2 for i in x], times_ray, width, label=f"Ray ({N_PARTITIONS} tasks)", color="#4a90d9", zorder=3)
    ax1.set_xlabel("Dataset size")
    ax1.set_ylabel("Time (s)")
    ax1.set_title("Wall-clock time")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    ax2.plot(labels, speedups, marker="o", linewidth=2.5, color="#27ae60", zorder=3)
    ax2.axhline(1.0, color="grey", linestyle="--", linewidth=1, label="break-even")
    for lbl, sp in zip(labels, speedups):
        ax2.annotate(f"{sp:.2f}x", (lbl, sp), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=9,
                     color="#27ae60", fontweight="bold")
    ax2.set_xlabel("Dataset size")
    ax2.set_ylabel("Speedup")
    ax2.set_title("Speedup factor")
    ax2.legend()
    ax2.grid(linestyle="--", alpha=0.5, zorder=0)
    ax2.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig("01_ray_tasks.png", dpi=150)
    print("\n  Chart saved → 01_ray_tasks.png")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    ray.init(ignore_reinit_error=True, logging_level="error")
    print("\n" + "═" * 55)
    print("  Tutorial 01: Ray Remote Functions & Task Parallelism")
    print("═" * 55 + "\n")

    demo_basic_remote()
    run_benchmark()

    ray.shutdown()
    print("\nDone.")


if __name__ == "__main__":
    main()
