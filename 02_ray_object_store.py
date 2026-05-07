"""
╔══════════════════════════════════════════════════════════════╗
║  Tutorial 02 — Ray Object Store & ray.put()                  ║
╚══════════════════════════════════════════════════════════════╝

Concept
───────
When you call  my_fn.remote(df),  Ray serialises (pickles) the
DataFrame and sends a separate copy to every worker.

  4 tasks × 200 MB DataFrame = 800 MB transferred & deserialised

ray.put() lets you upload an object ONCE into the shared object
store. All workers then read from the same in-memory copy via a
lightweight ObjectRef — zero redundant serialisation.

  ref = ray.put(df)          # one upload
  futures = [fn.remote(ref, i) for i in range(4)]   # ref passed by pointer

What this script shows
──────────────────────
1. The cost of passing large data directly vs. via ray.put()
2. How ObjectRefs work (pointer semantics)
3. Sharing a large lookup table across all tasks (a common pattern)
4. Bar chart comparing transfer overhead at three DataFrame sizes
"""

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ray

# ── config ────────────────────────────────────────────────────────────────────
N_PARTITIONS = 8      # more workers → more copies avoided by ray.put()
SIZES        = [100_000, 500_000, 1_000_000]


# ── data helpers ──────────────────────────────────────────────────────────────

def make_dummy_data(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "order_id":    np.arange(n),
        "customer_id": rng.integers(1000, 201000, n),  # matches lookup table range
        "product":     rng.choice(["electronics", "clothing", "food", "furniture", "sports"], n),
        "region":      rng.choice(["north", "south", "east", "west"], n),
        "price":       rng.uniform(5, 500, n).round(2),
        "quantity":    rng.integers(1, 20, n),
        "discount":    rng.uniform(0, 0.4, n).round(2),
        "rating":      rng.integers(1, 6, n),
        "returned":    rng.choice([True, False], n),
    })


def make_lookup_table(n: int = 200_000) -> pd.DataFrame:
    """
    A large customer-level enrichment table (~50k rows, ~4 MB).
    Simulates a real-world scenario: merging orders with a pre-built
    customer feature store (purchase history, loyalty tier, etc.).
    The size makes re-serialisation cost visible in the benchmark.
    """
    rng = np.random.default_rng(0)
    customer_ids = np.arange(1000, 1000 + n)   # 200k unique customers
    return pd.DataFrame({
        "customer_id":    customer_ids,
        "loyalty_score":  rng.uniform(0, 1, n).round(3),
        "lifetime_value": rng.lognormal(6, 1, n).round(2),
        "tax_rate":       rng.choice([0.05, 0.10, 0.12, 0.18], n),
        "base_bonus":     rng.uniform(0, 100, n).round(2),
        "segment":        rng.choice(["premium", "standard", "budget"], n),
    })


def score_row(row) -> str:
    revenue = row["price"] * row["quantity"] * (1 - row["discount"])
    if revenue > 1000 and row["rating"] >= 4 and not row["returned"]:
        return "platinum"
    elif revenue > 500 and row["rating"] >= 3:
        return "gold"
    elif revenue > 200:
        return "silver"
    return "bronze"


# ── task: receives df directly (pickled per-call) ─────────────────────────────

@ray.remote
def process_direct(chunk: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """Both chunk and lookup are serialised fresh for every call."""
    chunk  = chunk.copy()
    chunk  = chunk.merge(lookup, on="customer_id", how="left")
    chunk["revenue"]   = chunk["price"] * chunk["quantity"] * (1 - chunk["discount"])
    chunk["final_rev"] = chunk["revenue"] * (1 + chunk["tax_rate"].fillna(0.1)) + chunk["base_bonus"].fillna(0)
    chunk["tier"] = chunk.apply(score_row, axis=1)
    return chunk


# ── task: receives ObjectRefs — no re-serialisation ───────────────────────────

@ray.remote
def process_via_ref(
    chunk: pd.DataFrame,
    lookup_ref,          # ObjectRef — Ray resolves this in-place
    partition_idx: int,
    n_partitions: int,
) -> pd.DataFrame:
    """
    lookup_ref is an ObjectRef; Ray fetches it from the shared object store
    without pickling. The full DataFrame was uploaded once by the driver.
    """
    chunk  = chunk.copy()
    chunk  = chunk.merge(lookup_ref, on="customer_id", how="left")
    chunk["revenue"]   = chunk["price"] * chunk["quantity"] * (1 - chunk["discount"])
    chunk["final_rev"] = chunk["revenue"] * (1 + chunk["tax_rate"].fillna(0.1)) + chunk["base_bonus"].fillna(0)
    chunk["tier"] = chunk.apply(score_row, axis=1)
    return chunk


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Show ObjectRef mechanics
# ══════════════════════════════════════════════════════════════════════════════

def demo_object_ref():
    print("─" * 58)
    print("PART 1 — ray.put() and ObjectRef basics")
    print("─" * 58)

    sample = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})

    ref = ray.put(sample)
    print(f"  ray.put() returns: {type(ref)}")
    print(f"  ObjectRef value  : {ref}")

    # Retrieve from the object store
    retrieved = ray.get(ref)
    print(f"\n  ray.get(ref):\n{retrieved}\n")

    # Multiple workers can read the same ref — no copying
    @ray.remote
    def read_ref(obj_ref) -> int:
        return len(obj_ref)   # Ray auto-dereferences ObjectRef args

    futures = [read_ref.remote(ref) for _ in range(4)]
    print(f"  4 workers read same ref, each got len = {ray.get(futures)}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — Benchmark: direct passing vs ray.put()
# ══════════════════════════════════════════════════════════════════════════════

def benchmark_put(n: int, lookup: pd.DataFrame, lookup_ref) -> tuple[float, float]:
    df     = make_dummy_data(n)
    chunks = [df.iloc[i::N_PARTITIONS].copy() for i in range(N_PARTITIONS)]

    # approach 1: pass lookup directly (pickled for every task call)
    t0 = time.perf_counter()
    ray.get([process_direct.remote(c, lookup) for c in chunks])
    t_direct = time.perf_counter() - t0

    # approach 2: pass lookup_ref (fetched once from object store)
    t0 = time.perf_counter()
    ray.get([
        process_via_ref.remote(c, lookup_ref, i, N_PARTITIONS)
        for i, c in enumerate(chunks)
    ])
    t_ref = time.perf_counter() - t0

    return t_direct, t_ref


def run_benchmark(lookup: pd.DataFrame, lookup_ref):
    print("─" * 58)
    print("PART 2 — Direct passing vs ray.put() across dataset sizes")
    print("─" * 58)

    times_direct, times_ref = [], []

    for n in SIZES:
        label = f"{n // 1000}k" if n < 1_000_000 else f"{n // 1_000_000}M"
        t_d, t_r = benchmark_put(n, lookup, lookup_ref)
        times_direct.append(t_d)
        times_ref.append(t_r)
        saving = (t_d - t_r) / t_d * 100
        print(f"  {label:<5}  direct={t_d:.2f}s  ray.put={t_r:.2f}s  saved={saving:.0f}%")

    return times_direct, times_ref


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — Chart
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(times_direct, times_ref):
    labels = [
        f"{n // 1000}k" if n < 1_000_000 else f"{n // 1_000_000}M"
        for n in SIZES
    ]
    x     = range(len(SIZES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Tutorial 02 — Object Store: Direct Pass vs ray.put()",
                 fontsize=13, fontweight="bold")

    b1 = ax.bar([i - width/2 for i in x], times_direct, width,
                label="Direct (re-serialised each call)", color="#e05c5c", zorder=3)
    b2 = ax.bar([i + width/2 for i in x], times_ref, width,
                label="ray.put() (shared object store)", color="#4a90d9", zorder=3)

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}s", ha="center", va="bottom", fontsize=8)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}s", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Dataset size")
    ax.set_ylabel("Time (s)")
    ax.set_title("Lookup table shared across 4 parallel workers")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    plt.tight_layout()
    plt.savefig("02_ray_object_store.png", dpi=150)
    print("\n  Chart saved → 02_ray_object_store.png")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    ray.init(ignore_reinit_error=True, logging_level="error")
    print("\n" + "═" * 58)
    print("  Tutorial 02: Ray Object Store & ray.put()")
    print("═" * 58 + "\n")

    lookup     = make_lookup_table()
    lookup_ref = ray.put(lookup)   # upload ONCE
    lookup_mb  = lookup.memory_usage(deep=True).sum() / 1e6
    print(f"  Lookup table : {len(lookup):,} rows  ~{lookup_mb:.1f} MB")
    print(f"  Uploaded to object store → {lookup_ref}\n")

    demo_object_ref()

    times_direct, times_ref = run_benchmark(lookup, lookup_ref)
    plot_results(times_direct, times_ref)

    ray.shutdown()
    print("Done.")


if __name__ == "__main__":
    main()
