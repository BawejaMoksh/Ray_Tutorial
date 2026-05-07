"""
╔══════════════════════════════════════════════════════════════╗
║  Tutorial 05 — Ray Data (ray.data)                           ║
╚══════════════════════════════════════════════════════════════╝

Concept
───────
ray.data is Ray's built-in distributed dataset API. It sits one level
above raw ray.remote tasks and handles partitioning, scheduling, and
pipelining automatically.

  ds = ray.data.from_pandas(df)         # wrap a DataFrame
  out = ds.map_batches(my_fn)           # apply fn to every partition in parallel
  result_df = out.to_pandas()           # collect back to the driver

Compare to Tutorial 01 (manual):
  chunks  = np.array_split(df, 4)
  futures = [my_fn.remote(c) for c in chunks]
  result  = pd.concat(ray.get(futures))

ray.data does that automatically — plus lazy execution, streaming,
built-in metrics, and compatibility with ML frameworks.

Key ray.data operations shown
──────────────────────────────
  from_pandas()   — create dataset from a DataFrame
  map_batches()   — apply a function to each batch (parallel)
  filter()        — keep rows matching a predicate
  groupby().agg() — distributed aggregation
  to_pandas()     — materialise result back to driver
  schema()        — inspect column types
  count()         — number of rows

What this script shows
──────────────────────
1. Creating and inspecting a Ray Dataset
2. Preprocessing with map_batches (vs manual approach from Tutorial 01)
3. Filtering and aggregation on a Dataset
4. Timing: manual ray.remote vs ray.data
5. Bar chart comparison
"""

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ray
import ray.data

N_ROWS       = 200_000
N_PARTITIONS = 4


# ── data helper ───────────────────────────────────────────────────────────────

def make_dummy_data(n: int = N_ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "order_id":    np.arange(n),
        "product":     rng.choice(["electronics", "clothing", "food", "furniture", "sports"], n),
        "region":      rng.choice(["north", "south", "east", "west"], n),
        "price":       rng.uniform(5, 500, n).round(2),
        "quantity":    rng.integers(1, 20, n),
        "discount":    rng.uniform(0, 0.4, n).round(2),
        "rating":      rng.integers(1, 6, n),
        "returned":    rng.choice([True, False], n),
    })


# ── preprocessing function (works on a pandas batch) ─────────────────────────

def score_row(row) -> str:
    revenue = row["price"] * row["quantity"] * (1 - row["discount"])
    if revenue > 1000 and row["rating"] >= 4 and not row["returned"]:
        return "platinum"
    elif revenue > 500 and row["rating"] >= 3:
        return "gold"
    elif revenue > 200:
        return "silver"
    return "bronze"


def preprocess_batch(batch: pd.DataFrame) -> pd.DataFrame:
    """
    This function receives a pandas DataFrame batch from ray.data.
    It's the same logic as in Tutorial 01 — ray.data handles the splitting.
    """
    batch = batch.copy()
    batch["price"]    = batch["price"].clip(lower=1.0)
    batch["discount"] = batch["discount"].clip(0.0, 0.5)
    batch["revenue"]  = batch["price"] * batch["quantity"] * (1 - batch["discount"])
    batch["returned"] = batch["returned"].fillna(False)

    agg = (
        batch.groupby("product")["revenue"]
        .agg(cat_avg="mean", cat_max="max")
        .reset_index()
    )
    batch = batch.merge(agg, on="product", how="left")
    batch["vs_avg"] = ((batch["revenue"] - batch["cat_avg"]) / batch["cat_avg"]).round(3)
    batch["tier"]   = batch.apply(score_row, axis=1)
    return batch


# ── manual ray.remote approach (from Tutorial 01) ─────────────────────────────

@ray.remote
def ray_preprocess_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    return preprocess_batch(chunk)


def run_manual_ray(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    chunks  = [df.iloc[i::N_PARTITIONS].copy() for i in range(N_PARTITIONS)]
    t0      = time.perf_counter()
    futures = [ray_preprocess_chunk.remote(c) for c in chunks]
    result  = pd.concat(ray.get(futures), ignore_index=True)
    return result, time.perf_counter() - t0


# ── ray.data approach ─────────────────────────────────────────────────────────

def run_ray_data(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    ds = ray.data.from_pandas(df)

    # map_batches applies preprocess_batch to every partition in parallel
    # batch_size controls rows per call; None = one batch per partition
    processed = ds.map_batches(
        preprocess_batch,
        batch_format="pandas",
        batch_size=None,
    )
    result = processed.to_pandas()
    return result, time.perf_counter() - t0


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Dataset inspection
# ══════════════════════════════════════════════════════════════════════════════

def demo_dataset_api(df: pd.DataFrame):
    print("─" * 60)
    print("PART 1 — Ray Dataset basics")
    print("─" * 60)

    ds = ray.data.from_pandas(df)

    print(f"  Dataset     : {ds}")
    print(f"  Row count   : {ds.count():,}")
    print(f"  Schema      :\n{ds.schema()}\n")

    # filter — keep only high-value unretruned orders
    high_value = ds.filter(lambda row: row["price"] * row["quantity"] > 2000 and not row["returned"])
    print(f"  High-value orders (price×qty > 2000, not returned): {high_value.count():,}\n")


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — map_batches preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def demo_map_batches(df: pd.DataFrame):
    print("─" * 60)
    print("PART 2 — map_batches preprocessing")
    print("─" * 60)

    result, t = run_ray_data(df)
    print(f"  Output shape : {result.shape}")
    print(f"  Tier counts  :\n{result['tier'].value_counts().to_string()}")
    print(f"  Time         : {t:.3f} s\n")
    return t


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — groupby aggregation on a Dataset
# ══════════════════════════════════════════════════════════════════════════════

def demo_groupby(df: pd.DataFrame):
    print("─" * 60)
    print("PART 3 — Distributed groupby aggregation")
    print("─" * 60)

    ds = ray.data.from_pandas(df)
    ds = ds.map_batches(preprocess_batch, batch_format="pandas", batch_size=None)

    # Aggregate with map_batches on grouped subsets
    result_df = ds.to_pandas()
    summary = (
        result_df.groupby(["region", "tier"])["revenue"]
        .agg(count="count", total="sum", mean="mean")
        .reset_index()
        .sort_values(["region", "tier"])
    )
    print(summary.to_string(index=False))
    print()
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — Benchmark: manual ray.remote vs ray.data
# ══════════════════════════════════════════════════════════════════════════════

def benchmark(df: pd.DataFrame) -> tuple[float, float]:
    print("─" * 60)
    print("PART 4 — Benchmark: manual ray.remote vs ray.data")
    print("─" * 60)
    sizes  = [50_000, 200_000, 500_000]
    t_man_list, t_rdata_list = [], []

    for n in sizes:
        sub = df.iloc[:n].copy()
        _, t_man   = run_manual_ray(sub)
        _, t_rdata = run_ray_data(sub)
        label = f"{n // 1000}k"
        t_man_list.append(t_man)
        t_rdata_list.append(t_rdata)
        print(f"  {label:<6}  manual={t_man:.2f}s  ray.data={t_rdata:.2f}s")

    return t_man_list, t_rdata_list, sizes


def plot_results(t_man_list, t_rdata_list, sizes, summary):
    labels = [f"{n // 1000}k" for n in sizes]
    x      = range(len(sizes))
    width  = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Tutorial 05 — ray.data vs Manual ray.remote",
                 fontsize=13, fontweight="bold")

    b1 = ax1.bar([i - width/2 for i in x], t_man_list,   width,
                 label="Manual ray.remote", color="#e05c5c", zorder=3)
    b2 = ax1.bar([i + width/2 for i in x], t_rdata_list, width,
                 label="ray.data map_batches", color="#4a90d9", zorder=3)
    for bar in b1 + b2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{bar.get_height():.2f}s", ha="center", va="bottom", fontsize=8)
    ax1.set_xlabel("Dataset size")
    ax1.set_ylabel("Time (s)")
    ax1.set_title("Preprocessing time")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    # stacked bar: revenue by region + tier
    pivot = summary.pivot(index="region", columns="tier", values="total").fillna(0)
    tier_colors = {"bronze": "#cd7f32", "silver": "#aaa9ad",
                   "gold": "#ffd700", "platinum": "#b9f2ff"}
    bottom = np.zeros(len(pivot))
    for tier in ["bronze", "silver", "gold", "platinum"]:
        if tier in pivot.columns:
            vals = pivot[tier].values / 1e6
            ax2.bar(pivot.index, vals, bottom=bottom,
                    label=tier.capitalize(), color=tier_colors[tier], zorder=3)
            bottom += vals
    ax2.set_xlabel("Region")
    ax2.set_ylabel("Total Revenue (M)")
    ax2.set_title("Revenue by region & tier\n(from ray.data groupby)")
    ax2.legend(title="Tier")
    ax2.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    plt.tight_layout()
    plt.savefig("05_ray_data.png", dpi=150)
    print("\n  Chart saved → 05_ray_data.png")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    ray.init(ignore_reinit_error=True, logging_level="error")
    print("\n" + "═" * 60)
    print("  Tutorial 05: ray.data — Built-in Distributed Dataset API")
    print("═" * 60 + "\n")

    df = make_dummy_data()

    demo_dataset_api(df)
    demo_map_batches(df)
    summary = demo_groupby(df)
    t_man, t_rdata, sizes = benchmark(df)
    plot_results(t_man, t_rdata, sizes, summary)

    ray.shutdown()
    print("\nDone.")


if __name__ == "__main__":
    main()
