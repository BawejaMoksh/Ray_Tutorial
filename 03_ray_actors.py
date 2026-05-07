"""
╔══════════════════════════════════════════════════════════════╗
║  Tutorial 03 — Ray Actors (Stateful Distributed Objects)     ║
╚══════════════════════════════════════════════════════════════╝

Concept
───────
@ray.remote on a CLASS creates a distributed actor — a long-lived
object that lives in its own worker process and keeps state between
method calls.

  @ray.remote
  class Counter:
      def __init__(self):  self.n = 0
      def inc(self):       self.n += 1
      def get(self):       return self.n

  c = Counter.remote()   # create actor in a worker
  c.inc.remote()         # call methods with .remote()
  ray.get(c.get.remote()) # → 1

Unlike plain remote functions (stateless), actors are perfect for:
  • Accumulating statistics from many parallel workers
  • Shared mutable state (caches, counters, progress bars)
  • Streaming / online processing (feed rows as they arrive)

What this script shows
──────────────────────
1. Basic actor creation and method calls
2. A StatsTracker actor that aggregates metrics from 4 parallel workers
3. A ProgressLogger actor showing real-time task completion updates
4. Bar chart: per-region revenue summary collected by the actor
"""

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ray

N_PARTITIONS = 4


# ── data helpers ──────────────────────────────────────────────────────────────

def make_dummy_data(n: int = 200_000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "order_id":  np.arange(n),
        "product":   rng.choice(["electronics", "clothing", "food", "furniture", "sports"], n),
        "region":    rng.choice(["north", "south", "east", "west"], n),
        "price":     rng.uniform(5, 500, n).round(2),
        "quantity":  rng.integers(1, 20, n),
        "discount":  rng.uniform(0, 0.4, n).round(2),
        "rating":    rng.integers(1, 6, n),
        "returned":  rng.choice([True, False], n),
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


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Basic actor demo
# ══════════════════════════════════════════════════════════════════════════════

@ray.remote
class SimpleCounter:
    """Minimal actor — just a counter that persists between calls."""
    def __init__(self):
        self.count = 0

    def increment(self, by: int = 1):
        self.count += by

    def get(self) -> int:
        return self.count


def demo_basic_actor():
    print("─" * 58)
    print("PART 1 — Basic actor (stateful across calls)")
    print("─" * 58)

    counter = SimpleCounter.remote()

    # Increment from multiple places — state is preserved
    ray.get([counter.increment.remote(i) for i in range(1, 6)])
    total = ray.get(counter.get.remote())
    print(f"  Incremented by 1+2+3+4+5 = {total}  (expected 15)\n")


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — StatsTracker actor
# ══════════════════════════════════════════════════════════════════════════════

@ray.remote
class StatsTracker:
    """
    Collects preprocessing statistics from parallel workers.
    Workers call .record() after finishing their chunk; the driver
    calls .summary() once all futures are resolved.
    """

    def __init__(self):
        self._records: list[dict] = []

    def record(self, stats: dict):
        """Called by each worker with its chunk's statistics."""
        self._records.append(stats)

    def summary(self) -> pd.DataFrame:
        """Aggregate all per-chunk stats into a tidy DataFrame."""
        if not self._records:
            return pd.DataFrame()

        df = pd.DataFrame(self._records)

        region_summary = (
            df.groupby("region")
            .agg(
                total_orders=("n_rows", "sum"),
                total_revenue=("total_revenue", "sum"),
                avg_rating=("avg_rating", "mean"),
                pct_returned=("pct_returned", "mean"),
            )
            .reset_index()
        )
        region_summary["avg_revenue_per_order"] = (
            region_summary["total_revenue"] / region_summary["total_orders"]
        ).round(2)
        return region_summary

    def get_records(self) -> list:
        return self._records


@ray.remote
def preprocess_and_report(
    chunk: pd.DataFrame,
    tracker,          # StatsTracker actor handle
    logger,           # ProgressLogger actor handle
    partition_idx: int,
) -> pd.DataFrame:
    """Preprocess a chunk, then push stats to the shared StatsTracker actor."""
    chunk = chunk.copy()
    chunk["price"]    = chunk["price"].clip(lower=1.0)
    chunk["discount"] = chunk["discount"].clip(0.0, 0.5)
    chunk["revenue"]  = chunk["price"] * chunk["quantity"] * (1 - chunk["discount"])
    chunk["returned"] = chunk["returned"].fillna(False)
    chunk["tier"]     = chunk.apply(score_row, axis=1)

    # build per-region stats for this chunk
    for region, grp in chunk.groupby("region"):
        tracker.record.remote({
            "partition": partition_idx,
            "region":    region,
            "n_rows":    len(grp),
            "total_revenue": float(grp["revenue"].sum()),
            "avg_rating":    float(grp["rating"].mean()),
            "pct_returned":  float(grp["returned"].mean()),
        })

    logger.log.remote(f"Partition {partition_idx} done — {len(chunk):,} rows")
    return chunk


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — ProgressLogger actor (real-time updates)
# ══════════════════════════════════════════════════════════════════════════════

@ray.remote
class ProgressLogger:
    """Prints progress messages as workers complete."""

    def __init__(self):
        self._start  = time.perf_counter()
        self._events: list[str] = []

    def log(self, msg: str):
        elapsed = time.perf_counter() - self._start
        entry   = f"  [{elapsed:>5.2f}s] {msg}"
        self._events.append(entry)
        print(entry)

    def get_log(self) -> list[str]:
        return self._events


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — Putting it together
# ══════════════════════════════════════════════════════════════════════════════

def run_with_actors(df: pd.DataFrame):
    tracker = StatsTracker.remote()
    logger  = ProgressLogger.remote()

    chunks  = [df.iloc[i::N_PARTITIONS].copy() for i in range(N_PARTITIONS)]
    futures = [
        preprocess_and_report.remote(c, tracker, logger, i)
        for i, c in enumerate(chunks)
    ]
    results = ray.get(futures)

    # give actors a moment to flush queued .remote() calls
    time.sleep(0.2)

    summary = ray.get(tracker.summary.remote())
    log     = ray.get(logger.get_log.remote())
    return pd.concat(results, ignore_index=True), summary, log


def plot_summary(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Tutorial 03 — Ray Actors: Stats Collected Across Workers",
                 fontsize=13, fontweight="bold")

    # total revenue by region
    axes[0].bar(summary["region"], summary["total_revenue"] / 1e6,
                color="#4a90d9", zorder=3)
    axes[0].set_xlabel("Region")
    axes[0].set_ylabel("Total Revenue (M)")
    axes[0].set_title("Revenue by region")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    # avg revenue per order
    axes[1].bar(summary["region"], summary["avg_revenue_per_order"],
                color="#e05c5c", zorder=3)
    axes[1].set_xlabel("Region")
    axes[1].set_ylabel("Avg Revenue per Order ($)")
    axes[1].set_title("Avg order value by region")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    plt.tight_layout()
    plt.savefig("03_ray_actors.png", dpi=150)
    print("\n  Chart saved → 03_ray_actors.png")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    ray.init(ignore_reinit_error=True, logging_level="error")
    print("\n" + "═" * 58)
    print("  Tutorial 03: Ray Actors — Stateful Distributed Objects")
    print("═" * 58 + "\n")

    demo_basic_actor()

    print("─" * 58)
    print("PART 2 & 3 — Parallel preprocessing with StatsTracker actor")
    print("─" * 58)
    print("  Worker progress log:")
    df = make_dummy_data(200_000)
    output, summary, _ = run_with_actors(df)

    print(f"\n  Preprocessed {len(output):,} rows across {N_PARTITIONS} workers\n")

    print("─" * 58)
    print("  Regional summary (aggregated by StatsTracker actor):")
    print("─" * 58)
    print(summary.to_string(index=False))

    plot_summary(summary)

    ray.shutdown()
    print("\nDone.")


if __name__ == "__main__":
    main()
