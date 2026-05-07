"""
╔══════════════════════════════════════════════════════════════╗
║  Tutorial 04 — Ray Task Pipelines (Chained & Parallel DAGs)  ║
╚══════════════════════════════════════════════════════════════╝

Concept
───────
Ray tasks can depend on each other by passing ObjectRefs as arguments.
Ray builds an implicit DAG (Directed Acyclic Graph) and automatically
schedules tasks when their inputs are ready — no manual queue management.

  cleaned_ref  = clean.remote(raw_df)          # stage 1
  features_ref = engineer.remote(cleaned_ref)  # stage 2 — waits for stage 1
  scored_ref   = score.remote(features_ref)    # stage 3 — waits for stage 2

You can also FORK the pipeline — run independent branches in parallel
and then JOIN them back:

  validated_ref = validate.remote(cleaned_ref)   ─┐
  featured_ref  = engineer.remote(cleaned_ref)   ─┤─ both run concurrently
  result = join.remote(validated_ref, featured_ref) ─┘

What this script shows
──────────────────────
1. A simple 3-stage linear pipeline: clean → engineer → score
2. A fork-join pipeline: clean → [validate ‖ engineer] → merge
3. Timing comparison: sequential pipeline vs Ray pipeline
4. Visual DAG diagram + timing chart
"""

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import ray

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


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline stages
# ══════════════════════════════════════════════════════════════════════════════

# Each stage is a plain function AND a Ray remote — same logic, different runner.

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price"]    = df["price"].clip(lower=1.0)
    df["discount"] = df["discount"].clip(0.0, 0.5)
    df["returned"] = df["returned"].fillna(False)
    return df


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["revenue"] = df["price"] * df["quantity"] * (1 - df["discount"])
    agg = (
        df.groupby("product")["revenue"]
        .agg(cat_avg="mean", cat_std="std")
        .reset_index()
    )
    df = df.merge(agg, on="product", how="left")
    df["revenue_z"] = ((df["revenue"] - df["cat_avg"]) / (df["cat_std"] + 1e-8)).round(3)
    return df


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    """Flag suspicious rows — runs in parallel with _engineer in fork-join."""
    df = df.copy()
    df["flag_high_discount"] = df["discount"] > 0.38
    df["flag_low_price"]     = df["price"] < 10
    df["flag_bulk"]          = df["quantity"] > 18
    df["any_flag"]           = df[["flag_high_discount", "flag_low_price", "flag_bulk"]].any(axis=1)
    return df[["order_id", "any_flag", "flag_high_discount", "flag_low_price", "flag_bulk"]]


def _score(df: pd.DataFrame) -> pd.DataFrame:
    def label(row):
        rev = row["revenue"]
        if rev > 1000 and row["rating"] >= 4 and not row["returned"]:
            return "platinum"
        elif rev > 500 and row["rating"] >= 3:
            return "gold"
        elif rev > 200:
            return "silver"
        return "bronze"
    df = df.copy()
    df["tier"] = df.apply(label, axis=1)
    return df


def _merge(features: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    return features.merge(flags, on="order_id", how="left")


# ── Ray-remote versions (same function, just decorated) ───────────────────────

@ray.remote
def clean(df):      return _clean(df)

@ray.remote
def engineer(df):   return _engineer(df)

@ray.remote
def validate(df):   return _validate(df)

@ray.remote
def score(df):      return _score(df)

@ray.remote
def merge(feat, flags): return _merge(feat, flags)


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Chained pipeline concept (single DataFrame, shows DAG structure)
# ══════════════════════════════════════════════════════════════════════════════

def linear_sequential(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    t0  = time.perf_counter()
    out = _score(_engineer(_clean(df)))
    return out, time.perf_counter() - t0


def linear_ray(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Passes ObjectRefs between stages — Ray schedules each stage
    automatically when its input is ready.
    """
    t0         = time.perf_counter()
    cleaned    = clean.remote(df)           # stage 1 starts
    engineered = engineer.remote(cleaned)   # stage 2 waits for stage 1
    scored     = score.remote(engineered)   # stage 3 waits for stage 2
    out        = ray.get(scored)
    return out, time.perf_counter() - t0


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — Parallel fork-join: N chunks, each through [engineer ‖ validate]
#
# The real power of Ray pipelines: run the SAME DAG on N independent chunks
# simultaneously.  Sequential cost = N × pipeline_time.
# Ray cost ≈ 1 × pipeline_time (all chunks run in parallel).
# ══════════════════════════════════════════════════════════════════════════════

def fork_join_sequential(chunks: list) -> tuple[list, float]:
    t0  = time.perf_counter()
    out = []
    for chunk in chunks:
        cleaned  = _clean(chunk)
        features = _engineer(cleaned)
        flags    = _validate(cleaned)
        out.append(_merge(features, flags))
    return out, time.perf_counter() - t0


def fork_join_ray(chunks: list) -> tuple[list, float]:
    """
    Each chunk gets its own clean → [engineer ‖ validate] → merge DAG.
    All N DAGs execute concurrently.
    """
    t0 = time.perf_counter()
    results = []
    for chunk in chunks:
        cleaned   = clean.remote(chunk)
        feat_ref  = engineer.remote(cleaned)
        flags_ref = validate.remote(cleaned)
        results.append(merge.remote(feat_ref, flags_ref))
    out = ray.get(results)
    return out, time.perf_counter() - t0


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — Chart: DAG diagram + timing bars
# ══════════════════════════════════════════════════════════════════════════════

def draw_dag(ax):
    """Draw the fork-join pipeline as a simple node-edge diagram."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Fork-Join Pipeline DAG", fontsize=11, fontweight="bold")

    nodes = {
        "raw":      (1, 3),
        "clean":    (3, 3),
        "engineer": (5.5, 4.5),
        "validate": (5.5, 1.5),
        "merge":    (8, 3),
    }
    colors = {
        "raw":      "#cccccc",
        "clean":    "#4a90d9",
        "engineer": "#27ae60",
        "validate": "#e67e22",
        "merge":    "#8e44ad",
    }
    edges = [
        ("raw",   "clean"),
        ("clean", "engineer"),
        ("clean", "validate"),
        ("engineer", "merge"),
        ("validate", "merge"),
    ]

    for src, dst in edges:
        x0, y0 = nodes[src]
        x1, y1 = nodes[dst]
        ax.annotate(
            "", xy=(x1 - 0.55, y1), xytext=(x0 + 0.55, y0),
            arrowprops=dict(arrowstyle="->", color="gray", lw=1.5),
        )

    for name, (x, y) in nodes.items():
        color = colors[name]
        circle = plt.Circle((x, y), 0.5, color=color, zorder=3)
        ax.add_patch(circle)
        ax.text(x, y, name, ha="center", va="center",
                fontsize=8, fontweight="bold", color="white", zorder=4)

    ax.text(5.5, 5.3, "parallel", ha="center", fontsize=8,
            color="#27ae60", style="italic")
    ax.text(5.5, 0.7, "parallel", ha="center", fontsize=8,
            color="#e67e22", style="italic")


def plot_results(t_lin_seq, t_lin_ray, t_fj_seq, t_fj_ray):
    fig = plt.figure(figsize=(14, 5))
    fig.suptitle("Tutorial 04 — Ray Task Pipelines", fontsize=13, fontweight="bold")

    ax_dag  = fig.add_subplot(1, 3, 1)
    ax_lin  = fig.add_subplot(1, 3, 2)
    ax_fj   = fig.add_subplot(1, 3, 3)

    draw_dag(ax_dag)

    for ax, seq, ray_t, title in [
        (ax_lin, t_lin_seq, t_lin_ray, "Linear pipeline\nclean → engineer → score"),
        (ax_fj,  t_fj_seq,  t_fj_ray,  "Fork-join pipeline\nclean → [engineer ‖ validate] → merge"),
    ]:
        bars = ax.bar(["Sequential", f"Ray\n({t_fj_ray:.2f}s)"],
                      [seq, ray_t],
                      color=["#e05c5c", "#4a90d9"], zorder=3, width=0.5)
        ax.set_ylabel("Time (s)")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{bar.get_height():.2f}s", ha="center", va="bottom", fontsize=9)
        speedup = seq / ray_t
        ax.set_ylim(top=max(seq, ray_t) * 1.3)
        ax.text(0.5, 0.92, f"Speedup: {speedup:.2f}x",
                transform=ax.transAxes, ha="center", fontsize=10,
                color="#27ae60" if speedup > 1 else "#e05c5c", fontweight="bold")

    plt.tight_layout()
    plt.savefig("04_ray_pipeline.png", dpi=150)
    print("\n  Chart saved → 04_ray_pipeline.png")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    ray.init(ignore_reinit_error=True, logging_level="error")
    print("\n" + "═" * 60)
    print("  Tutorial 04: Ray Task Pipelines (Chained & Fork-Join DAGs)")
    print("═" * 60 + "\n")

    df = make_dummy_data()

    print("─" * 60)
    print("PART 1 — Linear pipeline: clean → engineer → score")
    print("─" * 60)
    _, t_lin_seq = linear_sequential(df)
    _, t_lin_ray = linear_ray(df)
    print(f"  Sequential : {t_lin_seq:.3f} s")
    print(f"  Ray        : {t_lin_ray:.3f} s  (speedup {t_lin_seq/t_lin_ray:.2f}x)")
    print()

    print("─" * 60)
    print("PART 2 — Fork-join pipeline: clean → [engineer ‖ validate] → merge")
    print("─" * 60)
    out_seq, t_fj_seq = fork_join_sequential(df)
    out_ray, t_fj_ray = fork_join_ray(df)
    print(f"  Sequential : {t_fj_seq:.3f} s")
    print(f"  Ray        : {t_fj_ray:.3f} s  (speedup {t_fj_seq/t_fj_ray:.2f}x)")
    print(f"\n  Output shape : {out_ray.shape}")
    print(f"  Flagged rows : {out_ray['any_flag'].sum():,} / {len(out_ray):,}")

    plot_results(t_lin_seq, t_lin_ray, t_fj_seq, t_fj_ray)

    ray.shutdown()
    print("\nDone.")


if __name__ == "__main__":
    main()
