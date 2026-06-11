# compare_sorts.py
import time
import math

import plotly.graph_objects as go  # pip install plotly

from AdaptiveShiverSort import AdaptiveShiversSort
from ArrayGenerator import ArrayGenerator
from TimSort import TimSort


def merge_cost_n_log_n(n: int) -> float:
    """Simple theoretical merge cost: Θ(n log n)."""
    if n <= 1:
        return 0.0
    return n * math.log2(n)


def run_experiment():
    # You can tweak these based on how long you want the script to run
    array_sizes = [
        100,
        500,
        1_000,
        5_000,
        10_000,
        50_000,
        100_000,
        200_000,
        500_000,
        1_000_000,
        # 5_000_000,
        # 10_000_000,  # uncomment if your machine can handle it
    ]

    # Shiver sort metrics
    measured_shiver_time = []
    theoretical_shiver_cost = []
    measured_shiver_merge_cost = []  # from instrumentation

    # Tim sort metrics
    measured_tim_time = []
    theoretical_tim_cost = []
    measured_tim_merge_cost = []  # from instrumentation

    generator = ArrayGenerator

    print("=== Adaptive Shiver Sort ===")
    for size in array_sizes:
        print(f"\nTesting size: {size}")
        arr = generator.generate_random_array(size, size * 2)

        # Theoretical merge cost (same Θ(n log n) for both)
        theoretical_cost = merge_cost_n_log_n(size)
        theoretical_shiver_cost.append(theoretical_cost)

        # Actual time + merge cost from the sorter
        sorter = AdaptiveShiversSort()
        sorter.reset_merge_cost()

        start = time.perf_counter()
        sorted_arr = sorter.sort_array(arr)
        end = time.perf_counter()

        elapsed = end - start
        measured_shiver_time.append(elapsed)
        measured_shiver_merge_cost.append(sorter.get_merge_cost())

        print(f"  time: {elapsed:.4f}s, merge_cost: {sorter.get_merge_cost()}")

    print("\n=== Tim Sort ===")
    for size in array_sizes:
        print(f"\nTesting size: {size}")
        arr = generator.generate_random_array(size, size * 2)

        theoretical_cost = merge_cost_n_log_n(size)
        theoretical_tim_cost.append(theoretical_cost)

        # TimSort: assuming you expose .sort() and merge cost accessors
        tim = TimSort()
        tim.reset_merge_cost()

        start = time.perf_counter()
        # adjust if your TimSort API is different
        tim.sort(arr, len(arr))
        end = time.perf_counter()

        elapsed = end - start
        measured_tim_time.append(elapsed)
        measured_tim_merge_cost.append(tim.get_merge_cost())

        print(f"  time: {elapsed:.4f}s, merge_cost: {tim.get_merge_cost()}")

    # ---- Plot 1: Shiver sort vs theoretical n log n ----
    num_shiver = min(
        len(array_sizes),
        len(measured_shiver_time),
        len(theoretical_shiver_cost),
    )

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=array_sizes[:num_shiver],
            y=measured_shiver_time[:num_shiver],
            mode="markers",
            name="Shiver (measured time)",
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=array_sizes[:num_shiver],
            y=theoretical_shiver_cost[:num_shiver],
            mode="lines",
            name="Θ(n log n) (theoretical cost)",
        )
    )
    fig1.update_layout(
        title="Adaptive Shiver Sort: array size vs duration",
        xaxis_title="Array size (log scale)",
        yaxis_title="Duration (seconds)",
        xaxis_type="log",
        hovermode="x unified",
    )
    fig1.show()

    # ---- Plot 2: Shiver vs Tim – runtime ----
    n_shiver = len(measured_shiver_time)
    n_tim = len(measured_tim_time)
    n_min = min(n_shiver, n_tim, len(array_sizes))

    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            x=array_sizes[:n_min],
            y=measured_shiver_time[:n_min],
            mode="lines",
            name="Shiver (time)",
        )
    )
    fig2.add_trace(
        go.Scatter(
            x=array_sizes[:n_min],
            y=measured_tim_time[:n_min],
            mode="lines",
            name="TimSort (time)",
        )
    )
    fig2.update_layout(
        title="Adaptive Shiver Sort vs TimSort (time)",
        xaxis_title="Array size (log scale)",
        yaxis_title="Duration (seconds)",
        xaxis_type="log",
        hovermode="x unified",
    )
    fig2.show()

    # ---- Optional Plot 3: Shiver vs Tim – merge cost ----
    n_shiver_cost = len(measured_shiver_merge_cost)
    n_tim_cost = len(measured_tim_merge_cost)
    n_cost = min(n_shiver_cost, n_tim_cost, len(array_sizes))

    fig3 = go.Figure()
    fig3.add_trace(
        go.Scatter(
            x=array_sizes[:n_cost],
            y=measured_shiver_merge_cost[:n_cost],
            mode="lines",
            name="Shiver (measured merge cost)",
        )
    )
    fig3.add_trace(
        go.Scatter(
            x=array_sizes[:n_cost],
            y=measured_tim_merge_cost[:n_cost],
            mode="lines",
            name="TimSort (measured merge cost)",
        )
    )
    fig3.update_layout(
        title="Adaptive Shiver Sort vs TimSort (merge cost)",
        xaxis_title="Array size (log scale)",
        yaxis_title="Merge cost (comparisons/moves)",
        xaxis_type="log",
        hovermode="x unified",
    )
    fig3.show()


if __name__ == "__main__":
    run_experiment()
