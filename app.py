import csv
import io
import math
import time
from typing import List, Dict, Any
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, html, dcc, Input, Output, State, callback_context, dash_table
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

from ArrayGenerator import ArrayGenerator
from SortingAlgos import SortingAlgos
from TimSort import TimSort
from AdaptiveShiversSort import AdaptiveShiversSort


# ----------------------------
# Configuration
# ----------------------------
MAX_ARRAY_SIZE_WARNING = 50000  # Warn user about large arrays
PARALLEL_EXECUTION = True  # Enable parallel processing for comparisons


# ----------------------------
# Helper data
# ----------------------------

ALGO_OPTIONS = [
    {"label": "Bubble Sort", "value": "bubble"},
    {"label": "Insertion Sort", "value": "insertion"},
    {"label": "Quick Sort", "value": "quick"},
    {"label": "Merge Sort", "value": "merge"},
    {"label": "Counting Sort", "value": "counting"},
    {"label": "Radix Sort", "value": "radix"},
    {"label": "Tim Sort", "value": "tim"},
    {"label": "Adaptive Shivers Sort", "value": "adaptive_shivers"},
    {"label": "Comparative Analysis", "value": "compare"},
]

ARRAY_TYPE_OPTIONS = [
    {"label": "Random array", "value": "random"},
    {"label": "Sorted array", "value": "sorted"},
    {"label": "Reverse sorted array", "value": "reverse"},
    {"label": "Array with duplicates", "value": "duplicates"},
    {"label": "Skewed two-block array", "value": "skewed"},
    {"label": "Custom array (manual input)", "value": "custom"},
]

ALGO_INFO: Dict[str, Dict[str, str]] = {
    "bubble": {
        "title": "Bubble Sort",
        "description": "Simple comparison-based sort that repeatedly swaps adjacent elements. "
                       "Time complexity is O(n²) in the worst and average case.",
        "complexity": "O(n²)",
        "best_case": "O(n)",
        "logic": """
def bubble_sort(nums):
    n = len(nums)
    for i in range(n):
        for j in range(0, n - i - 1):
            if nums[j] > nums[j + 1]:
                nums[j], nums[j + 1] = nums[j + 1], nums[j]
    return nums
        """,
        "complexity_formula": lambda n: n * n  # O(n²)
    },
    "insertion": {
        "title": "Insertion Sort",
        "description": "Builds the final sorted array one item at a time by inserting each element "
                       "into its correct position. Worst-case time complexity O(n²), but fast on nearly-sorted input.",
        "complexity": "O(n²)",
        "best_case": "O(n)",
        "logic": """
def insertion_sort(arr):
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr
        """,
        "complexity_formula": lambda n: n * n  # O(n²)
    },
    "quick": {
        "title": "Quick Sort",
        "description": "Divide-and-conquer sort that partitions the array around a pivot. "
                       "Average complexity O(n log n); worst case O(n²) with bad pivots.",
        "complexity": "O(n log n)",
        "best_case": "O(n log n)",
        "logic": """
def quick_sort(arr, lo, hi):
    if lo >= hi:
        return
    pivot = arr[(lo + hi) // 2]
    i, j = lo, hi
    while i <= j:
        while arr[i] < pivot: i += 1
        while arr[j] > pivot: j -= 1
        if i <= j:
            arr[i], arr[j] = arr[j], arr[i]
            i += 1; j -= 1
    if lo < j: quick_sort(arr, lo, j)
    if i < hi: quick_sort(arr, i, hi)
        """,
        "complexity_formula": lambda n: n * math.log2(n) if n > 1 else 0  # O(n log n)
    },
    "merge": {
        "title": "Merge Sort",
        "description": "Stable divide-and-conquer sort that repeatedly merges sorted halves. "
                       "Time complexity O(n log n) in all cases.",
        "complexity": "O(n log n)",
        "best_case": "O(n log n)",
        "logic": """
def merge_sort(arr, low, high):
    if low >= high:
        return
    mid = (low + high) // 2
    merge_sort(arr, low, mid)
    merge_sort(arr, mid + 1, high)
    merge(arr, low, mid, high)
    
def merge(arr, low, mid, high):
    temp = []
    left, right = low, mid + 1
    while left <= mid and right <= high:
        if arr[left] <= arr[right]:
            temp.append(arr[left])
            left += 1
        else:
            temp.append(arr[right])
            right += 1
    temp.extend(arr[left:mid+1])
    temp.extend(arr[right:high+1])
    arr[low:high+1] = temp
        """,
        "complexity_formula": lambda n: n * math.log2(n) if n > 1 else 0  # O(n log n)
    },
    "counting": {
        "title": "Counting Sort",
        "description": "Non-comparative sort for small integer ranges. Counts occurrences of each "
                       "value and reconstructs the sorted array in O(n + k).",
        "complexity": "O(n + k)",
        "best_case": "O(n + k)",
        "logic": """
def count_sort(nums):
    if not nums:
        return []
    k = max(nums)
    count = [0] * (k + 1)
    
    for val in nums:
        count[val] += 1
    
    for i in range(1, k + 1):
        count[i] += count[i - 1]
    
    output = [0] * len(nums)
    for i in range(len(nums) - 1, -1, -1):
        val = nums[i]
        count[val] -= 1
        output[count[val]] = val
    
    return output
        """,
        "complexity_formula": lambda n: n  # O(n) for fixed k
    },
    "radix": {
        "title": "Radix Sort",
        "description": "Processes digits from least to most significant using a stable subroutine like counting sort. "
                       "Runs in O(d·(n + b)) for d digits and base b.",
        "complexity": "O(d·(n + b))",
        "best_case": "O(d·(n + b))",
        "logic": """
def radix_sort(nums):
    if not nums:
        return []
    max_val = max(nums)
    position = 1
    
    while max_val // position > 0:
        # Counting sort for current digit
        count = [0] * 10
        
        for num in nums:
            digit = (num // position) % 10
            count[digit] += 1
        
        for i in range(1, 10):
            count[i] += count[i - 1]
        
        output = [0] * len(nums)
        for i in range(len(nums) - 1, -1, -1):
            digit = (nums[i] // position) % 10
            count[digit] -= 1
            output[count[digit]] = nums[i]
        
        nums = output
        position *= 10
    
    return nums
        """,
        "complexity_formula": lambda n: n * math.log10(n) if n > 1 else 0  # O(d*n) approximation
    },
    "tim": {
        "title": "Tim Sort",
        "description": "Hybrid sort (similar to Python's built-in) that merges small sorted runs and uses "
                       "galloping when one run wins repeatedly.",
        "complexity": "O(n log n)",
        "best_case": "O(n)",
        "logic": """
def tim_sort(arr):
    min_run = calc_min_run(len(arr))
    
    # Create runs using insertion sort
    for start in range(0, len(arr), min_run):
        end = min(start + min_run - 1, len(arr) - 1)
        insertion_sort(arr, start, end)
    
    # Merge runs
    size = min_run
    while size < len(arr):
        for start in range(0, len(arr), size * 2):
            mid = start + size - 1
            end = min(start + size * 2 - 1, len(arr) - 1)
            if mid < end:
                merge(arr, start, mid, end)
        size *= 2
    
    return arr
        """,
        "complexity_formula": lambda n: n * math.log2(n) if n > 1 else 0  # O(n log n)
    },
    "adaptive_shivers": {
        "title": "Adaptive Shivers Sort",
        "description": "Run-based adaptive merge sort that merges runs according to a level-based policy. "
                       "Designed to behave well on partially ordered or real-world data.",
        "complexity": "O(n log n)",
        "best_case": "O(n)",
        "logic": """
def adaptive_shivers_sort(arr):
    stack = []
    min_run = calc_min_run_length(len(arr))
    pos = 0
    
    # Discover runs
    while pos < len(arr):
        run = discover_next_run(arr, pos, min_run)
        stack.append(run)
        pos += run.length
        
        # Merge while conditions hold
        while should_merge(stack):
            merge_at(stack, len(stack) - 3)
    
    # Final collapse
    while len(stack) > 1:
        merge_at(stack, len(stack) - 2)
    
    return arr
        """,
        "complexity_formula": lambda n: n * math.log2(n) if n > 1 else 0  # O(n log n)
    },
    "compare": {
        "title": "Comparative Analysis",
        "description": "Compare multiple algorithms across different array types and sizes to analyze performance characteristics.",
        "complexity": "Various",
        "best_case": "Various",
        "logic": "Select algorithms and array types to compare performance metrics.",
        "complexity_formula": lambda n: 0
    },
}


# ----------------------------
# Small helpers
# ----------------------------

def theoretical_cost(algo: str, n: int) -> float:
    """Calculate theoretical cost using proper formulas."""
    if n <= 1:
        return 0.0
    
    info = ALGO_INFO.get(algo, {})
    formula = info.get("complexity_formula")
    
    if formula:
        return float(formula(n))
    
    return float(n)


VISUALIZER_URL = "https://sorting-visualizer-ea5p8zpac-sesha-siva-sankars-projects.vercel.app/"

THEME_COLORS = {
    "paper": "#0b1020",
    "plot": "#111827",
    "grid": "rgba(148, 163, 184, 0.16)",
    "text": "#e5e7eb",
    "muted": "#94a3b8",
    "blue": "#38bdf8",
    "violet": "#a78bfa",
    "teal": "#2dd4bf",
    "pink": "#f472b6",
    "amber": "#fbbf24",
}


def array_type_label(value: str) -> str:
    return next((opt["label"] for opt in ARRAY_TYPE_OPTIONS if opt["value"] == value), value or "N/A")


def format_seconds(value: float) -> str:
    if value is None:
        return "0.000000s"
    if value < 0.001:
        return f"{value * 1000:.3f}ms"
    if value < 1:
        return f"{value:.6f}s"
    return f"{value:.3f}s"


def plot_config() -> Dict[str, Any]:
    return {
        "displaylogo": False,
        "displayModeBar": False,
        "responsive": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    }


def apply_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    existing_hovermode = fig.layout.hovermode
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.62)",
        font=dict(family="Inter, system-ui, sans-serif", color=THEME_COLORS["text"], size=12),
        margin=dict(l=58, r=32, t=90, b=54),
        height=height,
        hovermode=existing_hovermode or "x unified",
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 42, 0.94)",
            bordercolor="rgba(148, 163, 184, 0.28)",
            font=dict(color="#e5e7eb", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(15, 23, 42, 0.5)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(
        gridcolor=THEME_COLORS["grid"],
        zerolinecolor=THEME_COLORS["grid"],
        linecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color=THEME_COLORS["muted"]),
        title_font=dict(color=THEME_COLORS["muted"]),
    )
    fig.update_yaxes(
        gridcolor=THEME_COLORS["grid"],
        zerolinecolor=THEME_COLORS["grid"],
        linecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color=THEME_COLORS["muted"]),
        title_font=dict(color=THEME_COLORS["muted"]),
    )
    return fig


def empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=15, color=THEME_COLORS["muted"]),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_plotly_theme(fig, height=340)


def create_navbar():
    links = [
        ("Single Algorithm", "#single"),
        ("Comparative Analysis", "#comparison"),
        ("Runtime History", "#history"),
        ("Sorting Visualizer", "#visualizer"),
        ("About", "#about"),
    ]
    return html.Nav(
        className="top-nav",
        children=[
            html.A("Complexity Analyzer", href="#top", className="nav-brand"),
            html.Div(
                className="nav-links",
                children=[html.A(label, href=href, className="nav-link") for label, href in links],
            ),
        ],
    )


def create_hero():
    return html.Section(
        id="top",
        className="hero-panel",
        children=[
            html.Div(
                className="hero-copy",
                children=[
                    html.P("Algorithm analytics dashboard", className="eyebrow"),
                    html.H1("Complexity Analyzer"),
                    html.P(
                        "Compare sorting algorithms across array sizes, input patterns, and theoretical complexity.",
                        className="hero-subtitle",
                    ),
                ],
            ),
            html.A("Open Sorting Visualizer", href=VISUALIZER_URL, target="_blank", className="btn-premium btn-hero"),
        ],
    )


def create_control_card(title: str, children, helper: str = None, card_id: str = None, class_name: str = ""):
    body = [
        html.Div(
            className="section-heading",
            children=[
                html.H3(title),
                html.P(helper) if helper else None,
            ],
        ),
        children,
    ]
    props = {"className": f"panel control-card {class_name}".strip(), "children": body}
    if card_id:
        props["id"] = card_id
    return html.Div(**props)


def create_kpi_card(label: str, value: str, detail: str = "", tone: str = "blue"):
    return html.Div(
        className=f"kpi-card kpi-{tone}",
        children=[
            html.Span(label, className="kpi-label"),
            html.Strong(value, className="kpi-value"),
            html.Span(detail, className="kpi-detail") if detail else None,
        ],
    )


def create_chart_card(title: str, subtitle: str, graph_id: str = None, figure: go.Figure = None, children=None, graph_height: int = 420):
    content = children
    if graph_id:
        content = dcc.Graph(
            id=graph_id,
            figure=figure or empty_figure("Run an experiment to populate this chart."),
            config=plot_config(),
            className="chart-graph",
            style={"--graph-height": f"{graph_height}px"},
        )
    return html.Div(
        className="panel chart-card",
        children=[
            html.Div(
                className="chart-card-header",
                children=[
                    html.Div([html.H3(title), html.P(subtitle)]),
                ],
            ),
            content,
        ],
    )


def create_status_banner(message: str = "Ready to run experiments.", tone: str = "neutral", detail: str = None):
    return html.Div(
        className=f"status-banner status-{tone}",
        children=[
            html.Strong(message),
            html.Span(detail) if detail else None,
        ],
    )


def default_kpis():
    return html.Div(
        className="kpi-grid",
        children=[
            create_kpi_card("Tests Completed", "0", "No runs yet", "blue"),
            create_kpi_card("Total Runtime", "0.000000s", "Awaiting data", "teal"),
            create_kpi_card("Fastest Algorithm", "N/A", "Run a test", "violet"),
            create_kpi_card("Slowest Algorithm", "N/A", "Run a test", "pink"),
            create_kpi_card("Best Case Input Type", "N/A", "Run a test", "amber"),
        ],
    )


def complexity_reference_table():
    rows = [
        {
            "Algorithm": info["title"],
            "Average / Typical": info["complexity"],
            "Best Case": info["best_case"],
        }
        for key, info in ALGO_INFO.items()
        if key != "compare"
    ]
    return dash_table.DataTable(
        columns=[{"name": col, "id": col} for col in ["Algorithm", "Average / Typical", "Best Case"]],
        data=rows,
        sort_action="native",
        page_size=9,
        style_as_list_view=True,
        style_table={"overflowX": "auto", "width": "100%", "maxWidth": "100%"},
        style_cell={
            "backgroundColor": "transparent",
            "color": "#e5e7eb",
            "border": "0",
            "padding": "12px",
            "fontFamily": "Inter, system-ui, sans-serif",
            "fontSize": "14px",
            "whiteSpace": "normal",
            "height": "auto",
            "minWidth": "110px",
            "maxWidth": "220px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        style_header={"backgroundColor": "rgba(148, 163, 184, 0.12)", "fontWeight": "700", "border": "0"},
        style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "rgba(255,255,255,0.025)"}],
    )


def runtime_table(records: List[Dict[str, Any]]):
    if not records:
        return html.Div("Run an experiment to build a sortable runtime table.", className="empty-state")
    columns = ["Mode", "Algorithm", "Array Type", "Array Size", "Runtime", "Complexity"]
    return dash_table.DataTable(
        columns=[{"name": col, "id": col} for col in columns],
        data=records,
        sort_action="native",
        page_size=8,
        style_as_list_view=True,
        style_table={"overflowX": "auto", "width": "100%", "maxWidth": "100%"},
        style_cell={
            "backgroundColor": "transparent",
            "color": "#e5e7eb",
            "border": "0",
            "padding": "12px",
            "fontFamily": "Inter, system-ui, sans-serif",
            "fontSize": "14px",
            "whiteSpace": "normal",
            "height": "auto",
            "minWidth": "95px",
            "maxWidth": "210px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        style_header={"backgroundColor": "rgba(56, 189, 248, 0.14)", "fontWeight": "700", "border": "0"},
        style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "rgba(255,255,255,0.025)"}],
    )


def single_history_records(history: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not history or not history.get("sizes"):
        return []
    algo = history.get("algo")
    array_types = history.get("array_types", ["N/A"] * len(history.get("sizes", [])))
    complexities = history.get("complexities", [ALGO_INFO.get(algo, {}).get("complexity", "N/A")] * len(history.get("sizes", [])))
    return [
        {
            "Mode": "Single",
            "Algorithm": ALGO_INFO.get(algo, {}).get("title", algo),
            "Array Type": array_type_label(array_types[idx]) if idx < len(array_types) else "N/A",
            "Array Size": size,
            "Runtime": format_seconds(history["measured"][idx]),
            "Complexity": complexities[idx] if idx < len(complexities) else "N/A",
        }
        for idx, size in enumerate(history.get("sizes", []))
    ]


def compare_records(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for result in results or []:
        for key in ["algo1", "algo2"]:
            rows.append(
                {
                    "Mode": "Compare",
                    "Algorithm": ALGO_INFO[result[key]]["title"],
                    "Array Type": array_type_label(result["array_type"]),
                    "Array Size": result["size"],
                    "Runtime": format_seconds(result[f"{key}_time"]),
                    "Complexity": ALGO_INFO[result[key]]["complexity"],
                }
            )
    return rows


def recommendation_card(records: List[Dict[str, Any]], title: str = "Best Algorithm Recommendation"):
    if not records:
        return html.Div(
            className="recommendation-card",
            children=[
                html.H3(title),
                html.P("Run a comparison to get a data-backed recommendation for the selected input mix."),
            ],
        )

    totals: Dict[str, List[float]] = {}
    for result in records:
        totals.setdefault(result["algo1"], []).append(result["algo1_time"])
        totals.setdefault(result["algo2"], []).append(result["algo2_time"])
    winner = min(totals.items(), key=lambda item: sum(item[1]) / len(item[1]))
    winner_key, winner_times = winner
    avg_time = sum(winner_times) / len(winner_times)
    return html.Div(
        className="recommendation-card recommendation-live",
        children=[
            html.Span("Recommended"),
            html.H3(ALGO_INFO[winner_key]["title"]),
            html.P(
                f"Fastest average runtime for this comparison set: {format_seconds(avg_time)} across {len(winner_times)} tests."
            ),
        ],
    )


def single_kpis(result: Dict[str, Any], history: Dict[str, Any], array_type: str):
    algo_name = ALGO_INFO[result["algo"]]["title"]
    return html.Div(
        className="kpi-grid",
        children=[
            create_kpi_card("Tests Completed", str(len(history.get("measured", []))), "Runtime history", "blue"),
            create_kpi_card("Total Runtime", format_seconds(sum(history.get("measured", []))), "Single algorithm runs", "teal"),
            create_kpi_card("Fastest Algorithm", algo_name, format_seconds(result["time"]), "violet"),
            create_kpi_card("Slowest Algorithm", algo_name, "Only one algorithm selected", "pink"),
            create_kpi_card("Best Case Input Type", array_type_label(array_type), ALGO_INFO[result["algo"]]["best_case"], "amber"),
        ],
    )


def compare_kpis(new_results: List[Dict[str, Any]], all_results: List[Dict[str, Any]]):
    rows = compare_records(new_results)
    all_rows = []
    for result in all_results:
        all_rows.extend(
            [
                (result["algo1"], result["algo1_time"], result["array_type"]),
                (result["algo2"], result["algo2_time"], result["array_type"]),
            ]
        )
    if not all_rows:
        return default_kpis()

    fastest = min(all_rows, key=lambda item: item[1])
    slowest = max(all_rows, key=lambda item: item[1])
    totals_by_type: Dict[str, List[float]] = {}
    for _, runtime, arr_type in all_rows:
        totals_by_type.setdefault(arr_type, []).append(runtime)
    best_type = min(totals_by_type.items(), key=lambda item: sum(item[1]) / len(item[1]))[0]
    total_runtime = sum(r["algo1_time"] + r["algo2_time"] for r in all_results)

    return html.Div(
        className="kpi-grid",
        children=[
            create_kpi_card("Tests Completed", str(len(rows)), "New comparative tests", "blue"),
            create_kpi_card("Total Runtime", format_seconds(total_runtime), "All comparison results", "teal"),
            create_kpi_card("Fastest Algorithm", ALGO_INFO[fastest[0]]["title"], format_seconds(fastest[1]), "violet"),
            create_kpi_card("Slowest Algorithm", ALGO_INFO[slowest[0]]["title"], format_seconds(slowest[1]), "pink"),
            create_kpi_card("Best Case Input Type", array_type_label(best_type), "Lowest average runtime", "amber"),
        ],
    )


def single_result_detail(result: Dict[str, Any], array_type: str):
    return html.Div(
        className="panel sample-panel",
        children=[
            html.Div(
                className="section-heading",
                children=[
                    html.H3("Run Summary"),
                    html.P(f"{ALGO_INFO[result['algo']]['title']} on {result['n']:,} {array_type_label(array_type).lower()} values."),
                ],
            ),
            html.Div(
                className="sample-grid",
                children=[
                    html.Div([html.Span("Before"), html.Code(str(result["before"][:10]))]),
                    html.Div([html.Span("After"), html.Code(str(result["after"][:10]))]),
                    html.Div([html.Span("Runtime"), html.Code(format_seconds(result["time"]))]),
                    html.Div([html.Span("Theoretical Cost"), html.Code(f"{result['theoretical']:.1f}")]),
                ],
            ),
        ],
    )


def compare_result_detail(new_results: List[Dict[str, Any]], compare_algo1: str, compare_algo2: str, compare_array_types: List[str], sizes: List[int]):
    total_time = sum(r["algo1_time"] + r["algo2_time"] for r in new_results)
    return html.Div(
        className="panel sample-panel",
        children=[
            html.Div(
                className="section-heading",
                children=[
                    html.H3("Comparison Summary"),
                    html.P(
                        f"{ALGO_INFO[compare_algo1]['title']} vs {ALGO_INFO[compare_algo2]['title']} across {len(compare_array_types)} input patterns."
                    ),
                ],
            ),
            html.Div(
                className="summary-chips",
                children=[
                    html.Span(f"{len(new_results) * 2} tests"),
                    html.Span(format_seconds(total_time)),
                    html.Span(", ".join(array_type_label(t) for t in compare_array_types)),
                    html.Span(", ".join(map(str, sizes))),
                ],
            ),
        ],
    )


def dashboard_outputs(
    detail,
    fig,
    history,
    compare_results,
    status=None,
    kpis=None,
    rows=None,
    recommendation=None,
    ratio=None,
):
    records = rows if rows is not None else single_history_records(history) + compare_records(compare_results)
    return (
        detail,
        fig,
        history,
        "",
        compare_results,
        status or create_status_banner("Ready to run experiments."),
        kpis or default_kpis(),
        runtime_table(records),
        recommendation if recommendation is not None else recommendation_card(compare_results),
        ratio or build_ratio_figure(compare_results),
    )


def quick_sort(arr: List[int]) -> List[int]:
    """Simple in-place quicksort for the UI."""
    a = arr.copy()

    def _qs(lo: int, hi: int):
        if lo >= hi:
            return
        pivot = a[(lo + hi) // 2]
        i, j = lo, hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                a[i], a[j] = a[j], a[i]
                i += 1
                j -= 1
        if lo < j:
            _qs(lo, j)
        if i < hi:
            _qs(i, hi)

    _qs(0, len(a) - 1)
    return a


def build_input_array(array_type: str, size: int, custom_raw: str) -> List[int]:
    """Use ArrayGenerator to build an array according to the user's choice."""
    size = max(0, int(size))

    if size == 0 and array_type != "custom":
        return []

    if array_type == "sorted":
        return ArrayGenerator.generate_sorted_array(size)
    if array_type == "reverse":
        return ArrayGenerator.generate_reverse_sorted_array(size)
    if array_type == "random":
        max_val = max(10, size * 2)
        return ArrayGenerator.generate_random_array(size, max_val)
    if array_type == "duplicates":
        max_unique = max(1, size // 10 or 1)
        return ArrayGenerator.generate_array_with_duplicates(size, max_unique)
    if array_type == "skewed":
        return ArrayGenerator.generate_skewed_two_block(
            size, split_ratio=0.7, gap_multiplier=2.0
        )
    if array_type == "custom":
        if not custom_raw or not custom_raw.strip():
            return []
        tokens = custom_raw.replace("[", "").replace("]", "").split(",")
        values: List[int] = []
        for t in tokens:
            t = t.strip()
            if not t:
                continue
            try:
                values.append(int(t))
            except ValueError:
                continue
        return values

    return []


def run_single_algorithm(algo: str, data: List[int]) -> Dict[str, Any]:
    """Run one algorithm on a copy of data and return timing + correct BEFORE snapshot."""

    # --- FIX: do NOT let in-place algorithms mutate the BEFORE snapshot ---
    original_before = data.copy()   # This will be shown in the UI
    working_copy = data.copy()      # This one will be passed to sorting algorithms

    n = len(working_copy)

    start = time.perf_counter()
    merge_cost = None

    try:
        if algo == "bubble":
            sorted_arr = SortingAlgos.bubble_sort(working_copy)
        elif algo == "insertion":
            sorted_arr = SortingAlgos.insertion_sort(working_copy)
        elif algo == "quick":
            sorted_arr = quick_sort(working_copy)
        elif algo == "merge":
            SortingAlgos.reset_merge_cost()
            sorted_arr = SortingAlgos.merge_sort(working_copy)
            merge_cost = SortingAlgos.get_merge_cost()
        elif algo == "counting":
            sorted_arr = SortingAlgos.count_sort(working_copy)
        elif algo == "radix":
            sorted_arr = SortingAlgos.radix_sort(working_copy)
        elif algo == "tim":
            TimSort.reset_merge_cost()
            sorted_arr = TimSort.sort(working_copy)
            merge_cost = TimSort.get_merge_cost()
        elif algo == "adaptive_shivers":
            AdaptiveShiversSort.reset_merge_cost()
            sorted_arr = AdaptiveShiversSort.sort_array(working_copy)
            merge_cost = AdaptiveShiversSort.get_merge_cost()
        else:
            sorted_arr = working_copy

    except Exception as e:
        print(f"Error in {algo}: {e}")
        sorted_arr = working_copy

    elapsed = time.perf_counter() - start

    return {
        "algo": algo,
        "n": n,
        "before": original_before,     # <---- REAL unsorted array
        "after": sorted_arr,           # <---- sorted version
        "time": elapsed,
        "merge_cost": merge_cost,
        "theoretical": theoretical_cost(algo, n),
    }



def run_comparison_task(args):
    """Helper function for parallel execution of comparison tasks."""
    algo1, algo2, arr_type, test_size = args
    try:
        data = build_input_array(arr_type, test_size, "")
        if not data:
            return None
        
        res1 = run_single_algorithm(algo1, data)
        res2 = run_single_algorithm(algo2, data)
        
        return {
            'array_type': arr_type,
            'size': test_size,
            'algo1': algo1,
            'algo2': algo2,
            'algo1_time': res1['time'],
            'algo2_time': res2['time'],
        }
    except Exception as e:
        print(f"Error in comparison task {arr_type} size {test_size}: {e}")
        return None


def build_history_figure(history: Dict[str, List[float]], algo_label: str) -> go.Figure:
    """Line chart of measured vs theoretical values across runs with normalized scaling."""
    sizes = history.get("sizes", [])
    measured = history.get("measured", [])
    theoretical_vals = history.get("theoretical", [])

    fig = go.Figure()
    if sizes and measured:
        num_points = min(len(sizes), len(measured), len(theoretical_vals))
        sizes_array = np.array(sizes[:num_points])
        measured_array = np.array(measured[:num_points])
        theoretical_array = np.array(theoretical_vals[:num_points])
        array_types = history.get("array_types", ["N/A"] * num_points)[:num_points]
        complexities = history.get("complexities", ["N/A"] * num_points)[:num_points]
        customdata = np.array([[array_type_label(a), c] for a, c in zip(array_types, complexities)])

        if measured_array.max() > 0 and theoretical_array.max() > 0:
            scaling_factor = measured_array.max() / theoretical_array.max()
            theoretical_normalized = theoretical_array * scaling_factor
        else:
            theoretical_normalized = theoretical_array

        fig.add_trace(
            go.Scatter(
                x=sizes_array,
                y=measured_array,
                mode="lines+markers",
                name=f"{algo_label} measured",
                line=dict(width=3, color=THEME_COLORS["blue"]),
                marker=dict(size=8, color=THEME_COLORS["blue"], line=dict(width=1, color="#e0f2fe")),
                customdata=customdata,
                hovertemplate=(
                    "Algorithm: " + algo_label
                    + "<br>Array type: %{customdata[0]}"
                    + "<br>Array size: %{x:,}"
                    + "<br>Runtime: %{y:.6f}s"
                    + "<br>Complexity: %{customdata[1]}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sizes_array,
                y=theoretical_normalized,
                mode="lines+markers",
                name="Theoretical bound scaled",
                line=dict(width=2, dash="dash", color=THEME_COLORS["violet"]),
                marker=dict(size=6, symbol="square", color=THEME_COLORS["violet"]),
                customdata=customdata,
                hovertemplate=(
                    "Algorithm: " + algo_label
                    + "<br>Array type: %{customdata[0]}"
                    + "<br>Array size: %{x:,}"
                    + "<br>Runtime: %{y:.6f}s"
                    + "<br>Complexity: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(text=f"Experimental vs theoretical runtime: {algo_label}", font=dict(size=17)),
        xaxis_title="Array size (log scale)",
        yaxis_title="Runtime seconds (log scale)",
        xaxis_type="log",
        yaxis_type="log",
    )
    return apply_plotly_theme(fig, height=440)


def build_compare_figure(results: List[Dict[str, Any]]) -> go.Figure:
    """Bar chart for simple Comparative Analysis mode."""
    algos = [ALGO_INFO[r["algo"]]["title"] for r in results]
    times = [r["time"] for r in results]
    theoretic = [r["theoretical"] for r in results]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=algos, y=times, name="Measured time", marker_color=THEME_COLORS["blue"]))
    fig.add_trace(go.Bar(x=algos, y=theoretic, name="Theoretical scaled", marker_color=THEME_COLORS["violet"]))
    fig.update_layout(
        title=dict(text="Comparative analysis: experimental vs theoretical", font=dict(size=17)),
        xaxis_title="Algorithm",
        yaxis_title="Time / cost (scaled units)",
        barmode="group",
    )
    return apply_plotly_theme(fig, height=360)


def build_comprehensive_compare_figure(compare_results: List[Dict]) -> go.Figure:
    """Build compact comparison figure with subplots for each array type."""
    if not compare_results:
        return empty_figure("Run a comparative analysis to see runtime by input pattern.")
    
    array_types = {}
    for result in compare_results:
        array_types.setdefault(result["array_type"], []).append(result)
    
    if not array_types:
        return empty_figure("Run a comparative analysis to see runtime by input pattern.")
    
    num_types = len(array_types)
    cols = 2 if num_types > 1 else 1
    rows = math.ceil(num_types / cols)
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[array_type_label(k) for k in array_types.keys()],
        vertical_spacing=0.20,
        horizontal_spacing=0.11,
    )
    
    colors = {"algo1": THEME_COLORS["blue"], "algo2": THEME_COLORS["teal"]}
    
    for idx, (arr_type, results) in enumerate(array_types.items()):
        row = idx // cols + 1
        col = idx % cols + 1
        results.sort(key=lambda x: x["size"])
        
        sizes = np.array([r["size"] for r in results])
        algo1_times = np.array([r["algo1_time"] for r in results])
        algo2_times = np.array([r["algo2_time"] for r in results])
        algo1_name = ALGO_INFO[results[0]["algo1"]]["title"]
        algo2_name = ALGO_INFO[results[0]["algo2"]]["title"]
        customdata1 = np.array([[array_type_label(arr_type), ALGO_INFO[results[0]["algo1"]]["complexity"]] for _ in results])
        customdata2 = np.array([[array_type_label(arr_type), ALGO_INFO[results[0]["algo2"]]["complexity"]] for _ in results])
        
        fig.add_trace(
            go.Scatter(
                x=sizes, 
                y=algo1_times, 
                mode="lines+markers",
                name=algo1_name,
                line=dict(color=colors["algo1"], width=2),
                marker=dict(size=7),
                customdata=customdata1,
                showlegend=(idx == 0),
                legendgroup="algo1",
                hovertemplate=(
                    "Algorithm: " + algo1_name
                    + "<br>Array type: %{customdata[0]}"
                    + "<br>Array size: %{x:,}"
                    + "<br>Runtime: %{y:.6f}s"
                    + "<br>Complexity: %{customdata[1]}<extra></extra>"
                ),
            ),
            row=row, col=col
        )
        
        fig.add_trace(
            go.Scatter(
                x=sizes, 
                y=algo2_times, 
                mode="lines+markers",
                name=algo2_name,
                line=dict(color=colors["algo2"], width=2),
                marker=dict(size=7),
                customdata=customdata2,
                showlegend=(idx == 0),
                legendgroup="algo2",
                hovertemplate=(
                    "Algorithm: " + algo2_name
                    + "<br>Array type: %{customdata[0]}"
                    + "<br>Array size: %{x:,}"
                    + "<br>Runtime: %{y:.6f}s"
                    + "<br>Complexity: %{customdata[1]}<extra></extra>"
                ),
            ),
            row=row, col=col
        )
        
        fig.update_xaxes(title_text="", type="log", row=row, col=col)
        fig.update_yaxes(title_text="", type="log", row=row, col=col)
    
    fig.update_layout(title_text="Runtime by input pattern", showlegend=True, hovermode="closest")
    fig.update_annotations(font=dict(size=14, color=THEME_COLORS["text"]))
    
    return apply_plotly_theme(fig, height=max(460, 285 * rows))


def build_ratio_figure(compare_results: List[Dict]) -> go.Figure:
    """Show performance ratio between selected algorithms across sizes."""
    if not compare_results:
        return empty_figure("Run comparative analysis to see the performance ratio chart.")

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for result in compare_results:
        grouped.setdefault(result["array_type"], []).append(result)

    fig = go.Figure()
    palette = [THEME_COLORS["blue"], THEME_COLORS["violet"], THEME_COLORS["teal"], THEME_COLORS["pink"], THEME_COLORS["amber"]]
    for idx, (arr_type, results) in enumerate(grouped.items()):
        results.sort(key=lambda x: x["size"])
        ratios = [(r["algo1_time"] / r["algo2_time"]) if r["algo2_time"] > 0 else None for r in results]
        algo1_name = ALGO_INFO[results[0]["algo1"]]["title"]
        algo2_name = ALGO_INFO[results[0]["algo2"]]["title"]
        fig.add_trace(
            go.Scatter(
                x=[r["size"] for r in results],
                y=ratios,
                mode="lines+markers",
                name=array_type_label(arr_type),
                line=dict(width=2, color=palette[idx % len(palette)]),
                marker=dict(size=7),
                customdata=np.array([[array_type_label(arr_type), f"{algo1_name} / {algo2_name}"] for _ in results]),
                hovertemplate=(
                    "Algorithm: %{customdata[1]}"
                    + "<br>Array type: %{customdata[0]}"
                    + "<br>Array size: %{x:,}"
                    + "<br>Runtime ratio: %{y:.3f}x"
                    + "<br>Complexity: comparative runtime ratio<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=1, line_dash="dash", line_color="rgba(226, 232, 240, 0.45)")
    fig.update_layout(
        title=dict(text="Performance ratio between selected algorithms", font=dict(size=17)),
        xaxis_title="Array size (log scale)",
        yaxis_title="Runtime ratio (algorithm 1 / algorithm 2)",
        xaxis_type="log",
        hovermode="closest",
    )
    return apply_plotly_theme(fig, height=400)


# ----------------------------
# Dash app layout with Bootstrap
# ----------------------------

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)
app.title = "Complexity Analyzer"
server = app.server

app.layout = html.Div(
    className="app-shell",
    children=[
        create_navbar(),
        html.Main(
            className="dashboard",
            children=[
                create_hero(),
                html.Section(
                    id="single",
                    className="dashboard-grid",
                    children=[
                        create_control_card(
                            "Experiment Controls",
                            html.Div(
                                className="form-grid",
                                children=[
                                    html.Div(
                                        className="field-group",
                                        children=[
                                            html.Label("Sorting Algorithm"),
                                            dcc.Dropdown(
                                                id="algorithm-dropdown",
                                                options=ALGO_OPTIONS,
                                                value="bubble",
                                                clearable=False,
                                            ),
                                            html.Small("Choose a single algorithm or switch to Comparative Analysis."),
                                        ],
                                    ),
                                    html.Div(
                                        className="field-group",
                                        children=[
                                            html.Label("Array Type"),
                                            dcc.Dropdown(
                                                id="array-type-dropdown",
                                                options=ARRAY_TYPE_OPTIONS,
                                                value="random",
                                                clearable=False,
                                            ),
                                            html.Small("Input pattern used to generate the test array."),
                                        ],
                                    ),
                                    html.Div(
                                        className="field-group",
                                        children=[
                                            html.Label("Array Size"),
                                            dbc.Input(id="array-size-input", type="number", min=1, step=1, value=1000),
                                            html.Small("Use smaller sizes for quadratic algorithms."),
                                        ],
                                    ),
                                    dbc.Collapse(
                                        html.Div(
                                            className="field-group full-width",
                                            children=[
                                                html.Label("Custom Array"),
                                                dbc.Textarea(
                                                    id="custom-array-input",
                                                    placeholder="Example: 5, 3, 9, 1, 4",
                                                    className="dark-textarea",
                                                ),
                                                html.Small("Comma-separated integers only."),
                                            ],
                                        ),
                                        id="custom-array-collapse",
                                        is_open=False,
                                    ),
                                ],
                            ),
                            "Compact inputs for single-run and history-based analysis.",
                        ),
                        html.Div(
                            className="panel algorithm-panel",
                            children=[
                                html.Div(
                                    className="section-heading",
                                    children=[
                                        html.H3(id="algorithm-title"),
                                        html.P(id="algorithm-description"),
                                    ],
                                ),
                                html.Div(id="algorithm-extra", className="badge-row"),
                                html.Div("Algorithm Logic", className="code-label"),
                                html.Pre(id="algorithm-logic", className="logic-block"),
                            ],
                        ),
                    ],
                ),
                dbc.Collapse(
                    html.Section(
                        id="comparison",
                        className="panel compare-panel",
                        children=[
                            html.Div(
                                className="section-heading",
                                children=[
                                    html.H3("Comparative Analysis"),
                                    html.P("Compare two algorithms across multiple input types and array sizes."),
                                ],
                            ),
                            html.Div(
                                className="compare-grid",
                                children=[
                                    html.Div(
                                        className="field-group",
                                        children=[
                                            html.Label("Algorithm 1"),
                                            dcc.Dropdown(
                                                id="compare-algo1-dropdown",
                                                options=[opt for opt in ALGO_OPTIONS if opt["value"] != "compare"],
                                                value="bubble",
                                                clearable=False,
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="field-group",
                                        children=[
                                            html.Label("Algorithm 2"),
                                            dcc.Dropdown(
                                                id="compare-algo2-dropdown",
                                                options=[opt for opt in ALGO_OPTIONS if opt["value"] != "compare"],
                                                value="merge",
                                                clearable=False,
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="field-group",
                                        children=[
                                            html.Label("Array Types to Test"),
                                            dcc.Dropdown(
                                                id="compare-array-types-dropdown",
                                                options=[opt for opt in ARRAY_TYPE_OPTIONS if opt["value"] != "custom"],
                                                value=["random", "sorted"],
                                                multi=True,
                                                placeholder="Select array types",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="field-group",
                                        children=[
                                            html.Label("Array Sizes"),
                                            dbc.Input(
                                                id="compare-sizes-input",
                                                type="text",
                                                value="100, 500, 1000, 5000",
                                                placeholder="100, 500, 1000",
                                            ),
                                            html.Small("Comma-separated sizes. Log-scale charts are used for broad ranges."),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    id="compare-settings-collapse",
                    is_open=False,
                ),
                html.Section(
                    className="action-row",
                    children=[
                        dbc.Button("Run Experiment", id="run-button", n_clicks=0, className="btn-premium"),
                        dbc.Button("Reset History", id="reset-button", n_clicks=0, className="btn-ghost"),
                        dbc.Button("Export Results", id="export-button", n_clicks=0, className="btn-ghost"),
                        dcc.Download(id="download-results"),
                    ],
                ),
                html.Div(id="loading-state", style={"display": "none"}),
                html.Section(id="status-banner", children=create_status_banner()),
                html.Section(id="kpi-row", children=default_kpis()),
                html.Section(id="array-summary", className="result-detail"),
                html.Section(
                    id="history",
                    className="chart-grid",
                    children=[
                        create_chart_card(
                            "Theoretical vs Experimental",
                            "Runtime by input pattern. Axes use log scale for broad size ranges.",
                            graph_id="performance-graph",
                            figure=empty_figure("Run an experiment to populate runtime history."),
                            graph_height=900,
                        ),
                        create_chart_card(
                            "Performance Ratio",
                            "Algorithm 1 divided by Algorithm 2 for comparative runs.",
                            graph_id="ratio-graph",
                            figure=empty_figure("Run comparative analysis to populate ratios."),
                            graph_height=460,
                        ),
                    ],
                ),
                html.Section(
                    className="insight-grid",
                    children=[
                        html.Div(
                            className="panel table-panel",
                            children=[
                                html.Div(
                                    className="section-heading",
                                    children=[html.H3("Runtime Table"), html.P("Sortable results from the current session.")],
                                ),
                                html.Div(id="runtime-table-section", children=runtime_table([])),
                            ],
                        ),
                        html.Div(id="recommendation-card", children=recommendation_card([])),
                    ],
                ),
                html.Section(
                    id="about",
                    className="reference-grid",
                    children=[
                        html.Div(
                            className="panel table-panel",
                            children=[
                                html.Div(
                                    className="section-heading",
                                    children=[html.H3("Algorithm Complexity Reference"), html.P("Quick reference for the available sorting methods.")],
                                ),
                                complexity_reference_table(),
                            ],
                        ),
                        html.Div(
                            id="visualizer",
                            className="panel about-panel",
                            children=[
                                html.Div(
                                    className="section-heading",
                                    children=[html.H3("Sorting Visualizer"), html.P("Open the companion visualizer for step-by-step algorithm playback.")],
                                ),
                                html.A("Open Sorting Visualizer", href=VISUALIZER_URL, target="_blank", className="btn-premium"),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        dcc.Store(
            id="history-store",
            data={"algo": None, "sizes": [], "measured": [], "theoretical": [], "array_types": [], "complexities": []},
        ),
        dcc.Store(id="compare-results-store", data=[]),
    ],
)


# ----------------------------
# Callbacks
# ----------------------------

@app.callback(
    Output("custom-array-collapse", "is_open"),
    Input("array-type-dropdown", "value"),
)
def toggle_custom_array(array_type: str):
    return array_type == "custom"


@app.callback(
    Output("compare-settings-collapse", "is_open"),
    Input("algorithm-dropdown", "value"),
)
def toggle_compare_settings(algo: str):
    return algo == "compare"


@app.callback(
    [
        Output("algorithm-title", "children"),
        Output("algorithm-description", "children"),
        Output("algorithm-extra", "children"),
        Output("algorithm-logic", "children"),
    ],
    Input("algorithm-dropdown", "value"),
)
def update_algorithm_info(selected_algo: str):
    info = ALGO_INFO.get(selected_algo, {})
    title = info.get("title", "Algorithm")
    desc = info.get("description", "")
    logic = info.get("logic", "No implementation details available.")
    
    badges = []
    if selected_algo != "compare":
        badges.append(
            dbc.Badge(f"Complexity: {info.get('complexity', 'N/A')}", color="primary", className="me-2")
        )
        badges.append(
            dbc.Badge(f"Best Case: {info.get('best_case', 'N/A')}", color="info")
        )
    
    return title, desc, html.Div(badges) if badges else "", logic


@app.callback(
    [
        Output("array-summary", "children"),
        Output("performance-graph", "figure"),
        Output("history-store", "data"),
        Output("loading-state", "children"),
        Output("compare-results-store", "data"),
        Output("status-banner", "children"),
        Output("kpi-row", "children"),
        Output("runtime-table-section", "children"),
        Output("recommendation-card", "children"),
        Output("ratio-graph", "figure"),
    ],
    [
        Input("run-button", "n_clicks"),
        Input("reset-button", "n_clicks"),
    ],
    [
        State("algorithm-dropdown", "value"),
        State("array-type-dropdown", "value"),
        State("array-size-input", "value"),
        State("custom-array-input", "value"),
        State("history-store", "data"),
        State("compare-algo1-dropdown", "value"),
        State("compare-algo2-dropdown", "value"),
        State("compare-array-types-dropdown", "value"),
        State("compare-sizes-input", "value"),
        State("compare-results-store", "data"),
    ],
    prevent_initial_call=True
)
def run_or_reset(
    run_clicks,
    reset_clicks,
    algo,
    array_type,
    size,
    custom_value,
    history,
    compare_algo1,
    compare_algo2,
    compare_array_types,
    compare_sizes_raw,
    compare_results,
):
    ctx = callback_context

    if not ctx.triggered:
        raise PreventUpdate

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]

    # Reset
    if trigger_id == "reset-button":
        empty_history = {"algo": None, "sizes": [], "measured": [], "theoretical": [], "array_types": [], "complexities": []}
        summary = ""
        return dashboard_outputs(
            summary,
            empty_figure("Run an experiment to populate runtime history."),
            empty_history,
            [],
            status=create_status_banner("History cleared.", "neutral", "Ready for new experiments."),
            rows=[],
            recommendation=recommendation_card([]),
            ratio=empty_figure("Run comparative analysis to populate ratios."),
        )

    if not run_clicks or run_clicks == 0:
        raise PreventUpdate

    try:
        # Comprehensive Comparative Analysis
        if algo == "compare":
            if not compare_algo1 or not compare_algo2 or not compare_array_types or not compare_sizes_raw:
                summary = dbc.Alert("Please configure all comparison settings.", color="warning")
                return dashboard_outputs(summary, empty_figure("Complete comparison settings to generate charts."), history, compare_results)
            
            # Parse sizes
            try:
                sizes = [int(s.strip()) for s in compare_sizes_raw.split(",") if s.strip()]
                if not sizes:
                    raise ValueError("No valid sizes")
                
                # Check for very large arrays
                max_size = max(sizes)
                if max_size > MAX_ARRAY_SIZE_WARNING:
                    # Check if using slow algorithms
                    slow_algos = ['bubble', 'insertion']
                    if compare_algo1 in slow_algos or compare_algo2 in slow_algos:
                        warning_msg = dbc.Alert([
                            html.H5("⚠️ Performance Warning", className="alert-heading"),
                            html.P(f"You're testing O(n²) algorithms with size {max_size}."),
                            html.P("This may take several minutes. Consider:"),
                            html.Ul([
                                html.Li("Reducing array sizes"),
                                html.Li("Using efficient algorithms (Merge Sort, Tim Sort, Adaptive Shivers Sort)"),
                            ])
                        ], color="warning")
                        return dashboard_outputs(warning_msg, empty_figure("Reduce the test size or choose faster algorithms."), history, compare_results)
                        
            except Exception as e:
                summary = dbc.Alert(f"Invalid size format: {str(e)}", color="danger")
                return dashboard_outputs(summary, empty_figure("Fix the size list to continue."), history, compare_results)
            
            # Prepare tasks for parallel execution
            tasks = []
            for arr_type in compare_array_types:
                for test_size in sizes:
                    tasks.append((compare_algo1, compare_algo2, arr_type, test_size))
            
            new_results = []
            
            # Use parallel execution for better performance
            if PARALLEL_EXECUTION and len(tasks) > 1:
                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = [executor.submit(run_comparison_task, task) for task in tasks]
                    for future in as_completed(futures):
                        result = future.result()
                        if result:
                            new_results.append(result)
            else:
                # Sequential execution for single task or if parallel disabled
                for task in tasks:
                    result = run_comparison_task(task)
                    if result:
                        new_results.append(result)
            
            all_results = compare_results + new_results
            
            if not all_results:
                summary = dbc.Alert("No results to display. Please try again.", color="warning")
                empty_fig = empty_figure("No results were generated.")
                return dashboard_outputs(summary, empty_fig, history, [], rows=[], recommendation=recommendation_card([]), ratio=empty_figure("Run comparative analysis to populate ratios."))
            
            fig = build_comprehensive_compare_figure(all_results)
            
            # Calculate total time
            total_time = sum(r['algo1_time'] + r['algo2_time'] for r in new_results)
            
            summary = compare_result_detail(new_results, compare_algo1, compare_algo2, compare_array_types, sizes)
            
            return dashboard_outputs(
                summary,
                fig,
                history,
                all_results,
                status=create_status_banner("Experiment complete.", "success", f"Completed {len(new_results) * 2} tests in {format_seconds(total_time)}."),
                kpis=compare_kpis(new_results, all_results),
                rows=compare_records(all_results),
                recommendation=recommendation_card(all_results),
                ratio=build_ratio_figure(all_results),
            )

        # Single algorithm mode
        data = build_input_array(array_type, size or 0, custom_value or "")
        if not data:
            summary = dbc.Alert("No valid input array. Please check your configuration.", color="warning")
            empty_fig = empty_figure("Check the selected size or custom array.")
            return dashboard_outputs(summary, empty_fig, history, compare_results)

        # Warn about slow algorithms with large arrays
        n = len(data)
        if n > MAX_ARRAY_SIZE_WARNING and algo in ['bubble', 'insertion']:
            warning_msg = dbc.Alert([
                html.H5("⚠️ Performance Warning", className="alert-heading"),
                html.P(f"Running {ALGO_INFO[algo]['title']} on {n} elements."),
                html.P(f"Expected time: O(n²) ≈ {(n*n)/1e9:.2f} billion operations"),
                html.P("This may take a while. Consider using a more efficient algorithm or reducing the array size.")
            ], color="warning")
            return dashboard_outputs(warning_msg, empty_figure("Reduce the size or choose a faster algorithm."), history, compare_results)

        res = run_single_algorithm(algo, data)

        if not history or history.get("algo") != algo:
            history = {"algo": algo, "sizes": [], "measured": [], "theoretical": [], "array_types": [], "complexities": []}

        history["algo"] = algo
        history["sizes"].append(res["n"])
        history["measured"].append(res["time"])
        history["theoretical"].append(res["theoretical"])
        history.setdefault("array_types", []).append(array_type)
        history.setdefault("complexities", []).append(ALGO_INFO[algo]["complexity"])

        fig = build_history_figure(history, ALGO_INFO[algo]["title"])

        before = res["before"]
        after = res["after"]
        n = res["n"]

        summary = dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Strong("Array size:"), f" {n}"
                    ], width=12, className="card-dark"),
                ]),
                dbc.Row([
                    dbc.Col([
                        html.Strong("Before (first 10):"), html.Br(),
                        html.Code(str(before[:10]))
                    ], md=6),
                    dbc.Col([
                        html.Strong("After (first 10):"), html.Br(),
                        html.Code(str(after[:10]))
                    ], md=6),
                ], className="mb-2"),
                html.Hr(),
                dbc.Row([
                    dbc.Col([
                        dbc.Badge(f"⏱️ Time: {res['time']:.6f}s", color="primary", className="me-2"),
                        dbc.Badge(f"📊 Theoretical: {res['theoretical']:.1f}", color="secondary", className="me-2"),
                        dbc.Badge(f"🔀 Merge Cost: {res['merge_cost']}", color="info") if res['merge_cost'] else None,
                    ])
                ])
            ])
        ], className="mt-3", style={"background": "#f1f5f9"})

        return dashboard_outputs(
            single_result_detail(res, array_type),
            fig,
            history,
            compare_results,
            status=create_status_banner(
                "Experiment complete.",
                "success",
                f"{ALGO_INFO[algo]['title']} sorted {res['n']:,} values in {format_seconds(res['time'])}.",
            ),
            kpis=single_kpis(res, history, array_type),
            rows=single_history_records(history) + compare_records(compare_results),
            recommendation=recommendation_card(compare_results),
            ratio=build_ratio_figure(compare_results),
        )
    
    except Exception as e:
        error_summary = dbc.Alert([
            html.H5("❌ Error occurred", className="alert-heading"),
            html.P(f"Error: {str(e)}"),
            html.P("Please check your inputs and try again.")
        ], color="danger")
        empty_fig = empty_figure("Resolve the input issue and run again.")
        return dashboard_outputs(
            error_summary,
            empty_fig,
            history,
            compare_results,
            status=create_status_banner("Error occurred.", "danger", str(e)),
        )


@app.callback(
    Output("download-results", "data"),
    Input("export-button", "n_clicks"),
    [
        State("history-store", "data"),
        State("compare-results-store", "data"),
    ],
    prevent_initial_call=True,
)
def export_results(n_clicks, history, compare_results):
    if not n_clicks:
        raise PreventUpdate

    rows = single_history_records(history) + compare_records(compare_results)
    if not rows:
        raise PreventUpdate

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return {"content": output.getvalue(), "filename": "complexity-analyzer-results.csv"}


if __name__ == "__main__":
    app.run(debug=False)
