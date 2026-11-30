# Complexity Analyzer

Interactive Dash dashboard for exploring how sorting algorithms behave across different input patterns and array sizes. The app pairs theoretical complexity curves with measured runtime, merge-cost instrumentation, comparative charts, and exportable experiment results.

**[Live demo →](https://complexity-analyzer-two.vercel.app/)**

## Features

- Run individual sorting experiments with generated or custom arrays.
- Compare two algorithms across multiple array types and sizes.
- Visualize measured runtime against theoretical complexity estimates.
- Track runtime history for the current session.
- Inspect first-value before/after samples for each run.
- View complexity notes and implementation snippets for each algorithm.
- Export experiment results as CSV.
- Deploy as a Python app on Vercel through `api/index.py`.

## Algorithms

The dashboard includes:

- Bubble Sort
- Insertion Sort
- Quick Sort
- Merge Sort
- Counting Sort
- Radix Sort
- Tim Sort
- Adaptive Shivers Sort

## Input Types

Experiments can use:

- Random arrays
- Sorted arrays
- Reverse-sorted arrays
- Arrays with duplicates
- Skewed two-block arrays
- Custom comma-separated integer arrays

## Tech Stack

- Python
- Dash
- Dash Bootstrap Components
- Plotly
- NumPy
- Vercel Python runtime

## Project Structure

```text
.
+-- api/
|   +-- index.py              # Vercel serverless entrypoint
+-- assets/
|   +-- style.css             # Dash app styling
+-- AdaptiveShiversSort.py    # Adaptive Shivers Sort implementation
+-- ArrayGenerator.py         # Array generation helpers
+-- SortingAlgos.py           # Core sorting algorithms
+-- TimSort.py                # TimSort implementation
+-- app.py                    # Main Dash application
+-- compare_sorts.py          # Optional local experiment script
+-- requirements.txt          # Python dependencies
+-- vercel.json               # Vercel deployment config
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/sesha456/complexity-analyzer.git
cd complexity-analyzer
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

Dash will print a local URL in the terminal. Open it in your browser to use the dashboard.

## Usage

### Single Algorithm Mode

1. Choose a sorting algorithm.
2. Select an input array type.
3. Enter an array size or provide a custom array.
4. Click **Run Experiment**.
5. Review runtime, theoretical cost, charts, and sorted output preview.

### Comparative Analysis Mode

1. Select **Comparative Analysis** from the algorithm dropdown.
2. Choose two algorithms to compare.
3. Select one or more array types.
4. Enter comma-separated array sizes, for example:

```text
100, 500, 1000, 5000
```

5. Run the experiment and review runtime charts, ratios, table results, and recommendations.

## Notes

- Bubble Sort and Insertion Sort are intentionally included for comparison, but they can be slow on large arrays.
- The app warns before running quadratic algorithms on very large inputs.
- Counting Sort and Radix Sort assume non-negative integer inputs.
- Results are session-based; use **Export Results** to download a CSV copy.
- `compare_sorts.py` is an optional standalone experiment script and may require small adjustments if algorithm module names change.

## Deployment

This repository includes Vercel configuration:

- `vercel.json` routes all requests to `api/index.py`.
- `api/index.py` imports the Dash Flask server from `app.py`.

To deploy:

```bash
vercel
```

or connect the GitHub repository to Vercel and deploy from the dashboard.

## License

No license file is currently included. Add a license before distributing or reusing this project publicly.
