# RepeaterFinder

A Python application for hunting random Minecraft world seeds (Java Edition, versions 1.18–1.21+) that feature repeating structures near spawn (0,0). For each qualifying seed, it identifies exact viable chunk coordinates (x,z) where structures generate.

## Project Overview

RepeaterFinder generates random 64-bit signed integer seeds, scans a configurable radius of chunks for specified structure types, and filters them to biome-compatible positions. It then analyzes these positions for periodicity along the X or Z axes (e.g., 4+ structures repeating every N chunks with >70% frequency). Only seeds with detected repeats (minimum 4 structures by default) are kept.

**Core Functionality:**
- **Seed Generation:** Generates random 64-bit signed integer seeds with uniform distribution.
- **Structure Scanning:** Uses the `cubiomespi` library for fast, accurate Overworld structure position detection (`find_structure_in_range`, `is_viable_structure_pos`). Supports various structure types (villages, mineshafts, desert pyramids, etc.) across Minecraft versions 1.18-1.21+.
- **Periodicity Analysis:** Sorts positions, computes delta frequencies using `numpy.bincount` on diffs, and scores periodicity. A seed is flagged as periodic if a significant pattern is found (e.g., `max_count / total_diffs > 0.7`).
- **CLI Mode:** Command-line interface for hunting seeds with customizable parameters, outputting results in a pretty table.
- **GUI Mode:** Tkinter-based graphical user interface for interactive seed hunting with real-time updates and plotting.
- **Data Export:** Exports qualifying seeds and their details to JSON (full data) and CSV (seeds + sample coordinates).
- **Visualization:** Generates Matplotlib scatter plots of structure positions, indicating detected intervals, saved as PNG.

## Key Features

- **Fast & Accurate:** Leverages `cubiomespi` for efficient structure detection.
- **Flexible Configuration:** Adjustable parameters for Minecraft version, structure type, scan radius, minimum structures, and periodicity threshold.
- **Hunt Mode:** Automatically searches for a specified number of repeating seeds with a maximum number of tries.
- **Single Scan Mode:** Allows scanning a specific known seed for analysis.
- **Non-blocking GUI:** Multi-threaded GUI ensures responsiveness during long hunting operations.
- **Modular Design:** Clear separation of concerns with a `StructureResult` dataclass and well-defined functions.
- **Production-Ready:** Includes `requirements.txt`, `setup.py`, unit tests, and comprehensive documentation.

## Tech Stack

- Python 3.11+
- `cubiomespi`: Core for world generation and structure finding.
- `numpy`: For array manipulation and periodicity analysis.
- `matplotlib`: For generating plots of structure positions.
- `tqdm`: For CLI progress bars.
- `argparse`: For CLI argument parsing.
- `tkinter`: Standard library for the GUI.
- `threading`, `queue`: For concurrent operations in the GUI.
- `csv`, `json`: Standard libraries for data export.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/repeaterfinder.git
    cd repeaterfinder
    ```

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    pip install .
    ```
    The `pip install .` command will install the `repeaterfinder` package in editable mode and make the `repeaterfinder` command available in your terminal.

## Usage

### Command-Line Interface (CLI)

Run `repeaterfinder --help` to see all available options.

**Example: Hunt Mode**

Hunt for 5 repeating `village` seeds in Minecraft 1.21, scanning a radius of 32 chunks, and export results to JSON and CSV:

```bash
repeaterfinder --hunt --num 5 --version 1.21 --struct village --radius 32 --json finds.json --csv coords.csv
```

**Example: Single Scan Mode & Plotting**

Scan a specific seed for `mineshaft` structures and generate a plot of the positions:

```bash
repeaterfinder --seed 107038380838084 --struct mineshaft --output-plot plot.png --version 1.20 --radius 64
```

**CLI Output Table Example:**

```
====================================================================================================
                               RepeaterFinder Results                               
====================================================================================================
Seed                 Struct       Count  X Interval/Score  Z Interval/Score  Coords (sample)       
------------------ ------------ ------ ------------------ ------------------ ------------------------------
-123456789012345     village      6      32/1.00           No                 (0,0), (32,0), (64,0), (96,0),...
```

### Graphical User Interface (GUI)

Launch the GUI:

```bash
repeaterfinder --gui
```

The GUI provides input fields for parameters and a "Hunt Random Seeds" button. Results are displayed in a scrollable text area. You can stop the hunt at any time and export the found results to JSON or CSV.

## Extensibility

-   **Adding more `STRUCT_IDS`:** Expand the `STRUCT_IDS` dictionary in `repeaterfinder.py` to include more `cubiomespi.java.Structure` enums.
-   **New Minecraft Versions:** Add new `MC_JAVA_X_XX` enums to `VERSION_ENUMS` in `repeaterfinder.py` as `cubiomespi` updates.

## Running Tests

To run the unit tests, navigate to the project root and execute:

```bash
python -m unittest discover -s . -p "test_*.py"
```

This will run the tests defined in `test_repeaterfinder.py`, primarily validating the `analyze_periodicity` function with various scenarios.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details. (Note: A `LICENSE` file is typically included in the root of the repository.)
