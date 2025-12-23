import argparse
import csv
import json
import random
import threading
import queue
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any

import numpy as np
from cubiomespi import Generator, MC_JAVA_1_18, MC_JAVA_1_19, MC_JAVA_1_20, MC_JAVA_1_21
from cubiomespi.java import Structure
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg') # Use the Agg backend for non-interactive plotting

# --- Constants ---
# Map structure names to cubiomespi Structure enum IDs
STRUCT_IDS: Dict[str, Structure] = {
    'village': Structure.Village,
    'mineshaft': Structure.Mineshaft,
    'desert_pyramid': Structure.DesertPyramid,
    'jungle_temple': Structure.JungleTemple,
    'swamp_hut': Structure.SwampHut,
    'stronghold': Structure.Stronghold,
    'ancient_city': Structure.AncientCity,
    'pillager_outpost': Structure.PillagerOutpost,
    'monument': Structure.Monument,
    'fortress': Structure.Fortress,
    'end_city': Structure.EndCity,
    'shipwreck': Structure.Shipwreck,
    'ocean_ruin': Structure.OceanRuin,
    'buried_treasure': Structure.BuriedTreasure,
    'nether_fossil': Structure.NetherFossil,
    'bastion_remnant': Structure.BastionRemnant,
    'ruined_portal': Structure.RuinedPortal,
    'igloo': Structure.Igloo,
    'ocean_monument': Structure.OceanMonument, # Alias for monument
}

# Map Minecraft version strings to cubiomespi Generator enums
VERSION_ENUMS: Dict[str, Any] = {
    '1.18': MC_JAVA_1_18,
    '1.19': MC_JAVA_1_19,
    '1.20': MC_JAVA_1_20,
    '1.21': MC_JAVA_1_21,
}

DEFAULT_RADIUS = 32 # Chunks
DEFAULT_MIN_STRUCTURES = 4
DEFAULT_MAX_HUNT_TRIES = 100000
DEFAULT_FREQUENCY_THRESHOLD = 0.7

# --- Data Structures ---
@dataclass
class StructureResult:
    """Stores information about detected repeating structures for a seed."""
    seed: int
    structure_type: str
    positions: List[Tuple[int, int]] = field(default_factory=list) # List of (chunk_x, chunk_z)
    is_periodic_x: bool = False
    is_periodic_z: bool = False
    x_interval: Optional[int] = None
    x_score: Optional[float] = None
    z_interval: Optional[int] = None
    z_score: Optional[float] = None
    count: int = 0

# --- Helper Functions ---
def _get_mc_version_enum(version_str: str):
    """Returns the cubiomespi MC_JAVA version enum for a given version string."""
    enum = VERSION_ENUMS.get(version_str)
    if not enum:
        raise ValueError(f"Unsupported Minecraft version: {version_str}. Supported versions: {', '.join(VERSION_ENUMS.keys())}")
    return enum

def scan_structures(
    seed: int,
    structure_type: str,
    mc_version_enum: Any,
    radius: int,
) -> List[Tuple[int, int]]:
    """
    Scans a configurable radius of chunks for a specified structure type for a given seed.
    Filters to viable positions (biome-compatible).
    """
    struct_id = STRUCT_IDS.get(structure_type)
    if struct_id is None:
        raise ValueError(f"Unknown structure type: {structure_type}. Supported types: {', '.join(STRUCT_IDS.keys())}")

    gen = Generator(mc_version_enum, seed)
    found_positions: List[Tuple[int, int]] = []

    # Iterate through a square region around spawn (0,0)
    for chunk_x in range(-radius, radius + 1):
        for chunk_z in range(-radius, radius + 1):
            if gen.is_viable_structure_pos(struct_id, chunk_x, chunk_z):
                found_positions.append((chunk_x, chunk_z))
    return found_positions

def analyze_periodicity(
    positions: List[Tuple[int, int]],
    min_structures: int = DEFAULT_MIN_STRUCTURES,
    frequency_threshold: float = DEFAULT_FREQUENCY_THRESHOLD
) -> Tuple[bool, Optional[int], Optional[float], bool, Optional[int], Optional[float]]:
    """
    Analyzes a list of structure positions for periodicity along X or Z axes.
    Returns periodicity flags, intervals, and scores for X and Z.
    """
    if len(positions) < min_structures:
        return False, None, None, False, None, None

    x_coords = np.array([p[0] for p in positions])
    z_coords = np.array([p[1] for p in positions])

    is_periodic_x, x_interval, x_score = _calculate_periodicity_for_axis(x_coords, frequency_threshold)
    is_periodic_z, z_interval, z_score = _calculate_periodicity_for_axis(z_coords, frequency_threshold)

    return is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score

def _calculate_periodicity_for_axis(
    coords: np.ndarray,
    frequency_threshold: float
) -> Tuple[bool, Optional[int], Optional[float]]:
    """Helper to calculate periodicity for a single axis (X or Z)."""
    if len(coords) < 2:
        return False, None, None

    sorted_coords = np.sort(np.unique(coords))
    if len(sorted_coords) < 2:
        return False, None, None

    diffs = np.diff(sorted_coords)
    if len(diffs) == 0:
        return False, None, None

    # Calculate frequency of each diff
    unique_diffs, counts = np.unique(diffs, return_counts=True)
    if len(unique_diffs) == 0:
        return False, None, None

    # Find the most frequent diff (potential interval)
    max_count_idx = np.argmax(counts)
    potential_interval = unique_diffs[max_count_idx]
    max_count = counts[max_count_idx]

    # Calculate frequency score
    total_diffs = len(diffs)
    frequency_score = max_count / total_diffs if total_diffs > 0 else 0.0

    if frequency_score >= frequency_threshold and potential_interval > 0:
        return True, int(potential_interval), round(frequency_score, 2)
    return False, None, None

def hunt_random_seeds(
    num_seeds_to_find: int,
    structure_type: str,
    mc_version_enum: Any,
    radius: int,
    min_structures: int,
    frequency_threshold: float,
    max_tries: int = DEFAULT_MAX_HUNT_TRIES,
    progress_callback: Optional[callable] = None,
    found_callback: Optional[callable] = None,
    stop_event: Optional[threading.Event] = None,
) -> List[StructureResult]:
    """
    Hunts random 64-bit signed integer seeds until it finds N qualifying ones.
    """
    found_results: List[StructureResult] = []
    tries = 0

    with tqdm(total=max_tries, desc="Hunting Seeds", unit="seed", disable=progress_callback is not None) as pbar:
        while len(found_results) < num_seeds_to_find and tries < max_tries:
            if stop_event and stop_event.is_set():
                break

            seed = random.randint(-2**63, 2**63 - 1)
            positions = scan_structures(seed, structure_type, mc_version_enum, radius)

            if len(positions) >= min_structures:
                is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
                    analyze_periodicity(positions, min_structures, frequency_threshold)

                if is_periodic_x or is_periodic_z:
                    result = StructureResult(
                        seed=seed,
                        structure_type=structure_type,
                        positions=positions,
                        is_periodic_x=is_periodic_x,
                        is_periodic_z=is_periodic_z,
                        x_interval=x_interval,
                        x_score=x_score,
                        z_interval=z_interval,
                        z_score=z_score,
                        count=len(positions)
                    )
                    found_results.append(result)
                    if found_callback:
                        found_callback(result)
            
            tries += 1
            if progress_callback:
                progress_callback(tries, max_tries)
            pbar.update(1)

    return found_results

def plot_positions(positions: List[Tuple[int, int]], structure_type: str, seed: int, output_path: str, x_interval: Optional[int], z_interval: Optional[int]):
    """
    Generates a matplotlib scatter plot of structure positions.
    """
    if not positions:
        print("No positions to plot.")
        return

    x = [p[0] for p in positions]
    z = [p[1] for p in positions]

    plt.figure(figsize=(10, 8))
    plt.scatter(x, z, marker='o', s=100, alpha=0.7, label=f'{structure_type} Structures')

    if x_interval:
        min_x, max_x = min(x), max(x)
        for i in range(min_x // x_interval * x_interval, (max_x // x_interval + 1) * x_interval, x_interval):
            plt.axvline(i, color='r', linestyle='--', alpha=0.5, label='X Interval' if i == min_x // x_interval * x_interval else "")
    
    if z_interval:
        min_z, max_z = min(z), max(z)
        for i in range(min_z // z_interval * z_interval, (max_z // z_interval + 1) * z_interval, z_interval):
            plt.axhline(i, color='b', linestyle='--', alpha=0.5, label='Z Interval' if i == min_z // z_interval * z_interval else "")

    plt.title(f'Structure Positions for Seed: {seed} ({structure_type})')
    plt.xlabel('Chunk X')
    plt.ylabel('Chunk Z')
    plt.grid(True)
    plt.axvline(0, color='gray', linestyle=':', linewidth=0.8)
    plt.axhline(0, color='gray', linestyle=':', linewidth=0.8)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

# --- CLI Mode ---
def main_cli():
    parser = argparse.ArgumentParser(
        description='RepeaterFinder: Hunt for repeating Minecraft world seeds.',
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Core arguments
    parser.add_argument('--version', type=str, default='1.20',
                        help='Minecraft version (e.g., 1.18, 1.19, 1.20, 1.21). Default: 1.20')
    parser.add_argument('--struct', type=str, required=True,
                        help=f'Structure type to find. Options: {", ".join(STRUCT_IDS.keys())}')
    parser.add_argument('--radius', type=int, default=DEFAULT_RADIUS,
                        help=f'Radius in chunks around (0,0) to scan. Default: {DEFAULT_RADIUS}')
    parser.add_argument('--min-structures', type=int, default=DEFAULT_MIN_STRUCTURES,
                        help=f'Minimum number of structures to consider a seed. Default: {DEFAULT_MIN_STRUCTURES}')
    parser.add_argument('--frequency-threshold', type=float, default=DEFAULT_FREQUENCY_THRESHOLD,
                        help=f'Minimum frequency score (0.0-1.0) for periodicity. Default: {DEFAULT_FREQUENCY_THRESHOLD}')

    # Mode arguments (mutually exclusive)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--hunt', action='store_true',
                            help='Hunt for random seeds until N qualifying ones are found.')
    mode_group.add_argument('--seed', type=int,
                            help='Scan a single known seed.')
    mode_group.add_argument('--gui', action='store_true',
                            help='Launch the graphical user interface.')

    # Hunt mode specific arguments
    parser.add_argument('--num', type=int, default=5,
                        help='[Hunt Mode] Number of qualifying seeds to find. Default: 5')
    parser.add_argument('--max-tries', type=int, default=DEFAULT_MAX_HUNT_TRIES,
                        help=f'[Hunt Mode] Maximum number of random seeds to try. Default: {DEFAULT_MAX_HUNT_TRIES}')

    # Output arguments
    parser.add_argument('--json', type=str,
                        help='Output file path for full JSON data.')
    parser.add_argument('--csv', type=str,
                        help='Output file path for CSV of seeds and sample coords.')
    parser.add_argument('--output-plot', type=str,
                        help='Output file path for a Matplotlib plot of the last found seed (PNG).')

    args = parser.parse_args()

    mc_version_enum = _get_mc_version_enum(args.version)

    if args.gui:
        # main_gui() needs to be defined
        print("Launching GUI...")
        main_gui()
        return

    results: List[StructureResult] = []

    if args.hunt:
        print(f"Hunting for {args.num} repeating {args.struct} seeds (MC {args.version}, radius {args.radius} chunks)...")
        results = hunt_random_seeds(
            num_seeds_to_find=args.num,
            structure_type=args.struct,
            mc_version_enum=mc_version_enum,
            radius=args.radius,
            min_structures=args.min_structures,
            frequency_threshold=args.frequency_threshold,
            max_tries=args.max_tries
        )
        if not results:
            print("No qualifying seeds found within the given parameters.")

    elif args.seed is not None:
        print(f"Scanning single seed {args.seed} for {args.struct} (MC {args.version}, radius {args.radius} chunks)...")
        positions = scan_structures(args.seed, args.struct, mc_version_enum, args.radius)
        if len(positions) >= args.min_structures:
            is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
                analyze_periodicity(positions, args.min_structures, args.frequency_threshold)

            if is_periodic_x or is_periodic_z:
                result = StructureResult(
                    seed=args.seed,
                    structure_type=args.struct,
                    positions=positions,
                    is_periodic_x=is_periodic_x,
                    is_periodic_z=is_periodic_z,
                    x_interval=x_interval,
                    x_score=x_score,
                    z_interval=z_interval,
                    z_score=z_score,
                    count=len(positions)
                )
                results.append(result)
                if args.output_plot:
                    plot_positions(positions, args.struct, args.seed, args.output_plot, x_interval, z_interval)
            else:
                print(f"Seed {args.seed} has structures, but no significant periodicity detected.")
        else:
            print(f"Seed {args.seed} found {len(positions)} {args.struct} structures, less than minimum {args.min_structures}.")

    # Output handling
    if results:
        _print_cli_table(results)
        if args.json:
            _export_json(results, args.json)
        if args.csv:
            _export_csv(results, args.csv)
        if args.output_plot and (args.hunt or (args.seed is not None and results)):
            # Plot only the last found seed in hunt mode, or the single seed
            last_result = results[-1] if args.hunt else results[0]
            plot_positions(
                last_result.positions,
                last_result.structure_type,
                last_result.seed,
                args.output_plot,
                last_result.x_interval,
                last_result.z_interval
            )

def _print_cli_table(results: List[StructureResult]):
    """Prints results in a pretty table format for CLI."""
    if not results:
        return

    headers = ["Seed", "Struct", "Count", "X Interval/Score", "Z Interval/Score", "Coords (sample)"]
    print(f"\\n{'='*100}\\n{'RepeaterFinder Results':^100}\\n{'='*100}")
    print(f"{headers[0]:<18} {headers[1]:<12} {headers[2]:<6} {headers[3]:<18} {headers[4]:<18} {headers[5]:<30}")
    print(f"{'-'*18:<18} {'-'*12:<12} {'-'*6:<6} {'-'*18:<18} {'-'*18:<18} {'-'*30:<30}")

    for res in results:
        x_info = f"{res.x_interval}/{res.x_score:.2f}" if res.is_periodic_x else "No"
        z_info = f"{res.z_interval}/{res.z_score:.2f}" if res.is_periodic_z else "No"
        
        sample_coords = ", ".join([f"({c[0]},{c[1]})" for c in res.positions[:4]])
        if len(res.positions) > 4:
            sample_coords += ",..."

        print(f"{res.seed:<18} {res.structure_type:<12} {res.count:<6} {x_info:<18} {z_info:<18} {sample_coords:<30}")
    print(f"{'='*100}\\n")

def _export_json(results: List[StructureResult], filepath: str):
    """Exports full results data to a JSON file."""
    data = []
    for res in results:
        data.append({
            "seed": res.seed,
            "structure_type": res.structure_type,
            "positions": res.positions,
            "is_periodic_x": res.is_periodic_x,
            "x_interval": res.x_interval,
            "x_score": res.x_score,
            "is_periodic_z": res.is_periodic_z,
            "z_interval": res.z_interval,
            "z_score": res.z_score,
            "count": res.count,
        })
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Exported full data to {filepath}")

def _export_csv(results: List[StructureResult], filepath: str):
    """Exports seeds and sample coordinates to a CSV file."""
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Seed", "Structure Type", "Count", "X Interval", "X Score", "Z Interval", "Z Score", "Sample Coords"])
        for res in results:
            sample_coords = ";".join([f"({c[0]},{c[1]})" for c in res.positions[:]])
            writer.writerow([
                res.seed,
                res.structure_type,
                res.count,
                res.x_interval if res.is_periodic_x else "N/A",
                f"{res.x_score:.2f}" if res.is_periodic_x else "N/A",
                res.z_interval if res.is_periodic_z else "N/A",
                f"{res.z_score:.2f}" if res.is_periodic_z else "N/A",
                sample_coords
            ])
    print(f"Exported seeds and sample coords to {filepath}")


# --- GUI Mode ---
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

class RepeaterFinderGUI:
    def __init__(self, master: tk.Tk):
        self.master = master
        master.title("RepeaterFinder")
        master.geometry("800x700")

        self.stop_event = threading.Event()
        self.result_queue = queue.Queue()
        self.progress_queue = queue.Queue()

        self._create_widgets()
        self._check_queues()

    def _create_widgets(self):
        # Input Frame
        input_frame = ttk.LabelFrame(self.master, text="Search Parameters", padding="10")
        input_frame.pack(padx=10, pady=10, fill="x")

        # Minecraft Version
        ttk.Label(input_frame, text="Minecraft Version:").grid(row=0, column=0, sticky="w", pady=2)
        self.version_var = tk.StringVar(value='1.20')
        version_options = list(VERSION_ENUMS.keys())
        self.version_menu = ttk.Combobox(input_frame, textvariable=self.version_var, values=version_options, state="readonly")
        self.version_menu.grid(row=0, column=1, sticky="ew", padx=5, pady=2)

        # Structure Type
        ttk.Label(input_frame, text="Structure Type:").grid(row=1, column=0, sticky="w", pady=2)
        self.struct_var = tk.StringVar(value='village')
        struct_options = list(STRUCT_IDS.keys())
        self.struct_menu = ttk.Combobox(input_frame, textvariable=self.struct_var, values=struct_options, state="readonly")
        self.struct_menu.grid(row=1, column=1, sticky="ew", padx=5, pady=2)

        # Radius
        ttk.Label(input_frame, text="Radius (chunks):").grid(row=2, column=0, sticky="w", pady=2)
        self.radius_var = tk.IntVar(value=DEFAULT_RADIUS)
        self.radius_entry = ttk.Entry(input_frame, textvariable=self.radius_var)
        self.radius_entry.grid(row=2, column=1, sticky="ew", padx=5, pady=2)

        # Number of seeds to hunt
        ttk.Label(input_frame, text="Num Seeds to Hunt:").grid(row=3, column=0, sticky="w", pady=2)
        self.num_seeds_var = tk.IntVar(value=5)
        self.num_seeds_entry = ttk.Entry(input_frame, textvariable=self.num_seeds_var)
        self.num_seeds_entry.grid(row=3, column=1, sticky="ew", padx=5, pady=2)

        # Minimum structures
        ttk.Label(input_frame, text="Min Structures:").grid(row=4, column=0, sticky="w", pady=2)
        self.min_structures_var = tk.IntVar(value=DEFAULT_MIN_STRUCTURES)
        self.min_structures_entry = ttk.Entry(input_frame, textvariable=self.min_structures_var)
        self.min_structures_entry.grid(row=4, column=1, sticky="ew", padx=5, pady=2)

        # Frequency Threshold
        ttk.Label(input_frame, text="Frequency Threshold:").grid(row=5, column=0, sticky="w", pady=2)
        self.frequency_threshold_var = tk.DoubleVar(value=DEFAULT_FREQUENCY_THRESHOLD)
        self.frequency_threshold_entry = ttk.Entry(input_frame, textvariable=self.frequency_threshold_var)
        self.frequency_threshold_entry.grid(row=5, column=1, sticky="ew", padx=5, pady=2)

        input_frame.grid_columnconfigure(1, weight=1)

        # Control Buttons
        button_frame = ttk.Frame(self.master, padding="10")
        button_frame.pack(padx=10, pady=5, fill="x")

        self.hunt_button = ttk.Button(button_frame, text="Hunt Random Seeds", command=self._start_hunt)
        self.hunt_button.pack(side="left", padx=5, expand=True, fill="x")

        self.stop_button = ttk.Button(button_frame, text="Stop Hunt", command=self._stop_hunt, state="disabled")
        self.stop_button.pack(side="left", padx=5, expand=True, fill="x")

        self.export_json_button = ttk.Button(button_frame, text="Export JSON", command=self._export_json_gui)
        self.export_json_button.pack(side="left", padx=5, expand=True, fill="x")

        self.export_csv_button = ttk.Button(button_frame, text="Export CSV", command=self._export_csv_gui)
        self.export_csv_button.pack(side="left", padx=5, expand=True, fill="x")

        # Progress Bar
        self.progress_label = ttk.Label(self.master, text="Progress: 0/0 (0.00%)")
        self.progress_label.pack(padx=10, pady=2, fill="x")
        self.progress_bar = ttk.Progressbar(self.master, orient="horizontal", length=400, mode="determinate")
        self.progress_bar.pack(padx=10, pady=5, fill="x")

        # Results Display
        results_frame = ttk.LabelFrame(self.master, text="Found Repeating Seeds", padding="10")
        results_frame.pack(padx=10, pady=10, fill="both", expand=True)

        self.results_text = tk.Text(results_frame, wrap="word", height=15, state="disabled", font=('Consolas', 10))
        self.results_text.pack(side="left", fill="both", expand=True)

        results_scroll = ttk.Scrollbar(results_frame, command=self.results_text.yview)
        results_scroll.pack(side="right", fill="y")
        self.results_text.config(yscrollcommand=results_scroll.set)

        self.found_results: List[StructureResult] = []

    def _start_hunt(self):
        if not self._validate_inputs():
            return

        self.hunt_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.export_json_button.config(state="disabled")
        self.export_csv_button.config(state="disabled")

        self.results_text.config(state="normal")
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "Starting hunt...\n")
        self.results_text.config(state="disabled")

        self.progress_bar['value'] = 0
        self.progress_label['text'] = "Progress: 0/0 (0.00%)"
        self.found_results = []
        self.stop_event.clear()

        # Get parameters from GUI
        version_str = self.version_var.get()
        structure_type = self.struct_var.get()
        radius = self.radius_var.get()
        num_seeds_to_find = self.num_seeds_var.get()
        min_structures = self.min_structures_var.get()
        frequency_threshold = self.frequency_threshold_var.get()
        
        try:
            mc_version_enum = _get_mc_version_enum(version_str)
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            self._reset_gui_buttons()
            return

        # Start hunt in a separate thread
        threading.Thread(target=self._run_hunt_thread, args=(
            num_seeds_to_find, structure_type, mc_version_enum, radius,
            min_structures, frequency_threshold, self.stop_event,
        )).start()

    def _run_hunt_thread(self, num_seeds_to_find, structure_type, mc_version_enum, radius, min_structures, frequency_threshold, stop_event):
        try:
            hunt_random_seeds(
                num_seeds_to_find=num_seeds_to_find,
                structure_type=structure_type,
                mc_version_enum=mc_version_enum,
                radius=radius,
                min_structures=min_structures,
                frequency_threshold=frequency_threshold,
                progress_callback=self._update_progress,
                found_callback=self._add_found_result,
                stop_event=stop_event
            )
        except Exception as e:
            self.result_queue.put(f"Error during hunt: {e}")
        finally:
            self.result_queue.put("HUNT_FINISHED") # Signal that the hunt thread has finished

    def _update_progress(self, current_tries: int, max_tries: int):
        self.progress_queue.put(('progress', current_tries, max_tries))

    def _add_found_result(self, result: StructureResult):
        self.found_results.append(result)
        self.result_queue.put(('result', result))

    def _stop_hunt(self):
        self.stop_event.set()
        self.results_text.config(state="normal")
        self.results_text.insert(tk.END, "\nStopping hunt...\n")
        self.results_text.config(state="disabled")
        self._reset_gui_buttons()

    def _check_queues(self):
        # Check for progress updates
        while not self.progress_queue.empty():
            _type, current_tries, max_tries = self.progress_queue.get()
            if _type == 'progress':
                if max_tries > 0:
                    percentage = (current_tries / max_tries) * 100
                    self.progress_bar['value'] = percentage
                    self.progress_label['text'] = f"Progress: {current_tries}/{max_tries} ({percentage:.2f}%)"
                else:
                    self.progress_label['text'] = f"Progress: {current_tries} seeds tried"


        # Check for found results or hunt finished signal
        while not self.result_queue.empty():
            item = self.result_queue.get()
            if item == "HUNT_FINISHED":
                self.results_text.config(state="normal")
                self.results_text.insert(tk.END, "\nHunt finished!\n")
                self.results_text.config(state="disabled")
                self._reset_gui_buttons()
                self.progress_bar['value'] = 100 # Ensure progress bar is full
                self.progress_label['text'] = "Progress: Hunt Complete!"
            elif isinstance(item, str) and item.startswith("Error"):
                self.results_text.config(state="normal")
                self.results_text.insert(tk.END, f"\n{item}\n")
                self.results_text.config(state="disabled")
                messagebox.showerror("Hunt Error", item)
                self._reset_gui_buttons()
            elif isinstance(item, tuple) and item[0] == 'result':
                result: StructureResult = item[1]
                x_info = f"X:{result.x_interval}/{result.x_score:.2f}" if result.is_periodic_x else "X:N/A"
                z_info = f"Z:{result.z_interval}/{result.z_score:.2f}" if result.is_periodic_z else "Z:N/A"
                coords_sample = ", ".join([f"({c[0]},{c[1]})" for c in result.positions[:4]])
                if len(result.positions) > 4:
                    coords_sample += ",..."

                display_text = f"Seed: {result.seed} | Struct: {result.structure_type} | Count: {result.count} | {x_info} | {z_info} | Coords: {coords_sample}\n"
                
                self.results_text.config(state="normal")
                self.results_text.insert(tk.END, display_text)
                self.results_text.see(tk.END) # Scroll to bottom
                self.results_text.config(state="disabled")

        self.master.after(100, self._check_queues) # Check again after 100ms

    def _reset_gui_buttons(self):
        self.hunt_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.export_json_button.config(state="normal")
        self.export_csv_button.config(state="normal")

    def _validate_inputs(self) -> bool:
        try:
            int(self.radius_entry.get())
            int(self.num_seeds_entry.get())
            int(self.min_structures_entry.get())
            float(self.frequency_threshold_entry.get())
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numbers for Radius, Num Seeds, Min Structures, and Frequency Threshold.")
            return False
        
        if self.struct_var.get() not in STRUCT_IDS:
            messagebox.showerror("Input Error", f"Invalid structure type. Choose from: {', '.join(STRUCT_IDS.keys())}")
            return False
        
        if self.version_var.get() not in VERSION_ENUMS:
            messagebox.showerror("Input Error", f"Invalid Minecraft version. Choose from: {', '.join(VERSION_ENUMS.keys())}")
            return False
        
        return True

    def _export_json_gui(self):
        if not self.found_results:
            messagebox.showinfo("Export", "No results to export.")
            return
        
        filepath = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if filepath:
            try:
                _export_json(self.found_results, filepath)
                messagebox.showinfo("Export Successful", f"Results exported to {filepath}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to export JSON: {e}")

    def _export_csv_gui(self):
        if not self.found_results:
            messagebox.showinfo("Export", "No results to export.")
            return
        
        filepath = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if filepath:
            try:
                _export_csv(self.found_results, filepath)
                messagebox.showinfo("Export Successful", f"Results exported to {filepath}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to export CSV: {e}")

def main_gui():
    root = tk.Tk()
    app = RepeaterFinderGUI(root)
    root.mainloop()

# --- Main Entry Point ---
def main():
    # This will be called by the console script entry point
    # We delegate to main_cli or main_gui based on arguments
    # To correctly handle --gui argument for Tkinter
    if '--gui' in sys.argv:
        main_gui()
    else:
        main_cli()

if __name__ == '__main__':
    import sys
    # When running directly, we still want to respect the --gui flag
    # However, if running directly, argparse will complain if --gui is not last
    # A cleaner approach is to check sys.argv directly before argparse.
    if '--gui' in sys.argv:
        main_gui()
    else:
        main_cli()