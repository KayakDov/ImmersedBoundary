#!/usr/bin/env python3
"""Checks that the grid which program.what_to_do_with_this_file = "find_largest_grid" reports really fits on this computer's GPUs.

usage: check_largest_grid.py CFDSOLVER EXAMPLE.json WORKFOLDER [--no-run]

The script asks the program for the largest grid, then runs three time steps on that grid while it watches the memory in use on every GPU with nvidia-smi,
and says whether the run finished and how much of each GPU it used at most. Set PRECISION=single in the environment to check single precision.
With --no-run only the question is asked. The folder WORKFOLDER is made by the script, and the run's files go into its output_1; delete it afterwards.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_speed_prediction import load  # noqa: E402


def write_file(base, folder, what, grid, name):
    """Writes the file for one question or run, with grid = (x, y, z) when given, and returns its path."""
    config = json.loads(json.dumps(base))
    config["program"] = {"what_to_do_with_this_file": what}
    config["numerics"]["floating_point_precision"] = os.environ.get("PRECISION", "double")
    if grid:
        config["grid_length"] = {"x": grid[0], "y": grid[1], "z": grid[2]}
        config["numerics"]["total_time"] = 3.5 * config["numerics"]["time_step_size"]
        config["numerics"]["stop_early_when_largest_residual_is_below"] = 1e-300
    path = os.path.join(folder, name)
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    return path


def ask(program, path):
    """Returns (the grid the program reports, its words)."""
    result = subprocess.run([program, path], capture_output=True, text=True)
    text = " ".join(result.stdout.split())
    found = re.search(r"a grid of (\d+) x (\d+) x (\d+) intervals", text)
    if result.returncode != 0 or not found:
        raise RuntimeError("find_largest_grid did not give a grid:\n" + result.stdout + result.stderr)
    return tuple(int(part) for part in found.groups()), text


def gpu_memory_in_use():
    """Returns the MiB in use on each GPU, or [] where nvidia-smi cannot say."""
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return [tuple(int(v) for v in line.split(",")) for line in result.stdout.strip().splitlines()] if result.returncode == 0 else []


def run_watched(program, path):
    """Runs the file and returns (return code, the most MiB seen in use on each GPU, total MiB of each GPU, the end of the program's output)."""
    peak, total, stop = {}, {}, threading.Event()

    def watch():
        while not stop.is_set():
            for index, (used, capacity) in enumerate(gpu_memory_in_use()):
                peak[index] = max(peak.get(index, 0), used)
                total[index] = capacity
            time.sleep(0.2)

    watcher = threading.Thread(target=watch)
    watcher.start()
    result = subprocess.run([program, path], capture_output=True, text=True, cwd=os.path.dirname(path))
    stop.set()
    watcher.join()
    return result.returncode, peak, total, (result.stdout + result.stderr)[-1500:]


def main(arguments):
    if len(arguments) < 3:
        print(__doc__)
        return 1
    program, example, folder = (os.path.abspath(argument) for argument in arguments[:3])
    os.makedirs(folder, exist_ok=True)
    base = load(example)
    grid, words = ask(program, write_file(base, folder, "find_largest_grid", None, "ask.json"))
    print(words)
    if "--no-run" in arguments:
        return 0
    print("\nRunning three steps on %d x %d x %d intervals ..." % grid, flush=True)
    status, peak, total, tail = run_watched(program, write_file(base, folder, "run", grid, "largest.json"))
    for index in sorted(peak):
        print("GPU %d: at most %d MiB in use of %d MiB (%.0f%%)" % (index, peak[index], total[index], 100.0 * peak[index] / total[index]))
    print("The run finished." if status == 0 else "The run FAILED (status %d). The end of its output:\n%s" % (status, tail))
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
