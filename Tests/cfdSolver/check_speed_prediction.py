#!/usr/bin/env python3
"""Compares the run time that program.what_to_do_with_this_file = "measure_speed" predicts with the time that the real run takes.

usage: check_speed_prediction.py CFDSOLVER EXAMPLE.json WORKFOLDER CASE [CASE ...]

A CASE is a grid and a length of run, written N:LENGTH. The grid is N x N x N intervals. The length is either a number of time steps (128:500) or the
time that the run should take, a number followed by s, m or h (128:90s, 192:20m): the script then rehearses the run once and takes as many steps as
the rehearsal says fill that time.

For every case the program is given the file twice, once saying "measure_speed" and once saying "run". The prediction is set beside what the run
took, in two ways: the seconds of the time loop, which the run prints itself, against the predicted stepping; and the wall-clock seconds of the whole
program against the predicted total. The prediction leaves out the files that the run writes, so the second figure is longer by their time.
While a run goes, the clock and the temperature of the first GPU are read with nvidia-smi, because a laptop GPU that heats up slows down, and a rehearsal
of ten seconds does not see that.

Each run is started in a folder of its own inside WORKFOLDER, which the script makes, so its files go into that folder's output_1, and each case empties its
folder afterwards. Keep the computer plugged in and awake, and its GPU free of other work, while it runs. Set PRECISION=single in the environment to check single precision.
"""
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

UNITS = {"us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0, "days": 86400.0}
LENGTH_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0}
SECONDS_BETWEEN_GPU_READINGS = 5


def load(path):
    """Reads a configuration file, whose comment lines begin with //."""
    with open(path) as f:
        return json.loads("".join(line for line in f if not line.lstrip().startswith("//")))


def seconds_of(text):
    """Returns the number of seconds in a duration the program wrote, such as '12.3 min'."""
    value, unit = text.split()
    return float(value) * UNITS[unit]


def write_case(base, folder, grid, steps, what, precision):
    """Writes the file of one case, which does `what` on a grid of N x N x N intervals for `steps` steps, and returns its path."""
    config = json.loads(json.dumps(base))
    config["program"] = {"what_to_do_with_this_file": what}
    config["grid_length"] = {"x": grid, "y": grid, "z": grid}
    config["numerics"]["delta_t"] = (steps + 0.5) * config["numerics"]["time_step_size"]
    config["numerics"]["stop_early_when_largest_residual_is_below"] = 1e-300
    config["numerics"]["stop_run_when_maximum_number_of_time_steps_is_reached"] = False
    config["numerics"]["floating_point_precision"] = precision
    path = os.path.join(folder, "case_%d_%d_%s.json" % (grid, steps, what))
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    return path


def run_folder(folder, grid, steps):
    """Returns the folder that the run of a case is started in, which is where the program makes the folder of its files."""
    return os.path.join(folder, "run_%d_%d" % (grid, steps))


def rehearse(program, path):
    """Returns what a file that says "measure_speed" reports, as seconds: the steps, the time of one step, of the setting up, of the stepping and in all."""
    result = subprocess.run([program, path], capture_output=True, text=True)
    text = " ".join(result.stdout.split())
    run = re.search(r"at most (\d+) steps, so about ([\d.]+ \S+) of stepping and ([\d.]+ \S+) of setting up, ([\d.]+ \S+) in all", text)
    step = re.search(r"Stepping: ([\d.]+ \S+) a step", text)
    if result.returncode != 0 or not run or not step:
        raise RuntimeError("measure_speed failed:\n" + result.stdout + result.stderr)
    return {"steps": int(run.group(1)), "step": seconds_of(step.group(1)), "stepping": seconds_of(run.group(2)),
            "setup": seconds_of(run.group(3)), "total": seconds_of(run.group(4))}


def steps_for(program, base, folder, grid, length, precision):
    """Returns the number of steps of a case: the number the length gives, or the number that the rehearsal says fill the time it gives."""
    if length[-1].isdigit():
        return int(length)
    seconds = float(length[:-1]) * LENGTH_UNITS[length[-1]]
    first = rehearse(program, write_case(base, folder, grid, 10, "measure_speed", precision))
    return max(1, round((seconds - first["setup"]) / first["step"]))


def gpu_reading():
    """Returns (SM clock in MHz, temperature in degrees C) of the first GPU, or None where nvidia-smi cannot say."""
    try:
        result = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True)
        return tuple(int(value) for value in result.stdout.split(",")) if result.returncode == 0 else None
    except (OSError, ValueError):
        return None


def sample_gpu(samples, stop):
    """Adds a reading of the GPU to samples every few seconds, until stop is set."""
    while not stop.is_set():
        reading = gpu_reading()
        if reading:
            samples.append(reading)
        stop.wait(SECONDS_BETWEEN_GPU_READINGS)


def gpu_summary(samples):
    """Returns a sentence about the clock and the temperature of the GPU while a run went, or "" if there were no readings."""
    if not samples:
        return ""
    clocks = [clock for clock, _ in samples]
    return "GPU 0 clock: %d MHz at the first reading, %d at the median, %d at the lowest; hottest %d C." % (
        clocks[0], statistics.median(clocks), min(clocks), max(temperature for _, temperature in samples))


def run_watched(program, path, where):
    """Runs a file in the folder `where` and returns (the wall-clock seconds it took, what it printed, the readings of the GPU while it went)."""
    samples, stop = [], threading.Event()
    watcher = threading.Thread(target=sample_gpu, args=(samples, stop))
    watcher.start()
    start = time.monotonic()
    result = subprocess.run([program, path], capture_output=True, text=True, cwd=where)
    seconds = time.monotonic() - start
    stop.set()
    watcher.join()
    if result.returncode != 0:
        raise RuntimeError("the run failed:\n" + result.stdout[-2000:] + result.stderr)
    return seconds, result.stdout, samples


def loop_seconds(output):
    """Returns the seconds of the time loop that a run printed, or None."""
    found = re.search(r"Time integration lasted\s+([-+\d.EeDd]+)\s+seconds", output)
    return float(found.group(1).replace("D", "E").replace("d", "e")) if found else None


def ratio(actual, predicted):
    """Returns actual / predicted as text, or n/a where there is no actual figure."""
    return "n/a" if actual is None else "%.3f" % (actual / predicted)


def run_case(program, base, folder, grid, length, precision):
    """Rehearses and runs one case, prints its line of the table and the state of the GPU, and returns nothing."""
    steps = steps_for(program, base, folder, grid, length, precision)
    guess = rehearse(program, write_case(base, folder, grid, steps, "measure_speed", precision))
    where = run_folder(folder, grid, steps)
    os.makedirs(where, exist_ok=True)
    seconds, output, samples = run_watched(program, write_case(base, folder, grid, steps, "run", precision), where)
    shutil.rmtree(where, ignore_errors=True)
    loop = loop_seconds(output)
    print("%-5d %-7d %10.1f %10.1f %10s %10.1f %10s %10s" % (grid, guess["steps"], guess["stepping"], guess["total"], "n/a" if loop is None else "%.1f" % loop,
                                                          seconds, ratio(loop, guess["stepping"]), ratio(seconds, guess["total"])), flush=True)
    print("      " + gpu_summary(samples), flush=True)


def print_header():
    """Prints the head of the table and what its columns are."""
    print("A ratio above 1 means that the run took longer than the program predicted.\n")
    print("%-5s %-7s %10s %10s %10s %10s %10s %10s" % ("", "", "predicted", "predicted", "actual", "actual", "loop /", "all /"))
    print("%-5s %-7s %10s %10s %10s %10s %10s %10s" % ("grid", "steps", "stepping", "all", "loop", "all", "stepping", "all"))
    print("(seconds; loop is the time loop that the run prints itself, all is the program from start to finish with the files it writes)", flush=True)


def main(arguments):
    """Runs the cases that the arguments name and returns the status for the shell."""
    if len(arguments) < 4:
        print(__doc__)
        return 1
    program, example, folder = (os.path.abspath(argument) for argument in arguments[:3])
    precision = os.environ.get("PRECISION", "double")
    base = load(example)
    os.makedirs(folder, exist_ok=True)
    print_header()
    try:
        for case in arguments[3:]:
            grid, length = case.split(":")
            run_case(program, base, folder, int(grid), length, precision)
    except RuntimeError as problem:
        print(problem)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
