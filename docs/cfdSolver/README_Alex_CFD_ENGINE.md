# cfdSolver

The GPU version of your three-dimensional convection solver. You describe an experiment in one JSON file, run it by name, and read
the results. You never need to touch the C++ or CUDA.

## 1. Compile (once)

You need an NVIDIA GPU with its driver, the CUDA toolkit, CMake 3.24 or newer, and C and C++ compilers. The first build downloads
GoogleTest, so it needs network access. From the project folder (the one holding `CMakeLists.txt`):

```sh
cmake -S . -B build
cmake --build build --config Release
```

The program is then `build/cfdSolver`.

## 2. Run

From the project folder, give the program the name of a JSON file and nothing else:

```sh
build/cfdSolver my_run.json
```

Every run writes its files into a new folder of its own in the folder you run from: `output_1` for the first run, then `output_2`, and so
on. The folder also holds a copy of the JSON file that started the run, so it always shows how its results were made. A run that cannot
begin, because of a mistake in the file or a GPU the computer lacks, leaves no folder behind. A relative path in a file is relative to the
folder you run from.

### Before a long run

Set `program.what_to_do_with_this_file`, the first setting in the file, to each of these in turn, run the file, and set it back to
`"run"`, which runs the experiment. Neither writes anything.

- `"check_settings"` lists every mistake in the file at once, with the closest valid name for a misspelling. A file without mistakes is listed
  setting by setting with its value, and the list goes on with what the run will need:
  - **The memory of each GPU**, in the run's precision, beside how much that GPU has free now and whether the run fits. It counts the
    fields, the matrices of the solvers, the mesh and, with time averaging on, the accumulators. CUDA keeps a few hundred MiB on each GPU
    for itself, which the program does not count, so when the report says a run fits with little to spare, leave room. A GPU that the file
    names and this computer lacks is reported as one that cannot be checked here.
  - **The computer's memory**: the most the run holds at one moment, which is when a checkpoint is written.
  - **The disk space**: every file the run writes, with its size. Files whose length is fixed have their exact size; the text files that
    grow by a line at a time (`Serie.dat`, `History.dat`, `Conv.out` and `Cpu.dat`) are given as an upper bound, marked "up to".

  A file without mistakes is also timed, on this computer, and the report ends with how long the run will take. The program builds the run as
  a run would, takes 3 steps to warm up, times from 3 to 20 steps (it stops once 10 seconds have been spent), multiplies the mean time of a
  step by the number of steps the file asks for, which is `numerics.total_time` divided by `numerics.time_step_size`, give or take a step, and
  adds the time of setting up. Writing the files, printing and the conservation checks are not in the time. A run can end sooner if
  `numerics.stop_early_when_largest_residual_is_below` is set. Where this computer cannot take the steps (it lacks a GPU that the file names, or a GPU
  with room for the run), the report says "Not timed" and why instead, and is no error: the rest of the report still holds.
- `"find_largest_grid"` says the largest grid that the free memory of the GPUs holds, as a number of elements and as a grid.

A file that gives the settings `lyapunov_exponents.*`, which are described below, measures the Lyapunov exponents in place of a run. For such a
file `"check_settings"` says what the measurement will need and how long it will take, in place of what a run needs and takes.

### While it runs

The screen shows, every `numerics.print_every_n_steps` steps:

```text
  Istp=  1000   Time Step=     0.0001   Time=            0.1   End Time=            0.1
  RNSx= ...  RNSy= ...  RNSz= ...  RTmpr= ...  RDP= ...
```

Istp is the step count of this run. The residuals are explained under `numerics.stop_early_when_largest_residual_is_below` (RNSx, RNSy,
RNSz and RTmpr) and `numerics.include_pressure_correction_residual_in_stop_test` (RDP). The run ends with the Nusselt number, the
midplane Nusselt number, the kinetic energy, the same two numbers for the flow averaged along y (2D), and MaxPsi_average, the largest
magnitude of the y-averaged stream function.

### What it writes

All of it goes into the run's folder, `output_1` and so on:

| File | Contents |
|---|---|
| The JSON file you ran | A copy of it, under its own name, exactly as it was when the run started. |
| `Conv.out` | The log of the run: the mesh, every progress report and the closing numbers. |
| `Serie.dat` | One line per step: time, kinetic energy, Nusselt number. |
| `History.dat` | One line per step: time, then the z velocity and temperature deviation at the probe cell (`history_probe_position.*`). |
| `History_extra_1.dat`, `History_extra_2.dat`, and so on | One for each extra probe that `history_probe_extra_positions.x` and its y and z twins give, in the form of `History.dat`. None unless the lists are filled in. |
| `checkpoint.cfdc` | The flow at the end, to continue from. `Conv.ddd` beside it is the same flow in the original's format. |
| `Psi_Yaverage.dat`, `Tmpr_Yaverage.dat` | The stream function and the temperature averaged along y (Tecplot text). |
| `Tmpr.dat`, `Vx.dat`, `Vy.dat`, `Vz.dat`, `Pres.dat`, `Potential.dat` | Tecplot snapshots of the final fields, if `output.write_tecplot_field_snapshots_at_end_of_run` is true. With `physics.hartmann` at 0 there is no magnetic field, so no step solves the electric potential, which shortens every step, and `Potential.dat` holds zeros. |
| `Tmpr_av.dat`, `Vx_av.dat`, `Vy_av.dat`, `Vz_av.dat`, `Amplitudes.dat` | The time averages and the Fourier amplitudes, with time averaging on. |

Other files may appear and be empty, as in the original. A checkpoint is written every
`restart.write_checkpoint_every_this_many_time_steps` steps and at the end. Ctrl-C writes none, so continue from the last one written, as
`restart.resume_from_this_restart_file` describes. The resumed run's `Serie.dat`, `History.dat` and `Conv.out` start again.

### Choosing the starting values

A run that starts fresh gives each of its five fields, the temperature deviation, the pressure and the three velocity components, a value from the `initial` section. Each setting is a number, which every cell takes, or the name of a text file in quotes, which gives every cell its own value:

```json
"initial": {
  "temperature_deviation": "my_temperature.txt",
  "pressure": 1e-06,
  "velocity": { "x": 1e-05, "y": 1e-06, "z": "my_z_velocity.txt" }
}
```

A file holds the values of its field, one for each cell inside the walls, with x running fastest, then y, then z, and `#` starting a comment. The section `initial` in section 5 says how many values each field needs and where they sit, and `"check_settings"` (see "Before a long run") reads each file and reports a wrong count at once. Three examples, written for a tiny grid of 2 x 1 x 1 intervals and explained line by line, are in `docs/cfdSolver/exampleStartingValues`:

- `docs/cfdSolver/exampleStartingValues/temperature_deviation_for_2x1x1.txt` gives the temperature deviation, and holds a short script that writes such a file for a grid of any size.
- `docs/cfdSolver/exampleStartingValues/x_velocity_for_2x1x1.txt` gives the x velocity, which has one value fewer along x than the temperature has.
- `docs/cfdSolver/exampleStartingValues/every_field_for_2x1x1.txt` holds all five fields in sections, so that every setting can name the one file.

A field can also be drawn at random, by a text in quotes: `"uniform(low, high)"` gives every cell a value of its own from that range, each value as likely as any other, and `"gaussian(mean, standard_deviation)"` gives every cell a value of its own from the bell curve around the mean. A run that draws any field must give `initial.random_seed`, a whole number of at least 0: the same seed gives the same start in every run of the same build, however the fields are placed on the GPUs, and another seed gives another start, which is how one flow is started from several different starts. A number, a file and a random start can be mixed, field by field, and Conv.out says which fields were drawn and with which seed. To start one flow from several seeds in one go, see "Several runs from different starts".

```json
"initial": {
  "temperature_deviation": "gaussian(0, 1e-05)",
  "pressure": "uniform(-1e-06, 1e-06)",
  "velocity": { "x": 1e-05, "y": 1e-06, "z": 1e-06 },
  "random_seed": 12345
}
```

Files written for earlier versions of the program, which kept the starting values in two sections called initial_conditions and initial_velocity_everywhere, and named a file of sections in the setting read_initial_fields_from_this_file, still load and mean what they always meant: the program renames those settings before it reads the file. A file that gives a field both the old way and the new way is refused, and the message names both settings.

Files that gave the run settings the way of earlier versions load the same way and mean what they meant. program.number_of_runs becomes the number in brackets after the action, as in `run(8)`. program.gpu_of_each_run_at_the_same_time and lyapunov_exponents.gpu_of_each_engine become `program.use_gpus`, and the settings that place fields go with them, which did nothing beside either list. A switch with a number beside it, output.write_serie_dat_and_history_dat and diagnostics.print_conservation_checks_to_terminal, becomes the one setting that is `false` or the number. A file of that kind that measures the Lyapunov exponents is read with the settings that write or print switched off, as the earlier versions ignored them. A file that gives an earlier setting and the setting that took its place is refused, and the message names both.

### Measuring the Lyapunov exponents and the attractor dimension

To find the largest Lyapunov exponents of the flow, and the Kaplan-Yorke dimension that they imply, give the four settings `lyapunov_exponents.*`,
which are `null` until you do. A file that gives all four measures the exponents, in place of a run, and a file that gives none of them is a run, as
before. A file that gives some and not all of them is refused, and the message names the ones that are missing. How long the measurement is comes from
`numerics.total_time`, the simulated time of all its intervals together. A first try, too short to read but long enough to show that the file works, is
5 intervals of 50 steps, which are 250 steps of the default `numerics.time_step_size`:

```json
"numerics": { "total_time": 0.025 },
"lyapunov_exponents": {
  "number_of_exponents_to_find": 1,
  "time_steps_per_interval": 50,
  "perturbation_length": 1e-6,
  "warm_up_time_steps_before_measuring": 0
}
```

The program starts from the flow that a run of the file would start from, which is the restart file if
`restart.resume_from_this_restart_file` names one. It steps that flow together with one perturbed copy of it for each exponent, and at the
end of every interval makes the perturbations orthonormal again. The pressure is only defined up to a constant, which no step changes, so the mean of the pressure is taken out of every
perturbation first: it would otherwise count as an exponent of zero that the flow does not have. An exponent is the average growth rate of its perturbation, per unit of
simulated time. The solver of the measurement has every field on one GPU, as in the one-GPU file of section 3; to use several GPUs, give
`program.use_gpus`, as the next section describes. Nothing of the run is written, and nothing is printed until the measurement is done, so leave out the settings that write or print, or give them as `false`: a file that measures and switches one on is refused, unless it was written for an earlier version, which ignored them: that file is read with them off. The one file that a measurement may write is its progress, which `output.write_lyapunov_progress_every_this_many_intervals` asks for, as the end of this section describes.

With `"run"` the program makes the measurement. Before a long measurement set `program.what_to_do_with_this_file` to `"check_settings"` to see what it
will need and how long it will take, and then back to `"run"`. A file written for an earlier version, which said
`"measure_lyapunov_exponents"`, still works: the program reads that value as `"run"`.

- **Time.** The solver takes `lyapunov_exponents.warm_up_time_steps_before_measuring` steps, and then `lyapunov_exponents.number_of_exponents_to_find`
  plus one, times the intervals, times `lyapunov_exponents.time_steps_per_interval`. The intervals are `numerics.total_time` divided by the time of
  one, which is `lyapunov_exponents.time_steps_per_interval` times `numerics.time_step_size`, and they must come to a whole number: a file whose total time does not is
  refused, and the message names the nearest total times that do. The program says how many in
  its first line, and "check_settings" says it before anything is run, and times a few steps of the measurement to say how long all of it takes.
- **Memory.** A state is the nine arrays of a checkpoint: about 31 million numbers on a 150 x 150 x 150 grid, 247 MB in double precision. The
  measurement keeps two states, and two more for each exponent, on the GPU beside the solver's own memory: 1.5 GB for two exponents on that grid.
  "check_settings" counts them with the rest of what the GPU holds.
- **The warm-up** brings the flow to the part of the attractor that the exponents are wanted for. A flow that does not start there needs a
  long one, or a restart file from the end of an earlier run. Its first steps may be taken in single precision, which is faster, if the file gives
  `lyapunov_exponents.warm_up_time_steps_taken_in_single_precision`; it is `false` unless the file says otherwise.
- **The intervals** should be many: the first carries a one-time transient, and the exponents of a run of a few are not to be read. An
  interval should be short enough that the perturbations are still small when it ends.
- **Ending early.** Give `numerics.stop_early_when_largest_residual_is_below`, which a measurement reads as how little its latest estimates may differ by, with
  `lyapunov_exponents.compare_estimates_every_this_many_intervals` and `lyapunov_exponents.number_of_estimates_compared`, and the measurement ends at the first look
  at which the latest estimates of every exponent differ by less than that. `numerics.total_time` is then the most it takes. A file that gives none of the three takes every interval, and one that gives some is refused. The report marks an
  exponent that had not settled.
- **The perturbation length** is about 1e-6 in double precision. In single precision it must be far larger, because 1e-6 over the 31 million numbers of the state is too small for a
  single-precision number to hold: measure a few intervals at several lengths, and take one where the exponents stop changing.

It prints the run, one line for each exponent with their sum, and the dimension:

```text
Lyapunov exponents of the flow in my_run.json
  State: ... numbers per point, in double precision, on a grid of ... x ... x ... intervals
  Run: ... intervals of ... steps of ... = ... time units, after ... warm-up steps; perturbations of length ...
  lambda 1 = ...
  lambda 2 = ...
  Sum of the exponents = ...
  Kaplan-Yorke dimension = ...
```

The exponents come largest first once the run is long enough, and the report says when they have not settled: use more intervals. A negative
largest exponent means that perturbations die out, as they do when the flow settles to a steady state; a short run, or one that starts off the
attractor, shows this too. The dimension is k + (lambda 1 + ... + lambda k) / |lambda k+1|, where k is the largest number of exponents, taken
largest first, whose sum is not negative. If the sum of all the exponents found is still not negative, the exponent to divide by was not found:
the dimension is then only a lower bound, printed with `>=`, and the report says to ask for more of them.

**Reading it while it goes.** A long measurement prints nothing until it is done. With `output.write_lyapunov_progress_every_this_many_intervals` set to a number, say `10`,
each measurement goes into a folder of its own, `output_1`, `output_2` and so on, with a copy of the file, and writes `Lyapunov.dat` there, a line at a time, which can be read while the
measurement goes, for example with `tail -n 3 output_*/Lyapunov.dat`. The warm-up comes first and takes most of a long measurement: its lines (stage `warm_up`) say how far the flow has got.
The lines of the measurement (stage `measuring`) hold the exponents and the dimension that the intervals so far give, which move a good deal at first and settle as the intervals add up,
and the last line (stage `done`) holds what the program prints when it is done. A measurement that is stopped leaves the file as far as it got, and does not resume from it. `false` writes nothing and makes no folder.

### Measuring on several GPUs

A measurement follows `lyapunov_exponents.number_of_exponents_to_find` plus one paths: the flow, and a perturbed copy of it for each exponent. To use
every GPU of a computer, list them in `program.use_gpus`. Each GPU in the list holds an engine, which is a complete solver with
every field on that GPU, so a file that gives the list leaves out the `gpu.*` settings that place fields, and is refused if it gives them. The engines take the paths in turn and step them at
the same time. At the end of every interval the paths are gathered on the first GPU of the list, made orthonormal again and sent back, which takes
little beside the steps of an interval.

```json
"program": { "use_gpus": [0, 1] },
"numerics": { "total_time": 10.0 },
"lyapunov_exponents": {
  "number_of_exponents_to_find": 5,
  "time_steps_per_interval": 500,
  "perturbation_length": 1e-6,
  "warm_up_time_steps_before_measuring": 20000
}
```

- **The list.** `[0, 1]` is for a computer with two GPUs, and a longer list for more. A file that leaves the setting out, or gives `null`, measures with one
  solver on the GPU that the `gpu.*` settings name. For one measurement the list shares its paths between the GPUs. For one run that measures nothing it is refused, because there is nothing to share.
- **Even sharing.** The measurement is quickest when the paths divide evenly between the engines: 5 exponents are 6 paths, 3 for each of two engines. With 4
  exponents there are 5 paths, and one engine waits for the other during the last of them. "check_settings" says so. A list with more engines than paths is refused.
- **The warm-up** is one path, so the first engine takes it alone while the others wait.
- **Memory.** Every engine holds a whole solver, so the grid must fit on one GPU. The first GPU of the list also holds the states of the measurement, and each
  other engine one state to step a path in. "check_settings" counts both beside the solver's memory, GPU by GPU, and says what to change when one does not fit.
- **The result** is the one that a single solver gives, to rounding: the engines step the same paths with the same solver, only on other GPUs. The report says how many engines there were and where.
- **Time.** "check_settings" times steps of the first engine and takes the other engines to be as fast. It does not time the copies of the paths between the GPUs, which are two for each path of another engine at every interval.
- **Trying it on one GPU.** `[0, 0]` puts two engines on GPU 0. It shows that the option works on a computer with one GPU, and it is slower than leaving the setting out, because the two solvers share the GPU.
- **Several measurements.** With `run(8)` the list gives each GPU a measurement of its own instead, which is quicker when there are as many runs as GPUs. See "Making the runs at the same time on several GPUs".

### Several runs from different starts

To start one flow from several different starts, write the number of runs in brackets after the action, as in `"run(10)"`. The runs are made one after the other, or at the same time on several GPUs (see below), and run n draws its random starting values with the seed `initial.random_seed` plus n - 1: ten runs with the seed 100 use the seeds 100 to 109. The first run draws as a file of one run with that seed does, and `"run"` with no brackets makes one run, as before.

```json
"program": { "what_to_do_with_this_file": "run(10)" },
"initial": {
  "temperature_deviation": "gaussian(0, 1e-05)",
  "random_seed": 100
}
```

- `"run"` makes every run in a new folder of its own, `output_5`, `output_6` and so on, each with a copy of the file. Conv.out says which run it is and which seed it drew with, and the program lists the runs, their seeds and their folders when the last one is done.
- A file that gives the settings `lyapunov_exponents.*` measures once for each run, instead of making the runs: it prints the report of each, and then one table of them all with the mean and the deviation of every column. The deviation divides by the number of runs. Nothing is written, unless `output.write_lyapunov_progress_every_this_many_intervals` asks for the progress of each run: then every run has its folder `output_<n>` and its own `Lyapunov.dat` in it, which can be read while the runs go.
- `"check_settings(10)"` takes the number in the same way, and counts the runs: the steps and the time, and the disk space of every run's folder. `"find_largest_grid"` takes none.
- The seed is needed only when some starting value is random. When none is, every run starts from the same state, `initial.random_seed` may be left out, and the program says so.
- The last seed, `initial.random_seed` plus the number of runs minus 1, must not exceed 2147483647. A file whose last seed does is refused.

The table of the Lyapunov runs has one row for each run, and a column for the dimension and one for each exponent:

```text
Lyapunov exponents of the flow in my_run.json, from 3 runs, per unit of simulated time
  The file asks for 3 runs, one after the other (program.what_to_do_with_this_file): ...

  run           dimension    lambda 1    lambda 2    lambda 3
  1                   ...         ...         ...         ...
  2                   ...         ...         ...         ...
  3                   ...         ...         ...         ...
  mean                ...         ...         ...         ...
  deviation           ...         ...         ...         ...
```

The spread between the runs is the effect of the starts and of the finite length of each run together. The program does not yet estimate the second. Longer runs (a larger `numerics.total_time`) shrink it and leave the first, so a spread that stays when the runs are made longer is due to the starts.

### Running at many values of the constants

`physics.grashof`, `physics.prandtl` and `physics.hartmann` may each be given as a range in place of a number. A range is a recipe for a list of numbers, written as text, in quotes, as `"range(start, stop, step)"`:

```json
"physics": {
  "aspect_ratio": 1.0,
  "width_ratio": 1.0,
  "grashof": "range(1000000, 4000000, 1000000)",
  "prandtl": 0.054,
  "hartmann": "range(100, 301, 100)"
}
```

The list begins at the **start**, adds the **step** to get each next number, and ends before the next number would reach the **stop**. The stop itself is never in the list. All three numbers are needed.

| Written | The numbers | Why |
|---|---|---|
| `range(1, 10, 2)` | 1, 3, 5, 7, 9 | It starts at 1 and adds 2. The next number, 11, is past the stop, 10. |
| `range(0.5, 2, 0.5)` | 0.5, 1, 1.5 | The stop, 2, is not one of the numbers. |
| `range(5, 0, -2)` | 5, 3, 1 | A negative step counts down, and the stop is then below the start. |
| `range(100, 401, 100)` | 100, 200, 300, 400 | To end at 400, give a stop a little above it. |
| `range(1, 10)` | refused | The step is needed. `range(1, 10, 1)` counts by one. |

The program makes its runs at every number of a range. A constant that is one number keeps that number everywhere. When several constants are ranges, the runs are made at every combination of their numbers, which is a loop inside a loop. With all three as ranges it is a triple loop: `physics.grashof` is the outermost loop and changes the slowest, and `physics.hartmann` is the innermost and changes at every point.

```text
for each grashof in its range
    for each prandtl in its range
        for each hartmann in its range
            make the runs at this point
```

The number of points is the product of the three counts. With grashof `"range(1, 10, 2)"` (5 numbers), prandtl `"range(0.01, 0.04, 0.01)"` (3 numbers: 0.01, 0.02 and 0.03) and hartmann `"range(100, 400, 100)"` (3 numbers: 100, 200 and 300) there are 5 x 3 x 3 = 45 points. The first four and the last are:

| Point | grashof | prandtl | hartmann |
|---|---|---|---|
| 1 | 1 | 0.01 | 100 |
| 2 | 1 | 0.01 | 200 |
| 3 | 1 | 0.01 | 300 |
| 4 | 1 | 0.02 | 100 |
| ... | | | |
| 45 | 9 | 0.03 | 300 |

- **Runs at each point.** The number in the brackets of `program.what_to_do_with_this_file` is the number of runs at each point, each from a start of its own as in the section above, and every point draws the same starts, so points differ only in their constants. The runs are numbered point by point. With the file above and `"run(4)"` there are 9 points and 36 runs, and run 7 is the third start at point 2. Conv.out and the terminal say so: "Run 7 of 36 (point 2 of 9, start 3 of 4)".
- **Folders.** `"run"` makes a folder for every run, as for several runs, and the list that ends the output gives the constants of each.
- **Measuring.** A file that gives the settings `lyapunov_exponents.*` measures at every point. Its table has a column for each constant that is a range, the runs of each point, and under them the mean and the deviation over those runs, the deviation dividing by their number. A file that makes one run at each point has no mean or deviation.
- **Counting.** `"check_settings"` counts every run of every point, in steps, time and disk space.
- **What is allowed.** Every number of a range must be one that the setting allows: `physics.grashof` must be above 0, for example. A range that has no number, such as `range(5, 1, 2)`, is refused, and so are ranges that make more than 2147483647 runs together. The shape of the cavity, `physics.aspect_ratio` and `physics.width_ratio`, is always one number, because the mesh and the history probes depend on it.

With two points of grashof, two of hartmann and two runs at each, the table of a measurement is:

```text
Lyapunov exponents of the flow in my_run.json, from 8 runs, per unit of simulated time
  The file asks for 8 runs, 2 at each of the 4 points of the ranges, one after the other
  (program.what_to_do_with_this_file), over physics.grashof (2 values: 1000, 2000) and physics.hartmann (2
  values: 100, 200): at each point, start n draws its random starting values with the seed
  initial.random_seed + n - 1, which is 100 for the first start and 101 for the last.

  run             grashof    hartmann   dimension    lambda 1    lambda 2    lambda 3
  1                  1000         100         ...         ...         ...         ...
  2                  1000         100         ...         ...         ...         ...
  mean               1000         100         ...         ...         ...         ...
  deviation          1000         100         ...         ...         ...         ...
  3                  1000         200         ...         ...         ...         ...
  ...
  The columns before the dimension give the constants of the point. The mean and the deviation under
  the runs of a point are over those runs, and the deviation divides by the number of them.
```

### Making the runs at the same time on several GPUs

The runs are independent of each other, so the quickest way to use several GPUs is one run on each. List the GPUs in `program.use_gpus`:

```json
"program": {
  "what_to_do_with_this_file": "run(4)",
  "use_gpus": [0, 1]
}
```

Each GPU in the list makes one run at a time, a complete solver with every field on that GPU, so the file leaves out the `gpu.*` settings that place fields, and is refused if it gives them. When a GPU has finished a run it takes the next run that has not begun, so no GPU waits while runs are left. A file that leaves the setting out, or gives `null`, makes the runs one after the other, as before. It works for plain runs and for measurements of the Lyapunov exponents, and for the points of ranges as well as for the starts at one point.

- **The same results.** A run is the run that it would be one after the other, with the same constants and the same seed, wherever it is made, so the results do not depend on how many GPUs there are.
- **Runs or engines.** For one measurement `program.use_gpus` shares it between the GPUs, as the section above says. For several runs it gives each GPU a run or a measurement of its own, which is quicker when there are at least as many runs as GPUs, because the GPUs never wait for each other.
- **What is printed.** The report of a measurement is printed when its run ends, so reports come in the order in which the runs finish, each naming its run. The table at the end is in the order of the runs. With `"run"`, the lines that the runs print as they go are mixed, the Conv.out of each run is its own, the folders follow the numbers of the runs (run 7 is in `output_7` in a folder that had none before, whichever run began first), and the list that ends the output says which run is in which.
- **Memory.** Every run holds a whole solver on its GPU, and for a measurement its states, so the grid must fit on one GPU, and a GPU that is listed twice holds two. `"check_settings"` counts GPU by GPU, and counts the computer's memory for as many runs as the list has.
- **Trying it on one GPU.** `[0, 0]` makes two runs at the same time on GPU 0. It shows that the option works on a computer with one GPU, and it is no quicker than one run at a time unless the grid is too small to keep the GPU busy.
- **A failure.** The runs that have begun finish, no new run begins, and the message names the first run, in the order of the runs, that failed.

### If something goes wrong

`Config error:` means the file has a mistake and the run did not start; the message lists all of them, as `"check_settings"` does.
`Simulation error:` comes from the run itself.

| What you see | What to do |
|---|---|
| `The configuration puts fields on GPU 1 (...), and this computer has 1 GPU, numbered 0.` | Run a file for one GPU, such as `default_config_one_gpu_machine.json`, or set `gpu_index_that_holds_and_solves_this_field` of each field the message names to a GPU the machine has, such as 0. `nvidia-smi -L` lists the GPUs. |
| `The file gives ... of the lyapunov_exponents settings but null for ...` | A measurement needs all four `lyapunov_exponents.*` settings. Give each of them a number, or set the ones you gave back to `null`, which makes the file a run. |
| `The file gives numerics.stop_early_when_largest_residual_is_below but not ...` | A measurement ends early only if the file gives all three of that setting and the two that compare estimates, and takes every interval if it gives none of them. Give the others, or set the one you gave to `false`: the example files give it as `1e-06`, which is for a run. |
| `numerics.total_time is ..., which is ... intervals of ...` | A measurement takes a whole number of intervals, and `numerics.total_time` is the time of all of them. Give one of the total times that the message names, or change `lyapunov_exponents.time_steps_per_interval`. |
| `"lyapunov_exponents.number_of_intervals" is no longer a setting.` | A file written for an earlier version. Give `numerics.total_time` as the number of intervals times `lyapunov_exponents.time_steps_per_interval` times `numerics.time_step_size`. The setting that gave a measurement its own tolerance for the estimates is gone too: `numerics.stop_early_when_largest_residual_is_below` takes its place. |
| `... measures the Lyapunov exponents, which needs every field on one GPU ...` | Put every field on the same GPU, as the one-GPU file of section 3 does, or give `program.use_gpus` the GPUs to measure on, a complete solver on each, or set the four `lyapunov_exponents.*` settings to `null` to run the flow on several GPUs. |
| `The file gives program.use_gpus, ... but it asks for one run that does not measure the exponents.` | One run that measures nothing has nothing to share between GPUs. Ask for several runs, as in `"run(8)"`, or give the four `lyapunov_exponents.*` settings, or set `program.use_gpus` to `null`. |
| `The file gives program.use_gpus, ... and also gives gpu.temperature.gpu_index_that_holds_and_solves_this_field, ...` | A file that lists the GPUs to use puts a complete solver on each, so it places no field. Delete the `gpu_index_that_holds_and_solves_this_field` settings that the message names. |
| `program.use_gpus lists 4 GPUs for the engines of the measurement, but a measurement of 2 exponents has 3 paths ...` | An engine that has no path does nothing and holds a solver's memory. List at most as many GPUs as the message says, or ask for more exponents. |
| `... writes nothing and prints nothing while it goes, but the file switches on ...` | A measurement has no use for the settings that the message names. Delete them from the file, or give them as `false`. |
| `The configuration puts engines on GPU 3 (engine 2), and this computer has 2 GPUs, numbered 0 to 1. ...` | Set `program.use_gpus` to GPUs that this computer has. `nvidia-smi -L` lists them. |
| `... "measure_lyapunov_exponents", which needs ...` | The file says the value of earlier versions and gives none of the settings `lyapunov_exponents.*`. Give each of the four a number, or set `program.what_to_do_with_this_file` to `"run"`. |
| `physics.grashof: range(start, stop, step) takes three numbers, but "range(1, 10)" gives 2.` | A range needs a start, a stop and a step. Write `range(1, 10, 1)` to count by one. |
| `... range(10, 1, 2) has no values: it counts up from 10 and 1 is below it; ...` | The step leads away from the stop, so there is no number. Give a negative step to count down, or put the start below the stop. |
| `physics.grashof, the first number of range(0, 3, 1), must be greater than 0 ...` | Every number of a range must be one that the setting allows. Move the start or the stop. |
| `The ranges ... make more runs than the program can count ...` | The points of the ranges, with the runs at each, are more than 2147483647. Give the ranges fewer numbers, or a smaller number of runs in the brackets of `program.what_to_do_with_this_file`. |
| `program.what_to_do_with_this_file = "run(0)": the number of runs in the brackets, "0", must be a whole number of at least 1.` | Write a whole number of at least 1 in the brackets, as in `"run(8)"`. |
| `The configuration puts runs on GPU 3 (run worker 2), and this computer has 2 GPUs, numbered 0 to 1. ...` | Set `program.use_gpus` to GPUs that this computer has. `nvidia-smi -L` lists them. |
| `output.write_serie_dat_and_history_dat_every_this_many_time_steps must be false, or a whole number that is at least 1, but the file gives true.` | A setting that is `false` or a number takes `false` to switch it off, or the number of steps between one time and the next. `0` means the same as `false`. Not `true`. |
| `... run 3 of 10 failed: ...` | The run that the message names stopped the program. The runs before it are done and keep their folders, and the runs after it were not made. What follows the colon is what went wrong with that run, as it would for a file of one run. |
| `Simulation error: ...` with the word memory | The grid does not fit the GPU. Use the two-GPU file of section 3, `numerics.floating_point_precision` "single", or a smaller grid; "check_settings" says beforehand how much each GPU needs, and "find_largest_grid" what fits. |
| `restart: ... was written for a 8x8x8 grid, but this run's grid is ...` | Use the grid of the file, or set `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` to true. |
| A run ends after very few steps | The residuals fell below the stopping value, as usual when resuming from a settled flow. Set `numerics.stop_early_when_largest_residual_is_below` to `false`. |
| Nothing is printed for a long time | On a large grid 1000 steps take minutes; "check_settings" says how long, and `nvidia-smi` shows the GPUs working. |

If a message is not here, send Dov `Conv.out`, your JSON file and the message. If something you want to change is not in the file,
that is a missing setting: tell him rather than editing the code.

## 3. The JSON files that already exist

`docs/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json` and `docs/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json`
are complete files, for a computer with one GPU and for one with two, with every setting written out and explained line by line. Each
runs as it is: a 100 x 100 x 100 case with the numbers of the Conv.dat that shipped with the original, which takes about a minute with
the one-GPU file on a laptop GPU. For an experiment of your own, copy one of them and change its values.

They differ only in which GPU holds which field. The one-GPU file has every field on GPU 0. The two-GPU file is the placement that
measured fastest on your two 16 GiB GPUs (GPU 0 the RTX 4080 SUPER, GPU 1 the RTX 4070 Ti SUPER; the measurements are under "GPU
placement" in section 5), and it allows the largest meshes: by "check_settings", not counting a size it calls tight, the largest cube that fits
is 544 in double precision and 704 in single, and 512 x 512 x 512 in double precision needs 11.1 GiB on each GPU. Those two GPUs cannot
read each other's memory, so the program copies between them (`gpu.how_gpus_share_fields`).

Besides the numbers of your Conv.dat (section 4), you will change most `numerics.floating_point_precision` ("double", like the original,
or "single"), `output.write_tecplot_field_snapshots_at_end_of_run` and `output.write_tecplot_field_snapshots_every_this_many_time_steps`
for Tecplot files of the fields, and the six `gpu_index_that_holds_and_solves_this_field` settings, which say which GPU holds each field.

Writing the JSON, for someone used to Fortran:

```text
Fortran                JSON
1.85D7                 1.85e7
1000.                  1000.0
.true.  .false.        true  false
'neumann'              "neumann"          (double quotes only)
! a comment            // a comment
```

A line that begins with `//` is a comment, and so is any entry whose name begins with an underscore. Put a comma after every setting
except the last in its section. The program points at the line of any slip.

## 4. Where each line of the original's Conv.dat went

The original read these lines of Conv.dat, in this order. Each is now a setting.

| Conv.dat | In the JSON |
|---|---|
| `AspRa` | `physics.aspect_ratio` |
| `WidRa` | `physics.width_ratio` |
| `Gr` | `physics.grashof` |
| `Prandtl` | `physics.prandtl` |
| `Hartmann` | `physics.hartmann` |
| `Nx`, `Ny`, `Nz` | `grid_length.x`, `grid_length.y`, `grid_length.z` |
| `EpsCnv` | `numerics.stop_early_when_largest_residual_is_below` |
| `ItMax` | Nothing. The original reads it and never uses it: the number of steps is `numerics.total_time` divided by `numerics.time_step_size`, and a run ends sooner only if the residuals are small. |
| `Htime` | `numerics.time_step_size` |
| `Time` | `numerics.total_time` |
| `Iprint` | `numerics.print_every_n_steps` and `restart.write_checkpoint_every_this_many_time_steps`: two settings for the two jobs of the one number. |
| `Iprint`, when negative | `restart.resume_from_this_restart_file`: a path resumes from that file, and null starts a fresh run, as a positive `Iprint` does. |
| `Icheck` | `diagnostics.print_conservation_checks_to_terminal_every_this_many_time_steps`: 1 where `Icheck` is 0, which checks at every step, and `false` where it is not, the other way round. |
| `Istat` | `temperature.solve_as_stationary_without_time_derivative`. The switch is on where `Istat` is 0, the other way round. |
| `EVD_BCx`, `EVD_BCy`, `EVD_BCz` | `temperature_boundary.x1`, `temperature_boundary.x2`, `temperature_boundary.y1`, `temperature_boundary.y2`, `temperature_boundary.z1`, `temperature_boundary.z2`. "dirichlet" is the original's 0 and "neumann" its 1. The original has one value per axis: give both walls of an axis its value. |
| `EVD_Pot_X`, `EVD_Pot_Y`, `EVD_Pot_Z` | `electric_potential_boundary.x1`, `electric_potential_boundary.x2`, `electric_potential_boundary.y1`, `electric_potential_boundary.y2`, `electric_potential_boundary.z1`, `electric_potential_boundary.z2`. Coded in the same way. |
| `Ncpus` | Nothing: the work is on the GPUs, and the `gpu` section says which one holds each field. |
| `I_Fourier` | `time_averaging.accumulate_time_averages_and_fourier_modes`. The switch is on where `I_Fourier` is 0, the other way round. |
| `N_Fourier` and `Omega(1)` to `Omega(N_Fourier)` | `time_averaging.fourier_angular_frequencies`, a list whose length is `N_Fourier` |

Beyond the lines of Conv.dat:

- The pressure and the potential are determined only up to an additive constant that depends on the solver, so compare them by
  differences.
- Not in the program: the listing Eigenvalues.dat, which the original's EVD_lap_Fi_3D.f90 has in a comment, and a tolerance or an
  iteration limit for the linear solvers, which are direct (an eigendecomposition, or the Thomas algorithm along y where
  `use_thomas_algorithm_instead_of_eigendecomposition_along_y` is on). What the file can trade for memory and time is the grid, the
  precision and `numerics.stop_early_when_largest_residual_is_below`.

## 5. The settings

Every setting of the JSON file is documented below, section by section in the order of the file. A line that you had to comment or
uncomment in the original's source, or a number that you had to change in it and recompile for, is a setting now.

To find a setting, give the program `--explain` and any word. It prints the documentation of every setting whose name or summary
mentions the word, and of every setting that replaces a variable or a file of the original by that name (`Iprint`, `Cpu.dat`). `--list-settings`
lists them all:

```sh
build/cfdSolver --explain restart
build/cfdSolver --explain Iprint
build/cfdSolver --list-settings
```

<!-- Everything below this line is generated by `cfdSolver --reference-manual docs/cfdSolver/README_Alex_CFD_ENGINE.md` from the table of settings in the program. Change the table, not this text. -->

The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting
marked required has none: the file must give it. A setting with no text of its own is explained by its name.

### Contents

- [What the program does with this file](#section-program) (`program`)
- [Grid](#section-grid_length) (`grid_length`)
- [Physical problem](#section-physics) (`physics`)
- [Time stepping and stopping](#section-numerics) (`numerics`)
- [Values of a fresh start](#section-initial) (`initial`)
- [Velocity of a fresh start](#section-initial.velocity) (`initial.velocity`)
- [Temperature equation](#section-temperature) (`temperature`)
- [Temperature at the walls](#section-temperature_boundary) (`temperature_boundary`)
- [Electric potential at the walls](#section-electric_potential_boundary) (`electric_potential_boundary`)
- [Mesh spacing](#section-mesh) (`mesh`)
- [Mesh: tanh clustering strength of one axis](#section-mesh_tanh_clustering_strength_per_axis) (`mesh_tanh_clustering_strength_per_axis`)
- [Mesh: sine law amplitude](#section-mesh_sine_distortion_amplitude) (`mesh_sine_distortion_amplitude`)
- [Mesh: sine law waves](#section-mesh_sine_distortion_number_of_waves) (`mesh_sine_distortion_number_of_waves`)
- [Time averages and Fourier modes](#section-time_averaging) (`time_averaging`)
- [Checks and diagnostics](#section-diagnostics) (`diagnostics`)
- [History probe](#section-history_probe_position) (`history_probe_position`)
- [Extra history probes](#section-history_probe_extra_positions) (`history_probe_extra_positions`)
- [Restart and checkpoints](#section-restart) (`restart`)
- [Output files](#section-output) (`output`)
- [GPU placement](#section-gpu) (`gpu`)
- [GPU: temperature](#section-gpu.temperature) (`gpu.temperature`)
- [GPU: velocity](#section-gpu.velocity) (`gpu.velocity`)
- [GPU: x velocity](#section-gpu.velocity.x) (`gpu.velocity.x`)
- [GPU: y velocity](#section-gpu.velocity.y) (`gpu.velocity.y`)
- [GPU: z velocity](#section-gpu.velocity.z) (`gpu.velocity.z`)
- [GPU: pressure](#section-gpu.pressure) (`gpu.pressure`)
- [GPU: electric potential](#section-gpu.electric_potential) (`gpu.electric_potential`)
- [Lyapunov exponents and the attractor dimension](#section-lyapunov_exponents) (`lyapunov_exponents`)

<a id="section-program"></a>
### What the program does with this file (`program`)

#### `program.what_to_do_with_this_file`

**What to do with this file. A number in brackets after "run" or "check_settings" is the number of runs: run(8) makes eight.**

- Type: one of "run", "check_settings", "find_largest_grid"
- Default: `"run"`
- Cost: "check_settings" takes no time to speak of for a file with a mistake or a computer that cannot time the run; otherwise it takes as long as a few steps and the setting up that every run does. A file that gives the settings of lyapunov_exponents takes, for "run", lyapunov_exponents.warm_up_time_steps_before_measuring steps of the solver, and then lyapunov_exponents.number_of_exponents_to_find + 1 times the intervals of numerics.total_time times lyapunov_exponents.time_steps_per_interval more, and prints nothing until they are done unless output.write_lyapunov_progress_every_this_many_intervals asks for a progress file; "check_settings" says how long that takes.
- Choices:
  - "run": Runs the simulation that the file describes. A file that gives the settings of lyapunov_exponents measures the Lyapunov exponents of that flow instead, and writes a file only if output.write_lyapunov_progress_every_this_many_intervals asks for one.
  - "check_settings": Lists every setting's value and every mistake in the file at once. If the file has no mistake, it also says what the run, or the measurement of the Lyapunov exponents, will need (memory on each GPU and of the computer, disk space, time steps) beside what this computer has, and times a few steps here to say how long the whole of it will take; where it cannot time them, because this computer lacks a GPU that the file names or a GPU lacks the room, it says why. Runs nothing and writes nothing.
  - "find_largest_grid": Says the largest grid that this computer's GPUs hold with this file's settings, in the proportions of grid_length.x, .y and .z and leaving a tenth of each GPU's memory free. Writes nothing.

A number in brackets after "run" or "check_settings" is the number of runs: run(8) makes eight runs at each point of the sweep over the constants of the physics (a file whose physics settings are all numbers has one point, and so eight runs in all), each in a folder of its own, output_<i>, with a copy of this file. They go one after the other, or at the same time on several GPUs (program.use_gpus). If the file gives the settings of lyapunov_exponents, run(8) measures the Lyapunov exponents eight times at each point instead, prints the exponents and the dimension of each run, and then their mean and deviation over the runs of each point, the deviation dividing by the number of runs. "run" alone is run(1). "check_settings(8)" does not make the runs, but reports what eight runs need and how long they take; "check_settings" alone reports one run. "find_largest_grid" takes no number.

The runs differ in the values that the starting values of the initial section draw at random: run number i at a point draws with the seed initial.random_seed + i - 1, so the first run draws with the seed itself, every point draws the same starts, and a file that makes one run does what it always did. The seed of the last run, initial.random_seed + the number of runs - 1, must not exceed 2147483647. Conv.out of each run says which run it is and which seed it drew with, and giving that seed as initial.random_seed, with "run" alone, repeats that run alone.

If no starting value is random, every run starts from the same state, and the program says so. initial.random_seed may then be left out, as it may when only one run is made; it is needed only when a starting value is random.

Example, which makes ten runs from ten different random starts of the temperature deviation, with the seeds 100 to 109:

    "program": { "what_to_do_with_this_file": "run(10)" },
    "initial": { "temperature_deviation": "gaussian(0, 1e-05)", "random_seed": 100 }

#### `program.use_gpus`

**The GPUs to use: for several runs, one run on each at the same time; for one measurement of the Lyapunov exponents, one engine on each. Null uses the GPUs that the gpu settings name.**

- Type: list of whole numbers, each at least 0, or null for "not set"
- Default: `null (not set)`
- Cost: Every GPU that is used holds a whole solver, as a run on one GPU does, and for a measurement the states of the measurement (see lyapunov_exponents.number_of_exponents_to_find), so a GPU that is listed twice holds two. With several runs the time is that of the busiest GPU, which has as many runs as the runs divided between the GPUs, and which takes longer for each run if it is listed more than once. With one measurement the first GPU of the list also holds the states of the measurement, and each other GPU one state to step a path in.

Null makes one run at a time, with the fields where the gpu settings put them. A list such as [0, 1] makes the program use each GPU that it names, and what each does depends on what the file asks for. While the list is given, the gpu settings that place fields are not used and the file may not give them: every GPU that is used holds a complete solver, with every field on it.

With several runs (run(8), or a range in the physics section), each GPU makes one run at a time, and takes the next run that has not begun when it has finished one, so the GPUs are all busy until the runs run out; the runs begin in the order of their numbers. Each run is the run that it would be one after the other, with the same constants and the same seed, so the results do not depend on how many GPUs there are. The terminal prints the report of a measurement of the Lyapunov exponents when its run ends, so the reports are not in the order of the runs, and each says which run it is; the table after the last run is in the order of the runs. With "run", the lines that the runs print while they go are mixed, and the Conv.out of each run holds its own; the folders output_<i> follow the numbers of the runs, so run 7 is in the folder numbered 7 more than the largest that was there before, whichever run began first, and the list that ends the output says which run is in which.

With one measurement of the Lyapunov exponents (the lyapunov_exponents settings given, and one run), each GPU holds an engine, and the engines take the paths of the measurement between them. A measurement follows number_of_exponents_to_find + 1 paths: the flow, and a perturbed copy of it for each exponent. The engines take them in turn, so that none has more than one path more than another, and step them at the same time, each on a thread of its own. At the end of every interval the paths are gathered on the first GPU of the list, made orthonormal again, and sent back; that takes little beside the steps of an interval. The warm-up is one path, and the first engine takes it alone. The measurement is quickest when number_of_exponents_to_find + 1 is a multiple of the number of GPUs: with two GPUs, an odd number of exponents. A list with more GPUs than paths is refused, because an engine without a path does nothing and holds a solver's memory.

A GPU may be listed twice, which puts two solvers on it. That is for trying this setting on a computer with one GPU, and it is no quicker than one at a time unless the grid is too small to keep the GPU busy. With several runs, more GPUs than runs are listed for nothing: a GPU without a run does nothing. A list is refused for one run that is not a measurement of the Lyapunov exponents, where it would do nothing.

<a id="section-grid_length"></a>
### Grid (`grid_length`)

Each is the number of grid intervals along its axis. Nz = 1, the original's quasi-two-dimensional run, is not supported. Only the memory of the GPUs limits the grid, not limits fixed when compiling like the original's Nxx = 200, Nyy = 1000 and Nzz = 200.

#### `grid_length.x`

- Type: whole number, at least 2
- Default: none, required

#### `grid_length.y`

- Type: whole number, at least 2
- Default: none, required

#### `grid_length.z`

- Type: whole number, at least 2
- Default: none, required

<a id="section-physics"></a>
### Physical problem (`physics`)

Grashof, Prandtl and Hartmann each take one number, or a range of numbers to run at. A range is written "range(start, stop, step)", in quotes. It begins at the start, adds the step to get the next number, and goes on adding the step until the next number would reach the stop; the stop itself is never used. So "range(1, 10, 2)" is 1, 3, 5, 7 and 9 (the next, 11, is past 10), "range(0.5, 2, 0.5)" is 0.5, 1 and 1.5, and "range(5, 0, -2)" is 5, 3 and 1, because a negative step counts down. All three numbers are needed, so write "range(1, 10, 1)" to count by one. Because the stop is never used, to end at 400 give a stop a little above it: "range(100, 401, 100)" is 100, 200, 300 and 400.

A constant that is a range is looped over: the program makes its runs at each of its values. When more than one is a range, it makes them at every combination of the values, as nested loops. The first constant listed here, grashof, is the outermost loop and changes the slowest; the last, hartmann, is the innermost and changes at every point. With all three given as ranges it is a triple loop, and the number of points is the product of the three counts. For example, grashof "range(1, 10, 2)" (5 values), prandtl "range(0.01, 0.04, 0.01)" (3 values: 0.01, 0.02 and 0.03) and hartmann "range(100, 400, 100)" (3 values: 100, 200 and 300) make 5 x 3 x 3 = 45 points. They come in this order: grashof 1 with prandtl 0.01 and hartmann 100, then 200, then 300; then grashof 1 with prandtl 0.02 and hartmann 100, 200, 300; then prandtl 0.03; then grashof 3 with the same nine; and so on to grashof 9. A constant that is one number has that number at every point. At each point the program makes the number of runs of program.what_to_do_with_this_file runs from different random starts, so a file makes that many times 45 runs in all, and the report of a measurement of the Lyapunov exponents gives the mean and the deviation over the runs at each point.

The cavity's shape, aspect_ratio and width_ratio, is always one number, because the mesh, the history probes and the files of grid lines depend on it. Every number of a range must be one that the setting allows, and a range that has no number, such as "range(5, 1, 2)", is refused.

#### `physics.aspect_ratio`

- Type: number, greater than 0
- Default: none, required

#### `physics.width_ratio`

- Type: number, greater than 0
- Default: none, required

#### `physics.grashof`

**A number, or a range written "range(start, stop, step)" in quotes to run at many values.**

- Type: number, or a range written "range(start, stop, step)" in quotes, every number greater than 0
- Default: none, required

This constant may be a range, written "range(start, stop, step)" in quotes, in place of a number: the program then makes the runs at every value of the range, and at every combination of its values with those of the other constants that are ranges. The section on the physical problem explains the notation, with the loops that several ranges make. For example, "grashof": "range(10000000, 30000000, 10000000)" runs at the values 10000000, 20000000, and not at the stop, 30000000.

#### `physics.prandtl`

**A number, or a range written "range(start, stop, step)" in quotes to run at many values.**

- Type: number, or a range written "range(start, stop, step)" in quotes, every number at least 0
- Default: none, required

When it is exactly 0 the temperature solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.

This constant may be a range, written "range(start, stop, step)" in quotes, in place of a number: the program then makes the runs at every value of the range, and at every combination of its values with those of the other constants that are ranges. The section on the physical problem explains the notation, with the loops that several ranges make. For example, "prandtl": "range(0.01, 0.04, 0.01)" runs at the values 0.01, 0.02, 0.03, and not at the stop, 0.04.

#### `physics.hartmann`

**A number, or a range written "range(start, stop, step)" in quotes to run at many values.**

- Type: number, or a range written "range(start, stop, step)" in quotes, every number at least 0
- Default: none, required

This constant may be a range, written "range(start, stop, step)" in quotes, in place of a number: the program then makes the runs at every value of the range, and at every combination of its values with those of the other constants that are ranges. The section on the physical problem explains the notation, with the loops that several ranges make. For example, "hartmann": "range(100, 400, 100)" runs at the values 100, 200, 300, and not at the stop, 400.

#### `physics.divide_gravitational_scale_by_hartmann_number`

**Use g = 1/(Hartmann sqrt(Gr)) in place of 1/sqrt(Gr), as the original's commented-out line would.**

- Type: true or false
- Default: `false`

It applies wherever the original uses DGr: the Helmholtz shifts, the buoyancy coefficient Bu_Gr, the electromagnetic coefficient and the stream function's scale. The time is then measured in a different unit, so a given time step and run duration cover a different physical interval and the results change. Needs hartmann above 0.

<a id="section-numerics"></a>
### Time stepping and stopping (`numerics`)

#### `numerics.time_step_size`

- Type: number, greater than 0
- Default: `0.0001`

The time scheme is second-order backward (BDF2), whose coefficient 1.5 is the original's Ckor; it is not a setting.

#### `numerics.total_time`

- Type: number, at least 0
- Default: none, required

An interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, so a restart adds this much to the file's clock. The number of steps is this divided by time_step_size, give or take a step.

For a measurement of the Lyapunov exponents it is the time of all the intervals together, after the start-up and the warm-up. Divided by the time of an interval, which is lyapunov_exponents.time_steps_per_interval times time_step_size, it is the number of intervals, which must be a whole number and at least one. The measurement takes that many unless its estimates settle first (stop_early_when_largest_residual_is_below).

#### `numerics.start_up_time_step_size`

**The time step of the start-up, the first stretch of a fresh run, which is smaller than time_step_size; false takes no start-up.**

- Type: false, or a number that is greater than 0; 0 means false
- Default: `false`
- Cost: The start-up's steps are extra: start_up_total_time divided by this value. A run writes them into a folder of its own, start_up, inside the run's folder, and resumes from the checkpoint that it leaves, which takes seconds. "check_settings" counts the steps of the start-up and times them.

A flow that starts from rest, and above all one that starts from random values, bursts within its first few time units to a speed far above that of the settled flow. The scheme takes the convection explicitly, so it is stable only for a time step below a limit that falls as the speed rises and as the thinnest cell narrows. A time step that suits the settled flow can therefore blow up in the first burst, and every number becomes NaN. The start-up takes the first start_up_total_time of simulated time at this smaller step; the run then goes on at time_step_size.

Neither numerics.total_time nor the warm-up of a measurement of the Lyapunov exponents counts the start-up, and the clock of the run goes on from its end. A run that resumes from a restart file takes no start-up, since the flow it resumes has settled. Give both start-up settings, or neither. It must be smaller than time_step_size.

#### `numerics.start_up_total_time`

**The simulated time of the start-up, which takes steps of start_up_time_step_size; false takes no start-up.**

- Type: false, or a number that is greater than 0; 0 means false
- Default: `false`
- Cost: The start-up takes this divided by start_up_time_step_size steps, and none of them counts in numerics.total_time.

Long enough for the first bursts of the flow to pass, after which the larger time step is safe. Serie.dat shows the bursts as peaks of the kinetic energy, so a short run at the small time step tells how long they last.

Neither numerics.total_time nor the warm-up of a measurement of the Lyapunov exponents counts the start-up, and the clock of the run goes on from its end. A run that resumes from a restart file takes no start-up, since the flow it resumes has settled. Give both start-up settings, or neither.

#### `numerics.stop_early_when_largest_residual_is_below`

**A run ends once its largest residual is below this, and a measurement of the Lyapunov exponents once its latest estimates differ by less than this. false never stops early.**

- Type: false, or a number that is greater than 0; 0 means false
- Default: `1e-06`
- Cost: A run: five reductions over the fields, and the copy of their results to the host, at every step while this is a number. With false they are made only at the steps that print a progress report. A measurement: each estimate is read from the GPUs, which makes the program wait for them, every compare_estimates_every_this_many_intervals intervals: a read of a few numbers, which costs nothing beside intervals of hundreds of steps.

The residuals of a run are the relative change of a field over a step: RNSx, RNSy and RNSz for the three velocity components and RTmpr for the temperature. The run ends once the largest is below this value. false never stops early.

A measurement of the Lyapunov exponents has no residuals, and reads this as how little its estimates must differ by, in the units of the exponents, per unit of simulated time. Every lyapunov_exponents.compare_estimates_every_this_many_intervals intervals it keeps the exponents that the intervals done give, and compares the latest lyapunov_exponents.number_of_estimates_compared of them. It ends once, for every exponent, the largest of those estimates less the smallest is below this value; numerics.total_time is then the most that it takes. The report says how many intervals it took and by how much the latest estimates of each exponent differ, and flags every exponent whose estimates differ by this much or more as not settled, and the Kaplan-Yorke dimension, which is found from them.

An estimate is an average over the intervals done, which changes by less and less as intervals are added whether or not it has reached its value, and a flow that stays in one part of its attractor for a long time looks settled for as long as that lasts. The estimates that are compared should therefore span a good part of the run: for a flow whose growth rates vary without a memory, the error of the last estimate is larger than the spread of the latest ones by about the square root of the intervals done over the intervals that they span. The tolerance should also be well below the differences that the runs are meant to tell apart. In single precision each estimate carries a rounding noise of about 5e-8 times the intervals of numerics.total_time over the square root of the intervals done, so keep the tolerance well above that.

A measurement is given this and the two settings of lyapunov_exponents that say how to compare estimates, or none of them: with none it takes every interval of numerics.total_time. A file that measures and does not give this takes it as false. A file that does not measure takes it as the residual of a run, and may not give the two settings that compare estimates.

#### `numerics.include_pressure_correction_residual_in_stop_test`

- Type: true or false
- Default: `false`

RDP, the relative change of the pressure correction over a step, then joins RNSx, RNSy, RNSz and RTmpr in the test.

#### `numerics.print_every_n_steps`

**The report goes to Conv.out as well as the terminal.**

- Type: whole number, at least 1
- Default: `1000`

#### `numerics.floating_point_precision`

- Type: one of "double", "single"
- Default: `"double"`
- Choices:
  - "double": 64-bit numbers, as the original uses everywhere.
  - "single": 32-bit numbers, about 7 significant digits instead of about 16. About half the memory, and much faster on GPUs that do 64-bit arithmetic slowly, as most graphics cards do, but less accurate.

Rounding errors of about one part in ten million enter every step, so the residuals cannot be expected to fall much below 1e-6 (a stop_early_when_largest_residual_is_below near or below that may never be reached), the conservation checks show errors of that size, and a flow that is sensitive to small disturbances, such as one at a high Grashof number or over a long run, can drift away from the double precision result. A mesh with very narrow cells, such as the strong clustering of the original's mesh settings, can cost more digits, because the narrowest cells make the equations for the pressure and the temperature stiffer. Compare both precisions on a coarse grid or a short time before relying on single precision.

The mesh, the clock and the Fourier angles are computed in double precision whatever this setting says (a 32-bit clock stops advancing correctly once the step is small next to the time), so both precisions run on the same mesh to 7 digits. Conv.ddd always holds 8-byte numbers, as the original reads it.

checkpoint.cfdc is written in the run's precision, and a run of either precision can resume from a checkpoint of the other: the numbers are converted when the file is read. A single precision checkpoint holds its clock in 32 bits too, so a run resumed from it starts its clock right to about 7 digits.

<a id="section-initial"></a>
### Values of a fresh start (`initial`)

Each of the five fields that a run starts from, the temperature deviation, the pressure and the three velocity components, is given as a number, which every cell takes; as the name of a text file in quotes, which gives every cell its own value; or as "uniform(low, high)" or "gaussian(mean, standard_deviation)" in quotes, which draws every cell's value at random. They are used only by a run that starts fresh. A run that resumes takes every field from its restart file, so it ignores them and cannot also name a file or draw values here. Both time levels that the second-order scheme keeps start from the same values, and the clock starts at 0. The form of a file is described under initial.temperature_deviation, and the files in `docs/cfdSolver/exampleStartingValues` are examples, explained line by line. Random starts and their seed are described under initial.random_seed.

#### `initial.temperature_deviation`

**The temperature's deviation from the conduction profile: a number that every cell takes, the name of a text file that gives every cell its own value, or "uniform(low, high)" or "gaussian(mean, standard_deviation)", which give every cell a value of its own, drawn at random with initial.random_seed.**

- Type: number, the name of a text file in quotes, or "uniform(low, high)" or "gaussian(mean, standard_deviation)" in quotes
- Default: `1e-06`
- Cost: A number costs nothing. A file is read twice, to check it when the configuration is loaded and at the start of the run; a file that several settings name is read once for each. Random values are drawn once, at the start of the run, on one core of the host. Host memory for a file or random values: the field's values, in the run's precision, until they are copied to the GPU.

The temperature is the deviation from the conduction profile 1 - x/aspect_ratio, with x the position of the cell centre, as the original's Tmpr is: to start from a temperature T, give T - (1 - x/aspect_ratio) at each cell.

A file for the temperature deviation holds that field's values and nothing else: one value for each cell inside the walls, separated by spaces, tabs, commas or line ends. The first value is the cell next to the origin, and x runs fastest, then y, then z, as the original's arrays do. A # begins a comment that runs to the end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06. The files of the other fields have the same form.

With Nx, Ny and Nz the grid_length.x, grid_length.y and grid_length.z of this run, the temperature deviation and the pressure have a value at the centre of each of (Nx+1) x (Ny+1) x (Nz+1) cells. A velocity component has one value fewer along its own axis, because it lives on the faces between the cells: the x velocity has Nx x (Ny+1) x (Nz+1) values, the y velocity (Nx+1) x Ny x (Nz+1), and the z velocity (Nx+1) x (Ny+1) x Nz. Number the grid lines along an axis from 0 at the wall where the axis begins, as the file of mesh.read_grid_line_positions_from_this_file does: then the k-th value along an axis, counting from 1, lies at the centre of the cell between grid lines k-1 and k, except for a velocity component along its own axis, whose k-th value lies on grid line k. The mesh tables that Conv.out holds (output.print_mesh_tables_to_conv_out) give the positions. The wall layers of the original's arrays are not in the file; the velocity on the faces at the walls is zero.

A file may also hold several fields, each in a section that begins with the field's name: temperature_deviation, x_velocity, y_velocity, z_velocity or pressure, in any case of letters. The original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity.x, velocity.y and velocity.z. A setting that names such a file takes its own field's section, so one file can serve several settings; a setting whose field has no section in it is an error. The sections come in any order, each at most once.

The program reads each file when it loads the configuration, so "check_settings" (program.what_to_do_with_this_file) reports a word that is neither a number nor a field's name, a value that is not a finite number, a field that is given twice, and a field with too many or too few values, naming the number that the grid needs and the line the trouble is on. In single precision (numerics.floating_point_precision) the values are rounded to 32 bits as they are read, and a number too large for 32 bits is refused.

Example of a file, on a grid of 2 x 1 x 1 intervals, which is smaller than the program accepts and used only to keep the example short. The file for the temperature deviation has 3 x 2 x 2 = 12 values:

    # the temperature deviation, with x running fastest
    0.001 0.002 0.003   # y = 1, z = 1
    0.004 0.005 0.006   # y = 2, z = 1
    0.007 0.008 0.009   # y = 1, z = 2
    0.010 0.011 0.012   # y = 2, z = 2

The file is named in the configuration, in place of a number:

    "initial": {
        "temperature_deviation": "start_temperature.txt",
        "pressure": 1e-06,
        "velocity": { "x": 1e-05, "y": 1e-06, "z": 1e-06 }
    }

More examples, each explained line by line, are in `docs/cfdSolver/exampleStartingValues`.

#### `initial.pressure`

**The pressure: a number that every cell takes, the name of a text file that gives every cell its own value, or "uniform(low, high)" or "gaussian(mean, standard_deviation)", which give every cell a value of its own, drawn at random with initial.random_seed.**

- Type: number, the name of a text file in quotes, or "uniform(low, high)" or "gaussian(mean, standard_deviation)" in quotes
- Default: `1e-06`
- Cost: A number costs nothing. A file is read twice, to check it when the configuration is loaded and at the start of the run; a file that several settings name is read once for each. Random values are drawn once, at the start of the run, on one core of the host. Host memory for a file or random values: the field's values, in the run's precision, until they are copied to the GPU.

The pressure enters the first step through its gradient, so give a pressure that goes with the velocity you give, or a number. A file gives (Nx+1) x (Ny+1) x (Nz+1) values, one for the centre of each cell. The form of a file is described under initial.temperature_deviation.

#### `initial.random_seed`

**The seed of the starting values that are drawn at random; needed only when one of them is.**

- Type: whole number, at least 0, or null for "not set"
- Default: `null (not set)`

A starting value written "uniform(low, high)" or "gaussian(mean, standard_deviation)" gives every cell a value of its own, drawn at random and independently of the other cells. A uniform value is as likely to be anywhere from low to high as anywhere else, and low may equal high. A gaussian value follows the bell curve around the mean, about two thirds of the values lying within one standard_deviation of it, and standard_deviation may be 0. The numbers may be written as they are in a file of values, such as 1.0D-06, and neither spaces nor the case of the letters matter. A file whose name begins with uniform( or gaussian( cannot be named by a starting value.

The values are drawn so that a run can be repeated, which is why this setting has no default: it must be a whole number whenever a starting value is random, and is ignored when none is. The same seed, grid and settings give the same values in every run of the same build of the program, however the fields are placed on the GPUs, and another seed gives other values, which is how to start one flow from several different starts: run(n) in program.what_to_do_with_this_file does it in one go, run number i drawing with this seed plus i - 1. Each field draws from a stream of its own, so two fields given the same distribution do not get the same values. The values are drawn on the host before any of them goes to a GPU, in the precision of the run, and a different compiler or math library can change their last digits.

Example, which starts the temperature deviation from a bell curve around 0 and the pressure from values anywhere between -1e-06 and 1e-06, each cell with its own value, and every cell of each velocity component from the number given for it:

    "initial": {
        "temperature_deviation": "gaussian(0, 1e-05)",
        "pressure": "uniform(-1e-06, 1e-06)",
        "velocity": { "x": 1e-05, "y": 1e-06, "z": 1e-06 },
        "random_seed": 12345
    }

A run that resumes from a restart file takes every field from it, so it cannot have a random start either.

<a id="section-initial.velocity"></a>
### Velocity of a fresh start (`initial.velocity`)

#### `initial.velocity.x`

**The x velocity: a number that every cell takes, the name of a text file that gives every cell its own value, or "uniform(low, high)" or "gaussian(mean, standard_deviation)", which give every cell a value of its own, drawn at random with initial.random_seed.**

- Type: number, the name of a text file in quotes, or "uniform(low, high)" or "gaussian(mean, standard_deviation)" in quotes
- Default: `1e-05`
- Cost: A number costs nothing. A file is read twice, to check it when the configuration is loaded and at the start of the run; a file that several settings name is read once for each. Random values are drawn once, at the start of the run, on one core of the host. Host memory for a file or random values: the field's values, in the run's precision, until they are copied to the GPU.

A file gives Nx x (Ny+1) x (Nz+1) values, which sit along x on the faces between the cells, and along y and z at the centres of the cells. The velocity need not be free of divergence: the pressure correction of every step makes it so, as with the original's constants. The form of a file is described under initial.temperature_deviation.

#### `initial.velocity.y`

**The y velocity: a number that every cell takes, the name of a text file that gives every cell its own value, or "uniform(low, high)" or "gaussian(mean, standard_deviation)", which give every cell a value of its own, drawn at random with initial.random_seed.**

- Type: number, the name of a text file in quotes, or "uniform(low, high)" or "gaussian(mean, standard_deviation)" in quotes
- Default: `1e-06`
- Cost: A number costs nothing. A file is read twice, to check it when the configuration is loaded and at the start of the run; a file that several settings name is read once for each. Random values are drawn once, at the start of the run, on one core of the host. Host memory for a file or random values: the field's values, in the run's precision, until they are copied to the GPU.

A file gives (Nx+1) x Ny x (Nz+1) values, which sit along y on the faces between the cells, and along x and z at the centres of the cells. The velocity need not be free of divergence: the pressure correction of every step makes it so, as with the original's constants. The form of a file is described under initial.temperature_deviation.

#### `initial.velocity.z`

**The z velocity: a number that every cell takes, the name of a text file that gives every cell its own value, or "uniform(low, high)" or "gaussian(mean, standard_deviation)", which give every cell a value of its own, drawn at random with initial.random_seed.**

- Type: number, the name of a text file in quotes, or "uniform(low, high)" or "gaussian(mean, standard_deviation)" in quotes
- Default: `1e-06`
- Cost: A number costs nothing. A file is read twice, to check it when the configuration is loaded and at the start of the run; a file that several settings name is read once for each. Random values are drawn once, at the start of the run, on one core of the host. Host memory for a file or random values: the field's values, in the run's precision, until they are copied to the GPU.

A file gives (Nx+1) x (Ny+1) x Nz values, which sit along z on the faces between the cells, and along x and y at the centres of the cells. The velocity need not be free of divergence: the pressure correction of every step makes it so, as with the original's constants. The form of a file is described under initial.temperature_deviation.

<a id="section-temperature"></a>
### Temperature equation (`temperature`)

#### `temperature.solve_as_stationary_without_time_derivative`

- Type: true or false
- Default: `false`

<a id="section-temperature_boundary"></a>
### Temperature at the walls (`temperature_boundary`)

The original gives one value per axis, EVD_BCx, EVD_BCy or EVD_BCz, to both walls of the axis.

#### `temperature_boundary.x1`

**The wall at the smallest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `temperature_boundary.x2`

**The wall at the largest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `temperature_boundary.y1`

**The wall at the smallest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `temperature_boundary.y2`

**The wall at the largest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `temperature_boundary.z1`

**The wall at the smallest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `temperature_boundary.z2`

**The wall at the largest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

<a id="section-electric_potential_boundary"></a>
### Electric potential at the walls (`electric_potential_boundary`)

The original gives one value per axis, EVD_Pot_X, EVD_Pot_Y or EVD_Pot_Z, to both walls of the axis.

#### `electric_potential_boundary.x1`

**The wall at the smallest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `electric_potential_boundary.x2`

**The wall at the largest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `electric_potential_boundary.y1`

**The wall at the smallest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `electric_potential_boundary.y2`

**The wall at the largest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `electric_potential_boundary.z1`

**The wall at the smallest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

#### `electric_potential_boundary.z2`

**The wall at the largest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required

<a id="section-mesh"></a>
### Mesh spacing (`mesh`)

#### `mesh.tanh_clustering_strength_for_all_axes`

- Type: number, greater than 0
- Default: `10.0`

One axis can have a strength of its own in mesh_tanh_clustering_strength_per_axis.

#### `mesh.apply_tanh_clustering_towards_walls`

- Type: true or false
- Default: `true`

Off leaves the lines uniformly spaced, or spaced by the sine law (apply_sine_distortion_before_tanh_clustering) if that is on, and ignores every tanh clustering strength.

#### `mesh.apply_sine_distortion_before_tanh_clustering`

- Type: true or false
- Default: `false`

The sine law is applied to the uniformly spaced lines before the tanh law, as the position of the commented lines implies. A positive amplitude crowds the lines towards the ends of the axis.

#### `mesh.read_grid_line_positions_from_this_file`

**Overrides every other setting of this section. null uses them.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`

The file has a section for each axis, which begins with a line that holds the axis's letter, x, y or z. The positions of that axis follow, in increasing order, separated by spaces, commas or line ends: the original's X, Y or Z, which are the cell corners including both walls. The first is 0, the last is the length of the axis (physics.aspect_ratio along x, physics.width_ratio along y, 1 along z), and there are intervals + 2 of them, where the intervals are grid_length.x, grid_length.y or grid_length.z. A # begins a comment. The program checks all of this when it reads the file, and "check_settings" (program.what_to_do_with_this_file) does so too.

Restarting with another grid (restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs) is not available with this setting, because the lines of the file's own grid are not known.

<a id="section-mesh_tanh_clustering_strength_per_axis"></a>
### Mesh: tanh clustering strength of one axis (`mesh_tanh_clustering_strength_per_axis`)

#### `mesh_tanh_clustering_strength_per_axis.x`

**null uses mesh.tanh_clustering_strength_for_all_axes.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`

#### `mesh_tanh_clustering_strength_per_axis.y`

**null uses mesh.tanh_clustering_strength_for_all_axes.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`

#### `mesh_tanh_clustering_strength_per_axis.z`

**null uses mesh.tanh_clustering_strength_for_all_axes.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`

<a id="section-mesh_sine_distortion_amplitude"></a>
### Mesh: sine law amplitude (`mesh_sine_distortion_amplitude`)

#### `mesh_sine_distortion_amplitude.x`

**Used only when the sine law is on.**

- Type: number
- Default: `0.12`

The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the file is rejected.

#### `mesh_sine_distortion_amplitude.y`

**Used only when the sine law is on.**

- Type: number
- Default: `0.12`

The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the file is rejected.

#### `mesh_sine_distortion_amplitude.z`

**Used only when the sine law is on.**

- Type: number
- Default: `0.12`

The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the file is rejected.

<a id="section-mesh_sine_distortion_number_of_waves"></a>
### Mesh: sine law waves (`mesh_sine_distortion_number_of_waves`)

#### `mesh_sine_distortion_number_of_waves.x`

**Used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`

#### `mesh_sine_distortion_number_of_waves.y`

**Used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`

#### `mesh_sine_distortion_number_of_waves.z`

**Used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`

<a id="section-time_averaging"></a>
### Time averages and Fourier modes (`time_averaging`)

#### `time_averaging.accumulate_time_averages_and_fourier_modes`

- Type: true or false
- Default: `false`
- Cost: Several extra passes over the fields every step, and extra N^3 buffers for the sums.

When the run ends the program writes Amplitudes.dat (the mean temperature and the cosine and sine amplitudes, as Tecplot points), Average_velocity.ddd (the five averaged fields as unformatted records), Tmpr_av.dat, Vx_av.dat, Vy_av.dat and Vz_av.dat. As in the original, the three velocity files hold the final instantaneous velocity and not its average, whatever their names say. The Nusselt number, kinetic energy and y-average reported at the end of the run then describe the averaged flow.

#### `time_averaging.fourier_angular_frequencies`

**May be empty.**

- Type: list of numbers
- Default: `[1.17114]`

One cosine and one sine amplitude per entry; N_Fourier is the length of the list. The default is the one frequency that the original reads from its shipped Conv.dat: its N_Fourier is 1, so it reads Omega1 = 1.17114, and the Omega2 = 3.32 below it is never read. The original can name at most three (its Title array stops at Omega3); this program takes any number, each of which costs two more buffers of the size of the temperature. The list is used only while accumulate_time_averages_and_fourier_modes is on.

<a id="section-diagnostics"></a>
### Checks and diagnostics (`diagnostics`)

None of them changes the solution.

#### `diagnostics.print_conservation_checks_to_terminal_every_this_many_time_steps`

**Print the original's conservation checks every this many time steps; false prints none.**

- Type: false, or a whole number that is at least 1; 0 means false
- Default: `false`
- Cost: A handful of passes over the grid on the GPU that holds the temperature, and a wait for the GPU, at each check.

The program runs the original's Check routine, after the velocity has been corrected and the pressure updated, and before the step's results become the current flow, and prints its six groups of lines to the terminal. Like the original, it does not write them to Conv.out. Everything except the divergence is measured on the level the step started from (its velocity and temperature) together with the pressure after this step's update; the divergence is that of the new velocity, as in the original.

Differences from the original: the first line, ` Div=`, is written with 15 significant digits, because the original's layout there depends on the Fortran compiler; the other lines use the original's own formats (G15.8). Where several cells tie for the largest divergence, the first in the order of i, then j, then k is reported, and if the divergence is zero everywhere the cell is printed as 0 0 0 (the original prints whatever its unset variables hold). If a value in the flow is NaN, the divergence lines and the sums show NaN.

With n, the checks run at the steps whose number is a multiple of n, counting from 1 at the first step of this run and not from the clock of a restart file: 10 checks steps 10, 20, 30 and so on. A larger n prints fewer lines and saves the wait for the GPU that each check makes. The original checks at every step, which is 1.

<a id="section-history_probe_position"></a>
### History probe (`history_probe_position`)

The probe is the grid cell whose centre is nearest the position, not counting the cells at the walls. Positions are in the units of the cavity: 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. A null position is the middle cell, number (N+2)/2 of the grid along that axis, where the original puts the probe along y and z.

The temperature is read at the centre of the cell and the z velocity at the face above it, as the original reads both with the one index. The top cell has no face above it, so a probe whose nearest cell is the top one reads the z velocity of the face below it.

#### `history_probe_position.x`

- Type: number, at least 0, or null for "not set"
- Default: `0.05`

#### `history_probe_position.y`

- Type: number, at least 0, or null for "not set"
- Default: `null (not set)`

#### `history_probe_position.z`

- Type: number, at least 0, or null for "not set"
- Default: `null (not set)`

<a id="section-history_probe_extra_positions"></a>
### Extra history probes (`history_probe_extra_positions`)

Entry k of the lists x, y and z is the position of extra probe k, which writes History_extra_k.dat in the form of History.dat. The lists that are not empty must be equally long. An empty list puts every extra probe at the middle cell along its axis; unlike history_probe_position, an extra probe has no x = 0.05.

#### `history_probe_extra_positions.x`

- Type: list of numbers
- Default: `[]`
- Cost: Two single-number copies from the GPUs per extra probe in every recorded step, made together with the reads of History.dat and Serie.dat, and one line of text in its file: independent of the grid, and no array.

For example, history_probe_extra_positions.x = [0.2, 0.5] with history_probe_extra_positions.z = [0.1, 0.9] puts probe 1 at x = 0.2, z = 0.1 and probe 2 at x = 0.5, z = 0.9, both at the middle of y, because the list for y is empty. Each probe is found and read as history_probe_position.x, .y and .z describe, and must lie inside the cavity. The files are written exactly when History.dat is: while output.write_serie_dat_and_history_dat_every_this_many_time_steps is a number, and at the steps that it names. At the start of a run the terminal and Conv.out say which cell every probe, History.dat's too, reads, and where its centre is.

At most 100 extra probes are allowed, because each keeps its file open for the whole run and an operating system allows a program only so many open files. Every file is opened at the start of the run, so a mistake shows then and not after hours of computing.

#### `history_probe_extra_positions.y`

- Type: list of numbers
- Default: `[]`

#### `history_probe_extra_positions.z`

- Type: list of numbers
- Default: `[]`

<a id="section-restart"></a>
### Restart and checkpoints (`restart`)

#### `restart.resume_from_this_restart_file`

**null starts a fresh run.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`
- Cost: The whole file is read into host memory once and copied to the GPUs: about nine arrays of the file's grid. With interpolation the new grid's five arrays are held as well.

The program never looks for a checkpoint by itself. To continue an earlier run, name its checkpoint, which is in that run's output folder, for example output_3/checkpoint.cfdc. The resumed run writes into a new folder of its own, so the earlier run's files stay as they were.

Two kinds of file can be named: this program's checkpoint.cfdc, and the original's Conv.ddd, which is read directly, so a run that the Fortran solver began can be carried on here. The kind, and whether the numbers are double or single precision, is worked out from the file; restart_file_format can name the kind to make the program check. The file's grid must be this run's grid unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. A Conv.ddd with only the first five of its ten records is read as the original's Init reads it: the previous level is the current one and the clock is 0.

#### `restart.restart_file_format`

- Type: one of "detect_from_the_file_itself", "this_programs_checkpoint", "original_fortran_conv_ddd"
- Default: `"detect_from_the_file_itself"`
- Choices:
  - "detect_from_the_file_itself": Decides from the file: this program's checkpoint starts with a mark that Conv.ddd cannot have.
  - "this_programs_checkpoint": The file must be a checkpoint.cfdc of this program; the program stops if it is not.
  - "original_fortran_conv_ddd": The file must be the original's Conv.ddd; the program stops if it is not.

#### `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs`

- Type: true or false
- Default: `false`
- Cost: Each cell of the new grid is visited once for each of the five fields, at the start: a few seconds for a grid of 10^8 cells. Host memory: the file's arrays and the new grid's five.

The interpolation is done at start-up, as the original's Mesh_Intrp does it, and is trilinear. The file's grid is found from the file itself. With this off, a file of another grid stops the run at the start with a message that names both grids; with it on and the same grid, nothing is interpolated. As in Mesh_Intrp, the previous time level is set equal to the interpolated current level, the clock starts at 0, and the pressure is set to 0 wherever it is below 1e-10 in size.

The program assumes the file's run had the same cavity shape and mesh settings as this one, with only the number of grid intervals changed, and nothing detects otherwise. (Mesh_Intrp has its own copy of the grid-line law, with the clustering strength typed in as 13; here the file's grid lines are those that this run's physics.aspect_ratio, physics.width_ratio and mesh.* settings give for the file's number of intervals.)

One difference from Mesh_Intrp: a pressure point nearer a wall than the file's first or last pressure cell centre, which happens when the new grid is finer, is extrapolated from the file's two nearest cells. The original's search for the cell runs past the end of its arrays for such a point near the first wall, so what it gives there depends on what memory holds.

#### `restart.reset_clock_to_zero_after_reading`

- Type: true or false
- Default: `false`

The run then ends numerics.total_time after 0. It is not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs, which restarts the clock by itself.

#### `restart.write_checkpoint_every_this_many_time_steps`

**A checkpoint every this many time steps, and one when the run ends; false writes only the one at the end.**

- Type: false, or a whole number that is at least 1; 0 means false
- Default: `1000`
- Cost: One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.

A checkpoint is the file checkpoint.cfdc of the output folder. Each replaces the last, and is moved into place only when it is complete, so a power cut or a full disk during the write leaves the previous one as it was. Conv.ddd, if it is on, is written at the same moments.

#### `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint`

- Type: true or false
- Default: `true`
- Cost: One more array of the grid at a time is built in host memory. The file is about as large as the checkpoint, and twice as large in single precision, because it is always double: about 78 MB per checkpoint for a 100 x 100 x 100 grid.

Turn it off to write only checkpoint.cfdc, which saves the second file.

Conv.ddd goes into the output folder, laid out as the original's Outp lays it out, so that the Fortran solver can carry the run on: put it in the Fortran solver's folder, give Iprint a negative value in Conv.dat, and name the same grid there. It holds ten unformatted records: the x, y and z velocity, the temperature and the pressure, then the previous level's four, then the clock. The arrays carry the wall layers that the original's do, holding what its EVDbounds leaves there. The numbers are always double precision, even when this program computes in single, and in the byte order of this computer. Each write replaces the previous Conv.ddd once the new one is complete.

An array larger than 2 GiB cannot be written, because Fortran splits such a record in a way this program does not reproduce. A grid with such an array (about 640 intervals along each axis) is refused when the configuration is read, with a message that names this setting, so that the run does not fail at its first checkpoint. Turn this off for such a grid.

<a id="section-output"></a>
### Output files (`output`)

#### `output.write_serie_dat_and_history_dat_every_this_many_time_steps`

**A line of Serie.dat and History.dat every this many time steps; false writes neither file.**

- Type: false, or a whole number that is at least 1; 0 means false
- Default: `1`
- Cost: Two reductions and two probe reads, then a wait for the GPU, at every step that is written.

The original's guard would also have skipped the time-average sums on the steps it skips, which makes the averages wrong; this program keeps summing at every step.

#### `output.write_wall_clock_seconds_to_cpu_dat`

- Type: true or false
- Default: `false`

The original opens Cpu.dat and never writes to it. Turning this on writes one line, the seconds that the time loop took by the wall clock, which includes everything the GPUs did (the original would have measured CPU time). The line ` Time integration lasted ... seconds` goes to the terminal at every run, whatever this setting says, as in the original, and not to Conv.out.

#### `output.write_lyapunov_progress_every_this_many_intervals`

**A measurement of the Lyapunov exponents writes Lyapunov.dat, a line every this many intervals, in a folder of its own; false writes no file and makes no folder.**

- Type: false, or a whole number that is at least 1; 0 means false
- Default: `false`
- Cost: Each line makes the program wait for the GPU to finish the steps before it, reads a few numbers from it, and writes about 100 bytes for each exponent: nothing next to the steps between the lines, unless this is 1 and the intervals are short.

A measurement prints nothing until it is done, which for a long one is days. With this setting each measurement goes into a folder of its own, output_<i>, with a copy of this file, as a run does, and the folder holds Lyapunov.dat, which can be read while the measurement goes, for example with `tail -n 3 output_*/Lyapunov.dat`.

The warm-up comes first, and takes most of a long measurement: it writes a line after as many steps as this many intervals take, with the flow time that it has reached. The measurement then writes a line after every this many intervals, with the exponents and the Kaplan-Yorke dimension that the intervals so far give, and the seconds since it began. Found from some of the intervals, an exponent is their average, so it moves a good deal at first and settles as the intervals add up. The last line holds the exponents that the program prints when the measurement is done. A measurement that is stopped leaves the file as far as it got; it does not resume from it.

A file that gives a number here must give the settings of lyapunov_exponents, since only a measurement has progress to write.

#### `output.print_initial_nusselt_and_kinetic_energy`

- Type: true or false
- Default: `true`
- Cost: Two reductions and a wait for the GPU, once.

#### `output.write_tecplot_field_snapshots_at_end_of_run`

**Write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat when the run ends.**

- Type: true or false
- Default: `false`
- Cost: One host copy of every field, and file writing, at the end of the run.

The files are Tecplot point files of the whole fields, with the conduction profile added to the temperature and the wall values included.

#### `output.write_tecplot_field_snapshots_every_this_many_time_steps`

**The six files of write_tecplot_field_snapshots_at_end_of_run into a new folder every this many steps; false writes none.**

- Type: false, or a whole number that is at least 1; 0 means false
- Default: `false`
- Cost: Each snapshot copies every field to the host, waits for the files to be written, and writes about 54 bytes for each grid point of each of the six fields: about 350 MB for a 100 x 100 x 100 grid. A snapshot every 100 steps of a run of 100000 steps on that grid is about 350 GB. If the disk fills, the run stops with a message that names the file that could not be written completely.

A snapshot follows each step whose number is a multiple of this setting. The folders are named snapshot_step_ and the number in eight digits, such as snapshot_step_00000500, and are in the run's output folder. Steps are numbered as the Istp of the progress lines is: a run from rest counts from 1, and a run that resumes continues the count from its file's clock (the clock divided by numerics.time_step_size, rounded). With 500 here, a run that resumes at step 730 writes its first snapshot after step 1000. The terminal and Conv.out say, for each snapshot, the step, the clock and the folder. The files of write_tecplot_field_snapshots_at_end_of_run stay in the output folder, beside the snapshot folders.

#### `output.write_steady_state_ddd_at_end_of_run`

- Type: true or false
- Default: `false`
- Cost: One copy of every field to the host and about five N^3 numbers written, once, at the end of the run.

The file holds five Fortran unformatted records, each a whole array with x varying fastest: the x velocity, the y velocity, the z velocity, the temperature and the pressure. The velocities and the temperature carry one layer of wall values on every side; the pressure holds its cells only. The numbers are 8 bytes each in a double-precision run and 4 in a single-precision one, and every record is framed by 4-byte length markers, as gfortran writes them.

The file holds the flow as it is when the solver returns: with time averaging on, the averaged velocity, temperature and pressure, not the last instantaneous ones (those are in the checkpoint). The original's averaging routine adds the conduction profile to the temperature when it finishes, so with time averaging on the temperature record is the full temperature, and with it off the deviation from the conduction profile. The original never reads this file; to restart a run use restart.resume_from_this_restart_file.

#### `output.write_pres_av_dat_pressure_average`

**Needs time averaging.**

- Type: true or false
- Default: `false`
- Cost: One copy of the pressure to the host, and N^3 lines of text, once, at the end of the run.

Pres_av.dat is a Tecplot point file with one line per grid cell, at the cell centre and with no wall layer. The program stops at start-up with an explanation if time_averaging.accumulate_time_averages_and_fourier_modes is off, because there is no average then.

#### `output.add_conduction_profile_to_y_averaged_temperature`

**Tmpr_Yaverage.dat then shows the full temperature.**

- Type: true or false
- Default: `false`

Tmpr_Yaverage.dat then holds the full temperature, hot wall 1 to cold wall 0, instead of the deviation from the conduction profile 1 - x / aspect ratio. The 2D Nusselt number printed at the end goes up by exactly 1 / aspect ratio (by 1 for a cube), as in the original with the lines restored. The stream function, Psi_Yaverage.dat and the 2D kinetic energy do not change. Leave it off for a 2D Nusselt number that agrees with the 3D one.

#### `output.print_mesh_tables_to_conv_out`

- Type: true or false
- Default: `true`

The tables are N + 3 lines long per axis and go to Conv.out only, not to the terminal. As in the original, the z table carries y's labels (`Y=`, `Hy12=`, `Y12=`, `HPy=`), because the original prints it with the y formats. Where a position is zero to rounding, the original shows the leftover rounding (for example `0.9109E-16`) and this program shows exactly 0.000, because the leftover depends on the maths library the program is built with.

<a id="section-gpu"></a>
### GPU placement (`gpu`)

Fields on different GPUs are solved at the same time. A GPU that the computer lacks stops the run before it starts.

The placement that measured fastest on two GPUs gives each GPU two fields solved by the Thomas algorithm and one by eigendecomposition, which also gives them the same memory. At 448 x 448 x 448 in double precision, one run of each, it took 2.90 s per step, against 3.20 s for temperature, velocity.x and pressure on GPU 0 with the rest on GPU 1, 3.47 s on one GPU, and about 4.1 s for {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure} in either order: avoid that split. `bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on your machine, and program.what_to_do_with_this_file set to "check_settings" times any one. At small grids a run that fits on one GPU is faster there (the split took 1.07 to 1.10 times as long at 100 x 100 x 100): split only a large grid or one that does not fit.

#### `gpu.how_gpus_share_fields`

- Type: one of "automatic", "direct", "copy"
- Default: `"automatic"`
- Choices:
  - "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
  - "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
  - "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.

Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory (GeForce cards often cannot, and some motherboards' chipsets do not allow it): `nvidia-smi topo -p2p r` shows OK between two GPUs that can and something else, such as CNS (chipset not supported), between two that cannot.

With "copy", and with "automatic" on such a machine, each field a GPU needs is copied into that GPU's own memory just before it is read and dropped when the step no longer needs it; the results are the same either way. The copies cost GPU memory, about three fields' worth on GPU 0 and two on GPU 1 in the default placement ("check_settings" counts it), and time, about eight copies through the computer's memory in each step.

<a id="section-gpu.temperature"></a>
### GPU: temperature (`gpu.temperature`)

#### `gpu.temperature.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`

#### `gpu.temperature.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the temperature's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.velocity"></a>
### GPU: velocity (`gpu.velocity`)

<a id="section-gpu.velocity.x"></a>
### GPU: x velocity (`gpu.velocity.x`)

#### `gpu.velocity.x.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`

#### `gpu.velocity.x.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.velocity.y"></a>
### GPU: y velocity (`gpu.velocity.y`)

#### `gpu.velocity.y.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`

#### `gpu.velocity.y.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.velocity.z"></a>
### GPU: z velocity (`gpu.velocity.z`)

#### `gpu.velocity.z.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`

#### `gpu.velocity.z.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.pressure"></a>
### GPU: pressure (`gpu.pressure`)

#### `gpu.pressure.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`

#### `gpu.pressure.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the pressure's Poisson equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `false`

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y. The two ways choose different constants, so the pressure written with the other setting differs by a uniform offset.

<a id="section-gpu.electric_potential"></a>
### GPU: electric potential (`gpu.electric_potential`)

#### `gpu.electric_potential.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`

#### `gpu.electric_potential.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the electric potential's Poisson equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `false`

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y. The two ways choose different constants, so the electric potential written with the other setting differs by a uniform offset.

<a id="section-lyapunov_exponents"></a>
### Lyapunov exponents and the attractor dimension (`lyapunov_exponents`)

A file that gives number_of_exponents_to_find, time_steps_per_interval, perturbation_length and warm_up_time_steps_before_measuring, and not null, measures the Lyapunov exponents of the flow that the rest of the file describes: "run" makes the measurement in place of a run, and "check_settings" says what the measurement needs and how long it takes. A file that leaves those four null, as they are, does not measure anything, and one that gives some and not all of them is refused. program.use_gpus says where to measure and may stay null. A solver of the measurement needs every field on one GPU: the gpu settings put them there, or program.use_gpus puts a complete solver on each of several GPUs. A measurement writes no file of a run and prints nothing while it goes, so a file that measures may not switch on any setting that writes or prints: leave those out, or give them as false. The one setting of output that a measurement uses is write_lyapunov_progress_every_this_many_intervals, which has it write a file of its progress that can be read while it goes. The program steps the flow, from its restart file if restart.resume_from_this_restart_file names one, together with one perturbed copy of it for each exponent. After every interval the perturbations are made orthonormal again, and an exponent is the average growth rate of its perturbation, per unit of simulated time. The Kaplan-Yorke dimension is found from the exponents in decreasing order; if their sum is not negative it is only a lower bound, printed with >=, and more exponents are needed. How long a measurement is, is numerics.total_time: the simulated time of all its intervals together, after the start-up and the warm-up, which must be a whole number of intervals of time_steps_per_interval steps each. A measurement takes (number_of_exponents_to_find + 1) * those intervals * time_steps_per_interval steps of the solver at most, fewer if its estimates settle first, and the warm-up steps, and prints nothing until it is done, unless a progress file is asked for. Each of those four settings is null until the file gives it, because how long a measurement must be, and how small its perturbations, depend on the flow, and only the person who asks knows. The fifth, warm_up_time_steps_taken_in_single_precision, asks for nothing: it is false unless the file gives a number, and then the warm-up takes that many of its first steps in single precision. The last two, compare_estimates_every_this_many_intervals and number_of_estimates_compared, ask for nothing either: they are false unless the file gives both, and a number in numerics.stop_early_when_largest_residual_is_below, which a measurement reads as how little its latest estimates may differ by; then the measurement compares them, ends once they have settled, and flags in its report the exponents that have not.

#### `lyapunov_exponents.number_of_exponents_to_find`

**How many of the largest exponents to find.**

- Type: whole number, at least 1, or null for "not set"
- Default: `null (not set)`
- Cost: A state is the nine arrays of a checkpoint (the current level of the temperature and the three velocities, the pressure, and the old level of the four): about 31 million numbers on a 150 x 150 x 150 grid, 247 MB in double precision. A measurement keeps two states, and two more for each exponent, on the GPU beside the solver's own memory: 1.5 GB for two exponents on that grid.

Each exponent needs a perturbed copy of the flow beside the flow itself. The Kaplan-Yorke dimension is found only if the exponents add up to a negative number; with too few of them the report gives a lower bound, and says to ask for more.

#### `lyapunov_exponents.time_steps_per_interval`

**Time steps of numerics.time_step_size in one interval.**

- Type: whole number, at least 1, or null for "not set"
- Default: `null (not set)`

An exponent is the average, over the intervals, of the growth rate of its perturbation, per unit of simulated time. The time that the exponents are averaged over is at most numerics.total_time, which is a whole number of intervals of this many steps of numerics.time_step_size each. The perturbations are made orthonormal again at the end of each interval, so an interval should be short enough that they are still small when it ends. Use many intervals: the exponents of a run of a few, such as a first check that the program runs, are not to be read. The first interval carries a one-time transient, because the part of the random perturbation that is not divergence free is projected away by the first step. Exponents that come out of decreasing order have not settled, and the report says so.

#### `lyapunov_exponents.perturbation_length`

**The length of each perturbation in the Euclidean norm over every number of the state.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`

About 1e-6 in double precision. A perturbation much smaller is lost in the rounding of the state, and one much larger is no longer small beside the variation of the flow, so that what grows is not what the linearised flow grows. The length is over every number of the state, about 31 million on a 150 x 150 x 150 grid, so 1e-6 is about 2e-10 for each number, which a number in single precision (numerics.floating_point_precision) cannot hold. In single precision the length must be far larger, and a length is found by measuring a few intervals at several and taking one where the exponents stop changing.

#### `lyapunov_exponents.warm_up_time_steps_before_measuring`

**Steps that the unperturbed flow takes first, which are not measured.**

- Type: whole number, at least 0, or null for "not set"
- Default: `null (not set)`

The exponents are those of the part of the flow that the measurement reaches, so a flow that does not start on its attractor needs a long warm-up, or a restart file from the end of an earlier run (restart.resume_from_this_restart_file). 0 is allowed, for a flow that starts where the exponents are wanted.

#### `lyapunov_exponents.warm_up_time_steps_taken_in_single_precision`

**Of the warm-up steps, how many are taken first in single precision, which is faster; false takes every step in the precision of the run.**

- Type: false, or a whole number that is at least 1; 0 means false
- Default: `false`
- Cost: A step in single precision takes less than a step in double precision, and "check_settings" times both and adds them up. The solver in single precision is built, and gone, before the solver of the measurement is built, so the GPUs hold no more than they do without this setting. The flow goes through the computer's memory between the two, which takes seconds.

The warm-up is most of a long measurement. Its first this many steps are taken in single precision, which a GPU takes a good deal faster where its double precision is slow; the flow is then converted to double precision, the rest of the warm-up is taken in double precision, and so is the measurement, whose perturbations are too small for single precision (see perturbation_length).

A flow in single precision rounds differently and follows a path of its own, and it may settle on an attractor that is a little different. The steps that are left of the warm-up, warm_up_time_steps_before_measuring less this number, are what bring the flow onto the attractor of the double precision flow, so leave enough of them, and before relying on this setting compare a short measurement on a coarse grid with and without it.

It may not be more than warm_up_time_steps_before_measuring, numerics.floating_point_precision must be double, and the file must give the other settings of lyapunov_exponents, since only a measurement has a warm-up. The progress file counts the steps of both precisions.

#### `lyapunov_exponents.compare_estimates_every_this_many_intervals`

**The intervals between the estimates that are kept and compared for settling; false looks at none.**

- Type: false, or a whole number that is at least 1; 0 means false
- Default: `false`
- Cost: An estimate is read from the GPUs after this many intervals, which makes the program wait for them; it should not be 1 for intervals of few steps.

The first estimate is kept after this many intervals, the next after as many again, and so on, and the latest number_of_estimates_compared of them are compared. The measurement cannot end before this times number_of_estimates_compared intervals, so numerics.total_time must hold at least that many, and the stretch of the run that the compared estimates span is this times one less than number_of_estimates_compared.

Give numerics.stop_early_when_largest_residual_is_below, which a measurement reads as how little the estimates may differ by, and the two settings that say how to compare them, compare_estimates_every_this_many_intervals and number_of_estimates_compared, or none of them. A file that gives none takes every interval of numerics.total_time, and cannot say which of its exponents have settled, beyond a note when they are out of decreasing order.

#### `lyapunov_exponents.number_of_estimates_compared`

**How many of the latest estimates are compared for settling; false looks at none.**

- Type: false, or a whole number that is at least 2; 0 means false
- Default: `false`
- Cost: Nothing: the estimates are a few numbers each.

The latest this many of the estimates that compare_estimates_every_this_many_intervals keeps are compared, and the oldest is dropped when another is kept. More of them make a stricter test, since every one of them must lie within numerics.stop_early_when_largest_residual_is_below of the others, and a longer stretch of the run.

Give numerics.stop_early_when_largest_residual_is_below, which a measurement reads as how little the estimates may differ by, and the two settings that say how to compare them, compare_estimates_every_this_many_intervals and number_of_estimates_compared, or none of them. A file that gives none takes every interval of numerics.total_time, and cannot say which of its exponents have settled, beyond a note when they are out of decreasing order.
