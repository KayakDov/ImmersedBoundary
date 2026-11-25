# cfdSolver

The GPU version of your three-dimensional convection solver: a C++/CUDA port of the Fortran program (`ConvMain_3D_Q2D.f90`
and the files it calls). It does what that program does. One text file in JSON format takes the place of `Conv.dat` and of
every choice that the original made you edit in its source and recompile, so you never need to touch the C++ or the CUDA.

| File | What it is |
|---|---|
| `README_Alex_CFD_ENGINE.md` | This file: set the program up, run it, write the JSON file, read what a run leaves behind, and fix what goes wrong. |
| `CONFIG_GUIDE.md` | Where each line of Conv.dat, and each of the original's other switches, went in the JSON file. |
| `CONFIG_REFERENCE.md` | The reference manual: every setting with its type, default, range, the Fortran it replaces, and what it costs. |
| `example_config.json` | A complete file with every setting written out and explained line by line. |

Sections 1 and 2 take you from nothing to a finished run. Section 3 explains the JSON file, and section 4 answers "how do I
change ...". Section 7 is for when something goes wrong, and section 8 says how far the program has been checked against the
original, and where it differs.

1. Setting the program up (once)
2. Your first run: the Conv.dat that ships with the original
3. The JSON file
4. How do I change ...
5. While it runs, and what it leaves behind
6. Stopping, continuing and restarting
7. When something goes wrong
8. Against the original: what has been checked, and what differs
9. For whoever looks after the build

## 1. Setting the program up (once)

### 1.1 What the machine needs

| You need | Check it with | Notes |
|---|---|---|
| An NVIDIA GPU and its driver | `nvidia-smi -L` | One line per GPU, numbered from 0. The program uses these numbers (section 2.2). |
| The CUDA toolkit | `nvcc --version` | The build finds the toolkit by itself; section 9.1 says what to do if it picks the wrong one. |
| CMake, version 3.24 or newer | `cmake --version` | CMake is the tool that builds the program. |
| C, C++ and Fortran compilers | `gfortran --version` | The library under the program has Fortran interfaces, so the build needs a Fortran compiler too. Intel's oneAPI compilers are used if they are installed in the usual place. |
| Network access, the first time | | The first build downloads GoogleTest, the framework that the tests use. |

### 1.2 Build it

From the project folder, the one that holds `CMakeLists.txt`, `src` and `Tests`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

The first build takes a while. When it ends, the program is the file `build/cfdSolver`. Two variations:

- If the first command stops with a complaint about VTK, a graphics library that an unrelated viewer in the library wants,
  add `-DBUILD_LORENZ_VIEWER=OFF` to it and run both commands again.
- To build the program alone, without the tests and benchmarks, add a target to the second command:

```sh
cmake --build build --config Release --target cfdSolver
```

### 1.3 Make the command available, and look at it

```sh
export PATH="$PATH:$PWD/build"      # run from the project folder; afterwards the name cfdSolver works in any folder
cfdSolver --help                    # prints the list of commands that section 3.4 explains
```

To keep this in every new terminal, put the same `export` line in your shell's start-up file, with the full path of the build
folder where `$PWD/build` stands. Every example below types `cfdSolver` alone; if you do not set the path, type the full path of
`build/cfdSolver` instead. The commands in this file are for the bash shell; another shell sets the path and writes the file in its
own way.

### 1.4 A test run that takes seconds

This runs a tiny case (6 grid intervals along each axis, 6 time steps) on GPU 0, and so shows that the program, the GPU and the
output folder work, before you spend minutes on a real run. Section 3 explains what the lines of the file mean.

```sh
mkdir -p ~/cfd_runs/smoke_test && cd ~/cfd_runs/smoke_test
cat > smoke_test.json <<'EOF'
{
  "grid": {
    "number_of_grid_intervals_along_x": 6,
    "number_of_grid_intervals_along_y": 6,
    "number_of_grid_intervals_along_z": 6
  },
  "physics": {
    "aspect_ratio_x_length_over_z_height": 1.0,
    "width_ratio_y_length_over_z_height": 1.0,
    "grashof_number": 1000.0,
    "biot_number": 0.0,
    "prandtl_number": 0.054,
    "hartmann_number": 10.0
  },
  "numerics": {
    "simulated_time_to_advance_in_this_run": 5.5e-4,
    "stop_early_when_largest_residual_is_below": 0,
    "print_progress_every_this_many_time_steps": 2
  },
  "temperature": {
    "boundary_condition_on_x_walls": "dirichlet",
    "boundary_condition_on_y_walls": "neumann",
    "boundary_condition_on_z_walls": "neumann"
  },
  "electric_potential": {
    "boundary_condition_on_x_walls": "neumann",
    "boundary_condition_on_y_walls": "neumann",
    "boundary_condition_on_z_walls": "neumann"
  },
  "gpu": {
    "temperature":        { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity_x":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity_y":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity_z":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "pressure":           { "gpu_index_that_holds_and_solves_this_field": 0 },
    "electric_potential": { "gpu_index_that_holds_and_solves_this_field": 0 }
  }
}
EOF
cfdSolver --check-config smoke_test.json
cfdSolver smoke_test.json
echo "exit code: $?"
```

Four things in this file are chosen for the test. `numerics.simulated_time_to_advance_in_this_run` is 5.5e-4, which at the time
step of 0.0001 takes 6 steps. `numerics.stop_early_when_largest_residual_is_below` is 0, so the stopping test of section 5.1
cannot end the run before its 6 steps are done. `numerics.print_progress_every_this_many_time_steps` is 2, so that the screen
shows three progress reports (after steps 2, 4 and 6). The `gpu` block puts every field on GPU 0, which is what a machine with
one GPU needs (section 2.2).

The run should end within seconds with the exit code 0, having printed the lines that section 2.4 shows, and the folder then holds
the files that section 5.3 lists. If it does not, section 7 is the place to look.

## 2. Your first run: the Conv.dat that ships with the original

### 2.1 The file

The smallest file that runs is the Conv.dat that ships with the original, and no more: the 16 settings that every Conv.dat must
give. Everything else is left out, and a setting that is left out does what your original program does. The comment line above
each section names the lines of Conv.dat that it replaces. A test reads this block and checks it against the shipped Conv.dat.

```json
{
  // Conv.dat: Nx, Ny, Nz
  "grid": {
    "number_of_grid_intervals_along_x": 100,
    "number_of_grid_intervals_along_y": 100,
    "number_of_grid_intervals_along_z": 100
  },

  // Conv.dat: Aspect ratio, Width ratio, Grashof number, Biot number, Prandtl number, Hartmann number
  "physics": {
    "aspect_ratio_x_length_over_z_height": 1.0,
    "width_ratio_y_length_over_z_height": 1.0,
    "grashof_number": 1.85185185e7,
    "biot_number": 0.0,
    "prandtl_number": 0.054,
    "hartmann_number": 1000.0
  },

  // Conv.dat: Time, the simulated time that this run adds to the clock
  "numerics": {
    "simulated_time_to_advance_in_this_run": 0.1
  },

  // Conv.dat: EVD_BCx, EVD_BCy, EVD_BCz ("dirichlet" is its 0, "neumann" its 1)
  "temperature": {
    "boundary_condition_on_x_walls": "dirichlet",
    "boundary_condition_on_y_walls": "neumann",
    "boundary_condition_on_z_walls": "neumann"
  },

  // Conv.dat: the three EVD_Pot lines (all 1 in the shipped file, so "neumann")
  "electric_potential": {
    "boundary_condition_on_x_walls": "neumann",
    "boundary_condition_on_y_walls": "neumann",
    "boundary_condition_on_z_walls": "neumann"
  }
}
```

What the other lines of Conv.dat became is in `CONFIG_GUIDE.md`: for example the time step `Htime` is
`numerics.time_step_size`, the stopping residual `EpsCnv` is `numerics.stop_early_when_largest_residual_is_below`, and `Iprint`,
which the original uses for two jobs, is `numerics.print_progress_every_this_many_time_steps` and
`restart.write_checkpoint_every_this_many_time_steps`. When your file leaves them out, they are the numbers that the shipped
Conv.dat has: a time step of 0.0001, a stopping residual of 0.000001, and a progress report and a checkpoint every 1000 steps.

### 2.2 How many GPUs does the machine have?

Run `nvidia-smi -L`. It prints one line per GPU.

- **Two or more GPUs.** Add nothing. The default split puts the temperature, the x velocity and the pressure on GPU 0, and the
  y velocity, the z velocity and the electric potential on GPU 1, so the work is shared by two GPUs. A third GPU is not used
  unless you ask for it (section 4).
- **One GPU.** Add this section to your file, just before its last closing brace, and put a comma after the section above it.
  It puts every field on GPU 0. Without it, the run stops at the start with a message that says `invalid device ordinal`,
  because the default split asks for a GPU numbered 1, and there is none.

```json
  "gpu": {
    "temperature":        { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity_x":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity_y":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity_z":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "pressure":           { "gpu_index_that_holds_and_solves_this_field": 0 },
    "electric_potential": { "gpu_index_that_holds_and_solves_this_field": 0 }
  }
```

The numbers are CUDA's. They are the numbers that `nvidia-smi -L` prints when the machine's GPUs are all of one model. On a
machine that mixes models, start the program with `CUDA_DEVICE_ORDER=PCI_BUS_ID` in front of its name to make them match. On a
shared machine, `CUDA_VISIBLE_DEVICES=2,3` in front of the name makes the program see only the physical GPUs 2 and 3, as its GPU
0 and GPU 1. Both are standard CUDA settings and not something this program adds.

### 2.3 Run it

```sh
mkdir -p ~/cfd_runs/first && cd ~/cfd_runs/first
# save the file of section 2.1 here as my_run.json, with the gpu section of 2.2 added if you have one GPU, then:
cfdSolver --check-config my_run.json
cfdSolver my_run.json
```

`--check-config` reads the file and runs nothing. It lists every mistake in one go, or else prints every setting with its value
and whether the file or the default supplied it. A run writes its files into the folder it is started from, unless the file
names another one with `output.output_directory`, so give each case its own folder.

A 100 x 100 x 100 case like this one took 67 seconds on a laptop GPU with 4 GiB of memory (section 8). To watch a run from a
second terminal, in the same folder:

```sh
tail -f Conv.out
```

### 2.4 What you see

The screen shows the Nusselt number and the kinetic energy of the starting flow, then a two-line progress report every
`numerics.print_progress_every_this_many_time_steps` steps (1000 unless you say otherwise), then the closing report. The numbers
here are left out; section 5.1 says what each part means.

```text
 Initial: Nu= ...   Ekin= ...

  Istp=  1000   Time Step=     0.0001   Time=            0.1   End Time=            0.1
  RNSx= ...  RNSy= ...  RNSz= ...  RTmpr= ...  RDP= ...
 Time integration lasted ...   seconds
           Nusselt number  = ...
  Midplane Nusselt number  = ...
            kinetic energy = ...
      2D Nusselt number  = ...
      2D kinetic energy  = ...
 MaxPsi_average= ...
```

Conv.out holds the progress reports and the closing report too, after a header line and the three mesh tables. It leaves out the
three things that the original prints to the screen only: the starting Nusselt number and kinetic energy, the integration time,
and MaxPsi_average.

## 3. The JSON file

### 3.1 What a file looks like

A file is a set of sections, and each section is a set of settings. Each setting is a name, a colon and a value. The names are
long on purpose: a name says what the setting does, so that a file can be read without the manual. The names that earlier
versions of this program used still work, so an older file still runs.

```text
{                                                  the whole file is one pair of braces
  "grid": {                                        a section: its name in double quotes, a colon, then its settings in braces
    "number_of_grid_intervals_along_x": 100,       a setting: its name in double quotes, a colon, its value
    "number_of_grid_intervals_along_y": 100,       a comma after every setting except the last one of its section
    "number_of_grid_intervals_along_z": 100
  },                                               a comma after every section except the last one of the file
  "physics": {
    ...
  }
}
```

The kinds of value, and how they are written:

```text
a whole number          100            9000
a real number           0.054          18518518.5      1.85185185e7      0.0001      1e-4
a switch                true           false
a word                  "neumann"      "dirichlet"     (always in double quotes; so is a file name: "checkpoint.cfdc")
nothing                 null           (the setting is not set)
a list                  [1.17114, 3.32]
```

The sections, and what each holds:

| Section | What it holds |
|---|---|
| `"grid"` | The number of grid intervals along x, y and z. |
| `"physics"` | The six physical numbers of Conv.dat: the two cavity ratios, and the Grashof, Biot, Prandtl and Hartmann numbers. |
| `"numerics"` | The time step, how much time to advance, when to stop early, how often to report. |
| `"initial_conditions"` | The values that a fresh run starts from. |
| `"temperature"` | The boundary condition of the temperature on each pair of walls, and whether its equation is stationary. |
| `"electric_potential"` | The boundary condition of the electric potential on each pair of walls. |
| `"mesh"` | How strongly the grid lines crowd towards the walls. |
| `"time_averaging"` | Time averages and Fourier amplitudes. |
| `"diagnostics"` | The original's checks of divergence and conservation. |
| `"history_probe"` | Where History.dat samples the flow. |
| `"restart"` | Resuming from a file, starting on a different grid, and how often checkpoints are written. |
| `"output"` | Which files are written, how often, and into which folder. |
| `"gpu"` | Which GPU holds and solves each field, and which solver it uses. |

### 3.2 What a file must say, and what it may leave out

A file must give what every Conv.dat gives: the grid, the six physical numbers, the time to advance, and the boundary conditions of
the temperature and of the electric potential. These 16 settings are the file of section 2.1. The program refuses to start
without them, and names the missing one. Everything else may be left out, and then **it does what your original program does**.
Where Conv.dat holds the number, the default is the number in the Conv.dat that ships with the original. Where the original's
source decides, the default is what the source does, with a feature that the source has commented out, or never uses, off. A test
states, for every setting, what the original does and the line of its source that says so, and fails if a default is anything
else.

| Setting | Default | The original |
|---|---|---|
| Time step, stopping residual, progress interval | 0.0001, 0.000001, every 1000 steps | `Htime`, `EpsCnv` and `Iprint` of the shipped Conv.dat |
| Step limit | None | The original reads `ItMax` and never uses it; `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` makes it a limit |
| Mesh | tanh clustering of strength 10 on every axis, no sine law | `MeshStretch.f90` |
| Starting flow | x velocity 0.00001, everything else 0.000001 | `Init` |
| Thomas algorithm | The temperature and the three velocities; not the pressure or the potential | `time_step_Q2D.f90` and `EM_forcing.f90` |
| Time averages, Fourier modes, conservation checks, stationary temperature | Off | `I_Fourier`, `Icheck` and `Istat` of the shipped Conv.dat |
| The `Initial: Nu=` line, the mesh tables in Conv.out, Serie.dat and History.dat every step, Conv.ddd | On | Printed or written by the original without being asked |
| A new Conv.out for each run | On | The original opens Conv.out without `position='append'`; it appends to Serie.dat, History.dat and Cpu.dat |
| Tecplot field snapshots, SteadyState.ddd, Pres_av.dat, the conduction profile in the y-averaged temperature, the timing in Cpu.dat | Off | Commented out in the original, or never written |

`CONFIG_GUIDE.md` has the full table, line by line. The GPU split has no original, because the original ran on the CPU.

### 3.3 Finding and checking settings

These commands read your file or the program's table of settings, and need no GPU. They are the quickest way to learn the names.

```sh
cfdSolver --list-settings          # every setting, with a one-line summary
cfdSolver --explain restart        # the full documentation of every setting that mentions the word
cfdSolver --explain EpsCnv         # the same, found by the name of a Fortran variable
cfdSolver --check-config my_run.json
```

`--explain` takes any word: a Fortran variable such as `Iprint`, a file such as `Cpu.dat`, or a subject such as `restart` or
`thomas`. `--check-config` prints the effective value of every setting, and for each one says `(from the file)` or `(default)`.
Read that list once before a long run: it is the quickest way to see that a setting you meant to change has changed, and that a
setting you left out is what you expect.

### 3.4 The commands

| Command | What it does |
|---|---|
| `cfdSolver <config.json>` | Runs the simulation the file describes. |
| `cfdSolver --check-config <config.json>` | Checks the file, reports every mistake in one go, and otherwise prints every setting's effective value and whether the file or the default supplied it. Runs nothing. |
| `cfdSolver --explain <word>` | Documents every setting whose name, earlier name, Fortran variable or summary contains the word. |
| `cfdSolver --list-settings` | Lists every setting with a one-line summary. |
| `cfdSolver --example-config` | Prints the complete, commented example file. Start from it with `cfdSolver --example-config > my_run.json`. |
| `cfdSolver --reference-manual` | Prints the reference manual of every setting, in Markdown. |
| `cfdSolver --help` | Prints this list. |

### 3.5 If you write Fortran: what JSON does differently

JSON is stricter than a Conv.dat, and a few habits of Fortran do not carry over. For a slip of punctuation the program reports the
line where it noticed it, and section 7 shows the messages. This is the list of the slips to expect:

```text
In Conv.dat or in Fortran           In the JSON file
1.85185185D+07   (a D exponent)    1.85185185e7   or   18518518.5      (an e exponent, or none)
1000.            (nothing after .) 1000.0   or   1000                   (a digit after the point, or no point)
.5                                 0.5                                  (a digit before the point)
.true.   .false.                   true   false                         (lower case, no dots)
1 or 0 as a switch                 true or false                        (three switches mean the opposite, see 3.6)
'neumann'    (single quotes)       "neumann"                            (double quotes only)
! a comment                        // a comment                         (a whole line, or after a setting)
```

- A comma follows every setting and every section except the last one inside its braces. A comma before a closing brace is an
  error, and so is a missing comma between two settings.
- A section may appear once in the file. Two sections of the same name are an error, because the second would silently replace
  the first.
- A line that begins with `//` is a comment, and so is the part of a line after `//`. An entry whose name begins with an
  underscore is ignored, in the file or inside a section, which gives you a place for a note to yourself, and a way to switch a
  setting off for a while: write `"_time_step_size": 0.00005` and the program uses the default time step.
- Names are written exactly as they appear in this manual, in lower case. The values `"dirichlet"` and `"neumann"` may be
  written with a capital letter.
- A whole number may be given where a real number is expected (`"biot_number": 0`), but not the other way round: a grid size
  of 100.5, or a number in quotes, is an error.

### 3.6 Three switches that mean the opposite of the original's

Conv.dat uses 0 for "do it" in three places. The JSON switches say what they do, so a switch that is true does it.

| In Conv.dat | In the JSON file | A 0 in Conv.dat is | A 1 in Conv.dat is |
|---|---|---|---|
| Icheck | `diagnostics.print_conservation_checks_to_terminal` | true: make the checks | false |
| Istat | `temperature.solve_as_stationary_without_time_derivative` | true: solve the stationary equation | false |
| I_Fourier | `time_averaging.accumulate_time_averages_and_fourier_modes` | true: make the Fourier integrals | false |

The shipped Conv.dat has all three at 1, which is why all three settings are false when the file leaves them out.

## 4. How do I change ...

### 4.1 How to use this section

Each recipe shows the lines of one or more sections, as they stand in a file. If your file already has a section of that name, put
the recipe's lines into it, and delete an older line for the same setting; if it has none, add the whole section. A section
must appear once, and the commas must be right (section 3.5). Recipes combine: the lines of two recipes for the same section go
into one section. Every recipe below has been checked with `cfdSolver --check-config`.

| I want to | Settings |
|---|---|
| Use another grid | `grid.number_of_grid_intervals_along_*` (each at least 2) |
| Use other physical numbers or another cavity shape | `physics.grashof_number`, `physics.prandtl_number`, `physics.hartmann_number`, `physics.biot_number`, `physics.aspect_ratio_x_length_over_z_height`, `physics.width_ratio_y_length_over_z_height` |
| Use other boundary conditions | `temperature.boundary_condition_on_x_walls` and the same for y and z; `electric_potential.boundary_condition_on_x_walls` and the same for y and z. Each is "dirichlet" or "neumann" |
| Run for a longer or a shorter time | `numerics.simulated_time_to_advance_in_this_run` |
| Use another time step | `numerics.time_step_size` |
| Stop when the flow is steady | `numerics.stop_early_when_largest_residual_is_below`. It is already 0.000001 by default; 0 never stops early |
| Stop after a number of steps | `numerics.maximum_number_of_time_steps` together with `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` |
| Have progress reports more or less often | `numerics.print_progress_every_this_many_time_steps` |
| Continue a run, or start from the original's Conv.ddd | `restart.resume_from_this_restart_file` (4.3) |
| Start on a different grid, as Mesh_Intrp did | `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` (4.4) |
| Save checkpoints more or less often, or save disk space | `restart.write_checkpoint_every_this_many_time_steps`, `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint` |
| Make time averages and Fourier amplitudes | `time_averaging.accumulate_time_averages_and_fourier_modes`, `time_averaging.fourier_angular_frequencies` (4.5) |
| Get Tecplot snapshots of the final fields and the other optional files | `output.write_tecplot_field_snapshots_at_end_of_run`, `output.write_steady_state_ddd_at_end_of_run`, `output.write_pres_av_dat_pressure_average`, `output.write_wall_clock_seconds_to_cpu_dat` (4.6) |
| Write the files into another folder | `output.output_directory` |
| Write fewer lines to Serie.dat and History.dat | `output.write_serie_dat_and_history_dat_every_this_many_time_steps`, or `output.write_serie_dat_and_history_dat` to switch them off |
| Keep the old Conv.out and add to it | `output.append_to_an_existing_conv_out_instead_of_replacing_it` |
| Change where the grid lines crowd | `mesh.tanh_clustering_strength_for_all_axes` and the setting for one axis (4.7) |
| Move the probe of History.dat | `history_probe.x_position_of_probe`, `history_probe.y_position_of_probe`, `history_probe.z_position_of_probe` |
| Change the starting values of a fresh run | `initial_conditions.initial_x_velocity_everywhere` and its four neighbours |
| Get the original's conservation checks | `diagnostics.print_conservation_checks_to_terminal`, `diagnostics.conservation_check_every_this_many_time_steps` |
| Solve the temperature as a stationary equation | `temperature.solve_as_stationary_without_time_derivative` |
| Choose the GPUs, or the solver of each field | `gpu.temperature.gpu_index_that_holds_and_solves_this_field` and the same for the other five fields (4.8) |

### 4.2 A longer run, a smaller time step, a stricter stop

```json
  "numerics": {
    "simulated_time_to_advance_in_this_run": 2.0,
    "time_step_size": 5e-5,
    "stop_early_when_largest_residual_is_below": 1e-8,
    "print_progress_every_this_many_time_steps": 5000
  }
```

The section must keep `simulated_time_to_advance_in_this_run`, which every file must give. The run ends at the first of: the end
time, a largest residual below the stopping value, and, if you ask for it, a number of steps (section 6.1). The time step is
yours to choose; the program does not check it for stability.

### 4.3 Continue a run

```json
  "numerics": {
    "simulated_time_to_advance_in_this_run": 0.5
  },
  "restart": {
    "resume_from_this_restart_file": "../first/checkpoint.cfdc"
  }
```

The time to advance is the time that this run adds to the clock that the file holds. The path is relative to the folder you run
from. To resume from a Conv.ddd of the original Fortran solver, give its path in the same place; the program finds out by itself
which kind of file it was given. Section 6 has the details.

### 4.4 Start on a different grid

```json
  "grid": {
    "number_of_grid_intervals_along_x": 120,
    "number_of_grid_intervals_along_y": 120,
    "number_of_grid_intervals_along_z": 120
  },
  "restart": {
    "resume_from_this_restart_file": "../first/checkpoint.cfdc",
    "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true
  }
```

The flow of the file is interpolated onto the new grid, as the original's Mesh_Intrp program did, and the run goes on from it. Use
the same cavity ratios and mesh settings as the run that wrote the file. Without the second setting, a file written for another
grid is refused, and the message names both grids. Section 8.3 says where this differs from Mesh_Intrp.

### 4.5 Time averages and Fourier amplitudes

```json
  "time_averaging": {
    "accumulate_time_averages_and_fourier_modes": true,
    "fourier_angular_frequencies": [1.17114, 3.32]
  }
```

The list is the original's `N_Fourier` and `Omega(i)`: its length is the number of frequencies. The sums are made at every time
step, as in the original, whatever the interval of Serie.dat. They start from zero in each run; a checkpoint does not hold them.
As in the original, the flow is replaced by its time average at the end of the run, after the checkpoint, Conv.ddd and the
snapshots are written and before the closing report and the y-averaged files: with time averaging on, the closing report and the
y-averaged files describe the averaged flow, while the checkpoint, Conv.ddd and the snapshots hold the instantaneous flow.

### 4.6 More files at the end of a run, in a folder of their own

```json
  "output": {
    "output_directory": "./run_gr_1e7",
    "write_tecplot_field_snapshots_at_end_of_run": true,
    "write_steady_state_ddd_at_end_of_run": true,
    "write_wall_clock_seconds_to_cpu_dat": true,
    "write_serie_dat_and_history_dat_every_this_many_time_steps": 10
  }
```

The folder is created if it does not exist. Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat are Tecplot text
files; SteadyState.ddd is the five-record binary file that the original's commented-out `Write (4)` lines make.

### 4.7 The mesh

```json
  "mesh": {
    "tanh_clustering_strength_for_all_axes": 10.0,
    "tanh_clustering_strength_along_z_overriding_the_all_axes_value": 6.0
  }
```

The strength is that of the tanh law in the original's `MeshStretch.f90`, which uses 10 on every axis. A strength along one axis
overrides the all-axes value for that axis. `mesh.apply_tanh_clustering_towards_walls` set to false turns the crowding off, and
`mesh.apply_sine_distortion_before_tanh_clustering` brings in the sine law that the original has commented out.

### 4.8 The GPUs and the solvers

```json
  "gpu": {
    "temperature": {
      "gpu_index_that_holds_and_solves_this_field": 0,
      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
    },
    "pressure": {
      "gpu_index_that_holds_and_solves_this_field": 1,
      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
    }
  }
```

This recipe needs two GPUs. Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. A field
that the file leaves out keeps its default: GPU 0 for the temperature, the x velocity and the pressure, GPU 1 for the other three,
the Thomas algorithm for the temperature and the three velocities, and the eigendecomposition for the pressure and the potential,
as in the original. `cfdSolver --explain thomas` says what the second setting trades. Spreading the fields over more GPUs also
lowers the memory that each GPU needs.

### 4.9 The original's checks of conservation

```json
  "diagnostics": {
    "print_conservation_checks_to_terminal": true,
    "conservation_check_every_this_many_time_steps": 100
  }
```

This prints the divergence and conservation checks that the original's `Check` routine prints when `Icheck` is 0, here every 100
steps. The default is off, as with the shipped `Icheck` of 1.

## 5. While it runs, and what it leaves behind

### 5.1 Reading the progress report

```text
  Istp=  1000   Time Step=     0.0001   Time=            0.1   End Time=            0.1
  RNSx= ...  RNSy= ...  RNSz= ...  RTmpr= ...  RDP= ...
```

| Part | Meaning |
|---|---|
| Istp | The number of time steps of this run so far. |
| Time Step | The time step. |
| Time | The simulated time so far: the clock of the file that the run resumed from, if any, plus the time advanced. |
| End Time | The clock at which this run ends: where it started, plus `numerics.simulated_time_to_advance_in_this_run`. |
| RNSx, RNSy, RNSz | The largest change of the x, y and z velocity during the last step. |
| RTmpr | The largest change of the temperature during the last step. |
| RDP | The largest pressure correction of the last step. |

A change is measured as the original's `Dist2D` measures it: as a fraction of the value of the field wherever that value is
larger than 0.1 in size, and as the plain difference where it is smaller. The run ends early when the largest of RNSx, RNSy, RNSz
and RTmpr falls below `numerics.stop_early_when_largest_residual_is_below`, which means that the flow has stopped changing. RDP
is printed but does not take part in that test, as in the original, unless
`numerics.include_pressure_correction_residual_in_stop_test` is on.

After the last step the original's closing report follows, in its own words: the Nusselt number and the kinetic energy of the
final flow, the Nusselt number at the midplane, the same two numbers for the flow averaged along y (labelled 2D), and the largest
magnitude of the y-averaged stream function in the original's scaling (MaxPsi_average).

### 5.2 Exit codes

| Code | Meaning |
|------|---------|
| `0` | The run finished, or a request such as `--check-config` found nothing wrong. |
| `1` | A usage error or a mistake in the file. The message is printed to stderr as `Config error: ...`. Running with no argument, or with more than one, prints the list of commands to stderr and exits with 1; `--help` prints it to stdout and exits with 0. |
| `2` | The simulation itself failed, for example a GPU that is missing, a file to resume from that cannot be read, or a device error. The message is printed to stderr as `Simulation error: ...`. |

### 5.3 The files a run writes

Everything goes into `output.output_directory`, which is the folder you run from unless the file says otherwise. A second run in
the same folder behaves as the original's does: Conv.out starts afresh, Serie.dat and History.dat go on from where they were, so
that a run and the runs that continue it make one series, and the files that the original opens and never writes to are left as
they were found. The other files are replaced.

| File | Contents | When |
|---|---|---|
| `Conv.out` | The run's log: a header line with the grid and the physical numbers, the three mesh tables (grid-line positions and spacings along x, y and z), the progress reports, and the closing report. | Always; each run replaces it unless `output.append_to_an_existing_conv_out_instead_of_replacing_it` is on |
| `Serie.dat`, `History.dat` | One line per time step. Serie.dat holds the time, the kinetic energy and the Nusselt number. History.dat holds the time, then the z velocity and the temperature deviation in the probe cell. | On by default; `output.write_serie_dat_and_history_dat`, `output.write_serie_dat_and_history_dat_every_this_many_time_steps`; the probe cell is set by `history_probe.x_position_of_probe` and its two neighbours |
| `checkpoint.cfdc` | The flow at both time levels, the pressure and the clock, which a later run can resume from. | Every `restart.write_checkpoint_every_this_many_time_steps` steps and at the end |
| `Conv.ddd` | The original's restart file, which the Fortran solver can read. | By default beside each checkpoint; `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint` |
| `Psi_Yaverage.dat`, `Tmpr_Yaverage.dat` | The stream function and the temperature averaged along y, as the original's `Average_flow` writes them (Tecplot text). | At the end of each run |
| `Amplitudes.dat`, `Average_velocity.ddd`, `Tmpr_av.dat`, `Vx_av.dat`, `Vy_av.dat`, `Vz_av.dat` | The Fourier amplitudes and the time averages. Average_velocity.ddd is a binary file. | With `time_averaging.accumulate_time_averages_and_fourier_modes` |
| `Tmpr.dat`, `Vx.dat`, `Vy.dat`, `Vz.dat`, `Pres.dat`, `Potential.dat` | Tecplot snapshots of the final fields. | With `output.write_tecplot_field_snapshots_at_end_of_run` |
| `SteadyState.ddd` | A binary record of the final flow. | With `output.write_steady_state_ddd_at_end_of_run` |
| `Pres_av.dat` | The time-averaged pressure. | With `output.write_pres_av_dat_pressure_average` and time averaging |
| `Cpu.dat` | The wall-clock seconds of the integration. | With `output.write_wall_clock_seconds_to_cpu_dat` |

As the original does, a run also creates SteadyState.ddd, Cpu.dat, Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat, Potential.dat,
Tmpr_av.dat, Vx_av.dat, Vy_av.dat, Vz_av.dat and Pres_av.dat when they are missing, and leaves each empty when nothing fills it.
An empty file is therefore normal. The line `Time integration lasted ... seconds` is always printed to the screen, and Cpu.dat stays
empty unless you ask for it, as in the original.

## 6. Stopping, continuing and restarting

### 6.1 How a run ends

A run ends when it has advanced `numerics.simulated_time_to_advance_in_this_run`, or when every residual falls below
`numerics.stop_early_when_largest_residual_is_below`, whichever comes first. The original has no other way to stop, and its
`ItMax` is read and never used, so by default this program has no step limit either. To end a run after a number of steps, give
`numerics.maximum_number_of_time_steps` and turn on `numerics.stop_run_when_maximum_number_of_time_steps_is_reached`. A run takes
as many steps as it needs: the first step that reaches the end time ends it.

### 6.2 Checkpoints, and a run that is interrupted

A checkpoint, `checkpoint.cfdc`, is written every `restart.write_checkpoint_every_this_many_time_steps` steps (1000 by default)
and at the end of the run. Each one is written to a neighbouring file with the ending `.partial` and then renamed, so a run that
is killed, or a disk that fills, in the middle of a checkpoint never damages the last good one. A run that you stop with Ctrl-C
writes no checkpoint at that moment: resume from the last one that was written, and at most that many steps are lost. A leftover
file ending in `.partial` is the remains of an interrupted write, and can be deleted.

With time averaging on, the checkpoint that ends a run holds the instantaneous flow, and not the average, as the original's
Conv.ddd does; the averages are in the files of section 5.3.

### 6.3 Continuing

To continue a run, give `restart.resume_from_this_restart_file` the path of the `checkpoint.cfdc` or the `Conv.ddd` that it left, and
set `numerics.simulated_time_to_advance_in_this_run` to the time you want to add. The clock goes on from where the file left it;
`restart.reset_clock_to_zero_after_reading` starts it at 0 instead. A run in the same folder goes on writing Serie.dat and
History.dat; a run in another folder starts new ones.

### 6.4 Moving between the Fortran solver and this one

The two programs read each other's restart files:

- `restart.resume_from_this_restart_file` can name a `Conv.ddd` written by the original. The program finds out by itself which kind
  of file it was given; `restart.restart_file_format` can name the kind, so that the program refuses a file of the wrong one.
- Unless `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint` is turned off, the program writes a Conv.ddd
  next to each checkpoint, as the original does. To carry a run on in the Fortran solver, put that file in the Fortran solver's
  folder, give `Iprint` a negative value in its Conv.dat, and have Conv.dat name the same grid.

A Fortran record cannot hold an array of more than 2 GiB, so on a grid of about 640 intervals along each axis or more the program
refuses to start with Conv.ddd on, and says which setting to turn off (section 7). The checkpoint has no such limit.

### 6.5 Starting on a different grid

Set the three grid settings to the new grid, point `restart.resume_from_this_restart_file` at the old file, and turn on
`restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` (section 4.4). As Mesh_Intrp leaves the file it writes,
the old time level then equals the current one and the clock starts at 0.

## 7. When something goes wrong

Messages that begin with `Config error:` come from reading the file, and the run has not started. Messages that begin with
`Simulation error:` come from the run itself. Check the file first: `cfdSolver --check-config my_run.json` lists every mistake in
it at once.

| What you see | What it means, and what to do |
|---|---|
| `cfdSolver: command not found` | The folder with the program is not on your path. Do the first line of section 1.3 again, or type the full path of `build/cfdSolver`. |
| `Config error: Malformed JSON in my_run.json: ... parse error at line 14 ...` | A slip of punctuation. The line number is where the reader noticed it, and the slip is on that line or on the one above. Look for a missing comma, a comma before a closing brace, a D exponent such as 1.85E+07 written with a D, a number like 1000. with nothing after the point, a name without quotes, a single quote, or a missing closing brace. Section 3.5 lists them. |
| `... invalid literal; last read: '1.85185185D'` | A Fortran exponent. Write e, not D. |
| `... invalid number; expected digit after '.'` | A number such as 1000. Write 1000.0 or 1000. |
| `... unexpected string literal; expected '}'` | A comma is missing at the end of the line above the line that is reported. |
| `... unexpected '}'; expected string literal` | A comma stands before a closing brace: remove the one after the last setting of the section. |
| `"physics.grashoff_number" is not a setting the program knows. Did you mean "grashof_number", "prandtl_number"?` | A misspelt name. The message offers the closest valid ones. `cfdSolver --list-settings` has them all. |
| `"physic" is not a section the program knows. Did you mean "physics"? Its contents were not checked.` | A misspelt section name. Its settings are checked after you correct it. |
| `physics.grashof_number is required but missing from the config file` | A setting that every file must give is missing. Add it. |
| `"numerics" appears twice in the top level; the second would silently replace the first, so remove one.` | Two sections of the same name. Put the settings of both into one section. |
| `"numerics.output_directory" is not a setting the program knows. A setting by that name belongs in the "output" section.` | The right name in the wrong section. |
| `grid.number_of_grid_intervals_along_x must be a whole number, but the file gives "100" (text).` | Remove the quotes: numbers are written without them. |
| `temperature.boundary_condition_on_x_walls = "periodic" is not valid; it must be one of "dirichlet", "neumann".` | A setting with a fixed list of choices was given something else. The message lists the choices. |
| `grid.number_of_grid_intervals_along_z must be at least 2, but the file gives 1.` | The program solves genuinely three-dimensional problems only (section 8.3). Messages of this form also report a number below its smallest allowed value. |
| `Simulation error: CUDA Error: invalid device ordinal at ...` | The file asks for a GPU that the machine does not have. On one GPU, put every field on GPU 0 (section 2.2). On more, use only the numbers that `nvidia-smi -L` lists. |
| `Simulation error: ...` with the word memory in it | The grid does not fit in the memory of a GPU. Spread the fields over more GPUs (section 4.8) or use a smaller grid. `nvidia-smi` shows how much memory is in use. |
| `Simulation error: restart: ... was written for a 8x8x8 grid, but this run's grid is 10x8x8.` | The file to resume from is for another grid. Set the three grid settings to the file's grid, or turn on the interpolation (section 4.4). |
| `Simulation error: restart: could not open ... to resume from it` | The path of `restart.resume_from_this_restart_file` is wrong; it is relative to the folder you run from. |
| `Simulation error: restart: restart.restart_file_format says ... but it does not start like one.` | The kind that the setting names is not the kind of the file. Name the right kind, or leave the setting at its default. |
| `Simulation error: cfdSolver: could not create output directory ...` | The folder of `output.output_directory` cannot be made. Check the path and your rights to write there. |
| `Config error: restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint is on, as it is by default, but on a grid of 700 x 700 x 700 intervals ...` | The grid is too large for the original's Conv.ddd. Set that setting to false; the checkpoint is written either way. |
| `libimf.so: cannot open shared object file` | Intel compilers only: the build used them, and their runtime libraries are not on the library path. Install the matching oneAPI runtime, or put its `lib` folder on the path. |
| A run ends after very few steps | The stopping test found every residual below `numerics.stop_early_when_largest_residual_is_below`, which is 0.000001 unless you say otherwise. This is usual when you resume from a flow that has settled. Set it to 0 to stop only at the end time. |
| Nothing is printed for a long time | The progress report comes every 1000 steps unless `numerics.print_progress_every_this_many_time_steps` says otherwise. On a large grid 1000 steps take minutes. `tail -f Conv.out` and `nvidia-smi` show that the run is alive. |
| Several files are empty | Normal. The original opens them and writes nothing unless a switch asks it to (section 5.3). |

If a message is not here, or the advice does not help, keep `Conv.out`, the file you ran and the message, and send them to Dov.
If something you want to change is not in the file, that is a missing setting, and it should be added to the table of settings
rather than done by editing the code: tell him that too.

## 8. Against the original: what has been checked, and what differs

### 8.1 What has been checked

**The program against the Fortran solver.** 26 cases were run through both programs and their files compared, on 23 November 2026,
on an NVIDIA RTX 500 Ada laptop GPU with 4 GiB of memory. All 26 agree. The cases are: the boundary condition of the temperature
and of the electric potential, each changed on one axis at a time; high and low Grashof, Prandtl and Hartmann numbers; cavity
ratios other than 1; a non-cubic grid; a Biot number above 0; a stationary temperature equation; the Thomas algorithm for the
electric potential; the full eigendecomposition in place of the Thomas algorithm for the temperature and the three velocities; a
halved time step; another progress interval; field snapshots; time averaging; and grids from small ones up to 100 x 100 x 100. Compared
are Conv.out (the progress reports and the closing report), Serie.dat, History.dat, Psi_Yaverage.dat and Tmpr_Yaverage.dat, and,
in the cases that write them, the time averages and the field snapshots. Numbers have to agree to a relative difference of 1e-6
plus an absolute 1e-12, and a number that the original prints only to some digits is compared to those digits.

**The Fortran solver used for that comparison is your original as it was modified to use the CUDA library** that this program is
built on (the `CFDSolverModified` project), with the commented-out block that writes the six field snapshots switched on, so that
the snapshots can be compared. So the comparison shows that this program does what that Fortran program does. It is not a
comparison with the unmodified original running on the CPU.

**The tests.** The program's own 247 unit tests ran on that machine and none failed; 4 of them need two GPUs, and skipped
themselves there.

**Speed.** On the 26 cases the program ran from 1.8 to 3.9 times faster than that Fortran solver, which already uses the library.
The largest case, 100 x 100 x 100, took 67 seconds against 262. The speed against the unmodified original on the CPU has not been
measured.

### 8.2 What has not been checked

- A comparison with the unmodified Fortran original on the CPU.
- A run on two or more GPUs on real hardware. The default split needs two, and the four tests that use two GPUs have not run.
- A grid larger than 100 x 100 x 100, and the memory that a grid needs. No table of memory against grid size has been measured.
  The 100 x 100 x 100 case ran with all six fields on one GPU of 4 GiB.
- The Thomas algorithm for the pressure, `gpu.pressure.use_thomas_algorithm_instead_of_eigendecomposition_along_y`. It leaves the
  pressure with another additive constant than the eigendecomposition does (section 8.3), so the Pres.dat of such a run cannot be
  compared with the original's point by point, and no such case is part of the comparison.
- Amplitudes.dat and Average_velocity.ddd against the Fortran solver's. The time averages are compared, and these two files are
  tested by the program's own tests only.
- The exact message of a one-GPU machine when the file asks for a second GPU (section 2.2). CUDA raises it, and its text for a
  GPU number that does not exist is `invalid device ordinal`, but it has not been seen on such a machine.

### 8.3 Where it differs from the original

| Difference | What it is |
|---|---|
| No quasi-two-dimensional runs | The original allowed Nz = 1. The program solves genuinely three-dimensional problems only, and each of the three grid settings must be at least 2. |
| Nusselt numbers after time averaging | With time averaging on, the original adds the conduction profile to the temperature before it prints the closing Nusselt number and the midplane Nusselt number, and both numbers already contain that profile, so the original counts it twice in them. This program counts it once. In that one case the two numbers differ from the original's. |
| Pressure and potential | They are determined only up to an additive constant, and which constant a solver leaves depends on how it solves. When you compare Pres.dat or Potential.dat with a file from another solver route, compare differences between points, or subtract a reference value first. |
| The first grid line in the mesh tables | It prints as exactly 0.000. The original prints a rounding residue of about 1E-16 there, which depends on the maths library. |
| Cpu.dat | It holds wall-clock seconds, not CPU seconds, because the work is on the GPUs. |
| Interpolating a restart onto another grid | The original's Mesh_Intrp builds its meshes with its own copy of the clustering law, with a strength of 13 on every axis, while the solver's `MeshStretch.f90` uses 10. This program builds both meshes from the run's own mesh settings, which are 10 on every axis unless the file says otherwise, so the interpolated flow sits on the mesh that the solver uses, and the result differs from Mesh_Intrp's wherever the strength is not 13. Where the new grid is finer, a pressure point nearer a wall than the file's first or last pressure cell centre is extrapolated from the file's two nearest cells; the original treats the last point by a fixed rule, and for the first point its search runs past the end of its arrays, so what it gives there depends on what memory holds. |
| What the original has that the program does not | Eigenvalues.dat, which the original has in a comment as a debugging aid, and the number of CPUs, `Ncpus`, which means nothing on a GPU. |
| Precision | All arithmetic is in double precision, as in the original. |

## 9. For whoever looks after the build

Everything in sections 1 to 8 is for running the program. This section is the rest of the build.

The build is a single CMake project (the root `CMakeLists.txt`) for Linux and Windows. It looks for its CUDA toolkit, its GPU
architecture and, on Linux, its compilers, rather than fixing them, so the same commands work on different machines. It needs
CMake 3.24 or newer and working C, C++, CUDA and Fortran compilers. Adding or removing a source file in `src/` or `Tests/` needs no
change to `CMakeLists.txt`: the lists of sources are globbed, and CMake looks again at every build.

### 9.1 Prerequisites in more detail

- **CUDA toolkit.** Found at configure time: the build asks `nvidia-smi` for the newest CUDA version that the installed driver
  supports, searches the standard install locations (NVIDIA HPC SDK, `/usr/local/cuda-*` on Linux, `C:/Program Files/NVIDIA GPU
  Computing Toolkit/CUDA/v*` on Windows, `$CUDA_PATH`, `~/cuda-*`), and picks the newest toolkit that the driver supports. To
  choose one, pass `-DCUDA_TOOLKIT_VERSION=12.9`, or point at an install with `-DCUDAToolkit_ROOT=/path/to/toolkit`.
- **GPU architecture.** The default is `-DCMAKE_CUDA_ARCHITECTURES=native`, which targets the GPU that is in the build machine.
  On a machine with no GPU, such as a cluster login node, give the architecture of the GPUs that will run the program, for
  example `-DCMAKE_CUDA_ARCHITECTURES=89`.
- **Compilers.** On Linux, Intel's oneAPI compilers (`icx`, `icpx`, `ifx`) are found and preferred if they are installed under
  `/opt/intel/oneapi/compiler/` (or `$HOME/intel/oneapi/...`, or `$ONEAPI_ROOT`); otherwise CMake's own default compilers are
  used. Set `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` and `CMAKE_Fortran_COMPILER` to choose others. Windows has no such search: it
  uses the toolchain that is configured, for example MSVC and an installed Fortran compiler. With the Intel compilers on Linux, if
  configuring prints `libintlc.so not found`, the program may fail when it runs with `libimf.so: cannot open shared object file`;
  install the matching oneAPI runtime, or make its `lib` folder findable.
- **GoogleTest** is fetched at configure time, so the first configuration needs network access.
- **VTK** is wanted by default, but is optional. A viewer of Lorenz phase portraits, unrelated to the CFD solver, is built into the
  library by default and needs VTK (`CommonCore`, `CommonDataModel`, `InteractionStyle`, `RenderingCore` and `RenderingOpenGL2`).
  Without VTK, configure with `-DBUILD_LORENZ_VIEWER=OFF`.

### 9.2 Build products

| Target | What it is |
|---|---|
| `cfdSolver` | The solver executable that sections 1 to 8 describe. |
| `run_unit_tests` | The GoogleTest binary: the unit tests, and the tests of `cfdSolver`, including the comparison with the Fortran solver (see 9.4). |
| `run_benchmarks` | The benchmark binary. It is deliberately not run by `ctest`. |
| `CudaBandedLib` | The static library that the three executables link against. It is not something you run. |

Build one target with `cmake --build build --target <name>`, or everything, which is the default, with no `--target`.

### 9.3 Running the tests

```sh
cd build
ctest --output-on-failure
```

This is the same as `cmake --build build --target run_all_tests`, and runs every registered test. `run_benchmarks` is never
registered with `ctest`, so run it on purpose:

```sh
cmake --build build --target benchmark
```

or run `build/run_benchmarks`, which takes the usual GoogleTest flags such as `--gtest_filter=...`.

The tests that check this folder's documentation are in `Tests/cfdSolver/`. `AlexDefaultsTest` states, for every setting, what the
original does about it, or that the original has no such setting, and where there is one, the line of the original's source that
says so, and it fails if a default is anything else. `ShippedConfigFilesTest` fails if
`example_config.json` or `CONFIG_REFERENCE.md` is not exactly what the program writes, or if this README or `CONFIG_GUIDE.md` names
a setting, a section or a request that does not exist; it also checks that the table of commands in section 3.4 and the table of
files in section 5.3 are complete, and the first JSON file of this README against the shipped Conv.dat. When a setting is added or
changed, regenerate the two files from the program:

```sh
cfdSolver --reference-manual > src/cfdSolver/CONFIG_REFERENCE.md
cfdSolver --example-config > src/cfdSolver/example_config.json
```

A few tests run the whole program and need a GPU; on a machine without one they skip themselves. Four of them need two GPUs and
skip themselves on a machine with fewer.

### 9.4 Platform caveat: the comparison with the Fortran solver

Everything above is written for Linux and for Windows alike. One test is tied to one machine: the comparison with the Fortran solver
(`Tests/cfdSolver/test_golden_value.cpp`, part of `run_unit_tests`) finds that program by absolute paths written into
`CMakeLists.txt`:

```cmake
CFD_FORTRAN_EXE="/home/usr/Documents/TelAvivU/Alex Code/CFDSolverModified/cmake-build-debug/CFDSolver"
CFD_FORTRAN_BASE_CONV="/home/usr/Documents/TelAvivU/Alex Code/CFDSolverModified/Conv.dat"
```

The path of `cfdSolver` itself is found through CMake and never goes stale. On any machine other than the one the project was
developed on, either edit those two paths to point at your own build of the Fortran project, or leave that test out:

```sh
ctest --output-on-failure -E GoldenValueTest
```

### 9.5 Installing (optional)

`cmake --install build` installs `CudaBandedLib`, its Fortran `.mod` files and a CMake package configuration, so that another CMake
project can use it with `find_package(CudaBandedLib REQUIRED)` and `target_link_libraries(... CudaBandedLib::CudaBandedLib)`. It is
not needed to build and run `cfdSolver`.
