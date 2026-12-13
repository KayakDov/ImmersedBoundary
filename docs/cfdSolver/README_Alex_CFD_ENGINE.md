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
`"run"`, which runs the experiment. None of the three writes anything.

- `"check"` lists every mistake in the file at once, with the closest valid name for a misspelling. A file without mistakes is listed
  setting by setting with its value, and the list ends with what the run will need:
  - **The memory of each GPU**, in the run's precision, beside how much that GPU has free now and whether the run fits. It counts the
    fields, the matrices of the solvers, the mesh and, with time averaging on, the accumulators. CUDA keeps a few hundred MiB on each GPU
    for itself, which the program does not count, so when the report says a run fits with little to spare, leave room. A GPU that the file
    names and this computer lacks is reported as one that cannot be checked here.
  - **The computer's memory**: the most the run holds at one moment, which is when a checkpoint is written.
  - **The disk space**: every file the run writes, with its size. Files whose length is fixed have their exact size; the text files that
    grow by a line at a time (`Serie.dat`, `History.dat`, `Conv.out` and `Cpu.dat`) are given as an upper bound, marked "up to".
- `"measure_speed"` says how long the run will take. It builds the run as a run would, takes 3 steps to warm up, times from 3 to 20 steps
  (it stops once 10 seconds have been spent), multiplies the mean time of a step by the number of steps the file asks for, which is
  `numerics.total_time` divided by `numerics.time_step_size`, give or take a step, and adds the time of setting up. Writing the files,
  printing and the conservation checks are not in the time. A run can end sooner if `numerics.stop_early_when_largest_residual_is_below`
  is set.
- `"find_largest_grid"` says the largest grid that the free memory of the GPUs holds, as a number of elements and as a grid.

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
| `Tmpr.dat`, `Vx.dat`, `Vy.dat`, `Vz.dat`, `Pres.dat`, `Potential.dat` | Tecplot snapshots of the final fields, if `output.write_tecplot_field_snapshots_at_end_of_run` is true. |
| `Tmpr_av.dat`, `Vx_av.dat`, `Vy_av.dat`, `Vz_av.dat`, `Amplitudes.dat` | The time averages and the Fourier amplitudes, with time averaging on. |

Other files may appear and be empty, as in the original. A checkpoint is written every
`restart.write_checkpoint_every_this_many_time_steps` steps and at the end. Ctrl-C writes none, so continue from the last one written, as
`restart.resume_from_this_restart_file` describes. The resumed run's `Serie.dat`, `History.dat` and `Conv.out` start again.

### If something goes wrong

`Config error:` means the file has a mistake and the run did not start; the message lists all of them, as `"check"` does.
`Simulation error:` comes from the run itself.

| What you see | What to do |
|---|---|
| `The configuration puts fields on GPU 1 (...), and this computer has 1 GPU, numbered 0.` | Run a file for one GPU, such as `default_config_one_gpu_machine.json`, or set `gpu_index_that_holds_and_solves_this_field` of each field the message names to a GPU the machine has, such as 0. `nvidia-smi -L` lists the GPUs. |
| `Simulation error: ...` with the word memory | The grid does not fit the GPU. Use the two-GPU file of section 3, `numerics.floating_point_precision` "single", or a smaller grid; "check" says beforehand how much each GPU needs, and "find_largest_grid" what fits. |
| `restart: ... was written for a 8x8x8 grid, but this run's grid is ...` | Use the grid of the file, or set `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` to true. |
| A run ends after very few steps | The residuals fell below the stopping value, as usual when resuming from a settled flow. Set `numerics.stop_early_when_largest_residual_is_below` to 0. |
| Nothing is printed for a long time | On a large grid 1000 steps take minutes; "measure_speed" says how long, and `nvidia-smi` shows the GPUs working. |

If a message is not here, send Dov `Conv.out`, your JSON file and the message. If something you want to change is not in the file,
that is a missing setting: tell him rather than editing the code.

## 3. The JSON files that already exist

`docs/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json` and `docs/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json`
are complete files, for a computer with one GPU and for one with two, with every setting written out and explained line by line. Each
runs as it is: a 100 x 100 x 100 case with the numbers of the Conv.dat that shipped with the original, which takes about a minute with
the one-GPU file on a laptop GPU. For an experiment of your own, copy one of them and change its values.

They differ only in which GPU holds which field. The one-GPU file has every field on GPU 0. The two-GPU file is the placement that
measured fastest on your two 16 GiB GPUs (GPU 0 the RTX 4080 SUPER, GPU 1 the RTX 4070 Ti SUPER; the measurements are under "GPU
placement" in section 5), and it allows the largest meshes: by "check", not counting a size it calls tight, the largest cube that fits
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
| `Icheck` | `diagnostics.print_conservation_checks_to_terminal`. The switch is on where `Icheck` is 0, the other way round. |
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

To find a setting, give the program `--explain` and any word. It prints the documentation of every setting whose name, summary or
Fortran origin mentions the word, be it a Fortran variable (`Iprint`), a file (`Cpu.dat`) or a subject (`restart`). `--list-settings`
lists them all:

```sh
build/cfdSolver --explain restart
build/cfdSolver --explain Iprint
build/cfdSolver --list-settings
```

<!-- Everything below this line is generated by `cfdSolver --reference-manual docs/cfdSolver/README_Alex_CFD_ENGINE.md` from the table of settings in the program. Change the table, not this text. -->

The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting
marked required has none: the file must give it. "Fortran" says which variable or line of the original program a setting replaces. A setting
with no text of its own is explained by its name and its Fortran line.

### Contents

- [What the program does with this file](#section-program) (`program`)
- [Grid](#section-grid_length) (`grid_length`)
- [Physical problem](#section-physics) (`physics`)
- [Time stepping and stopping](#section-numerics) (`numerics`)
- [Values of a fresh start](#section-initial_conditions) (`initial_conditions`)
- [Velocity of a fresh start](#section-initial_velocity_everywhere) (`initial_velocity_everywhere`)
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

<a id="section-program"></a>
### What the program does with this file (`program`)

#### `program.what_to_do_with_this_file`

- Type: one of "run", "check", "measure_speed", "find_largest_grid"
- Default: `"run"`
- Fortran: None.
- Cost: "check" takes no time to speak of. "measure_speed" takes as long as a few steps and the setting up that every run does.
- Choices:
  - "run": Runs the simulation that the file describes.
  - "check": Lists every setting's value and every mistake in the file at once, and says what the run will need (memory on each GPU and of the computer, disk space, time steps) beside what this computer has. Runs nothing.
  - "measure_speed": Times a few steps on this computer and says how long the whole run will take. Needs the GPUs that the file names. Writes nothing.
  - "find_largest_grid": Says the largest grid that this computer's GPUs hold with this file's settings, in the proportions of grid_length.x, .y and .z and leaving a tenth of each GPU's memory free. Writes nothing.

<a id="section-grid_length"></a>
### Grid (`grid_length`)

Each is the number of grid intervals along its axis. Nz = 1, the original's quasi-two-dimensional run, is not supported. Only the memory of the GPUs limits the grid, not limits fixed when compiling like the original's Nxx = 200, Nyy = 1000 and Nzz = 200.

#### `grid_length.x`

- Type: whole number, at least 2
- Default: none, required
- Fortran: Nx, Conv.dat

#### `grid_length.y`

- Type: whole number, at least 2
- Default: none, required
- Fortran: Ny, Conv.dat

#### `grid_length.z`

- Type: whole number, at least 2
- Default: none, required
- Fortran: Nz, Conv.dat

<a id="section-physics"></a>
### Physical problem (`physics`)

#### `physics.aspect_ratio`

- Type: number, greater than 0
- Default: none, required
- Fortran: AspRa, Conv.dat

#### `physics.width_ratio`

- Type: number, greater than 0
- Default: none, required
- Fortran: WidRa, Conv.dat

#### `physics.grashof`

- Type: number, greater than 0
- Default: none, required
- Fortran: Gr, Conv.dat

#### `physics.prandtl`

- Type: number, at least 0
- Default: none, required
- Fortran: Prandtl, Conv.dat

When it is exactly 0 the temperature solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.

#### `physics.hartmann`

- Type: number, at least 0
- Default: none, required
- Fortran: Hartmann, Conv.dat

#### `physics.divide_gravitational_scale_by_hartmann_number`

**Use g = 1/(Hartmann sqrt(Gr)) in place of 1/sqrt(Gr), as the original's commented-out line would.**

- Type: true or false
- Default: `false`
- Fortran: `DGr = DGr / Hartmann`, commented out at ConvMain_3D_Q2D.f90:76

It applies wherever the original uses DGr: the Helmholtz shifts, the buoyancy coefficient Bu_Gr, the electromagnetic coefficient and the stream function's scale. The time is then measured in a different unit, so a given time step and run duration cover a different physical interval and the results change. Needs hartmann above 0.

<a id="section-numerics"></a>
### Time stepping and stopping (`numerics`)

#### `numerics.time_step_size`

- Type: number, greater than 0
- Default: `0.0001`
- Fortran: Htime, Conv.dat

The time scheme is second-order backward (BDF2), whose coefficient 1.5 is the original's Ckor; it is not a setting.

#### `numerics.total_time`

- Type: number, at least 0
- Default: none, required
- Fortran: Time, Conv.dat

An interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, so a restart adds this much to the file's clock. The number of steps is this divided by time_step_size, give or take a step.

#### `numerics.stop_early_when_largest_residual_is_below`

- Type: number, at least 0
- Default: `1e-06`
- Fortran: EpsCnv, Conv.dat
- Cost: Five reductions over the fields, and the copy of their results to the host, at every step while this is above 0. At 0 they are made only at the steps that print a progress report.

The residuals are the relative change of a field over a step: RNSx, RNSy and RNSz for the three velocity components and RTmpr for the temperature. The run ends once the largest is below this value. 0 never stops early.

#### `numerics.include_pressure_correction_residual_in_stop_test`

- Type: true or false
- Default: `false`
- Fortran: The comment at the end of line 107 of Solution_time_Q2D.f90

RDP, the relative change of the pressure correction over a step, then joins RNSx, RNSy, RNSz and RTmpr in the test.

#### `numerics.print_every_n_steps`

**The report goes to Conv.out as well as the terminal.**

- Type: whole number, at least 1
- Default: `1000`
- Fortran: Iprint, Conv.dat (its magnitude)

#### `numerics.floating_point_precision`

- Type: one of "double", "single"
- Default: `"double"`
- Fortran: None. The original is double precision only.
- Choices:
  - "double": 64-bit numbers, as the original uses everywhere.
  - "single": 32-bit numbers, about 7 significant digits instead of about 16. About half the memory, and much faster on GPUs that do 64-bit arithmetic slowly, as most graphics cards do, but less accurate.

Rounding errors of about one part in ten million enter every step, so the residuals cannot be expected to fall much below 1e-6 (a stop_early_when_largest_residual_is_below near or below that may never be reached), the conservation checks show errors of that size, and a flow that is sensitive to small disturbances, such as one at a high Grashof number or over a long run, can drift away from the double precision result. A mesh with very narrow cells, such as the strong clustering of the original's mesh settings, can cost more digits, because the narrowest cells make the equations for the pressure and the temperature stiffer. Compare both precisions on a coarse grid or a short time before relying on single precision.

The mesh, the clock and the Fourier angles are computed in double precision whatever this setting says (a 32-bit clock stops advancing correctly once the step is small next to the time), so both precisions run on the same mesh to 7 digits. Conv.ddd always holds 8-byte numbers, as the original reads it.

checkpoint.cfdc is written in the run's precision, and a run of either precision can resume from a checkpoint of the other: the numbers are converted when the file is read. A single precision checkpoint holds its clock in 32 bits too, so a run resumed from it starts its clock right to about 7 digits.

<a id="section-initial_conditions"></a>
### Values of a fresh start (`initial_conditions`)

These constants and those of initial_velocity_everywhere are used only by a run that starts fresh, and for a field only if read_initial_fields_from_this_file does not set it. A run that resumes takes every field from its restart file, so it ignores them and cannot also name a file here.

#### `initial_conditions.initial_temperature_deviation_everywhere`

- Type: number
- Default: `1e-06`
- Fortran: `Tmpr = 1.D-06` in init_3D.f90

#### `initial_conditions.initial_pressure_everywhere`

- Type: number
- Default: `1e-06`
- Fortran: `Prs = 1.D-06` in init_3D.f90

#### `initial_conditions.read_initial_fields_from_this_file`

**A text file that gives some or all of the fields cell by cell; null starts every field from the constants.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`
- Fortran: None.
- Cost: The file is read twice, to check it when the configuration is loaded and at the start of the run: about a second for the five fields of a 100 x 100 x 100 grid. Host memory: the fields that the file sets, in the run's precision, until they are copied to the GPUs.

Each field that the file sets replaces the constant of that field; a field that the file leaves out starts from its constant. The file cannot be combined with restart.resume_from_this_restart_file, which already holds every field, and the program refuses the combination.

The file has a section for each field it sets: the field's name, then one value for each cell inside the walls, on the same line or the lines after it, separated by spaces, tabs, commas or line ends. The names are temperature_deviation, x_velocity, y_velocity, z_velocity and pressure, in any case of letters; the original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity.x, velocity.y and velocity.z. The sections come in any order, each at most once. A # begins a comment that runs to the end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06.

The values run with x fastest, then y, then z, as the original's arrays do. With Nx, Ny and Nz the grid_length.x, grid_length.y and grid_length.z of this run, the temperature deviation and the pressure have a value at the centre of each of (Nx+1) x (Ny+1) x (Nz+1) cells. A velocity component has one value fewer along its own axis, because it lives on the faces between the cells: the x velocity has Nx x (Ny+1) x (Nz+1) values, the y velocity (Nx+1) x Ny x (Nz+1), and the z velocity (Nx+1) x (Ny+1) x Nz. Number the grid lines along an axis from 0 at the wall where the axis begins, as the file of mesh.read_grid_line_positions_from_this_file does: then the k-th value along an axis, counting from 1, lies at the centre of the cell between grid lines k-1 and k, except for a velocity component along its own axis, whose k-th value lies on grid line k. The mesh tables that Conv.out holds (output.print_mesh_tables_to_conv_out) give the positions. The wall layers of the original's arrays are not in the file; the velocity on the faces at the walls is zero.

The temperature is the deviation from the conduction profile 1 - x/aspect_ratio, with x the position of the cell centre, as the original's Tmpr is: to start from a temperature T, give T - (1 - x/aspect_ratio) at each cell. The pressure enters the first step through its gradient, so give a pressure that goes with the velocity you give, or leave it out. Both time levels that the second-order scheme keeps start from the file's values. The velocity need not be free of divergence: the pressure correction of every step makes it so, as with the original's constants.

The program reads the file when it loads the configuration, so "check" (program.what_to_do_with_this_file) reports a word that is neither a number nor a field's name, a value that is not a finite number, a field that is given twice, and a field with too many or too few values, naming the number that the grid needs and the line the trouble is on. In single precision (numerics.floating_point_precision) the values are rounded to 32 bits as they are read, and a number too large for 32 bits is refused.

Example, on a grid of 2 x 1 x 1 intervals, which is smaller than the program accepts and used only to keep the example short. The temperature deviation has 3 x 2 x 2 = 12 values and the x velocity has 2 x 2 x 2 = 8:

    # the temperature deviation, with x running fastest
    temperature_deviation
      0.001 0.002 0.003   # y = 1, z = 1
      0.004 0.005 0.006   # y = 2, z = 1
      0.007 0.008 0.009   # y = 1, z = 2
      0.010 0.011 0.012   # y = 2, z = 2
    x_velocity
      0 0 0 0 0 0 0 0

<a id="section-initial_velocity_everywhere"></a>
### Velocity of a fresh start (`initial_velocity_everywhere`)

#### `initial_velocity_everywhere.x`

- Type: number
- Default: `1e-05`
- Fortran: `VMx = 10.D-06` in init_3D.f90

#### `initial_velocity_everywhere.y`

- Type: number
- Default: `1e-06`
- Fortran: `VMy = 1.D-06` in init_3D.f90

#### `initial_velocity_everywhere.z`

- Type: number
- Default: `1e-06`
- Fortran: `VMz = 1.D-06` in init_3D.f90

<a id="section-temperature"></a>
### Temperature equation (`temperature`)

#### `temperature.solve_as_stationary_without_time_derivative`

- Type: true or false
- Default: `false`
- Fortran: Istat, Conv.dat (inverted: Istat = 0 is true here)

<a id="section-temperature_boundary"></a>
### Temperature at the walls (`temperature_boundary`)

The original gives one value per axis, EVD_BCx, EVD_BCy or EVD_BCz, to both walls of the axis.

#### `temperature_boundary.x1`

**The wall at the smallest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann)

#### `temperature_boundary.x2`

**The wall at the largest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann)

#### `temperature_boundary.y1`

**The wall at the smallest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCy, Conv.dat (0 is dirichlet, 1 is neumann)

#### `temperature_boundary.y2`

**The wall at the largest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCy, Conv.dat (0 is dirichlet, 1 is neumann)

#### `temperature_boundary.z1`

**The wall at the smallest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCz, Conv.dat (0 is dirichlet, 1 is neumann)

#### `temperature_boundary.z2`

**The wall at the largest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCz, Conv.dat (0 is dirichlet, 1 is neumann)

<a id="section-electric_potential_boundary"></a>
### Electric potential at the walls (`electric_potential_boundary`)

The original gives one value per axis, EVD_Pot_X, EVD_Pot_Y or EVD_Pot_Z, to both walls of the axis.

#### `electric_potential_boundary.x1`

**The wall at the smallest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann)

#### `electric_potential_boundary.x2`

**The wall at the largest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann)

#### `electric_potential_boundary.y1`

**The wall at the smallest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Y, Conv.dat (0 is dirichlet, 1 is neumann)

#### `electric_potential_boundary.y2`

**The wall at the largest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Y, Conv.dat (0 is dirichlet, 1 is neumann)

#### `electric_potential_boundary.z1`

**The wall at the smallest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Z, Conv.dat (0 is dirichlet, 1 is neumann)

#### `electric_potential_boundary.z2`

**The wall at the largest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Z, Conv.dat (0 is dirichlet, 1 is neumann)

<a id="section-mesh"></a>
### Mesh spacing (`mesh`)

#### `mesh.tanh_clustering_strength_for_all_axes`

- Type: number, greater than 0
- Default: `10.0`
- Fortran: delta_x, delta_y, delta_z in MeshStretch.f90 (all 10)

One axis can have a strength of its own in mesh_tanh_clustering_strength_per_axis.

#### `mesh.apply_tanh_clustering_towards_walls`

- Type: true or false
- Default: `true`
- Fortran: The `X = 0.5d0 + 0.5d0 * tanh(...)` lines of MeshStretch.f90, active in the original

Off leaves the lines uniformly spaced, or spaced by the sine law (apply_sine_distortion_before_tanh_clustering) if that is on, and ignores every tanh clustering strength.

#### `mesh.apply_sine_distortion_before_tanh_clustering`

- Type: true or false
- Default: `false`
- Fortran: The commented `X = X - a * Sin( 2.D0 * Pi * X )` lines of MeshStretch.f90

The sine law is applied to the uniformly spaced lines before the tanh law, as the position of the commented lines implies. A positive amplitude crowds the lines towards the ends of the axis.

#### `mesh.read_grid_line_positions_from_this_file`

**Overrides every other setting of this section. null uses them.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`
- Fortran: None.

The file has a section for each axis, which begins with a line that holds the axis's letter, x, y or z. The positions of that axis follow, in increasing order, separated by spaces, commas or line ends: the original's X, Y or Z, which are the cell corners including both walls. The first is 0, the last is the length of the axis (physics.aspect_ratio along x, physics.width_ratio along y, 1 along z), and there are intervals + 2 of them, where the intervals are grid_length.x, grid_length.y or grid_length.z. A # begins a comment. The program checks all of this when it reads the file, and "check" (program.what_to_do_with_this_file) does so too.

Restarting with another grid (restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs) is not available with this setting, because the lines of the file's own grid are not known.

<a id="section-mesh_tanh_clustering_strength_per_axis"></a>
### Mesh: tanh clustering strength of one axis (`mesh_tanh_clustering_strength_per_axis`)

#### `mesh_tanh_clustering_strength_per_axis.x`

**null uses mesh.tanh_clustering_strength_for_all_axes.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`
- Fortran: delta_x in MeshStretch.f90 (10)

#### `mesh_tanh_clustering_strength_per_axis.y`

**null uses mesh.tanh_clustering_strength_for_all_axes.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`
- Fortran: delta_y in MeshStretch.f90 (10)

#### `mesh_tanh_clustering_strength_per_axis.z`

**null uses mesh.tanh_clustering_strength_for_all_axes.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`
- Fortran: delta_z in MeshStretch.f90 (10)

<a id="section-mesh_sine_distortion_amplitude"></a>
### Mesh: sine law amplitude (`mesh_sine_distortion_amplitude`)

#### `mesh_sine_distortion_amplitude.x`

**Used only when the sine law is on.**

- Type: number
- Default: `0.12`
- Fortran: a = 0.12D0 in MeshStretch.f90

The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the file is rejected.

#### `mesh_sine_distortion_amplitude.y`

**Used only when the sine law is on.**

- Type: number
- Default: `0.12`
- Fortran: b = 0.12D0 in MeshStretch.f90

The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the file is rejected.

#### `mesh_sine_distortion_amplitude.z`

**Used only when the sine law is on.**

- Type: number
- Default: `0.12`
- Fortran: c = 0.12D0 in MeshStretch.f90

The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the file is rejected.

<a id="section-mesh_sine_distortion_number_of_waves"></a>
### Mesh: sine law waves (`mesh_sine_distortion_number_of_waves`)

#### `mesh_sine_distortion_number_of_waves.x`

**Used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The commented line of MeshStretch.f90 has one wave.

#### `mesh_sine_distortion_number_of_waves.y`

**Used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The commented line of MeshStretch.f90 has one wave.

#### `mesh_sine_distortion_number_of_waves.z`

**Used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The commented line of MeshStretch.f90 has one wave.

<a id="section-time_averaging"></a>
### Time averages and Fourier modes (`time_averaging`)

#### `time_averaging.accumulate_time_averages_and_fourier_modes`

- Type: true or false
- Default: `false`
- Fortran: I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)
- Cost: Several extra passes over the fields every step, and extra N^3 buffers for the sums.

When the run ends the program writes Amplitudes.dat (the mean temperature and the cosine and sine amplitudes, as Tecplot points), Average_velocity.ddd (the five averaged fields as unformatted records), Tmpr_av.dat, Vx_av.dat, Vy_av.dat and Vz_av.dat. As in the original, the three velocity files hold the final instantaneous velocity and not its average, whatever their names say. The Nusselt number, kinetic energy and y-average reported at the end of the run then describe the averaged flow.

#### `time_averaging.fourier_angular_frequencies`

**May be empty.**

- Type: list of numbers
- Default: `[1.17114]`
- Fortran: N_Fourier and Omega(i), Conv.dat

One cosine and one sine amplitude per entry; N_Fourier is the length of the list. The default is the one frequency that the original reads from its shipped Conv.dat: its N_Fourier is 1, so it reads Omega1 = 1.17114, and the Omega2 = 3.32 below it is never read. The original can name at most three (its Title array stops at Omega3); this program takes any number, each of which costs two more buffers of the size of the temperature. The list is used only while accumulate_time_averages_and_fourier_modes is on.

<a id="section-diagnostics"></a>
### Checks and diagnostics (`diagnostics`)

None of them changes the solution.

#### `diagnostics.print_conservation_checks_to_terminal`

- Type: true or false
- Default: `false`
- Fortran: Icheck, Conv.dat (inverted: Icheck = 0 is true here); the Check subroutine of check_3D.f90 and the routines it calls (FDdiv, GradPx/y/z, VgrTmp, VgrdVx/y/z)
- Cost: A handful of passes over the grid on the GPU that holds the temperature, and a wait for the GPU, at each check. conservation_check_every_this_many_time_steps checks less often.

The program runs the original's Check routine in each step, after the velocity has been corrected and the pressure updated, and before the step's results become the current flow, and prints its six groups of lines to the terminal. Like the original, it does not write them to Conv.out. Everything except the divergence is measured on the level the step started from (its velocity and temperature) together with the pressure after this step's update; the divergence is that of the new velocity, as in the original.

Differences from the original: the first line, ` Div=`, is written with 15 significant digits, because the original's layout there depends on the Fortran compiler; the other lines use the original's own formats (G15.8). Where several cells tie for the largest divergence, the first in the order of i, then j, then k is reported, and if the divergence is zero everywhere the cell is printed as 0 0 0 (the original prints whatever its unset variables hold). If a value in the flow is NaN, the divergence lines and the sums show NaN.

#### `diagnostics.conservation_check_every_this_many_time_steps`

**Used only when the checks are on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The original checks at every step.

With n, the checks run at the steps whose number is a multiple of n, counting from 1 at the first step of this run and not from the clock of a restart file: 10 checks steps 10, 20, 30 and so on. A larger n prints fewer lines and saves the wait for the GPU that each check makes.

<a id="section-history_probe_position"></a>
### History probe (`history_probe_position`)

The probe is the grid cell whose centre is nearest the position, not counting the cells at the walls. Positions are in the units of the cavity: 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. A null position is the middle cell, number (N+2)/2 of the grid along that axis, where the original puts the probe along y and z.

The temperature is read at the centre of the cell and the z velocity at the face above it, as the original reads both with the one index. The top cell has no face above it, so a probe whose nearest cell is the top one reads the z velocity of the face below it.

#### `history_probe_position.x`

- Type: number, at least 0, or null for "not set"
- Default: `0.05`
- Fortran: i_x_write, the cell centre nearest x = 0.05 (`MinLoc(abs(X12(1:Nx1) - 0.05D0))`) in Solution_time_Q2D.f90

#### `history_probe_position.y`

- Type: number, at least 0, or null for "not set"
- Default: `null (not set)`
- Fortran: j_y_write = Ny2 / 2 in Solution_time_Q2D.f90

#### `history_probe_position.z`

- Type: number, at least 0, or null for "not set"
- Default: `null (not set)`
- Fortran: k_z_write = Nz2 / 2 in Solution_time_Q2D.f90

<a id="section-history_probe_extra_positions"></a>
### Extra history probes (`history_probe_extra_positions`)

Entry k of the lists x, y and z is the position of extra probe k, which writes History_extra_k.dat in the form of History.dat. The lists that are not empty must be equally long. An empty list puts every extra probe at the middle cell along its axis; unlike history_probe_position, an extra probe has no x = 0.05.

#### `history_probe_extra_positions.x`

- Type: list of numbers
- Default: `[]`
- Fortran: None.
- Cost: Two single-number copies from the GPUs per extra probe in every recorded step, made together with the reads of History.dat and Serie.dat, and one line of text in its file: independent of the grid, and no array.

For example, history_probe_extra_positions.x = [0.2, 0.5] with history_probe_extra_positions.z = [0.1, 0.9] puts probe 1 at x = 0.2, z = 0.1 and probe 2 at x = 0.5, z = 0.9, both at the middle of y, because the list for y is empty. Each probe is found and read as history_probe_position.x, .y and .z describe, and must lie inside the cavity. The files are written exactly when History.dat is: while output.write_serie_dat_and_history_dat is on, and at the steps that output.write_serie_dat_and_history_dat_every_this_many_time_steps chooses. At the start of a run the terminal and Conv.out say which cell every probe, History.dat's too, reads, and where its centre is.

At most 100 extra probes are allowed, because each keeps its file open for the whole run and an operating system allows a program only so many open files. Every file is opened at the start of the run, so a mistake shows then and not after hours of computing.

#### `history_probe_extra_positions.y`

- Type: list of numbers
- Default: `[]`
- Fortran: None.

#### `history_probe_extra_positions.z`

- Type: list of numbers
- Default: `[]`
- Fortran: None.

<a id="section-restart"></a>
### Restart and checkpoints (`restart`)

#### `restart.resume_from_this_restart_file`

**null starts a fresh run.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`
- Fortran: A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)
- Cost: The whole file is read into host memory once and copied to the GPUs: about nine arrays of the file's grid. With interpolation the new grid's five arrays are held as well.

The program never looks for a checkpoint by itself. To continue an earlier run, name its checkpoint, which is in that run's output folder, for example output_3/checkpoint.cfdc. The resumed run writes into a new folder of its own, so the earlier run's files stay as they were.

Two kinds of file can be named: this program's checkpoint.cfdc, and the original's Conv.ddd, which is read directly, so a run that the Fortran solver began can be carried on here. The kind, and whether the numbers are double or single precision, is worked out from the file; restart_file_format can name the kind to make the program check. The file's grid must be this run's grid unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. A Conv.ddd with only the first five of its ten records is read as the original's Init reads it: the previous level is the current one and the clock is 0.

#### `restart.restart_file_format`

- Type: one of "detect_from_the_file_itself", "this_programs_checkpoint", "original_fortran_conv_ddd"
- Default: `"detect_from_the_file_itself"`
- Fortran: None. The original read only Conv.ddd.
- Choices:
  - "detect_from_the_file_itself": Decides from the file: this program's checkpoint starts with a mark that Conv.ddd cannot have.
  - "this_programs_checkpoint": The file must be a checkpoint.cfdc of this program; the program stops if it is not.
  - "original_fortran_conv_ddd": The file must be the original's Conv.ddd; the program stops if it is not.

#### `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs`

- Type: true or false
- Default: `false`
- Fortran: Mesh_Intrp.f90, which is run before the solver on a new grid
- Cost: Each cell of the new grid is visited once for each of the five fields, at the start: a few seconds for a grid of 10^8 cells. Host memory: the file's arrays and the new grid's five.

The interpolation is done at start-up, as the original's Mesh_Intrp does it, and is trilinear. The file's grid is found from the file itself. With this off, a file of another grid stops the run at the start with a message that names both grids; with it on and the same grid, nothing is interpolated. As in Mesh_Intrp, the previous time level is set equal to the interpolated current level, the clock starts at 0, and the pressure is set to 0 wherever it is below 1e-10 in size.

The program assumes the file's run had the same cavity shape and mesh settings as this one, with only the number of grid intervals changed, and nothing detects otherwise. (Mesh_Intrp has its own copy of the grid-line law, with the clustering strength typed in as 13; here the file's grid lines are those that this run's physics.aspect_ratio, physics.width_ratio and mesh.* settings give for the file's number of intervals.)

One difference from Mesh_Intrp: a pressure point nearer a wall than the file's first or last pressure cell centre, which happens when the new grid is finer, is extrapolated from the file's two nearest cells. The original's search for the cell runs past the end of its arrays for such a point near the first wall, so what it gives there depends on what memory holds.

#### `restart.reset_clock_to_zero_after_reading`

- Type: true or false
- Default: `false`
- Fortran: The commented `Tstart = 0.d0` after the restart reads in init_3D.f90

The run then ends numerics.total_time after 0. It is not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs, which restarts the clock by itself.

#### `restart.write_checkpoint_every_this_many_time_steps`

- Type: whole number, at least 1
- Default: `1000`
- Fortran: Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps
- Cost: One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.

A checkpoint is the file checkpoint.cfdc of the output folder; one is also written when the run ends. Each replaces the last, and is moved into place only when it is complete, so a power cut or a full disk during the write leaves the previous one as it was. Conv.ddd, if it is on, is written at the same moments.

#### `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint`

- Type: true or false
- Default: `true`
- Fortran: Outp (outp_3D.f90), which writes Conv.ddd, unit 3, every Iprint steps and at the end
- Cost: One more array of the grid at a time is built in host memory. The file is about as large as the checkpoint, and twice as large in single precision, because it is always double: about 78 MB per checkpoint for a 100 x 100 x 100 grid.

Turn it off to write only checkpoint.cfdc, which saves the second file.

Conv.ddd goes into the output folder, laid out as the original's Outp lays it out, so that the Fortran solver can carry the run on: put it in the Fortran solver's folder, give Iprint a negative value in Conv.dat, and name the same grid there. It holds ten unformatted records: the x, y and z velocity, the temperature and the pressure, then the previous level's four, then the clock. The arrays carry the wall layers that the original's do, holding what its EVDbounds leaves there. The numbers are always double precision, even when this program computes in single, and in the byte order of this computer. Each write replaces the previous Conv.ddd once the new one is complete.

An array larger than 2 GiB cannot be written, because Fortran splits such a record in a way this program does not reproduce. A grid with such an array (about 640 intervals along each axis) is refused when the configuration is read, with a message that names this setting, so that the run does not fail at its first checkpoint. Turn this off for such a grid.

<a id="section-output"></a>
### Output files (`output`)

#### `output.write_serie_dat_and_history_dat`

- Type: true or false
- Default: `true`
- Fortran: Write (25) and Write (26) in Solution_time_Q2D.f90
- Cost: Two reductions and two probe reads, then a wait for the GPU, every step.

#### `output.write_serie_dat_and_history_dat_every_this_many_time_steps`

- Type: whole number, at least 1
- Default: `1`
- Fortran: Nwrite = 1 and the commented guard in Solution_time_Q2D.f90

The original's guard would also have skipped the time-average sums on the steps it skips, which makes the averages wrong; this program keeps summing at every step.

#### `output.write_wall_clock_seconds_to_cpu_dat`

- Type: true or false
- Default: `false`
- Fortran: Open (77, file='Cpu.dat') in ConvMain_3D_Q2D.f90, which nothing writes to; the `Time integration lasted` screen line is in Solution_time_Q2D.f90

The original opens Cpu.dat and never writes to it. Turning this on writes one line, the seconds that the time loop took by the wall clock, which includes everything the GPUs did (the original would have measured CPU time). The line ` Time integration lasted ... seconds` goes to the terminal at every run, whatever this setting says, as in the original, and not to Conv.out.

#### `output.print_initial_nusselt_and_kinetic_energy`

- Type: true or false
- Default: `true`
- Fortran: `Write (*,*) ' Initial: Nu=', Nusselt(), '   Ekin=', Ekinem()` in Solution_time_Q2D.f90
- Cost: Two reductions and a wait for the GPU, once.

#### `output.write_tecplot_field_snapshots_at_end_of_run`

**Write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat when the run ends.**

- Type: true or false
- Default: `false`
- Fortran: The commented `Call Point_Write` lines after label 880 of Solution_time_Q2D.f90
- Cost: One host copy of every field, and file writing, at the end of the run.

The files are Tecplot point files of the whole fields, with the conduction profile added to the temperature and the wall values included.

#### `output.write_tecplot_field_snapshots_every_this_many_time_steps`

**The six files of write_tecplot_field_snapshots_at_end_of_run into a new folder every this many steps; 0 writes none.**

- Type: whole number, at least 0
- Default: `0`
- Fortran: None. The original writes these files only after the time loop.
- Cost: Each snapshot copies every field to the host, waits for the files to be written, and writes about 54 bytes for each grid point of each of the six fields: about 350 MB for a 100 x 100 x 100 grid. A snapshot every 100 steps of a run of 100000 steps on that grid is about 350 GB. If the disk fills, the run stops with a message that names the file that could not be written completely.

A snapshot follows each step whose number is a multiple of this setting. The folders are named snapshot_step_ and the number in eight digits, such as snapshot_step_00000500, and are in the run's output folder. Steps are numbered as the Istp of the progress lines is: a run from rest counts from 1, and a run that resumes continues the count from its file's clock (the clock divided by numerics.time_step_size, rounded). With 500 here, a run that resumes at step 730 writes its first snapshot after step 1000. The terminal and Conv.out say, for each snapshot, the step, the clock and the folder. The files of write_tecplot_field_snapshots_at_end_of_run stay in the output folder, beside the snapshot folders.

#### `output.write_steady_state_ddd_at_end_of_run`

- Type: true or false
- Default: `false`
- Fortran: `Open (4, file='SteadyState.ddd')` in ConvMain_3D_Q2D.f90 and the five commented `Write (4)` lines after `Call Solution_time`
- Cost: One copy of every field to the host and about five N^3 numbers written, once, at the end of the run.

The file holds five Fortran unformatted records, each a whole array with x varying fastest: the x velocity, the y velocity, the z velocity, the temperature and the pressure. The velocities and the temperature carry one layer of wall values on every side; the pressure holds its cells only. The numbers are 8 bytes each in a double-precision run and 4 in a single-precision one, and every record is framed by 4-byte length markers, as gfortran writes them.

The file holds the flow as it is when the solver returns: with time averaging on, the averaged velocity, temperature and pressure, not the last instantaneous ones (those are in the checkpoint). The original's averaging routine adds the conduction profile to the temperature when it finishes, so with time averaging on the temperature record is the full temperature, and with it off the deviation from the conduction profile. The original never reads this file; to restart a run use restart.resume_from_this_restart_file.

#### `output.write_pres_av_dat_pressure_average`

**Needs time averaging.**

- Type: true or false
- Default: `false`
- Fortran: `Open (61, file='Pres_av.dat')` in ConvMain_3D_Q2D.f90 and the commented `Call Point_Write (... 61, 'Prs       ')` in Plot_Amplitude
- Cost: One copy of the pressure to the host, and N^3 lines of text, once, at the end of the run.

Pres_av.dat is a Tecplot point file with one line per grid cell, at the cell centre and with no wall layer. The program stops at start-up with an explanation if time_averaging.accumulate_time_averages_and_fourier_modes is off, because there is no average then.

#### `output.add_conduction_profile_to_y_averaged_temperature`

**Tmpr_Yaverage.dat then shows the full temperature.**

- Type: true or false
- Default: `false`
- Fortran: The three commented lines `Tr(0:Nx2,k) = Tr(0:Nx2,k) + Teta(0:Nx2, Ny2/2, k)` in Average_flow, Yaverage.f90

Tmpr_Yaverage.dat then holds the full temperature, hot wall 1 to cold wall 0, instead of the deviation from the conduction profile 1 - x / aspect ratio. The 2D Nusselt number printed at the end goes up by exactly 1 / aspect ratio (by 1 for a cube), as in the original with the lines restored. The stream function, Psi_Yaverage.dat and the 2D kinetic energy do not change. Leave it off for a 2D Nusselt number that agrees with the 3D one.

#### `output.print_mesh_tables_to_conv_out`

- Type: true or false
- Default: `true`
- Fortran: Subroutine PrMesh of prmesh.f90, called from Solution_time_Q2D.f90

The tables are N + 3 lines long per axis and go to Conv.out only, not to the terminal. As in the original, the z table carries y's labels (`Y=`, `Hy12=`, `Y12=`, `HPy=`), because the original prints it with the y formats. Where a position is zero to rounding, the original shows the leftover rounding (for example `0.9109E-16`) and this program shows exactly 0.000, because the leftover depends on the maths library the program is built with.

<a id="section-gpu"></a>
### GPU placement (`gpu`)

Fields on different GPUs are solved at the same time. A GPU that the computer lacks stops the run before it starts.

The placement that measured fastest on two GPUs gives each GPU two fields solved by the Thomas algorithm and one by eigendecomposition, which also gives them the same memory. At 448 x 448 x 448 in double precision, one run of each, it took 2.90 s per step, against 3.20 s for temperature, velocity.x and pressure on GPU 0 with the rest on GPU 1, 3.47 s on one GPU, and about 4.1 s for {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure} in either order: avoid that split. `bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on your machine, and program.what_to_do_with_this_file set to "measure_speed" times any one. At small grids a run that fits on one GPU is faster there (the split took 1.07 to 1.10 times as long at 100 x 100 x 100): split only a large grid or one that does not fit.

#### `gpu.how_gpus_share_fields`

- Type: one of "automatic", "direct", "copy"
- Default: `"automatic"`
- Fortran: None.
- Choices:
  - "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
  - "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
  - "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.

Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory (GeForce cards often cannot, and some motherboards' chipsets do not allow it): `nvidia-smi topo -p2p r` shows OK between two GPUs that can and something else, such as CNS (chipset not supported), between two that cannot.

With "copy", and with "automatic" on such a machine, each field a GPU needs is copied into that GPU's own memory just before it is read and dropped when the step no longer needs it; the results are the same either way. The copies cost GPU memory, about three fields' worth on GPU 0 and two on GPU 1 in the default placement ("check" counts it), and time, about eight copies through the computer's memory in each step.

<a id="section-gpu.temperature"></a>
### GPU: temperature (`gpu.temperature`)

#### `gpu.temperature.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`
- Fortran: None.

#### `gpu.temperature.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the temperature's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Fortran: The `EVD_Thomas (TmpNew ...` call in time_step_Q2D.f90

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.velocity"></a>
### GPU: velocity (`gpu.velocity`)

<a id="section-gpu.velocity.x"></a>
### GPU: x velocity (`gpu.velocity.x`)

#### `gpu.velocity.x.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`
- Fortran: None.

#### `gpu.velocity.x.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.velocity.y"></a>
### GPU: y velocity (`gpu.velocity.y`)

#### `gpu.velocity.y.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`
- Fortran: None.

#### `gpu.velocity.y.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.velocity.z"></a>
### GPU: z velocity (`gpu.velocity.z`)

#### `gpu.velocity.z.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`
- Fortran: None.

#### `gpu.velocity.z.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.

<a id="section-gpu.pressure"></a>
### GPU: pressure (`gpu.pressure`)

#### `gpu.pressure.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`
- Fortran: None.

#### `gpu.pressure.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the pressure's Poisson equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `false`
- Fortran: The `EVDmethod (Dprs ...` call in time_step_Q2D.f90, with the `EVD_Thomas (Dprs ...` call beside it commented out

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y. The two ways choose different constants, so the pressure written with the other setting differs by a uniform offset.

<a id="section-gpu.electric_potential"></a>
### GPU: electric potential (`gpu.electric_potential`)

#### `gpu.electric_potential.gpu_index_that_holds_and_solves_this_field`

**Numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`
- Fortran: None.

#### `gpu.electric_potential.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the electric potential's Poisson equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `false`
- Fortran: The `EVDmethod (Potential ...` call in Get_Potential of EM_forcing.f90, with the `EVD_Thomas (Potential ...` call beside it commented out

Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y. The two ways choose different constants, so the electric potential written with the other setting differs by a uniform offset.
