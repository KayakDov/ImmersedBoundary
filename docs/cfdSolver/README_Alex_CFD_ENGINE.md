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
    fields (the temperature and the velocities keep three copies of their cells, the pressure and the electric potential two, and the
    pressure one more for its correction), the matrices of the solvers, the mesh and, with time averaging on, the accumulators. CUDA keeps
    a few hundred MiB on each GPU for itself, which `nvidia-smi` shows and the program does not count, so when the report says a run
    fits with little to spare, leave room. A GPU that the file names and this computer lacks is reported as one that cannot be checked here.
  - **The computer's memory**: the most the run holds at one moment, which is when a checkpoint is written.
  - **The disk space**: every file the run writes, with its size. Files whose length is fixed have their exact size; the text files that
    grow by a line at a time (`Serie.dat`, `History.dat`, `Conv.out` and `Cpu.dat`) are given as an upper bound, marked "up to".
- `"measure_speed"` says how long the run will take. It builds the run as a run would, takes 3 steps to warm up, times from 3 to 20 steps
  (it stops once 10 seconds have been spent), multiplies the mean time of a step by the number of steps the file asks for, and adds the
  time of setting up. The steps are taken in the run's precision, and the report says which. Writing the files, printing and the
  conservation checks are not in the time, and the report says so. The number of steps is `numerics.delta_t` divided by
  `numerics.time_step_size`, give or take a step; with `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` on, it is at most
  `numerics.maximum_number_of_time_steps`. A run can end sooner if `numerics.stop_early_when_largest_residual_is_below` is set.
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
`restart.write_checkpoint_every_this_many_time_steps` steps and at the end. Ctrl-C writes none, so continue from the last one written, with
`restart.resume_from_this_restart_file`: give it the path of the checkpoint in the run's folder, such as `output_3/checkpoint.cfdc`. A run
that resumes gets a folder of its own, where its `Serie.dat`, `History.dat` and `Conv.out` start again, and the folder it resumed from stays
as it was.

### If something goes wrong

`Config error:` means the file has a mistake and the run did not start; the message lists all of them, as `"check"` does.
`Simulation error:` comes from the run itself.

| What you see | What to do |
|---|---|
| `No such file or directory`, or `command not found` | The program is `build/cfdSolver`, made by the build of section 1: run it from the project folder, or type its full path from another folder. |
| `The configuration puts fields on GPU 1 (...), and this computer has 1 GPU, numbered 0.` | The file puts those fields on a GPU the machine does not have, as the two-GPU file does on a computer with one GPU. Run a file for one GPU, such as `default_config_one_gpu_machine.json`, or set `gpu_index_that_holds_and_solves_this_field` of each field the message names to a GPU the machine has, such as 0. `nvidia-smi -L` lists the GPUs. |
| `Simulation error: ...` with the word memory | The grid does not fit the GPU. Use the two-GPU file of section 3, `numerics.floating_point_precision` "single", or a smaller grid. "check" says beforehand how much each GPU needs, and "find_largest_grid" the largest grid that fits. |
| `restart: ... was written for a 8x8x8 grid, but this run's grid is ...` | Use the grid of the file, or set `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` to true. |
| A run ends after very few steps | The residuals fell below the stopping value, as usual when resuming from a settled flow. Set `numerics.stop_early_when_largest_residual_is_below` to 0. |
| Nothing is printed for a long time | On a large grid 1000 steps take minutes; "measure_speed" says how long. `tail -f output_1/Conv.out` (the run says at its start which folder it writes into) and `nvidia-smi` show that it is alive. |

If a message is not here, send Dov `Conv.out`, your JSON file and the message. If something you want to change is not in the file,
that is a missing setting: tell him rather than editing the code.

## 3. The JSON files that already exist

`src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json` and `src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json`
are complete files, for a computer with one GPU and for one with two, with every setting written out and explained line by line. Each
runs as it is: a 100 x 100 x 100 case with the numbers of the Conv.dat that shipped with the original, which takes about a minute with
the one-GPU file on a laptop GPU. For an experiment of your own, copy one of them and change its values.

They differ only in which GPU holds which field. The one-GPU file has every field on GPU 0, as a computer with one GPU must. The
two-GPU file is the placement that measured fastest on your two 16 GiB GPUs (GPU 0 the RTX 4080 SUPER, GPU 1 the RTX 4070 Ti SUPER;
the measurements are under "GPU placement" in section 5), and it allows the largest meshes: the largest cube that fits them, by
"check" (a size it calls tight is left out), is 544 in double precision and 704 in single, and at 512 x 512 x 512 in double
precision it needs 11.1 GiB on each GPU. Those two GPUs cannot read each other's memory, so the program copies between them
(`gpu.how_gpus_share_fields`).

Besides the numbers of your Conv.dat (section 4), the settings you will change most are `numerics.floating_point_precision` ("double",
like the original, or "single", which takes about half the memory), `output.write_tecplot_field_snapshots_at_end_of_run` and
`output.write_tecplot_field_snapshots_every_this_many_time_steps` for Tecplot files of the fields, and the six
`gpu_index_that_holds_and_solves_this_field` settings, which say which GPU holds each field.

Writing the JSON, for someone used to Fortran:

```text
Fortran                JSON
1.85D7                 1.85e7
1000.                  1000.0
.true.  .false.        true  false
'neumann'              "neumann"          (double quotes only)
! a comment            // a comment
```

A line that begins with `//` is a comment, and so is any entry whose name begins with an underscore, which is a place for notes to
yourself. Put a comma after every setting except the last in its section. The program points at the line of any slip.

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
| `ItMax` | `numerics.maximum_number_of_time_steps`. The run ends after this many steps if `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` is on; if it is off, the number does nothing. |
| `Htime` | `numerics.time_step_size`, the length of one time step |
| `Time` | `numerics.delta_t`, how much simulated time the whole run covers, which is not the length of one step |
| `Iprint` | `numerics.print_every_n_steps` and `restart.write_checkpoint_every_this_many_time_steps`. The original uses the one number for both jobs; here they are two settings. |
| `Iprint`, when negative | `restart.resume_from_this_restart_file`. A path resumes the run from that file. Null starts a fresh run, which is what a positive `Iprint` does. |
| `Icheck` | `diagnostics.print_conservation_checks_to_terminal`. The switch is on where `Icheck` is 0, the other way round. |
| `Istat` | `temperature.solve_as_stationary_without_time_derivative`. The switch is on where `Istat` is 0, the other way round. |
| `EVD_BCx`, `EVD_BCy`, `EVD_BCz` | `temperature_boundary.x1`, `temperature_boundary.x2`, `temperature_boundary.y1`, `temperature_boundary.y2`, `temperature_boundary.z1`, `temperature_boundary.z2`. "dirichlet" is the original's 0 and "neumann" its 1. The original has one value per axis; here each of the axis's two walls has its own, so give both walls the original's value. |
| `EVD_Pot_X`, `EVD_Pot_Y`, `EVD_Pot_Z` | `electric_potential_boundary.x1`, `electric_potential_boundary.x2`, `electric_potential_boundary.y1`, `electric_potential_boundary.y2`, `electric_potential_boundary.z1`, `electric_potential_boundary.z2`. Coded in the same way: "dirichlet" is 0 and "neumann" is 1. |
| `Ncpus` | Nothing. The original used it to share the work among CPU threads. The work is on the GPUs now, and the `gpu` section says which one holds each field. |
| `I_Fourier` | `time_averaging.accumulate_time_averages_and_fourier_modes`. The switch is on where `I_Fourier` is 0, the other way round. |
| `N_Fourier` and `Omega(1)` to `Omega(N_Fourier)` | `time_averaging.fourier_angular_frequencies`, a list whose length is `N_Fourier` |

Beyond the lines of Conv.dat:

- Pressure and potential are determined only up to an additive constant, and the constant depends on the solver, so compare them by
  differences.
- Not in the program: the listing Eigenvalues.dat, which the original's EVD_lap_Fi_3D.f90 has in a comment as a debugging aid, and a
  tolerance or an iteration limit for the linear solvers. The solvers of the Helmholtz and Poisson equations in each step are direct (an
  eigendecomposition, with the Thomas algorithm along y where `use_thomas_algorithm_instead_of_eigendecomposition_along_y` is on), so
  there is none to set. What the file can trade for memory and time is the grid, the precision, and
  `numerics.stop_early_when_largest_residual_is_below`.

## 5. The settings

Every setting of the JSON file is documented below, section by section in the order of the file. A line that you had to comment or
uncomment in the original's source, or a number that you had to change in it and recompile for, is a setting now, and each setting says
which variable or line of the source it replaces.

To find a setting, give the program `--explain` and any word. It prints the documentation of every setting whose name, summary or
Fortran origin mentions the word, be it a Fortran variable (`Iprint`), a file (`Cpu.dat`) or a subject (`restart`). `--list-settings`
prints one line per setting:

```sh
build/cfdSolver --explain restart
build/cfdSolver --explain Iprint
build/cfdSolver --list-settings          # one line per setting
```

<!-- Everything below this line is generated by `cfdSolver --reference-manual docs/cfdSolver/README_Alex_CFD_ENGINE.md` from the table of settings in the program. Change the table, not this text. -->

The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting
marked required has none: the file must give it. Under each setting, "Fortran" says which variable or line of the original program it replaces, and
"Earlier names" lists the names that earlier files gave it, which are still accepted.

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
- [GPU: x velocity](#section-gpu.velocity_x) (`gpu.velocity_x`)
- [GPU: y velocity](#section-gpu.velocity_y) (`gpu.velocity_y`)
- [GPU: z velocity](#section-gpu.velocity_z) (`gpu.velocity_z`)
- [GPU: pressure](#section-gpu.pressure) (`gpu.pressure`)
- [GPU: electric potential](#section-gpu.electric_potential) (`gpu.electric_potential`)

<a id="section-program"></a>
### What the program does with this file (`program`)

The program takes one argument, the name of this file, and this section says what it does with it. It runs the simulation, unless the file asks to be checked or to have a few steps timed first.

#### `program.what_to_do_with_this_file`

**What the program does when it is given this file: run the simulation, check the file, time a few steps, or find the largest grid that fits.**

- Type: one of "run", "check", "measure_speed", "find_largest_grid"
- Default: `"run"`
- Fortran: None. The original did one thing: it ran.
- Cost: "check" takes no time to speak of. "measure_speed" takes as long as a few steps and the setting up that every run does.
- Choices:
  - "run": Runs the simulation that the file describes.
  - "check": Lists every setting with the value the run would use, says what the run will need beside what this computer has, and runs nothing.
  - "measure_speed": Takes a few steps on this computer, times them and says how long the whole run will take; writes nothing.
  - "find_largest_grid": Says the largest grid that this computer's GPUs hold with this file's settings, precision included; writes nothing.

The program takes one argument, the name of this file, and does what this setting says. Leave it at "run" to run the simulation, which is what you want nearly always.

"check" reads the file and lists every setting with its value. It then adds up what the run will need, which is memory on each GPU, memory of the computer, disk space and the number of time steps, and sets that beside what this computer has. If the file has mistakes, every one is listed at once. Nothing runs and nothing is written.

"measure_speed" builds what a run builds, takes a few steps on this computer, times them and says how long the whole run will take at that speed. It creates no folder and writes no file. It needs the GPUs that the file names.

"find_largest_grid" says the largest mesh that fits in the free memory of the GPUs that the file names, as a number of elements and as a grid. It uses the file's numerics.floating_point_precision and its placement of the fields on the GPUs, keeps the proportions of grid_length.x, .y and .z, and leaves a tenth of each GPU's memory unused for CUDA's own. It runs nothing and writes nothing.

To ask one of these questions, change the value, run `cfdSolver <file>`, and change the value back to "run" before you run the simulation. A file that does not give this setting runs.

<a id="section-grid_length"></a>
### Grid (`grid_length`)

How finely the cavity is divided: the number of grid intervals along each axis. The cavity is a box whose height runs along z. Every run must say what grid it uses.

#### `grid_length.x`

**How many intervals the cavity is divided into along x.**

- Type: whole number, at least 2
- Default: none, required
- Fortran: Nx, Conv.dat

The number of grid intervals along the x axis. It is the original's Nx on the second block of Conv.dat. Fields are stored on a grid of about (Nx+1) x (Ny+1) x (Nz+1) cells, so memory and the time per step both grow with the product of the three numbers; the three may differ.

Each must be at least 2. This program solves genuinely three-dimensional problems: the original's quasi-two-dimensional runs (Nz = 1) are not supported. The original also stops at limits fixed when it is compiled (Nxx = 200, Nyy = 1000, Nzz = 200); this program has no such limit, only the memory of the GPUs.

#### `grid_length.y`

**How many intervals the cavity is divided into along y.**

- Type: whole number, at least 2
- Default: none, required
- Fortran: Ny, Conv.dat

The number of grid intervals along the y axis. It is the original's Ny; what the number means for memory and speed is the same as for grid_length.x.

#### `grid_length.z`

**How many intervals the cavity is divided into along z, the vertical direction.**

- Type: whole number, at least 2
- Default: none, required
- Fortran: Nz, Conv.dat

The number of grid intervals along the z axis, the vertical one. It is the original's Nz; what the number means for memory and speed is the same as for grid_length.x.

<a id="section-physics"></a>
### Physical problem (`physics`)

The cavity's shape and the dimensionless numbers of the problem.

#### `physics.aspect_ratio`

**The cavity's length along x divided by its height along z.**

- Type: number, greater than 0
- Default: none, required
- Earlier names, still accepted: `aspect_ratio_x_length_over_z_height`
- Fortran: AspRa, Conv.dat

The height of the cavity, along z, is 1 and sets the unit of length; x extends over this many heights. Gravity acts along z.

#### `physics.width_ratio`

**The cavity's length along y divided by its height along z.**

- Type: number, greater than 0
- Default: none, required
- Earlier names, still accepted: `width_ratio_y_length_over_z_height`
- Fortran: WidRa, Conv.dat

y extends over this many heights. The magnetic-field strength of the electromagnetic force also scales with it: the force coefficient is g (Hartmann x width ratio)^2, as in the original's EM_forcing.f90.

#### `physics.grashof`

**The Grashof number: how strongly buoyancy drives the flow.**

- Type: number, greater than 0
- Default: none, required
- Earlier names, still accepted: `grashof_number`
- Fortran: Gr, Conv.dat

It sets the velocity scale. The program works in units where the gravitational scale is g = 1/sqrt(Gr), which the original calls DGr, and every other coefficient (buoyancy, the Helmholtz shifts, the electromagnetic force) follows from it.

#### `physics.prandtl`

**The Prandtl number: momentum diffusivity over thermal diffusivity.**

- Type: number, at least 0
- Default: none, required
- Earlier names, still accepted: `prandtl_number`
- Fortran: Prandtl, Conv.dat

It scales the temperature equation, whose diffusion coefficient is Pr/g. When it is exactly 0 the temperature solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.

#### `physics.hartmann`

**The Hartmann number: the strength of the imposed magnetic field.**

- Type: number, at least 0
- Default: none, required
- Earlier names, still accepted: `hartmann_number`
- Fortran: Hartmann, Conv.dat

The electromagnetic force coefficient is g (Hartmann x width ratio)^2, so 0 removes the force.

#### `physics.divide_gravitational_scale_by_hartmann_number`

**Use the scaling that the original's source has commented out: g = 1/(Hartmann sqrt(Gr)) in place of 1/sqrt(Gr).**

- Type: true or false
- Default: `false`
- Fortran: `DGr = DGr / Hartmann`, commented out at ConvMain_3D_Q2D.f90:76

ConvMain_3D_Q2D.f90 line 76 holds `DGr = DGr / Hartmann`, commented out, so the original never ran with it. Turning this on applies it. g then becomes 1/(Ha sqrt(Gr)) everywhere the original uses DGr: the Helmholtz shift of each momentum and temperature solve, the buoyancy coefficient Bu_Gr, the electromagnetic coefficient, and the stream function's scale. The Grashof and Hartmann numbers keep their meaning, but the time is measured in a different unit, so a given time step and run duration describe a different physical interval and the results change. Use it to compare the two scalings; leave it off to reproduce the original's runs.

Needs hartmann above 0.

<a id="section-numerics"></a>
### Time stepping and stopping (`numerics`)

How long one step is, how long the run lasts, and when it ends early.

#### `numerics.time_step_size`

**The length of one time step.**

- Type: number, greater than 0
- Default: `0.0001`
- Earlier names, still accepted: `time_step`
- Fortran: Htime, Conv.dat

A smaller step is more accurate and needs more steps: a run takes delta_t divided by this many. The time scheme is second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.

#### `numerics.delta_t`

**How much simulated time the whole run covers: not the length of one step (that is time_step_size).**

- Type: number, at least 0
- Default: none, required
- Earlier names, still accepted: `simulated_time_to_advance_in_this_run, run_duration`
- Fortran: Time, Conv.dat (the original adds the starting clock Tstart to it in Solution_time_Q2D.f90)

It is an interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is zero or comes from a restart file. Time averages divide by this interval. The run stops earlier if the test of stop_early_when_largest_residual_is_below is met.

#### `numerics.stop_early_when_largest_residual_is_below`

**End the run once the flow has stopped changing: when every residual is below this value.**

- Type: number, at least 0
- Default: `1e-06`
- Earlier names, still accepted: `eps_convergence`
- Fortran: EpsCnv, Conv.dat
- Cost: Five reductions over the fields, and the copy of their results to the host, at every step while this is above 0. At 0 they are made only at the steps that print a progress report.

After each step the program measures how much each solved field changed over the step, as a relative difference: RNSx, RNSy and RNSz for the three velocity components and RTmpr for the temperature. The run ends once the largest of the four is below this threshold, which means the flow has reached a steady state. This is the original's test `max(RNSx, RNSy, RNSz, RTmpr) < EpsCnv` in Solution_time_Q2D.f90. Set it to 0 to never stop early.

#### `numerics.include_pressure_correction_residual_in_stop_test`

**Also require the pressure-correction residual RDP to be small before stopping early.**

- Type: true or false
- Default: `false`
- Fortran: The comment at the end of line 107 of Solution_time_Q2D.f90

The original's source has this variant in a comment beside the active test: `max(RDP, RNSx, RNSy, RNSz, RTmpr)`. RDP measures how much the pressure correction changed. With this on, the stop test uses all five residuals, which is stricter and ends steady-state runs later. Off reproduces the original.

#### `numerics.maximum_number_of_time_steps`

**The run ends after this many time steps, if stop_run_when_maximum_number_of_time_steps_is_reached is on.**

- Type: whole number, at least 1
- Default: `9000`
- Earlier names, still accepted: `max_iterations`
- Fortran: ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)

Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. The original reads and prints it and never compares anything with it, so here too it does nothing until that switch is on. Earlier versions of this program applied it whenever it was given, so a file written for them that relies on the limit must now turn that switch on.

#### `numerics.stop_run_when_maximum_number_of_time_steps_is_reached`

**End the run after maximum_number_of_time_steps steps, if no other stopping rule has ended it first.**

- Type: true or false
- Default: `false`
- Fortran: None. ItMax of the original does nothing.

The original has no step limit: a run ends when the simulated time has been advanced or the residuals are small. Turn this on to add a limit, as a safeguard against a run that is set up to last far longer than intended. A run that ends this way has not reached its simulated time or steady state; the final report says so.

#### `numerics.print_every_n_steps`

**How often a progress report goes to the terminal and to Conv.out.**

- Type: whole number, at least 1
- Default: `1000`
- Earlier names, still accepted: `print_progress_every_this_many_time_steps, print_every`
- Fortran: Iprint, Conv.dat (its magnitude)

A report gives the step number, the time step, the clock, the end time and the five residuals RNSx, RNSy, RNSz, RTmpr and RDP, in the format of the original's progress lines. The original's Iprint also carried the restart choice in its sign (negative: read initial values from a file); here that is the separate setting resume_from_this_restart_file. The residuals are measured at the steps that print a report, and at every step while stop_early_when_largest_residual_is_below is above 0.

#### `numerics.floating_point_precision`

**Whether the run computes with 64-bit (double) or 32-bit (single) numbers.**

- Type: one of "double", "single"
- Default: `"double"`
- Fortran: None. The original is double precision throughout (its constants are written like 1.85D7) and has no single precision mode.
- Choices:
  - "double" (also "double_precision" "64_bit"): 64-bit numbers, about 16 significant digits. What the original uses everywhere.
  - "single" (also "single_precision" "32_bit" "float"): 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.

Double is what the original uses everywhere, and every comparison with the original's results assumes it. Single keeps about 7 significant digits instead of about 16. It needs about half the memory for the fields and the solvers, so a larger grid fits on a GPU, and it can be much faster on GPUs that do 64-bit arithmetic slowly, as most graphics cards do. The price is accuracy: rounding errors of about one part in ten million enter every step, so the residuals cannot be expected to fall much below 1e-6, a stop_early_when_largest_residual_is_below threshold near or below that may never be reached, the conservation checks show errors of that size instead of the tiny ones of double precision, and a flow that is sensitive to small disturbances, such as one at a high Grashof number or a long run, can drift away from the double precision result. A mesh with very narrow cells, such as the strong clustering of the original's default settings, can cost more digits than that, because the narrowest cells make the equations for the pressure and the temperature stiffer. Run a case in both precisions on a coarse grid or a short time and compare them before relying on single precision.

Some things do not change with the precision. The mesh is worked out in double precision and then rounded, so both precisions run on the same mesh to 7 digits. The clock and the Fourier angles are always computed in double precision, because a 32-bit clock stops advancing correctly once the step is small next to the time. Conv.ddd is always written with 8-byte numbers, as the original's Fortran reads it. Conv.out says when a run is in single precision.

checkpoint.cfdc is written in the run's precision, and a run of either precision can resume from a checkpoint of the other: the numbers are converted when the file is read. A single precision checkpoint keeps its clock in 32 bits too, so a run resumed from it starts its clock right to about 7 digits, and the run then keeps it in double precision again.

<a id="section-initial_conditions"></a>
### Values of a fresh start (`initial_conditions`)

What the temperature and the pressure hold at the start of a run that does not resume from a restart file (the velocity has its own section, initial_velocity_everywhere), and optionally a text file that gives some or all of the fields cell by cell. A run that resumes takes every field from its restart file, so it cannot also name a file here, and it ignores the constants.

#### `initial_conditions.initial_temperature_deviation_everywhere`

**The temperature, as a deviation from the conduction profile, at every point at the start of a fresh run.**

- Type: number
- Default: `1e-06`
- Fortran: `Tmpr = 1.D-06` in init_3D.f90

The original starts from 1e-6, a small value that keeps the first relative residuals finite and lets the flow develop from a tiny perturbation. The same constant is put in both time levels the second-order scheme keeps, so the first step sees a flow that has not changed. It is used only by a run that starts fresh, and only for a field that the file named by read_initial_fields_from_this_file does not set; a run that resumes from a restart file takes its fields from the file.

#### `initial_conditions.initial_pressure_everywhere`

**The pressure at every point at the start of a fresh run.**

- Type: number
- Default: `1e-06`
- Fortran: `Prs = 1.D-06` in init_3D.f90

The original starts from 1e-6. The pressure is determined only up to a constant, so this value has no effect on the velocity or temperature. The same constant is put in both time levels the second-order scheme keeps, so the first step sees a flow that has not changed. It is used only by a run that starts fresh, and only for a field that the file named by read_initial_fields_from_this_file does not set; a run that resumes from a restart file takes its fields from the file.

#### `initial_conditions.read_initial_fields_from_this_file`

**A text file that sets the starting temperature deviation, velocities or pressure cell by cell, or null to start every field from the constants of initial_conditions and initial_velocity_everywhere.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`
- Fortran: None. The original starts from the constants of init_3D.f90, or from Conv.ddd.
- Cost: The file is read twice: when the configuration is loaded, to check it, and at the start of the run. Reading takes a fraction of a second for every million values, so about a second for the five fields of a 100 x 100 x 100 grid. Host memory: the fields that the file sets, in the run's precision, until they are copied to the GPUs.

Use it to start from a flow that you have made yourself: a chosen disturbance, a field from another program, or the fields of an earlier run that you have edited. Each field that the file sets replaces the constant of that field; a field that the file leaves out starts from its constant. The file cannot be combined with restart.resume_from_this_restart_file, which already holds every field, and the program refuses the combination.

The file has one section for each field it sets. A section begins with the field's name, and the field's values follow, on the same line or the lines after it, one value for each cell inside the walls, separated by spaces, tabs, commas or line ends. The names are temperature_deviation, x_velocity, y_velocity, z_velocity and pressure, in any case of letters; the original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity_x, velocity_y and velocity_z. The sections come in any order, each at most once. A # begins a comment that runs to the end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06.

The values run with x fastest, then y, then z, which is the order of the original's arrays, whose first index runs fastest: first the cells along x at the smallest y and z, then the next row along y, then the next plane along z. With Nx, Ny and Nz the grid_length.x, grid_length.y and grid_length.z of this run, the temperature deviation and the pressure have a value at the centre of each of (Nx+1) x (Ny+1) x (Nz+1) cells. A velocity component has one value fewer along its own axis, because it lives on the faces between the cells: the x velocity has Nx x (Ny+1) x (Nz+1) values, the y velocity (Nx+1) x Ny x (Nz+1), and the z velocity (Nx+1) x (Ny+1) x Nz. Number the grid lines along an axis from 0 at the wall where the axis begins, as the file of mesh.read_grid_line_positions_from_this_file does: then the k-th value along an axis, counting from 1, lies at the centre of the cell between grid lines k-1 and k, except for a velocity component along its own axis, whose k-th value lies on grid line k. The mesh tables that Conv.out holds (output.print_mesh_tables_to_conv_out) give the positions. The wall layers of the original's arrays are not in the file; the velocity on the faces at the walls is zero.

The temperature is the deviation from the conduction profile 1 - x/aspect_ratio, with x the position of the cell centre, which is how the program holds it and what the original's Tmpr is. To start from a temperature T, give T - (1 - x/aspect_ratio) at each cell. The pressure enters the first step through its gradient, which a constant does not have, so give a pressure that goes with the velocity you give, or leave it out.

Both time levels that the second-order scheme keeps start from the file's values, as they do from a constant, so the first step sees a flow that has not changed. The velocity does not have to satisfy the continuity equation exactly: the original's constants do not either, and the pressure correction of every step brings the velocity onto one that does.

The program reads the file when it loads the configuration, so "check" (program.what_to_do_with_this_file) reports a word that is neither a number nor a field's name, a value that is not a finite number, a field that is given twice, and a field with too many or too few values, naming the number that the grid needs and the line the trouble is on. In single precision (numerics.floating_point_precision) the values are rounded to 32 bits as they are read, and a number too large for 32 bits is refused. Relative paths are relative to the folder the program is started from.

Example of the layout, on a grid of 2 x 1 x 1 intervals, which is smaller than the program accepts (each number of intervals must be at least 2) and is used only to keep the example short. The temperature deviation has 3 x 2 x 2 = 12 values and the x velocity has 2 x 2 x 2 = 8:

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

The x, y and z velocity at every point at the start of a run that does not resume from a restart file.

#### `initial_velocity_everywhere.x`

**The x velocity at every point at the start of a fresh run.**

- Type: number
- Default: `1e-05`
- Fortran: `VMx = 10.D-06` in init_3D.f90

The original starts from 10e-6, ten times the others, which gives the flow a small preferred direction. The same constant is put in both time levels the second-order scheme keeps, so the first step sees a flow that has not changed. It is used only by a run that starts fresh, and only for a field that the file named by read_initial_fields_from_this_file does not set; a run that resumes from a restart file takes its fields from the file.

#### `initial_velocity_everywhere.y`

**The y velocity at every point at the start of a fresh run.**

- Type: number
- Default: `1e-06`
- Fortran: `VMy = 1.D-06` in init_3D.f90

The original starts from 1e-6. The same constant is put in both time levels the second-order scheme keeps, so the first step sees a flow that has not changed. It is used only by a run that starts fresh, and only for a field that the file named by read_initial_fields_from_this_file does not set; a run that resumes from a restart file takes its fields from the file.

#### `initial_velocity_everywhere.z`

**The z velocity at every point at the start of a fresh run.**

- Type: number
- Default: `1e-06`
- Fortran: `VMz = 1.D-06` in init_3D.f90

The original starts from 1e-6. The same constant is put in both time levels the second-order scheme keeps, so the first step sees a flow that has not changed. It is used only by a run that starts fresh, and only for a field that the file named by read_initial_fields_from_this_file does not set; a run that resumes from a restart file takes its fields from the file.

<a id="section-temperature"></a>
### Temperature equation (`temperature`)

Whether the temperature equation keeps its time derivative.

#### `temperature.solve_as_stationary_without_time_derivative`

**Drop the temperature equation's time derivative, so each step solves the steady balance for the current flow.**

- Type: true or false
- Default: `false`
- Earlier names, still accepted: `stationary`
- Fortran: Istat, Conv.dat (inverted: Istat = 0 is true here)

The original's Istat is 0 for a stationary temperature and 1 for a time-dependent one. This switch is the other way round: true is stationary.

<a id="section-temperature_boundary"></a>
### Temperature at the walls (`temperature_boundary`)

What the temperature does at each of the six walls. Wall x1 is the one at the smallest x and x2 the one at the largest; y1, y2, z1 and z2 likewise. Every run must say what it does at all six.

"dirichlet" means the temperature deviation is zero on the wall: an isothermal wall held at the conduction profile. "neumann" means the temperature has zero gradient into the wall: an insulated wall. The usual differentially heated cavity has dirichlet on both walls along x, where the walls are held hot and cold, and neumann on the walls along y and z; that is the Conv.dat the original ships with (0, 1, 1, where 0 is dirichlet and 1 is neumann).

The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both walls of an axis its value. A file whose two walls differ has no counterpart in the original to compare with. A file written for an earlier version may give one value per axis, as temperature.boundary_x; the program sets both walls of the axis from it.

#### `temperature_boundary.x1`

**What the temperature does at wall x1, the one at the smallest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.
  - "neumann": The temperature has zero gradient into this wall: an insulated wall.

Wall x1 is the one at the smallest x. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `temperature_boundary.x2`

**What the temperature does at wall x2, the one at the largest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.
  - "neumann": The temperature has zero gradient into this wall: an insulated wall.

Wall x2 is the one at the largest x. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `temperature_boundary.y1`

**What the temperature does at wall y1, the one at the smallest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCy, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.
  - "neumann": The temperature has zero gradient into this wall: an insulated wall.

Wall y1 is the one at the smallest y. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `temperature_boundary.y2`

**What the temperature does at wall y2, the one at the largest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCy, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.
  - "neumann": The temperature has zero gradient into this wall: an insulated wall.

Wall y2 is the one at the largest y. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `temperature_boundary.z1`

**What the temperature does at wall z1, the one at the smallest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCz, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.
  - "neumann": The temperature has zero gradient into this wall: an insulated wall.

Wall z1 is the one at the smallest z. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `temperature_boundary.z2`

**What the temperature does at wall z2, the one at the largest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_BCz, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.
  - "neumann": The temperature has zero gradient into this wall: an insulated wall.

Wall z2 is the one at the largest z. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

<a id="section-electric_potential_boundary"></a>
### Electric potential at the walls (`electric_potential_boundary`)

The electromagnetic force comes from an electric potential, which is solved at every step (the original's Potential.dat). This section sets what that potential does at each of the six walls, named as in temperature_boundary. Every run must say it.

"dirichlet" means the potential is zero on the wall: a perfectly conducting wall. "neumann" means the potential has zero gradient into the wall: an electrically insulating wall. The Conv.dat the original ships with has neumann on all three axes (1, 1, 1, where 0 is dirichlet and 1 is neumann), which is what the example files show.

The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value. A file written for an earlier version may give one value per axis, as electric_potential.boundary_x; the program sets both walls of the axis from it.

#### `electric_potential_boundary.x1`

**What the electric potential does at wall x1, the one at the smallest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The potential is zero on this wall: a perfectly conducting wall.
  - "neumann": The potential has zero gradient into this wall: an electrically insulating wall.

Wall x1 is the one at the smallest x. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `electric_potential_boundary.x2`

**What the electric potential does at wall x2, the one at the largest x.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The potential is zero on this wall: a perfectly conducting wall.
  - "neumann": The potential has zero gradient into this wall: an electrically insulating wall.

Wall x2 is the one at the largest x. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `electric_potential_boundary.y1`

**What the electric potential does at wall y1, the one at the smallest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Y, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The potential is zero on this wall: a perfectly conducting wall.
  - "neumann": The potential has zero gradient into this wall: an electrically insulating wall.

Wall y1 is the one at the smallest y. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `electric_potential_boundary.y2`

**What the electric potential does at wall y2, the one at the largest y.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Y, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The potential is zero on this wall: a perfectly conducting wall.
  - "neumann": The potential has zero gradient into this wall: an electrically insulating wall.

Wall y2 is the one at the largest y. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `electric_potential_boundary.z1`

**What the electric potential does at wall z1, the one at the smallest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Z, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The potential is zero on this wall: a perfectly conducting wall.
  - "neumann": The potential has zero gradient into this wall: an electrically insulating wall.

Wall z1 is the one at the smallest z. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

#### `electric_potential_boundary.z2`

**What the electric potential does at wall z2, the one at the largest z.**

- Type: one of "dirichlet", "neumann"
- Default: none, required
- Fortran: EVD_Pot_Z, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
- Choices:
  - "dirichlet": The potential is zero on this wall: a perfectly conducting wall.
  - "neumann": The potential has zero gradient into this wall: an electrically insulating wall.

Wall z2 is the one at the largest z. The section's introduction says what the two kinds mean and how they relate to Conv.dat.

<a id="section-mesh"></a>
### Mesh spacing (`mesh`)

Where the grid lines lie. The original packs lines towards the walls with a tanh law, and has a sine law in its source that it leaves switched off.

#### `mesh.tanh_clustering_strength_for_all_axes`

**How strongly grid lines crowd towards the walls, on every axis that has no strength of its own.**

- Type: number, greater than 0
- Default: `10.0`
- Earlier names, still accepted: `stretching_factor`
- Fortran: delta_x, delta_y, delta_z in MeshStretch.f90 (all 10)

The original places the lines with a tanh law: delta = 10 on every axis in MeshStretch.f90. A larger value crowds more lines against the walls, where the boundary layers are, and leaves the core coarser; a value near 0 approaches uniform spacing. To set one axis differently, use mesh_tanh_clustering_strength_per_axis.

#### `mesh.apply_tanh_clustering_towards_walls`

**Whether to crowd grid lines towards the walls at all.**

- Type: true or false
- Default: `true`
- Fortran: The `X = 0.5d0 + 0.5d0 * tanh(...)` lines of MeshStretch.f90, active in the original

The original applies the tanh law on every axis. Turning it off leaves the lines uniformly spaced, or spaced by the sine law (apply_sine_distortion_before_tanh_clustering) if that is on, and ignores every tanh clustering strength.

#### `mesh.apply_sine_distortion_before_tanh_clustering`

**Bend the uniform grid lines with the sine law that the original's source has commented out.**

- Type: true or false
- Default: `false`
- Fortran: The commented `X = X - a * Sin( 2.D0 * Pi * X )` lines of MeshStretch.f90

MeshStretch.f90 holds `X = X - a * Sin(2 Pi X)` (and the same for Y with b and Z with c), commented out. Turning this on applies it to the uniformly spaced lines before the tanh law, as the comment's position implies. With a positive amplitude the lines crowd towards the ends of the axis; the amplitudes in mesh_sine_distortion_amplitude must stay under 1/(2 pi), about 0.159, or the lines cross and the mesh folds over (the file is then rejected).

#### `mesh.read_grid_line_positions_from_this_file`

**A text file that gives the position of every grid line, or null to use the mesh laws of this section.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`
- Fortran: None. The original builds its mesh with the tanh law of MeshStretch.f90 and has no way to read one.

When a file is named, the grid lines are exactly the positions in it, and every other setting of this section is ignored. The file has a section for each axis, which begins with a line that holds the axis's letter, x, y or z. The positions of that axis follow, in increasing order, separated by spaces, commas or line ends: the original's X, Y or Z, which are the cell corners including both walls. The first is 0, the last is the length of the axis (physics.aspect_ratio along x, physics.width_ratio along y, 1 along z), and there are intervals + 2 of them, where the intervals are grid_length.x, grid_length.y or grid_length.z. A # begins a comment. The program checks all of this when it reads the file, and "check" (program.what_to_do_with_this_file) does so too.

Restarting with another grid (restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs) is not available with this setting, because the lines of the file's own grid are not known.

Relative paths are relative to the folder the program is started from.

<a id="section-mesh_tanh_clustering_strength_per_axis"></a>
### Mesh: tanh clustering strength of one axis (`mesh_tanh_clustering_strength_per_axis`)

Gives one axis a tanh clustering strength of its own, in place of mesh.tanh_clustering_strength_for_all_axes. null leaves the axis with that value.

#### `mesh_tanh_clustering_strength_per_axis.x`

**The tanh clustering strength along x alone; null uses the all-axes value.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`
- Fortran: delta_x in MeshStretch.f90 (10)

Sets delta_x of MeshStretch.f90 for this axis, which the original sets to 10 together with the other two. Leave it null to follow mesh.tanh_clustering_strength_for_all_axes.

#### `mesh_tanh_clustering_strength_per_axis.y`

**The tanh clustering strength along y alone; null uses the all-axes value.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`
- Fortran: delta_y in MeshStretch.f90 (10)

Sets delta_y of MeshStretch.f90 for this axis, which the original sets to 10 together with the other two. Leave it null to follow mesh.tanh_clustering_strength_for_all_axes.

#### `mesh_tanh_clustering_strength_per_axis.z`

**The tanh clustering strength along z alone; null uses the all-axes value.**

- Type: number, greater than 0, or null for "not set"
- Default: `null (not set)`
- Fortran: delta_z in MeshStretch.f90 (10)

Sets delta_z of MeshStretch.f90 for this axis, which the original sets to 10 together with the other two. Leave it null to follow mesh.tanh_clustering_strength_for_all_axes.

<a id="section-mesh_sine_distortion_amplitude"></a>
### Mesh: sine law amplitude (`mesh_sine_distortion_amplitude`)

The amplitude of the sine law along each axis. Used only when mesh.apply_sine_distortion_before_tanh_clustering is on.

#### `mesh_sine_distortion_amplitude.x`

**Amplitude a of the sine law along x; used only when the sine law is on.**

- Type: number
- Default: `0.12`
- Fortran: a = 0.12D0 in MeshStretch.f90

The constant a that the original's commented sine line would use, 0.12. Its magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave.

#### `mesh_sine_distortion_amplitude.y`

**Amplitude b of the sine law along y; used only when the sine law is on.**

- Type: number
- Default: `0.12`
- Fortran: b = 0.12D0 in MeshStretch.f90

The constant b that the original's commented sine line would use, 0.12. Its magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave.

#### `mesh_sine_distortion_amplitude.z`

**Amplitude c of the sine law along z; used only when the sine law is on.**

- Type: number
- Default: `0.12`
- Fortran: c = 0.12D0 in MeshStretch.f90

The constant c that the original's commented sine line would use, 0.12. Its magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave.

<a id="section-mesh_sine_distortion_number_of_waves"></a>
### Mesh: sine law waves (`mesh_sine_distortion_number_of_waves`)

The number of whole waves of the sine law along each axis. Used only when mesh.apply_sine_distortion_before_tanh_clustering is on.

#### `mesh_sine_distortion_number_of_waves.x`

**Whole waves of the sine law along x; used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The commented line of MeshStretch.f90 has exactly one wave.

The wavelength of the sine law is the length of the x axis divided by this number, so 1, the original's `Sin(2 Pi X)`, is one wave across the whole axis and 2 is two waves, each half as long. The number is whole so that the law leaves both walls where they are. The magnitude of the amplitude must stay below 1/(2 pi times this number), or the grid lines cross and the file is rejected.

#### `mesh_sine_distortion_number_of_waves.y`

**Whole waves of the sine law along y; used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The commented line of MeshStretch.f90 has exactly one wave.

The wavelength of the sine law is the length of the y axis divided by this number, so 1, the original's `Sin(2 Pi X)`, is one wave across the whole axis and 2 is two waves, each half as long. The number is whole so that the law leaves both walls where they are. The magnitude of the amplitude must stay below 1/(2 pi times this number), or the grid lines cross and the file is rejected.

#### `mesh_sine_distortion_number_of_waves.z`

**Whole waves of the sine law along z; used only when the sine law is on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The commented line of MeshStretch.f90 has exactly one wave.

The wavelength of the sine law is the length of the z axis divided by this number, so 1, the original's `Sin(2 Pi X)`, is one wave across the whole axis and 2 is two waves, each half as long. The number is whole so that the law leaves both walls where they are. The magnitude of the amplitude must stay below 1/(2 pi times this number), or the grid lines cross and the file is rejected.

<a id="section-time_averaging"></a>
### Time averages and Fourier modes (`time_averaging`)

Accumulates running averages of the fields and Fourier amplitudes of the temperature while the run goes on.

#### `time_averaging.accumulate_time_averages_and_fourier_modes`

**Accumulate running time averages and Fourier amplitudes during the run.**

- Type: true or false
- Default: `false`
- Earlier names, still accepted: `enabled`
- Fortran: I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)
- Cost: Several extra passes over the fields every step, and extra N^3 buffers for the sums.

When on, every step adds the velocity, temperature and pressure, each times the time step, to running sums, and adds the temperature times cos(omega t) and sin(omega t) for each angular frequency in fourier_angular_frequencies. When the run ends the sums are divided by the run's simulated-time interval, and the program writes Amplitudes.dat (the mean temperature and the cosine and sine amplitudes, as Tecplot points), Average_velocity.ddd (the five averaged fields as unformatted records), Tmpr_av.dat, Vx_av.dat, Vy_av.dat and Vz_av.dat. As in the original, the three velocity files hold the final instantaneous velocity and not its average, whatever their names say. The Nusselt number, kinetic energy and y-average reported at the end of the run then describe the averaged flow.

#### `time_averaging.fourier_angular_frequencies`

**Angular frequencies (omega) at which to compute Fourier amplitudes. May be empty.**

- Type: list of numbers
- Default: `[1.17114]`
- Earlier names, still accepted: `fourier_frequencies`
- Fortran: N_Fourier and Omega(i), Conv.dat

One cosine and one sine amplitude per entry. The original gives the count as N_Fourier and then lists Omega(1) to Omega(N_Fourier) on the lines after it; here the count is the length of the list. The default is the one frequency that the original's shipped Conv.dat makes it read: its N_Fourier is 1, so it reads Omega1 = 1.17114, and the Omega2 = 3.32 below it is never read. The original can name at most three (its Title array stops at Omega3); this program takes any number, each of which costs two more buffers of the size of the temperature. The list is used only while accumulate_time_averages_and_fourier_modes is on.

<a id="section-diagnostics"></a>
### Checks and diagnostics (`diagnostics`)

Optional extra measurements. Each costs time, and none changes the solution.

#### `diagnostics.print_conservation_checks_to_terminal`

**Print the original's checks of divergence and conservation to the terminal, as its Check routine does.**

- Type: true or false
- Default: `false`
- Earlier names, still accepted: `run_conservation_checks`
- Fortran: Icheck, Conv.dat (inverted: Icheck = 0 is true here); the Check subroutine of check_3D.f90 and the routines it calls (FDdiv, GradPx/y/z, VgrTmp, VgrdVx/y/z)
- Cost: Each check is a handful of passes over the grid on the GPU that holds the temperature, and the program waits for the answer before going on, so each check also costs one wait for the GPU. No extra memory beyond a few numbers. Use conservation_check_every_this_many_time_steps to check less often.

The original's Check routine (check_3D.f90) is its test that a step conserves what it should. When this is on, the program runs the same test in each step after the velocity has been corrected and the pressure updated, and before the step's results become the current flow. It prints six groups of lines to the terminal; like the original, it does not write them to Conv.out. Off, it costs nothing at all.

1. ` Div=`: the largest absolute divergence of the new velocity anywhere on the grid. The pressure step exists to remove the divergence, so with a working pressure solve this is rounding noise, near the size of the velocity divided by the narrowest cell times the machine's rounding error. A large value means the divergence is not being removed.

2. `Maximum of Div(V)` and the cell `in point i j k` where it lies: the largest divergence after scaling. In a cell where the squared speed of the velocity the step started from exceeds 1, the squared divergence is first divided by that squared speed. Where several cells tie, the first in the order of i, then j, then k is reported. If the divergence is zero everywhere the cell is printed as 0 0 0 (the original prints whatever its unset variables hold).

3. `Check of <grad(p),V>` and its parts `Sx`, `Sy`, `Sz`: the sum over the grid, in each direction, of the velocity times the pressure gradient times the volume of the velocity's cell, and the total of the three.

4. `Check of < (Vgrad)Tmpr,Tmpr>`: the advection of the temperature (the deviation plus the conduction profile) times that temperature, summed over the volume.

5. `Check of < (Vgrad)V, V>` and its parts `Sx`, `Sy`, `Sz`: the advection of each velocity component times that component, summed over the volume. Below it, `Maximal values of convective terms` `Px`, `Py`, `Pz`: in each direction the largest value, over the cells, of that advection times the component, or 0 if none is above 0.

6. `Check of <grad(V*V),V>`: the velocity times the gradient of half the squared speed, summed over the volume and halved.

Everything except the divergence is measured on the level the step started from (its velocity and temperature) together with the pressure after this step's update; the divergence is that of the new velocity. This is exactly what the original measures.

How to read the numbers: for a velocity without divergence the sums in groups 3 to 6 vanish analytically. Each adds large terms of both signs, so on the computer 'vanishes' means small beside the sizes of its own terms, not exactly 0.0; a value near 1e-12 beside terms of order 1 is rounding noise and not a flaw. The program prints the numbers and does not judge them.

Differences from the original: the first line is written with 15 significant digits, because the original's layout there depends on the Fortran compiler; the other lines use the original's own formats (G15.8). If a value in the flow is NaN, the divergence lines and the sums show NaN.

In Conv.dat the switch is Icheck, and 0 turns the checks on; here true does.

#### `diagnostics.conservation_check_every_this_many_time_steps`

**How many time steps pass between conservation checks; used only when the checks are on.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: None. The original checks at every step.

The original checks at every step, which is the default of 1. With a larger number n the checks run at the steps whose number is a multiple of n, counting from 1 at the first step of this run: 10 checks steps 10, 20, 30 and so on. The step number is counted from the start of this run, not from the time stored in a restart file. A larger number prints fewer lines and saves the wait for the GPU that each check makes, and loses nothing else. It has no effect while print_conservation_checks_to_terminal is off.

<a id="section-history_probe_position"></a>
### History probe (`history_probe_position`)

The point of the cavity whose temperature and z velocity History.dat records at every step.

#### `history_probe_position.x`

**Where along x History.dat samples the flow; null is the middle cell.**

- Type: number, at least 0, or null for "not set"
- Default: `0.05`
- Fortran: i_x_write, the cell centre nearest x = 0.05 (`MinLoc(abs(X12(1:Nx1) - 0.05D0))`) in Solution_time_Q2D.f90

The probe is the grid cell whose centre is nearest this position (the cells at the walls are not candidates), and History.dat records the z velocity and the temperature deviation there at every step. Positions are in the units of the cavity, which spans 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. A null position is the middle cell, number (N+2)/2 of the grid along that axis, which is where the original puts the probe along y and z. The original's x position is 0.05, which is the default.

The temperature is read at the centre of that cell and the z velocity at the face above it, as the original reads both with the one index. The z velocity is stored on the faces between cells, one fewer than there are cells along z, so the top cell has no face above it; a probe whose nearest cell is the top one reads the z velocity of the face below it.

#### `history_probe_position.y`

**Where along y History.dat samples the flow; null is the middle cell.**

- Type: number, at least 0, or null for "not set"
- Default: `null (not set)`
- Fortran: j_y_write = Ny2 / 2 in Solution_time_Q2D.f90

The probe is the grid cell whose centre is nearest this position (the cells at the walls are not candidates), and History.dat records the z velocity and the temperature deviation there at every step. Positions are in the units of the cavity, which spans 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. A null position is the middle cell, number (N+2)/2 of the grid along that axis, which is where the original puts the probe along y and z.

The temperature is read at the centre of that cell and the z velocity at the face above it, as the original reads both with the one index. The z velocity is stored on the faces between cells, one fewer than there are cells along z, so the top cell has no face above it; a probe whose nearest cell is the top one reads the z velocity of the face below it.

#### `history_probe_position.z`

**Where along z History.dat samples the flow; null is the middle cell.**

- Type: number, at least 0, or null for "not set"
- Default: `null (not set)`
- Fortran: k_z_write = Nz2 / 2 in Solution_time_Q2D.f90

The probe is the grid cell whose centre is nearest this position (the cells at the walls are not candidates), and History.dat records the z velocity and the temperature deviation there at every step. Positions are in the units of the cavity, which spans 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. A null position is the middle cell, number (N+2)/2 of the grid along that axis, which is where the original puts the probe along y and z.

The temperature is read at the centre of that cell and the z velocity at the face above it, as the original reads both with the one index. The z velocity is stored on the faces between cells, one fewer than there are cells along z, so the top cell has no face above it; a probe whose nearest cell is the top one reads the z velocity of the face below it.

<a id="section-history_probe_extra_positions"></a>
### Extra history probes (`history_probe_extra_positions`)

More points, each with a History file of its own.

#### `history_probe_extra_positions.x`

**The x positions of extra history probes, one entry per probe, each with a History file of its own.**

- Type: list of numbers
- Default: `[]`
- Fortran: None. The original has the one probe, which is set by history_probe_position.x, .y and .z.
- Cost: Each extra probe adds two single-number copies on the GPUs to the reads of every recorded step, which are done together with the ones that History.dat and Serie.dat need, so the cost does not depend on the grid, and one line of text in its file; a probe adds no array.

This list is for x. A run can sample the flow at more points than the one that History.dat holds. The three settings history_probe_extra_positions.x, history_probe_extra_positions.y and history_probe_extra_positions.z are three lists, and entry k of each is the position of extra probe k. For example, history_probe_extra_positions.x = [0.2, 0.5] with history_probe_extra_positions.z = [0.1, 0.9] puts probe 1 at x = 0.2, z = 0.1 and probe 2 at x = 0.5, z = 0.9, both at the middle of y, because the list for y is empty. An empty list, which is the default, puts every extra probe at the middle cell along its axis, number (N+2)/2 of the grid; unlike history_probe_position, an extra probe has no default of x = 0.05. The lists that are not empty must all be as long as each other.

Each extra probe is found and read as history_probe_position is, which the documentation of history_probe_position.x, .y and .z gives in full, including what is read in the top cell. Positions must lie inside the cavity: 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. Each probe writes a file of its own, History_extra_1.dat for entry 1 of the lists, History_extra_2.dat for entry 2, and so on, in the folder of History.dat. A line has the same form as a line of History.dat: the clock, the z velocity and the temperature. The files are written exactly when History.dat is: while output.write_serie_dat_and_history_dat is on, and at the steps that output.write_serie_dat_and_history_dat_every_this_many_time_steps chooses. At the start of a run the terminal and Conv.out say which cell every probe, History.dat's too, reads, and where its centre is.

At most 100 extra probes are allowed, because each keeps its file open for the whole run and an operating system allows a program only so many open files. Every file that was asked for is opened at the start of the run, so a mistake shows then and not after hours of computing.

#### `history_probe_extra_positions.y`

**The y positions of extra history probes, one entry per probe, each with a History file of its own.**

- Type: list of numbers
- Default: `[]`
- Fortran: None. The original has the one probe, which is set by history_probe_position.x, .y and .z.
- Cost: Each extra probe adds two single-number copies on the GPUs to the reads of every recorded step, which are done together with the ones that History.dat and Serie.dat need, so the cost does not depend on the grid, and one line of text in its file; a probe adds no array.

This list is for y. A run can sample the flow at more points than the one that History.dat holds. The three settings history_probe_extra_positions.x, history_probe_extra_positions.y and history_probe_extra_positions.z are three lists, and entry k of each is the position of extra probe k. For example, history_probe_extra_positions.x = [0.2, 0.5] with history_probe_extra_positions.z = [0.1, 0.9] puts probe 1 at x = 0.2, z = 0.1 and probe 2 at x = 0.5, z = 0.9, both at the middle of y, because the list for y is empty. An empty list, which is the default, puts every extra probe at the middle cell along its axis, number (N+2)/2 of the grid; unlike history_probe_position, an extra probe has no default of x = 0.05. The lists that are not empty must all be as long as each other.

Each extra probe is found and read as history_probe_position is, which the documentation of history_probe_position.x, .y and .z gives in full, including what is read in the top cell. Positions must lie inside the cavity: 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. Each probe writes a file of its own, History_extra_1.dat for entry 1 of the lists, History_extra_2.dat for entry 2, and so on, in the folder of History.dat. A line has the same form as a line of History.dat: the clock, the z velocity and the temperature. The files are written exactly when History.dat is: while output.write_serie_dat_and_history_dat is on, and at the steps that output.write_serie_dat_and_history_dat_every_this_many_time_steps chooses. At the start of a run the terminal and Conv.out say which cell every probe, History.dat's too, reads, and where its centre is.

At most 100 extra probes are allowed, because each keeps its file open for the whole run and an operating system allows a program only so many open files. Every file that was asked for is opened at the start of the run, so a mistake shows then and not after hours of computing.

#### `history_probe_extra_positions.z`

**The z positions of extra history probes, one entry per probe, each with a History file of its own.**

- Type: list of numbers
- Default: `[]`
- Fortran: None. The original has the one probe, which is set by history_probe_position.x, .y and .z.
- Cost: Each extra probe adds two single-number copies on the GPUs to the reads of every recorded step, which are done together with the ones that History.dat and Serie.dat need, so the cost does not depend on the grid, and one line of text in its file; a probe adds no array.

This list is for z. A run can sample the flow at more points than the one that History.dat holds. The three settings history_probe_extra_positions.x, history_probe_extra_positions.y and history_probe_extra_positions.z are three lists, and entry k of each is the position of extra probe k. For example, history_probe_extra_positions.x = [0.2, 0.5] with history_probe_extra_positions.z = [0.1, 0.9] puts probe 1 at x = 0.2, z = 0.1 and probe 2 at x = 0.5, z = 0.9, both at the middle of y, because the list for y is empty. An empty list, which is the default, puts every extra probe at the middle cell along its axis, number (N+2)/2 of the grid; unlike history_probe_position, an extra probe has no default of x = 0.05. The lists that are not empty must all be as long as each other.

Each extra probe is found and read as history_probe_position is, which the documentation of history_probe_position.x, .y and .z gives in full, including what is read in the top cell. Positions must lie inside the cavity: 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. Each probe writes a file of its own, History_extra_1.dat for entry 1 of the lists, History_extra_2.dat for entry 2, and so on, in the folder of History.dat. A line has the same form as a line of History.dat: the clock, the z velocity and the temperature. The files are written exactly when History.dat is: while output.write_serie_dat_and_history_dat is on, and at the steps that output.write_serie_dat_and_history_dat_every_this_many_time_steps chooses. At the start of a run the terminal and Conv.out say which cell every probe, History.dat's too, reads, and where its centre is.

At most 100 extra probes are allowed, because each keeps its file open for the whole run and an operating system allows a program only so many open files. Every file that was asked for is opened at the start of the run, so a mistake shows then and not after hours of computing.

<a id="section-restart"></a>
### Restart and checkpoints (`restart`)

Resuming a run from a file, and saving files to resume from.

#### `restart.resume_from_this_restart_file`

**The file to resume from. A path resumes the run from that file; null starts a fresh run.**

- Type: text in quotes, or null for "not set"
- Default: `null (not set)`
- Earlier names, still accepted: `read_from_file`
- Fortran: A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)
- Cost: The whole file is read into host memory once and copied to the GPUs: about nine arrays of the file's grid. With interpolation the new grid's five arrays are held as well.

This setting alone decides how the run starts. Given a path, the run resumes from that file. Given null, the run starts fresh, from the constants of initial_conditions and initial_velocity_everywhere, or from the file that initial_conditions.read_initial_fields_from_this_file names. The program never looks for a checkpoint by itself: a fresh run starts in a new output folder, and the way to continue an earlier run is to name its checkpoint here, which is in that run's folder, for example output_3/checkpoint.cfdc. The resumed run writes into a new folder of its own, so the files of the earlier run stay as they were.

A resumed run continues from the flow stored in the file: the temperature and the three velocity components at the current and the previous time step, the pressure, and the clock. Two kinds of file can be named: this program's own checkpoint (checkpoint.cfdc, which the run writes into its output folder), and the original Fortran solver's Conv.ddd, which this program reads directly, so a run that the Fortran solver began can be carried on here. Which kind the file is, and whether its numbers are double or single precision, is worked out from the file itself; restart_file_format can name the kind to make the program check.

The file's grid must be this run's grid, unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. The clock the run starts from is the file's clock, so the run's end time is that clock plus numerics.delta_t. Relative paths are relative to the folder the program is started from; the file may have any name.

In the original this is done by giving Iprint a negative value in Conv.dat, which makes it read the file Conv.ddd from its own folder. If the file holds only the first five of Conv.ddd's ten records (the flow without its previous time level and clock), the previous level is taken to be the current one and the clock to be 0, which is what the original's Init is written to do.

#### `restart.restart_file_format`

**Which kind of restart file resume_from_this_restart_file names. detect_from_the_file_itself finds out by itself.**

- Type: one of "detect_from_the_file_itself", "this_programs_checkpoint", "original_fortran_conv_ddd"
- Default: `"detect_from_the_file_itself"`
- Fortran: None. The original read only Conv.ddd.
- Choices:
  - "detect_from_the_file_itself" (also "detect"): Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
  - "this_programs_checkpoint" (also "cfdc"): The file is checkpoint.cfdc, written by this program. The program stops if it is not.
  - "original_fortran_conv_ddd" (also "alex_conv_ddd" "conv_ddd"): The file is the original Fortran solver's Conv.ddd. The program stops if it is not.

Leave this at the default unless you want the program to refuse a file of the wrong kind. Naming a kind that the file is not stops the run at the start with a message, before anything is computed. The checkpoint holds the cells inside the walls only; Conv.ddd holds the original's arrays with a layer of wall cells on every side, and this program drops the layers when it reads it and puts them back when it writes it (see also_write_the_original_fortran_conv_ddd_beside_each_checkpoint).

#### `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs`

**Resume from a file written for another grid by interpolating it onto this run's grid, as the original's Mesh_Intrp does.**

- Type: true or false
- Default: `false`
- Earlier names, still accepted: `interpolate_restart_onto_this_grid`
- Fortran: The program Mesh_Intrp.f90, which reads BasOld.ddd and writes BasNew.ddd, with the old and new grids typed into fromto.dat
- Cost: Each cell of the new grid is visited once for each of the five fields, once, at the start: a few seconds for a grid of 10^8 cells. Host memory: the file's arrays and the new grid's five.

Use this to carry on a run on a finer or coarser grid, for example a 100 x 100 x 100 result on 200 x 200 x 200. The original did it with a separate program, Mesh_Intrp, run before the solver on a new grid. With this switch on the program does the same at start-up: for every point of this run's grid it finds the cell of the file's grid that holds the point and blends the cell's eight corner values, each weighted by the distance to the opposite side of the cell (trilinear interpolation). The file's grid is found from the file itself. With the switch off, a file for another grid stops the run at the start with a message that names both grids. With the switch on and the same grid, nothing is interpolated and the file is read as it is.

Three things follow, all as in Mesh_Intrp. The previous time level is set equal to the interpolated current level, which makes the first step a first-order step, as in a fresh start. The clock starts at 0. And the pressure is set to 0 wherever its size is below 1e-10.

The program assumes the file's run had the same cavity shape and mesh settings as this one, with only the number of grid intervals changed: the file's grid lines are the ones this run's physics.aspect_ratio, physics.width_ratio and mesh.* settings give for the file's number of intervals. (Mesh_Intrp has its own copy of the grid-line law with the clustering strength typed in as 13, which has to be edited in its source; here the strength is whatever mesh.* says.) If the file's run used other mesh settings the interpolated flow is shifted accordingly, and nothing detects it.

One difference from Mesh_Intrp: a pressure point lying nearer a wall than the file's first or last pressure cell centre, which happens when the new grid is finer, is extrapolated from the file's two nearest cells. The original's search for the cell runs past the end of its arrays for such a point near the first wall, so what it gives there depends on what memory holds.

#### `restart.reset_clock_to_zero_after_reading`

**Start the clock at 0 even though the restart file holds a later time.**

- Type: true or false
- Default: `false`
- Fortran: The commented `Tstart = 0.d0` after the restart reads in init_3D.f90

The original has a line `Tstart = 0.d0` after it reads Conv.ddd, commented out, which would restart the clock. Left as it is, the run continues from the clock stored in the file. With this switch on the clock starts at 0 whatever the file holds, and the run ends numerics.delta_t later. The clock appears in Serie.dat and History.dat (whose time column then starts at 0), in the progress reports, and in the phase of the Fourier modes. It does not change the flow. The setting is not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs: interpolation restarts the clock by itself.

#### `restart.write_checkpoint_every_this_many_time_steps`

**How many steps pass between checkpoints, which a later run can resume from.**

- Type: whole number, at least 1
- Default: `1000`
- Earlier names, still accepted: `write_checkpoint_every`
- Fortran: Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps
- Cost: One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.

A checkpoint, checkpoint.cfdc in the output folder, is also written when the run ends. Each one replaces the last. It is written beside its name and moved into place only when it is complete, so a power cut or a full disk during the write leaves the previous checkpoint as it was. If the setting that writes Conv.ddd is on, that file is written at the same moments.

#### `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint`

**Write Conv.ddd, the original Fortran solver's restart file, whenever a checkpoint is written.**

- Type: true or false
- Default: `true`
- Earlier names, still accepted: `also_write_conv_ddd`
- Fortran: Outp (outp_3D.f90), which writes Conv.ddd, unit 3, every Iprint steps and at the end
- Cost: At each checkpoint one more array of the grid at a time is built in host memory and written. The file is about the size of the checkpoint again: a little larger because every array carries its wall layers, and twice as large when this program computes in single precision, because the file is always double precision. For a 100 x 100 x 100 grid that is about 78 MB of disk writing per checkpoint, which is small beside the 1000 steps between checkpoints.

The original keeps its restart file Conv.ddd up to date: its Outp routine rewrites it every Iprint steps and at the end of the run, and it is the only record of the flow that the original leaves. This program does the same by default, at the moments it writes its own checkpoint, so that whatever reads Conv.ddd, the original Fortran solver included, finds it as before. Turn this off to write only checkpoint.cfdc, which saves the second file.

The file Conv.ddd goes into the output folder, laid out as the original's Outp routine lays it out, so that the Fortran solver can carry the run on: put it in the Fortran solver's folder, give Iprint a negative value in Conv.dat, and have Conv.dat name the same grid. It holds ten Fortran unformatted records: the x, y and z velocity, the temperature and the pressure, then the previous level's four, then the clock. Each array carries a layer of wall cells on every side, as the original's arrays do: the velocity layers hold 0, and the temperature layers hold 0 past a wall whose boundary condition is Dirichlet and a copy of the adjacent cell past a Neumann wall, which is what the original's EVDbounds leaves there. The numbers are always double precision, the original's, even when this program computes in single precision, and the file is in the byte order of this computer.

Each write replaces the previous Conv.ddd, after the new one is complete. An array larger than 2 GiB cannot be written, because Fortran splits such a record in a way this program does not reproduce. A grid with such an array (about 640 intervals along each axis) is refused when the file is read, with a message that names this setting, so that the run does not get as far as its first checkpoint before failing; turn the setting off for such a grid, and the checkpoint is the only file. Conv.ddd is not needed to resume in this program: the checkpoint can be resumed from, and so can Conv.ddd.

<a id="section-output"></a>
### Output files (`output`)

Which files the run writes. Each run writes them into a new folder of its own, output_1 for the first run and then output_2, output_3 and so on, in the folder the program is run from, with a copy of the configuration file that started it.

#### `output.write_serie_dat_and_history_dat`

**Record Serie.dat and History.dat, one line per step.**

- Type: true or false
- Default: `true`
- Earlier names, still accepted: `write_serie_and_history`
- Fortran: Write (25) and Write (26) in Solution_time_Q2D.f90
- Cost: Two reductions and two probe reads, then a wait for the GPU, every step.

Each line of Serie.dat holds the clock, the kinetic energy and the Nusselt number (the original's Write (25)). Each line of History.dat holds the clock and, at the probe point, the z velocity and the temperature (Write (26)). Turning this off removes two reductions and a wait for the GPU from every step.

#### `output.write_serie_dat_and_history_dat_every_this_many_time_steps`

**Write a line of Serie.dat and History.dat once per this many steps.**

- Type: whole number, at least 1
- Default: `1`
- Fortran: Nwrite = 1 and the commented guard in Solution_time_Q2D.f90
- Cost: Saves the cost of the two lines on every skipped step.

The original has a guard `If (Nwrite*(Istp/Nwrite) == Istp)` around these writes, with Nwrite fixed at 1, so every step; the guard itself is commented out. Larger values thin the files and, since each line costs two reductions and a wait for the GPU, speed up the run. The original's guard would also have skipped the time-average sums on the steps it skips, which makes the averages wrong; this program keeps summing at every step.

#### `output.write_wall_clock_seconds_to_cpu_dat`

**Write the integration's wall-clock seconds to Cpu.dat.**

- Type: true or false
- Default: `false`
- Fortran: Open (77, file='Cpu.dat') in ConvMain_3D_Q2D.f90, which nothing writes to; the `Time integration lasted` screen line is in Solution_time_Q2D.f90

The original opens Cpu.dat for appending and never writes to it, so the file stays empty, and that is the default here. Turning this on writes one line, the wall-clock seconds the time loop took.

The line ` Time integration lasted ... seconds` goes to the screen at every run, whatever this setting says, as in the original; it goes to the screen only and not to Conv.out. Wall-clock time includes everything the GPUs did; the original measured CPU time.

#### `output.print_initial_nusselt_and_kinetic_energy`

**Print the Nusselt number and kinetic energy of the starting flow, before the first step.**

- Type: true or false
- Default: `true`
- Fortran: `Write (*,*) ' Initial: Nu=', Nusselt(), '   Ekin=', Ekinem()` in Solution_time_Q2D.f90

The original prints ` Initial: Nu= ... Ekin= ...` to the screen after setting up the starting flow, at every run, and so does this program by default. It shows whether a restart file was read correctly: the numbers should match the end of the run that wrote it. Turning it off saves two reductions and a wait for the GPU, once.

#### `output.write_tecplot_field_snapshots_at_end_of_run`

**Write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat when the run ends.**

- Type: true or false
- Default: `false`
- Earlier names, still accepted: `write_field_snapshots`
- Fortran: The commented `Call Point_Write` lines after label 880 of Solution_time_Q2D.f90
- Cost: One host copy of every field, and file writing, at the end of the run.

The original has these six writes in its source, in Solution_time_Q2D.f90 after the time loop, with the matching Open statements in ConvMain_3D_Q2D.f90, but the writes are commented out, so its runs leave the files empty. Turning this on runs them: Tecplot point files of the whole fields, with the conduction profile added to the temperature and the wall values included. They are large for large grids.

#### `output.write_tecplot_field_snapshots_every_this_many_time_steps`

**During the run, write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat into a new folder every this many steps; 0 writes none.**

- Type: whole number, at least 0
- Default: `0`
- Fortran: None. The original writes these files only after the time loop, in lines that are commented out.
- Cost: Each snapshot copies every field to the host, waits for the files to be written, and writes about 54 bytes for each grid point of each of the six fields: about 350 MB for a 100 x 100 x 100 grid. Choose the number so that the snapshots fit on the disk: a snapshot every 100 steps of a run of 100000 steps on that grid is about 350 GB. If the disk fills, the run stops with a message that names the file that could not be written completely.

With a number above 0, the program writes the six Tecplot point files of write_tecplot_field_snapshots_at_end_of_run, with the conduction profile added to the temperature and the wall values included, into a folder of their own after every time step whose number is a multiple of this setting. Use it to follow a flow as it develops, to make a movie of it, or to see when it turns unsteady. 0, the default, writes none, and a run is then exactly what it was. The original has no such output: its six writes come once, after the time loop, and are commented out.

The number of a step is the clock divided by numerics.time_step_size, rounded. A run that starts from rest numbers its steps 1, 2, 3 and so on, as the Istp of the progress lines does, and a run that resumes from a restart file continues the count from its clock. With 500 here, a run from rest writes after steps 500, 1000, 1500 and so on, and so does a run that resumes at step 730, whose first snapshot comes after step 1000. The folders are named snapshot_step_ and the number in eight digits, so that they sort in time order: snapshot_step_00000500, snapshot_step_00001000. They are in the run's output folder, and each holds Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat. The terminal and Conv.out say, for each snapshot, the step, the clock and the folder. Changing numerics.time_step_size when you resume changes what a step number means.

The six files that write_tecplot_field_snapshots_at_end_of_run writes when the run ends are not changed by this setting: they stay in the output folder itself, beside the snapshot folders. When the last step of a run is one of the snapshots, its folder and those files hold the same fields.

#### `output.write_steady_state_ddd_at_end_of_run`

**Write SteadyState.ddd, a binary record of the final flow, when the run ends.**

- Type: true or false
- Default: `false`
- Fortran: `Open (4, file='SteadyState.ddd')` in ConvMain_3D_Q2D.f90 and the five commented `Write (4)` lines after `Call Solution_time`
- Cost: One copy of every field to the host and about five N^3 numbers written, once, at the end of the run.

The original opens SteadyState.ddd and, after the solver returns, has five `Write (4)` statements for it, which are commented out, so its runs leave the file empty. Turning this on runs them. The file holds five Fortran unformatted records, each a whole array with x varying fastest: the x velocity, the y velocity, the z velocity, the temperature and the pressure. The velocities and the temperature include one layer of wall values on every side (the velocity is zero at its walls; the temperature has the value its boundary condition gives); the pressure holds its cells only. The numbers are 8 bytes each in a double-precision build and 4 in a single-precision one, and every record is framed by 4-byte length markers, as gfortran writes them.

Two details come from the original. First, the file holds the flow as it is when the solver returns: if time averaging is on, the averaged velocity, temperature and pressure, not the last instantaneous ones (the instantaneous state is in the checkpoint file). Second, the original's averaging routine adds the conduction profile to the temperature when it finishes, so with time averaging on the temperature record is the full temperature, hot wall 1 to cold wall 0, and with time averaging off it is the deviation from the conduction profile.

The original never reads this file. To restart a run use restart.resume_from_this_restart_file.

#### `output.write_pres_av_dat_pressure_average`

**Write Pres_av.dat, the time-averaged pressure, when the run ends. Needs time averaging.**

- Type: true or false
- Default: `false`
- Fortran: `Open (61, file='Pres_av.dat')` in ConvMain_3D_Q2D.f90 and the commented `Call Point_Write (... 61, 'Prs       ')` in Plot_Amplitude
- Cost: One copy of the pressure to the host, and N^3 lines of text, once, at the end of the run.

The original opens Pres_av.dat and has a `Call Point_Write` for it in its time-averaging routine, which is commented out, so its runs leave the file empty. Turning this on runs it: a Tecplot point file of the averaged pressure, one line per grid cell, with the position of the cell centre and no wall layer. The same average is always in Average_velocity.ddd when time averaging is on.

This needs time_averaging.accumulate_time_averages_and_fourier_modes to be true, because there is no average otherwise; the program stops at start-up with an explanation if it is not.

#### `output.add_conduction_profile_to_y_averaged_temperature`

**Add the conduction temperature profile to the y-averaged temperature, so Tmpr_Yaverage.dat shows the full temperature.**

- Type: true or false
- Default: `false`
- Fortran: The three commented lines `Tr(0:Nx2,k) = Tr(0:Nx2,k) + Teta(0:Nx2, Ny2/2, k)` in Average_flow, Yaverage.f90

At the end of the run the program averages the flow along y, as the original's Average_flow routine does. The temperature it averages is the deviation from the conduction profile 1 - x / aspect ratio. The original has three lines, commented out, that add the profile back to the averaged temperature before anything is computed from it. Turning this on runs them.

Two results change. Tmpr_Yaverage.dat then holds the full temperature, hot wall 1 to cold wall 0, instead of the deviation. And the 2D Nusselt number printed at the end changes: it is built from the slope of the temperature at the hot wall plus a conduction term 1 / aspect ratio that the formula already contains, and the added profile contributes the same 1 / aspect ratio once more, so the 2D Nusselt number goes up by exactly 1 / aspect ratio (by 1 for a cube). That is what the original gives with the lines restored. The stream function, Psi_Yaverage.dat and the 2D kinetic energy do not change. Leave this off for a 2D Nusselt number that agrees with the 3D one.

#### `output.print_mesh_tables_to_conv_out`

**Print the original's three mesh tables (grid-line positions and spacings along x, y and z) to Conv.out.**

- Type: true or false
- Default: `true`
- Fortran: Subroutine PrMesh of prmesh.f90, called from Solution_time_Q2D.f90

The original's PrMesh routine writes these tables to Conv.out at the start of every run, and so does this program by default. For every grid line i it lists the cell-corner position (X), the cell width (Hx12), the cell-centre position (X12) and the distance to the next cell centre (HPx), each to four significant digits, and the two last lines are shorter. The tables are N + 3 lines long per axis, so turn this off for a shorter Conv.out. They go to Conv.out only, not to the terminal.

As in the original, the z table carries y's labels (`Y=`, `Hy12=`, `Y12=`, `HPy=`), because the original prints it with the y formats; the numbers in it are z's. Where a position is zero to rounding, the original shows the leftover rounding (for example `0.9109E-16`) and this program shows exactly 0.000, because the leftover depends on the maths library the program is built with.

<a id="section-gpu"></a>
### GPU placement (`gpu`)

Which GPU holds and solves each field, and how. The sections inside it name the fields.

The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds velocity_x, velocity_z and electric_potential, and GPU 1 holds temperature, velocity_y and pressure. Each GPU then solves two fields by the Thomas algorithm and one by eigendecomposition, and the two GPUs need the same memory. default_config_two_gpu_machine.json writes that placement out. On a computer with one GPU every field goes on GPU 0, which default_config_one_gpu_machine.json does.

Measured at 448 x 448 x 448 in double precision on one machine, one run of each placement: 2.90 s per step for that placement, 3.20 s for the split the program used before (temperature, velocity_x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one GPU. The split {temperature, velocity_y, electric_potential} against {velocity_x, velocity_z, pressure}, in either order, measured about 4.1 s: avoid it. `bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on yours, and program.what_to_do_with_this_file set to "measure_speed" times any one. A run that fits on one GPU is faster on one GPU at small grids (the split took 1.07 to 1.10 times as long at 100 x 100 x 100): split only a large grid or one that does not fit.

#### `gpu.how_gpus_share_fields`

**How a field on one GPU is made available to a GPU that needs to read it, when the fields are split over two GPUs.**

- Type: one of "automatic", "direct", "copy"
- Default: `"automatic"`
- Fortran: None. The original ran on the CPU.
- Choices:
  - "automatic" (also "auto"): Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
  - "direct" (also "peer_access" "peer_to_peer"): Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
  - "copy" (also "copies" "staged"): Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.

Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory: GeForce cards often cannot, and some motherboards' chipsets do not allow it. `nvidia-smi topo -p2p r` shows OK between two GPUs that can and something else, such as CNS (chipset not supported), between two that cannot.

With "copy" (and with "automatic" on a machine that cannot read directly) the solver copies each field a GPU needs into that GPU's own memory just before the GPU reads it, and drops the copy when the step no longer needs it. The numbers in the results are the same either way. The copies cost GPU memory, about three fields' worth on GPU 0 and two on GPU 1 in the default placement, and time, about eight copies through the computer's memory in each step; "check" (program.what_to_do_with_this_file) includes the memory in its estimate. A run that fits on one GPU is usually faster there at small grids: see "GPU placement" for what was measured.

<a id="section-gpu.temperature"></a>
### GPU: temperature (`gpu.temperature`)

Where the temperature is solved.

#### `gpu.temperature.gpu_index_that_holds_and_solves_this_field`

**The GPU that stores the temperature and solves its equation, numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`
- Earlier names, still accepted: `device`
- Fortran: None. The original ran on the CPU.

Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.

#### `gpu.temperature.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the temperature's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Earlier names, still accepted: `use_thomas_algorithm`
- Fortran: The `EVD_Thomas (TmpNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90

The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.

Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.

<a id="section-gpu.velocity_x"></a>
### GPU: x velocity (`gpu.velocity_x`)

Where the x component of the velocity is solved.

#### `gpu.velocity_x.gpu_index_that_holds_and_solves_this_field`

**The GPU that stores the x velocity and solves its equation, numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`
- Earlier names, still accepted: `device`
- Fortran: None. The original ran on the CPU.

Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.

#### `gpu.velocity_x.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Earlier names, still accepted: `use_thomas_algorithm`
- Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90

The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.

Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.

<a id="section-gpu.velocity_y"></a>
### GPU: y velocity (`gpu.velocity_y`)

Where the y component of the velocity is solved.

#### `gpu.velocity_y.gpu_index_that_holds_and_solves_this_field`

**The GPU that stores the y velocity and solves its equation, numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`
- Earlier names, still accepted: `device`
- Fortran: None. The original ran on the CPU.

Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.

#### `gpu.velocity_y.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Earlier names, still accepted: `use_thomas_algorithm`
- Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90

The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.

Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.

<a id="section-gpu.velocity_z"></a>
### GPU: z velocity (`gpu.velocity_z`)

Where the z component of the velocity is solved.

#### `gpu.velocity_z.gpu_index_that_holds_and_solves_this_field`

**The GPU that stores the z velocity and solves its equation, numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`
- Earlier names, still accepted: `device`
- Fortran: None. The original ran on the CPU.

Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.

#### `gpu.velocity_z.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `true`
- Earlier names, still accepted: `use_thomas_algorithm`
- Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90

The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.

Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.

<a id="section-gpu.pressure"></a>
### GPU: pressure (`gpu.pressure`)

Where the pressure correction is solved.

#### `gpu.pressure.gpu_index_that_holds_and_solves_this_field`

**The GPU that stores the pressure and solves its equation, numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `1`
- Earlier names, still accepted: `device`
- Fortran: None. The original ran on the CPU.

Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.

#### `gpu.pressure.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the pressure's Poisson equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `false`
- Earlier names, still accepted: `use_thomas_algorithm`
- Fortran: The `EVDmethod (Dprs ...` call in time_step_Q2D.f90, with the `EVD_Thomas (Dprs ...` call beside it commented out

The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the full eigendecomposition in the original, so the default here is off.

Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.

<a id="section-gpu.electric_potential"></a>
### GPU: electric potential (`gpu.electric_potential`)

Where the electric potential is solved.

#### `gpu.electric_potential.gpu_index_that_holds_and_solves_this_field`

**The GPU that stores the electric potential and solves its equation, numbered as nvidia-smi numbers them.**

- Type: whole number, at least 0
- Default: `0`
- Earlier names, still accepted: `device`
- Fortran: None. The original ran on the CPU.

Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.

#### `gpu.electric_potential.use_thomas_algorithm_instead_of_eigendecomposition_along_y`

**Solve the electric potential's Poisson equation with the Thomas algorithm along y.**

- Type: true or false
- Default: `false`
- Earlier names, still accepted: `use_thomas_algorithm`
- Fortran: The `EVDmethod (Potential ...` call in Get_Potential of EM_forcing.f90, with the `EVD_Thomas (Potential ...` call beside it commented out

The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the full eigendecomposition in the original, so the default here is off.

Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.
