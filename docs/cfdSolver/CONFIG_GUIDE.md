# Editing the cfdSolver JSON file: a guide for Alex

## Compile

From the project folder:

```sh
cmake -S . -B build
cmake --build build --config Release
```

`README_Alex_CFD_ENGINE.md`, beside this guide, says what the build needs.

## Run

To run the program on a JSON file from the program's folder (by default: `build`), give `./cfdSolver` the file's name:

```sh
./cfdSolver my_run.json
```

`src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json` and `src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json`
are complete files, for a computer with one GPU and for one with two, with every setting written out and explained line by line.
Each runs as it is, and they differ only in which GPU holds which field. The two-GPU file's distribution of the fields over the GPUs allows for the largest meshes.

## Working with the file

Conv.dat and all other settings are now managed in a JSON file. This guide says how to work with the file.
`CONFIG_REFERENCE.md`, beside this guide, documents every setting in full.

1. Check it without running anything: set `program.what_to_do_with_this_file`, the first setting in the file, to `"check"` and
   run the file. It lists every mistake in one go, with the closest valid name for a misspelling, and otherwise
   prints every setting with its value and ends with what the run will need
   (see "What a run needs, and how long it takes").
2. Find out how long it will take: set `program.what_to_do_with_this_file` to `"measure_speed"` and run the file.
   Nothing is written. To find the largest grid that your GPUs hold, set it to `"find_largest_grid"` instead.
3. Run it: set `program.what_to_do_with_this_file` back to `"run"`.

To find a setting, give the program `--explain EpsCnv`: it prints the documentation of every setting whose name, summary or
Fortran origin mentions `EpsCnv`. Any word works: a Fortran variable (`Iprint`), a file (`Cpu.dat`) or a subject
(`restart`). `--list-settings` prints one line per setting.

In the file, a line that begins with `//` is a comment, and so is any entry whose name begins with an underscore, which
is a place for notes to yourself. The names are long on purpose. The names that earlier versions used still work.

## Where each line of Conv.dat went

The original read these lines of Conv.dat, in this order. Each is now a setting, and the two example files hold the numbers of
the Conv.dat that shipped with the original.

| Conv.dat | In the JSON |
|---|---|
| `AspRa` | `physics.aspect_ratio` |
| `WidRa` | `physics.width_ratio` |
| `Gr` | `physics.grashof` |
| `Prandtl` | `physics.prandtl` |
| `Hartmann` | `physics.hartmann` |
| `Nx`, `Ny`, `Nz` | `grid_length.x`, `grid_length.y`, `grid_length.z` |
| `EpsCnv` | `numerics.stop_early_when_largest_residual_is_below` |
| `ItMax` | `numerics.maximum_number_of_time_steps`. The run ends after this many steps if `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` is on; if it is off, the number does nothing. See the next table. |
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

## Where the original's other switches went

The rest of what the original does is decided by its source, nd a line that you had to comment or uncomment, or a number
that you had to change in the source and recompile, is now a setting.

| In the original | In the JSON |
|---|---|
| `DGr = DGr / Hartmann`, commented out | `physics.divide_gravitational_scale_by_hartmann_number` |
| The sine law for the mesh in MeshStretch.f90, commented out | `mesh.apply_sine_distortion_before_tanh_clustering`, with `mesh_sine_distortion_amplitude.x`, `mesh_sine_distortion_amplitude.y` and `mesh_sine_distortion_amplitude.z`, and the number of waves across each axis in `mesh_sine_distortion_number_of_waves.x`, `mesh_sine_distortion_number_of_waves.y` and `mesh_sine_distortion_number_of_waves.z`. The wavelength is the length of the axis divided by the number of waves, so the walls stay where they are. |
| The tanh clustering of grid lines, and the strength fixed in the source | `mesh.apply_tanh_clustering_towards_walls`, `mesh.tanh_clustering_strength_for_all_axes`, and `mesh_tanh_clustering_strength_per_axis.x`, `mesh_tanh_clustering_strength_per_axis.y`, `mesh_tanh_clustering_strength_per_axis.z`, which override it for one axis |
| The stopping test `max(RNSx, RNSy, RNSz, RTmpr) < EpsCnv`, and the variant with RDP in a comment | `numerics.stop_early_when_largest_residual_is_below` (0 never stops early), `numerics.include_pressure_correction_residual_in_stop_test` |
| The time loop, which ends only at the end time or when the residuals fall below `EpsCnv`. `ItMax` is read and printed, and the loop never looks at it | `numerics.maximum_number_of_time_steps` holds the number, and `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` makes it a limit |
| The constants in `Init` that every fresh run starts from | `initial_conditions.initial_temperature_deviation_everywhere`, `initial_velocity_everywhere.x`, `initial_velocity_everywhere.y`, `initial_velocity_everywhere.z`, `initial_conditions.initial_pressure_everywhere` |
| The cell where History.dat samples the flow: `i_x_write`, `j_y_write` and `k_z_write` | `history_probe_position.x`, `history_probe_position.y`, `history_probe_position.z` |
| More probes than the one above. The original has only that one | `history_probe_extra_positions.x`, `history_probe_extra_positions.y`, `history_probe_extra_positions.z`: three lists, of which entry k of each places extra probe k. Extra probe k writes `History_extra_k.dat` in the form of History.dat, and a list that is empty puts every extra probe at the middle cell along its axis. |
| `Nwrite`, and the commented guard around the Serie.dat and History.dat lines | `output.write_serie_dat_and_history_dat`, `output.write_serie_dat_and_history_dat_every_this_many_time_steps` |
| The `Initial: Nu=` line that the original prints before the first step | `output.print_initial_nusselt_and_kinetic_energy` |
| `PrMesh`, the mesh tables that the original writes to Conv.out | `output.print_mesh_tables_to_conv_out` |
| Cpu.dat, which the original opens and never writes to, and the line `Time integration lasted` that it prints | `output.write_wall_clock_seconds_to_cpu_dat`. The line is always printed. |
| Conv.ddd, which `Outp` rewrites every `Iprint` steps and at the end | `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint`. It costs about 78 MB of disk writing per checkpoint on a 100 x 100 x 100 grid. |
| The commented `Write (4)` lines that make SteadyState.ddd | `output.write_steady_state_ddd_at_end_of_run` |
| Pres_av.dat, which the original opens and fills only through a commented line | `output.write_pres_av_dat_pressure_average` |
| The three commented lines in `Average_flow` that add the conduction profile | `output.add_conduction_profile_to_y_averaged_temperature` |
| The commented `Call Point_Write` lines that make Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat | `output.write_tecplot_field_snapshots_at_end_of_run` |
| The six fields while the run is going. The original writes them only after the time loop | `output.write_tecplot_field_snapshots_every_this_many_time_steps`. 0 means none. With a number, the six files go into a folder `snapshot_step_<n>` of their own after every step whose number is a multiple of it. |
| The `Check` routine, which runs at every step when `Icheck` is 0 | `diagnostics.conservation_check_every_this_many_time_steps` |
| The commented `Tstart = 0.d0` after the restart is read | `restart.reset_clock_to_zero_after_reading` |
| The program Mesh_Intrp.f90, which you ran by hand | `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` |
| `Conv.out`, which each run of the original replaces. Serie.dat, History.dat and Cpu.dat are the files that it appends to | `output.append_to_an_existing_conv_out_instead_of_replacing_it`. Serie.dat and History.dat always append, as in the original. |
| Grid lines that you place yourself. The original has only its two laws, in MeshStretch.f90 | `mesh.read_grid_line_positions_from_this_file`, the name of a text file with the position of every grid line along x, y and z. With a file, every other mesh setting is ignored, and the file cannot be combined with interpolating a restart file onto the grid. |
| Starting fields that you choose cell by cell. The original starts every field from the constants in `Init`, or from `Conv.ddd` | `initial_conditions.read_initial_fields_from_this_file`, the name of a text file with the value of every cell of any of the five starting fields. With a file, the fields it names start from its values and the others from their constants. The file cannot be combined with `restart.resume_from_this_restart_file`, which brings every field with it. |
| The number type. The original is written in double precision, with constants like `1.85D7`, and has no single precision | `numerics.floating_point_precision`, "double" or "single". Single is about half the memory and half the checkpoint size, with about 7 digits instead of 16 |
| The files the original wrote into the folder it ran in | `output.output_directory` |

The original has nothing like a few of the settings, and the reference says "None" under each: the GPU that holds
each field, the format of the restart file, the output folder as a setting, the grid line file, the initial fields file, the snapshots while the run is going, and single precision.

## Continuing a run, and starting from a coarser one

A run ends by writing `checkpoint.cfdc` into `output.output_directory`. It holds the flow at both time levels, the
pressure and the clock. The program never picks a checkpoint up by itself: it resumes only if `restart.resume_from_this_restart_file` is a path, and starts fresh if it is null. To continue, give it the path of that file and set
`numerics.delta_t` to the time you want to add. The clock continues from where the file
left it, unless `restart.reset_clock_to_zero_after_reading` is on.

Your Fortran solver's `Conv.ddd` works the same way, in both directions:

- `restart.resume_from_this_restart_file` can name a `Conv.ddd` written by the original. The program finds out by itself
  which kind of file it was given; `restart.restart_file_format` can force one.
- With `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint` on, the program writes a
  `Conv.ddd` next to each checkpoint, as the original does, and the original can read it. The checkpoint holds the same
  flow, so turn the setting off if you only want `checkpoint.cfdc`. A Fortran record cannot hold an array of more than
  2 GiB, so on a grid of about 640 intervals along each axis or more the program refuses to start with the setting on,
  and says so before the run begins.

To resume on a different grid, as Mesh_Intrp.f90 did, set the three `grid_length` settings to
the new grid, point `restart.resume_from_this_restart_file` at the old file, and turn on
`restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs`. The flow is interpolated onto the new grid.
As Mesh_Intrp leaves the file it writes, the old time level then equals the current one and the clock starts at 0. The
interpolation assumes that the run that wrote the file used the same cavity ratios and mesh settings as this one.
Without that switch, a restart file for another grid is refused, with a message that names both grids.

## Using several GPUs, and the Thomas algorithm

The `gpu` section says which GPU holds and solves each field: `gpu.temperature`, `gpu.velocity_x`, `gpu.velocity_y`,
`gpu.velocity_z`, `gpu.pressure` and `gpu.electric_potential`. Each has `gpu_index_that_holds_and_solves_this_field`,
numbered as `nvidia-smi` numbers the GPUs, and `use_thomas_algorithm_instead_of_eigendecomposition_along_y`. Give the program
`--explain thomas` for what the second one trades.

The original solves the temperature and the three velocities with its Thomas routine, `EVD_Thomas`, and the pressure and
the electric potential with its eigendecomposition routine, `EVDmethod`; the commented lines beside them are the other
choice. The example files do the same: the Thomas algorithm for the temperature and the three velocities, and the
eigendecomposition for the pressure and the potential. The original ran on the CPU, so the GPU numbers have no
original. A machine with one GPU needs all six set to 0, as `default_config_one_gpu_machine.json` has them. `default_config_two_gpu_machine.json`
is for two GPUs: velocity_x, velocity_z and electric_potential on GPU 0 and
temperature, velocity_y and pressure on GPU 1. Each GPU then solves two Thomas fields and one eigendecomposition field, the two
need equal memory, and on your machine (RTX 4080 SUPER and RTX 4070 Ti SUPER) it was the fastest of twelve placements timed at
448 x 448 x 448, 2.90 s per step against 3.47 s on one GPU. The README has the measurements and the largest grids that fit.

Fields on different GPUs have to be read across them: the temperature needs the velocity, the velocity needs the pressure,
and so on. Some machines let a GPU read another's memory directly, and some do not; `nvidia-smi topo -p2p r` says OK
between two GPUs that can, and something else, such as CNS, between two that cannot. `gpu.how_gpus_share_fields` chooses:
`automatic` reads directly where the machine allows it and copies where it does not, `direct` insists on
reading directly and stops with an error if the machine cannot, and `copy` always copies. The results are the same in every case.
Copies cost GPU memory and time (about eight copies through the computer's memory in each step in the two-GPU file's placement);
`"check"` (see `program.what_to_do_with_this_file`) counts the memory.

Split the fields over two GPUs when the grid does not fit one, or is large: at 100 x 100 x 100 the split took 1.07 to 1.10 times as
long as one GPU. In between, `"measure_speed"` (see `program.what_to_do_with_this_file`) on each version of the file says which is faster, and
`bash Tests/cfdSolver/gpu_placement_trial.sh <grid length>` times the twelve placements that give each GPU one eigendecomposition
and two Thomas fields.

## What a run needs, and how long it takes

The settings fix how much memory and disk space a run takes, so the program can say so before it starts. With
`program.what_to_do_with_this_file` set to `"check"`, running the file ends with:

- **The memory of each GPU**, in the run's precision: the fields (the temperature and the velocities keep three copies of their
  cells, the pressure and the electric potential two, and the pressure one more for its correction), the matrices of the solvers,
  the mesh and, with time averaging on, the accumulators. Beside each GPU it says how much that GPU has free now and whether the
  run fits. CUDA keeps a few hundred MiB on each GPU for itself, which `nvidia-smi` shows and the program does not count, so when the
  report says a run fits with little to spare, leave room. A GPU that the file names and this computer lacks is reported as one that
  cannot be checked here.
- **The computer's memory**: the most the run holds at one moment, which is when a checkpoint is written.
- **The disk space**: every file the run writes, with its size. Files whose length is fixed have their exact size; the text files
  that grow by a line at a time (`Serie.dat`, `History.dat`, `Conv.out` and `Cpu.dat`) are given as an upper bound, marked "up to". A
  folder that holds the files of an earlier run needs less, because the run replaces them.

With `program.what_to_do_with_this_file` set to `"measure_speed"`, running the file says how long the run will take. It builds the run as a run would,
takes 3 steps to warm up, times from 3 to 20 steps (it stops once 10 seconds have been spent), and multiplies the mean time of a
step by the number of steps the file asks for, adding the time of setting up. Nothing is written. The steps are taken in the precision
that the run uses (`numerics.floating_point_precision`), and the report says which. The writing of the files, the printing, and the
conservation checks are not in the time, and the report says so. The number of steps is `numerics.delta_t`
divided by `numerics.time_step_size`, give or take a step. With `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` on, it is
at most `numerics.maximum_number_of_time_steps`. A run can end sooner if `numerics.stop_early_when_largest_residual_is_below` is set.

With `program.what_to_do_with_this_file` set to `"find_largest_grid"`, running the file says the largest mesh that fits in the free memory of the
GPUs the file names, as a number of elements and as a grid. It uses the file's precision and its placement of the fields, keeps the proportions of
`grid_length.x`, `.y` and `.z`, and leaves a tenth of each GPU's memory unused for CUDA's own. Nothing runs and nothing is written.

The solvers of the Helmholtz and Poisson equations in each step are direct (an eigendecomposition, with the Thomas algorithm along y
where `use_thomas_algorithm_instead_of_eigendecomposition_along_y` is on), so they have no tolerance or iteration limit to set. What
the file can trade for memory and time is the grid, the precision, and the stopping value above.

If the file puts a field on a GPU that this computer lacks, a run stops before it starts and says which GPUs, with the fields on
them, and which setting to change.

## What is not in the program

- Quasi-two-dimensional runs (Nz = 1). The program solves genuinely three-dimensional problems only; each of the three
  grid settings must be at least 2.
- The listing Eigenvalues.dat, which the original's EVD_lap_Fi_3D.f90 has in a comment as a debugging aid.
- The number of CPUs, `Ncpus`, which has no meaning on a GPU.
- A tolerance or an iteration limit for the linear solvers, which are direct.
