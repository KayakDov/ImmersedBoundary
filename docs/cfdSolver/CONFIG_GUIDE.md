# Editing the cfdSolver JSON file: a guide for Alex

Everything the original asked you to change in its Fortran source, or to type into Conv.dat, is now a setting in one
JSON file. You never need to touch the C++ or CUDA. This guide says how to work with the file, where each line of
Conv.dat and each of the original's switches went, and what a setting does when your file does not mention it.
`CONFIG_REFERENCE.md`, beside this guide, documents every setting in full. `src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json`
and `src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json` are complete files, for a computer with one GPU and for one
with two, with every setting written out and explained line by line. `README_Alex_CFD_ENGINE.md`, also beside this guide, says how
to build and run the program.

**A setting your file leaves out does what your original program does.** Where Conv.dat holds the number, the default is
the number in the Conv.dat that ships with the original. Where the original decides by its source, the default is what
the source does: a feature the source has commented out, or never uses, is off, and one it runs without being asked is
on. The settings that have no default are the ones every Conv.dat must give: the grid, the six physical numbers, the time
to advance, and the boundary conditions of the temperature and the electric potential. The defaults are checked line by
line against the original's source by a test, and its table of what each setting replaces, with the file and line of the
original, is the test file `Tests/cfdSolver/test_alex_defaults.cpp`.

`CONFIG_REFERENCE.md` and the two default files are written by the program from its own table of settings, and a
test fails if any of them falls behind the program, so what they say is what the program does. This guide and the README
name settings in `code` style, and a test checks that every name written that way exists.

## Working with the file

1. Make a file to start from: `cfdSolver --example-config one-gpu > my_run.json` on a computer with one GPU, or
   `cfdSolver --example-config two-gpus > my_run.json` on a computer with two. They are the files in `src/cfdSolver/exampleConfigs`,
   and differ only in which GPU holds which field.
2. Edit the values. A setting you delete takes its default, except the required ones, which have none: the grid, the
   six physical numbers, the time to advance, and the boundary conditions of the temperature and the electric potential.
3. Check it without running anything: `cfdSolver --check-config my_run.json`. It lists every mistake in one go, with
   the closest valid name for a misspelling, and otherwise prints every setting with its value and whether the file or
   the default supplied it, and ends with what the run will need (see "What a run needs, and how long it takes").
4. Find out how long it will take: `cfdSolver --measure-speed my_run.json`. Nothing is written.
5. Run it: `cfdSolver my_run.json`.

To find a setting, `cfdSolver --explain EpsCnv` prints the documentation of every setting whose name, summary or
Fortran origin mentions `EpsCnv`. Any word works: a Fortran variable (`Iprint`), a file (`Cpu.dat`) or a subject
(`restart`). `cfdSolver --list-settings` prints one line per setting.

In the file, a line that begins with `//` is a comment, and so is any entry whose name begins with an underscore, which
is a place for notes to yourself. The names are long on purpose. The names that earlier versions used still work.

## Where each line of Conv.dat went

The original read these lines of Conv.dat, in this order. Each is now a setting. The last column says what the setting
does when your file leaves it out; a line that Conv.dat must always give has no default, so the file must give it, and
the default files show the number that the Conv.dat shipped with the original holds.

| Conv.dat | In the JSON | When the file leaves it out |
|---|---|---|
| `AspRa` | `physics.aspect_ratio` | Required. The shipped Conv.dat has 1.0. |
| `WidRa` | `physics.width_ratio` | Required. The shipped Conv.dat has 1.0. |
| `Gr` | `physics.grashof` | Required. The shipped Conv.dat has 1.85185185D+07. |
| `Bi` | `physics.biot` | Required. The shipped Conv.dat has 0.0. The original reads and prints it and nothing uses it, and neither does this program. |
| `Prandtl` | `physics.prandtl` | Required. The shipped Conv.dat has 0.054. |
| `Hartmann` | `physics.hartmann` | Required. The shipped Conv.dat has 1000. |
| `Nx`, `Ny`, `Nz` | `grid.grid_length_x`, `grid.grid_length_y`, `grid.grid_length_z` | Required. The shipped Conv.dat has 100 for each. |
| `Eps` | `numerics.eps_value_not_used_by_the_solver` | 1e-7, the shipped value. The original reads and prints it and nothing uses it, and neither does this program. |
| `EpsCnv` | `numerics.stop_early_when_largest_residual_is_below` | 1e-6, the shipped value. |
| `ItMax` | `numerics.maximum_number_of_time_steps` | 9000, the shipped value, which ends nothing unless `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` is on. See the next table. |
| `Htime` | `numerics.time_step_size` | 1e-4, the shipped value. |
| `Time` | `numerics.delta_t` | Required. The shipped Conv.dat has 0.1. |
| `Iprint` | `numerics.print_every_n_steps` and `restart.write_checkpoint_every_this_many_time_steps` | 1000 for both, the shipped value. The original uses the one number for both jobs; here they are two settings. |
| `Iprint`, when negative | `restart.resume_from_this_restart_file`, the path of the file | Null: a fresh start, which is what a positive `Iprint` does. |
| `Icheck` | `diagnostics.print_conservation_checks_to_terminal` | False, which is the shipped `Icheck` of 1. The switch is on where `Icheck` is 0, the other way round. |
| `Iexcl` | `diagnostics.equation_selection_iexcl_not_used_by_the_solver` | "full", the shipped 0. The original reads and prints it and nothing uses it, and neither does this program. |
| `Istat` | `temperature.solve_as_stationary_without_time_derivative` | False, which is the shipped `Istat` of 1. The switch is on where `Istat` is 0, the other way round. |
| `EVD_BCx`, `EVD_BCy`, `EVD_BCz` | `temperature.boundary_x1`, `temperature.boundary_x2`, `temperature.boundary_y1`, `temperature.boundary_y2`, `temperature.boundary_z1`, `temperature.boundary_z2` | Required. "dirichlet" is the original's 0 and "neumann" its 1. The original has one value per axis; here each of the axis's two walls has its own, so give both walls the original's value. The shipped Conv.dat has 0, 1 and 1. |
| `EVD_Pot_X`, `EVD_Pot_Y`, `EVD_Pot_Z` | `electric_potential.boundary_x1`, `electric_potential.boundary_x2`, `electric_potential.boundary_y1`, `electric_potential.boundary_y2`, `electric_potential.boundary_z1`, `electric_potential.boundary_z2` | Required. The shipped Conv.dat has 1, 1 and 1, which is "neumann" on every wall. |
| `Ncpus` | Nothing | The original used it to share the work among CPU threads. The work is on the GPUs now, and the `gpu` section says which one holds each field. |
| `I_Fourier` | `time_averaging.accumulate_time_averages_and_fourier_modes` | False, which is the shipped `I_Fourier` of 1. The switch is on where `I_Fourier` is 0, the other way round. |
| `N_Fourier` and `Omega(1)` to `Omega(N_Fourier)` | `time_averaging.fourier_angular_frequencies`, a list whose length is `N_Fourier` | The one frequency 1.17114: the shipped `N_Fourier` is 1, so the original reads its first Omega line, and its second line, 3.32, is never read. |

## Where the original's other switches went

The rest of what the original does is decided by its source, and a line that you had to comment or uncomment, or a number
that you had to change in the source and recompile, is now a setting. The default is what the original does. A feature
whose lines the original has commented out is off, and a feature that it runs without being asked is on, so your file
needs a line only where you want something different.

| In the original | In the JSON | Default |
|---|---|---|
| `DGr = DGr / Hartmann`, commented out | `physics.divide_gravitational_scale_by_hartmann_number` | Off |
| The sine law for the mesh in MeshStretch.f90, commented out | `mesh.apply_sine_distortion_before_tanh_clustering`, with `mesh.sine_distortion_amplitude_along_x`, `mesh.sine_distortion_amplitude_along_y` and `mesh.sine_distortion_amplitude_along_z`, and the number of waves across each axis in `mesh.sine_distortion_number_of_waves_along_x`, `mesh.sine_distortion_number_of_waves_along_y` and `mesh.sine_distortion_number_of_waves_along_z` | Off, with the source's amplitude of 0.12 and its one wave on each axis. The wavelength is the length of the axis divided by the number of waves, so the walls stay where they are |
| The tanh clustering of grid lines, and the strength fixed in the source | `mesh.apply_tanh_clustering_towards_walls`, `mesh.tanh_clustering_strength_for_all_axes`, and one strength per axis that overrides it | On, with the source's strength of 10 on every axis |
| The stopping test `max(RNSx, RNSy, RNSz, RTmpr) < EpsCnv`, and the variant with RDP in a comment | `numerics.stop_early_when_largest_residual_is_below` (0 never stops early), `numerics.include_pressure_correction_residual_in_stop_test` | The test as written, without RDP |
| The time loop, which ends only at the end time or when the residuals fall below `EpsCnv`. `ItMax` is read and printed, and the loop never looks at it | `numerics.maximum_number_of_time_steps` holds the number, and `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` makes it a limit | Off: no step limit, as in the original. Earlier versions of this program ended a run at `max_iterations` steps; a file that relied on that must now turn the switch on |
| The constants in `Init` that every fresh run starts from | `initial_conditions.initial_temperature_deviation_everywhere`, `initial_conditions.initial_x_velocity_everywhere`, `initial_conditions.initial_y_velocity_everywhere`, `initial_conditions.initial_z_velocity_everywhere`, `initial_conditions.initial_pressure_everywhere` | The source's: 10e-6 for the x velocity and 1e-6 for the others |
| The cell where History.dat samples the flow: `i_x_write`, `j_y_write` and `k_z_write` | `history_probe.x_position_of_probe`, `history_probe.y_position_of_probe`, `history_probe.z_position_of_probe` | x = 0.05 and the middle cell along y and z, as in the source |
| More probes than the one above. The original has only that one | `history_probe.x_positions_of_extra_probes`, `history_probe.y_positions_of_extra_probes`, `history_probe.z_positions_of_extra_probes`: three lists, of which entry k of each places extra probe k | Empty lists: no extra probes. With them, extra probe k writes `History_extra_k.dat` in the form of History.dat, and a list that is empty puts every extra probe at the middle cell along its axis |
| `Nwrite`, and the commented guard around the Serie.dat and History.dat lines | `output.write_serie_dat_and_history_dat`, `output.write_serie_dat_and_history_dat_every_this_many_time_steps` | On, every step |
| The `Initial: Nu=` line that the original prints before the first step | `output.print_initial_nusselt_and_kinetic_energy` | On |
| `PrMesh`, the mesh tables that the original writes to Conv.out | `output.print_mesh_tables_to_conv_out` | On |
| Cpu.dat, which the original opens and never writes to, and the line `Time integration lasted` that it prints | `output.write_wall_clock_seconds_to_cpu_dat` | Off, so Cpu.dat stays empty as the original leaves it. The line is always printed |
| Conv.ddd, which `Outp` rewrites every `Iprint` steps and at the end | `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint` | On. It costs about 78 MB of disk writing per checkpoint on a 100 x 100 x 100 grid |
| The commented `Write (4)` lines that make SteadyState.ddd | `output.write_steady_state_ddd_at_end_of_run` | Off |
| Pres_av.dat, which the original opens and fills only through a commented line | `output.write_pres_av_dat_pressure_average` | Off |
| The three commented lines in `Average_flow` that add the conduction profile | `output.add_conduction_profile_to_y_averaged_temperature` | Off |
| The commented `Call Point_Write` lines that make Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat | `output.write_tecplot_field_snapshots_at_end_of_run` | Off |
| The six fields while the run is going. The original writes them only after the time loop | `output.write_tecplot_field_snapshots_every_this_many_time_steps` | 0: none. With a number, the six files go into a folder `snapshot_step_<n>` of their own after every step whose number is a multiple of it |
| The `Check` routine, which runs at every step when `Icheck` is 0 | `diagnostics.conservation_check_every_this_many_time_steps` | 1, every step |
| The commented `Tstart = 0.d0` after the restart is read | `restart.reset_clock_to_zero_after_reading` | Off |
| The program Mesh_Intrp.f90, which you ran by hand | `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` | Off |
| `Conv.out`, which each run of the original replaces. Serie.dat, History.dat and Cpu.dat are the files that it appends to | `output.append_to_an_existing_conv_out_instead_of_replacing_it` | Off: each run starts a new Conv.out, as in the original. Serie.dat and History.dat always append, as in the original |
| Grid lines that you place yourself. The original has only its two laws, in MeshStretch.f90 | `mesh.read_grid_line_positions_from_this_file`, the name of a text file with the position of every grid line along x, y and z | Null: the laws above. With a file, every other mesh setting is ignored, and the file cannot be combined with interpolating a restart file onto the grid |
| Starting fields that you choose cell by cell. The original starts every field from the constants in `Init`, or from `Conv.ddd` | `initial_conditions.read_initial_fields_from_this_file`, the name of a text file with the value of every cell of any of the five starting fields | Null: every field starts from the constants above. With a file, the fields it names start from its values and the others from their constants. The file cannot be combined with `restart.resume_from_this_restart_file`, which brings every field with it |
| The number type. The original is written in double precision, with constants like `1.85D7`, and has no single precision | `numerics.floating_point_precision`, "double" or "single". Single is about half the memory and half the checkpoint size, with about 7 digits instead of 16 | "double", which is the original's |
| The files the original wrote into the folder it ran in | `output.output_directory` | The folder the program is run from |

The original has nothing like a few of the settings, and the reference says "None" under each: the GPU that holds
each field, the format of the restart file, the output folder as a setting, the grid line file, the initial fields file, the snapshots while the run is going, and single precision.

## Continuing a run, and starting from a coarser one

A run ends by writing `checkpoint.cfdc` into `output.output_directory`. It holds the flow at both time levels, the
pressure and the clock. To continue, give `restart.resume_from_this_restart_file` the path of that file and set
`numerics.delta_t` to the time you want to add. The clock continues from where the file
left it, unless `restart.reset_clock_to_zero_after_reading` is on.

Your Fortran solver's `Conv.ddd` works the same way, in both directions:

- `restart.resume_from_this_restart_file` can name a `Conv.ddd` written by the original. The program finds out by itself
  which kind of file it was given; `restart.restart_file_format` can force one.
- Unless `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint` is turned off, the program writes a
  `Conv.ddd` next to each checkpoint, as the original does, and the original can read it. The checkpoint holds the same
  flow, so turn the setting off if you only want `checkpoint.cfdc`. A Fortran record cannot hold an array of more than
  2 GiB, so on a grid of about 640 intervals along each axis or more the program refuses to start with the setting on,
  and says so before the run begins.

To resume on a different grid, as Mesh_Intrp.f90 did, set the three `grid.grid_length_*` settings to
the new grid, point `restart.resume_from_this_restart_file` at the old file, and turn on
`restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs`. The flow is interpolated onto the new grid.
As Mesh_Intrp leaves the file it writes, the old time level then equals the current one and the clock starts at 0. The
interpolation assumes that the run that wrote the file used the same cavity ratios and mesh settings as this one.
Without that switch, a restart file for another grid is refused, with a message that names both grids.

## Using several GPUs, and the Thomas algorithm

The `gpu` section says which GPU holds and solves each field: `gpu.temperature`, `gpu.velocity_x`, `gpu.velocity_y`,
`gpu.velocity_z`, `gpu.pressure` and `gpu.electric_potential`. Each has `gpu_index_that_holds_and_solves_this_field`,
numbered as `nvidia-smi` numbers the GPUs, and `use_thomas_algorithm_instead_of_eigendecomposition_along_y`. Run
`cfdSolver --explain thomas` for what the second one trades.

The original solves the temperature and the three velocities with its Thomas routine, `EVD_Thomas`, and the pressure and
the electric potential with its eigendecomposition routine, `EVDmethod`; the commented lines beside them are the other
choice. The defaults are the same: the Thomas algorithm for the temperature and the three velocities, and the
eigendecomposition for the pressure and the potential. The original ran on the CPU, so the GPU numbers have no
original. A machine with one GPU needs all six set to 0, as `default_config_one_gpu_machine.json` has them. The default, which
`default_config_two_gpu_machine.json` shows, is for two GPUs: velocity_x, velocity_z and electric_potential on GPU 0 and
temperature, velocity_y and pressure on GPU 1. Each GPU then solves two Thomas fields and one eigendecomposition field, the two
need equal memory, and on your machine (RTX 4080 SUPER and RTX 4070 Ti SUPER) it was the fastest of twelve placements timed at
448 x 448 x 448, 2.90 s per step against 3.20 s for the default of earlier versions (temperature, velocity_x and pressure on GPU 0;
the rest on GPU 1) and 3.47 s on one GPU. The README has the measurements and the largest grids that fit.

Fields on different GPUs have to be read across them: the temperature needs the velocity, the velocity needs the pressure,
and so on. Some machines let a GPU read another's memory directly, and some do not; `nvidia-smi topo -p2p r` says OK
between two GPUs that can, and something else, such as CNS, between two that cannot. `gpu.how_gpus_share_fields` chooses:
`automatic` (the default) reads directly where the machine allows it and copies where it does not, `direct` insists on
reading directly and stops with an error if the machine cannot, and `copy` always copies. The results are the same in every case.
Copies cost GPU memory and time (about eight copies through the computer's memory in each step in the default placement, nine in the
default of earlier versions); `--check-config` counts the memory.

Split the fields over two GPUs when the grid does not fit one, or is large: at 100 x 100 x 100 the split took 1.07 to 1.10 times as
long as one GPU. In between, `cfdSolver --measure-speed` on each version of the file says which is faster, and
`bash Tests/cfdSolver/gpu_placement_trial.sh <grid length>` times the twelve placements that give each GPU one eigendecomposition
and two Thomas fields.

## What a run needs, and how long it takes

The settings fix how much memory and disk space a run takes, so the program can say so before it starts. `cfdSolver --check-config my_run.json`
ends with:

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

`cfdSolver --measure-speed my_run.json` says how long the run will take. It builds the run as `cfdSolver my_run.json` would,
takes 3 steps to warm up, times from 3 to 20 steps (it stops once 10 seconds have been spent), and multiplies the mean time of a
step by the number of steps the file asks for, adding the time of setting up. Nothing is written. The steps are taken in the precision
that the run uses (`numerics.floating_point_precision`), and the report says which. The writing of the files, the printing, and the
conservation checks are not in the time, and the report says so. The number of steps is `numerics.delta_t`
divided by `numerics.time_step_size`, give or take a step. With `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` on, it is
at most `numerics.maximum_number_of_time_steps`. A run can end sooner if `numerics.stop_early_when_largest_residual_is_below` is set.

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
