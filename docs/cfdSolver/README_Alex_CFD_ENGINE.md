# cfdSolver

The GPU version of your three-dimensional convection solver. You describe an experiment in one JSON file, run it by name, and read
the results. You never need to touch the C++ or CUDA.

## 1. Build it (once)

You need an NVIDIA GPU with its driver, the CUDA toolkit, CMake 3.24 or newer, and C, C++ and Fortran compilers. The first build
downloads a library, so it needs network access. From the project folder (the one holding `CMakeLists.txt`):

```sh
cmake -S . -B build
cmake --build build --config Release
```

## 2. Run an experiment

To run a JSON file, give the program `build/cfdSolver` the file's name and nothing else, from the project folder:

```sh
build/cfdSolver my_run.json
```

`src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json` and `src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json`
are complete files, for a computer with one GPU and for one with two, with every setting written out and explained line by line. Each runs
as it is: a 100 x 100 x 100 case, which takes about a minute with the one-GPU file on a laptop GPU. They differ only in which GPU holds
which field. A file of your own may leave out any setting but the required ones, which have no default: the grid, the six physical
numbers, the time to advance, and the boundary conditions of the temperature and the electric potential.

A run writes its files into the folder named by `output.output_directory` (`./output` in the two files above), so give each experiment a
folder of its own. A relative path in a file, that one included, is relative to the folder you run from.

Before a long run, set `program.what_to_do_with_this_file`, the first setting in the file, to `"check"` and run the file: nothing runs.
The program lists every mistake in the file, or else says what the run will need: the memory of each GPU beside what that GPU has free,
the computer's memory, and the disk space. `"measure_speed"` times a few steps and says how long the whole run will take; it writes
nothing. `"run"`, which the default files have, runs the experiment.

## 3. Choose the settings

To find a setting, give `--explain` any word, or ask for `--list-settings`:

```sh
build/cfdSolver --explain restart        # documents every setting that mentions the word
build/cfdSolver --explain Iprint         # the same, found by a Fortran variable name of the original
build/cfdSolver --list-settings          # every setting with a one-line summary
```

The same documentation is in files, in `docs/cfdSolver` beside this README: `CONFIG_REFERENCE.md` describes every setting (what it does,
what values it takes, its default, and the Fortran variable it replaces), and `CONFIG_GUIDE.md` says how to work with the file and where
each line of the original's Conv.dat and each of its other switches went.

The settings you will change most:

| To change | Setting |
|---|---|
| The grid | `grid.grid_length_x`, `grid.grid_length_y`, `grid.grid_length_z` |
| The physics | `physics.grashof`, `physics.prandtl`, `physics.hartmann`, `physics.biot`, `physics.aspect_ratio`, `physics.width_ratio` |
| The walls | `temperature.boundary_x1` and `boundary_x2` (the walls at the smallest and the largest x), likewise `y1`, `y2`, `z1`, `z2`; `electric_potential.boundary_x1` and the rest are the same for the potential. Each is "dirichlet" or "neumann" |
| How long to run | `numerics.delta_t` is the total simulated time of the run, `numerics.time_step_size` the time step, and `numerics.stop_early_when_largest_residual_is_below` ends the run early (0 never does) |
| Single or double precision | `numerics.floating_point_precision`: "double" (64-bit, what the original uses) or "single" (32-bit: about half the memory and the checkpoint size, about 7 digits instead of 16) |
| Continue a run | `restart.resume_from_this_restart_file`: the path of a `checkpoint.cfdc` (or a Conv.ddd of the original) |
| Snapshots of the fields | `output.write_tecplot_field_snapshots_at_end_of_run`, and `output.write_tecplot_field_snapshots_every_this_many_time_steps` while the run goes |
| Which GPU solves which field | The six `gpu_index_that_holds_and_solves_this_field` settings: see section 7 |

**Writing the JSON**, for someone used to Fortran:

```text
Fortran                JSON
1.85D7                 1.85e7
1000.                  1000.0
.true.  .false.        true  false
'neumann'              "neumann"          (double quotes only)
! a comment            // a comment
```

Put a comma after every setting except the last in its section. The program points at the line of any slip. Three switches mean the
opposite of the original's Conv.dat, where 0 means "do it": `diagnostics.print_conservation_checks_to_terminal` (Icheck),
`temperature.solve_as_stationary_without_time_derivative` (Istat) and `time_averaging.accumulate_time_averages_and_fourier_modes`
(I_Fourier). In the JSON, `true` does it.

## 4. The results

While it runs, the screen shows every `numerics.print_every_n_steps` steps:

```text
  Istp=  1000   Time Step=     0.0001   Time=            0.1   End Time=            0.1
  RNSx= ...  RNSy= ...  RNSz= ...  RTmpr= ...  RDP= ...
```

Istp is the step count of this run; RNSx, RNSy and RNSz are the largest change of each velocity during the last step, RTmpr that of
the temperature, RDP the largest pressure correction. The run ends early when the largest of the first four falls below
`numerics.stop_early_when_largest_residual_is_below`: the flow has stopped changing. It ends with the Nusselt number, the midplane Nusselt
number, the kinetic energy, the same two numbers for the flow averaged along y (2D), and MaxPsi_average, the largest magnitude of the
y-averaged stream function.

The files, all in `output.output_directory`:

| File | Contents |
|---|---|
| `Conv.out` | The log of the run: the mesh, every progress report and the closing numbers. |
| `Serie.dat` | One line per step: time, kinetic energy, Nusselt number. |
| `History.dat` | One line per step: time, then the z velocity and temperature deviation at the probe cell (`history_probe.*`). |
| `History_extra_1.dat`, `History_extra_2.dat`, and so on | One for each extra probe that `history_probe.x_positions_of_extra_probes` and its y and z twins give, in the form of `History.dat`. None unless the lists are filled in. |
| `checkpoint.cfdc` | The flow at the end, to continue from. `Conv.ddd` beside it is the same flow in the original's format. |
| `Psi_Yaverage.dat`, `Tmpr_Yaverage.dat` | The stream function and the temperature averaged along y (Tecplot text). |
| `Tmpr.dat`, `Vx.dat`, `Vy.dat`, `Vz.dat`, `Pres.dat`, `Potential.dat` | Tecplot snapshots of the final fields, if `output.write_tecplot_field_snapshots_at_end_of_run` is true. |
| `Tmpr_av.dat`, `Vx_av.dat`, `Vy_av.dat`, `Vz_av.dat`, `Amplitudes.dat` | The time averages and the Fourier amplitudes, with time averaging on. |

Other files may appear and be empty, as in the original. A second run in the same folder replaces the files, except that
`Serie.dat`, `History.dat` and the extra probes' History files carry on. A checkpoint is written every `restart.write_checkpoint_every_this_many_time_steps`
steps and at the end; Ctrl-C writes none, so continue from the last one written.

## 5. Where it differs from the original

- The grid must be at least 2 in every direction: quasi-two-dimensional runs are not supported.
- Pressure and potential are determined only up to an additive constant, and the constant depends on the solver, so compare them
  by differences.
- The original has one boundary kind per axis. Here each wall has its own setting; give both walls of an axis the same kind to run
  the original's problem. A run with different kinds on the two walls has nothing in the original to compare with.
- Cpu.dat is wall-clock seconds, not CPU seconds.
- The arithmetic is in double precision, as in the original, unless `numerics.floating_point_precision` is "single", which the original does not have.

## 6. When something goes wrong

`Config error:` means the file has a mistake and the run did not start; the message lists all of them, as "check" does.
`Simulation error:` comes from the run itself.

| What you see | What to do |
|---|---|
| `No such file or directory`, or `command not found` | The program is `build/cfdSolver`, made by the build of section 1: run it from the project folder, or type its full path from another folder. |
| `The configuration puts fields on GPU 1 (...), and this computer has 1 GPU, numbered 0.` | The file puts those fields on a GPU the machine does not have, as the two-GPU default does on a computer with one GPU. Run a file for one GPU, such as `default_config_one_gpu_machine.json`, or set `gpu_index_that_holds_and_solves_this_field` of each field the message names to a GPU the machine has, such as 0. |
| `Simulation error: ...` with the word memory | The grid does not fit the GPU. Use the two-GPU placement of section 7, `numerics.floating_point_precision` "single", or a smaller grid. "check" says beforehand how much each GPU needs. |
| `restart: ... was written for a 8x8x8 grid, but this run's grid is ...` | Use the grid of the file, or set `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` to true. |
| A run ends after very few steps | The residuals fell below the stopping value, as usual when resuming from a settled flow. Set `numerics.stop_early_when_largest_residual_is_below` to 0. |
| Nothing is printed for a long time | On a large grid 1000 steps take minutes; "measure_speed" says how long. `tail -f Conv.out` and `nvidia-smi` show that it is alive. |

If a message is not here, send Dov `Conv.out`, your JSON file and the message. If something you want to change is not in the file,
that is a missing setting: tell him rather than editing the code.

## 7. Using two GPUs

The default placement is the one that measured fastest on your two GPUs (GPU 0 is the RTX 4080 SUPER and GPU 1 the RTX 4070 Ti SUPER,
both 16 GiB), so `default_config_two_gpu_machine.json`, and a file that leaves the GPU settings out, use it:

```json
{
  "gpu": {
    "velocity_x":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity_z":         { "gpu_index_that_holds_and_solves_this_field": 0 },
    "electric_potential": { "gpu_index_that_holds_and_solves_this_field": 0 },
    "temperature":        { "gpu_index_that_holds_and_solves_this_field": 1 },
    "velocity_y":         { "gpu_index_that_holds_and_solves_this_field": 1 },
    "pressure":           { "gpu_index_that_holds_and_solves_this_field": 1 }
  }
}
```

A computer with one GPU must have every field on GPU 0, as `default_config_one_gpu_machine.json` has it. A GPU number that the machine does
not have stops the run before it starts, with a message that names it; `nvidia-smi -L` lists the GPUs. In the placement above each GPU
solves two fields by the Thomas algorithm and one by eigendecomposition, and the GPUs need equal memory. Measured on your machine, in
double precision (each placement was timed once):

| Placement | 448 x 448 x 448, seconds per step |
|---|---|
| The block above, which is the default | 2.90 |
| The default of earlier versions (temperature, velocity_x, pressure on GPU 0; the rest on GPU 1) | 3.20 |
| Everything on GPU 0 | 3.47 |
| temperature, velocity_y, electric_potential on one GPU and the other three on the other (either way round): avoid | about 4.1 |

The largest cube that fits two 16 GiB GPUs, by "check" (a size it calls tight is left out), is 544 in double precision and 704 in
single; the default of earlier versions managed 512 and 672. At 512 x 512 x 512 in double precision the default needs 11.1 GiB on each GPU
(the earlier one 12.1 and 11.1). CUDA keeps a few hundred MiB beyond what "check" counts, so leave room. Your two GPUs cannot read each
other's memory, so the program copies between them (`gpu.how_gpus_share_fields`); `CONFIG_GUIDE.md` says how that is chosen and when
splitting a grid over two GPUs pays.
