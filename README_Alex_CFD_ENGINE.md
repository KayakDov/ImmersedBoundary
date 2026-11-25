# cfdSolver

The GPU version of your three-dimensional convection solver. You describe an experiment in one text file (JSON), run it, and read
the results. You never need to touch the C++ or CUDA.

## 1. Build it (once)

You need an NVIDIA GPU with its driver, the CUDA toolkit, CMake 3.24 or newer, and C, C++ and Fortran compilers. The first build
downloads a library, so it needs network access. From the project folder (the one holding `CMakeLists.txt`):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
export PATH="$PATH:$PWD/build"      # afterwards the name cfdSolver works in any folder
```

If the first command complains about VTK, add `-DBUILD_LORENZ_VIEWER=OFF` to it and run both build commands again.

Check that it works, in a few seconds:

```sh
cd src/cfdSolver
cfdSolver --check-config exampleConfigs/basicTest.json
cfdSolver exampleConfigs/basicTest.json
```

This runs a tiny case on GPU 0 and writes its files into `basicTestOutput`.

## 2. Run your experiment

An experiment is one JSON file that gives every setting. Start from a copy of `example_config.json`, which is complete and has a
comment on every line, and change the values you want:

```sh
mkdir -p ~/cfd_runs/first && cd ~/cfd_runs/first
cp /path/to/src/cfdSolver/example_config.json my_run.json
# edit my_run.json
cfdSolver --check-config my_run.json
cfdSolver my_run.json
```

`--check-config` runs nothing. It lists every mistake in the file at once, or else prints each setting with its value. A run
writes its files into the folder named by `output.output_directory` (the example uses `./output`), so give each experiment a
folder of its own. `example_config.json` is a 100 x 100 x 100 case with every field on GPU 0; on a laptop GPU it takes about a
minute.

**Finding the setting you want:**

```sh
cfdSolver --explain restart        # documents every setting that mentions the word
cfdSolver --explain Iprint         # the same, found by a Fortran variable name of the original
cfdSolver --list-settings          # every setting with a one-line summary
```

`CONFIG_REFERENCE.md` is the same documentation in one file, and `CONFIG_GUIDE.md` says where each line of the original's Conv.dat
went.

The settings you will change most:

| To change | Setting |
|---|---|
| The grid | `grid.grid_length_x`, `grid.grid_length_y`, `grid.grid_length_z` |
| The physics | `physics.grashof`, `physics.prandtl`, `physics.hartmann`, `physics.biot`, `physics.aspect_ratio`, `physics.width_ratio` |
| The walls | `temperature.boundary_x1` and `boundary_x2` (the walls at the smallest and the largest x), likewise `y1`, `y2`, `z1`, `z2`; `electric_potential.boundary_x1` and the rest are the same for the potential. Each is "dirichlet" or "neumann" |
| How long to run | `numerics.delta_t` is the total simulated time of the run; `numerics.time_step_size` is the time step |
| When to stop early | `numerics.stop_early_when_largest_residual_is_below` (0 never stops early) |
| How often to report | `numerics.print_every_n_steps` |
| Continue a run | `restart.resume_from_this_restart_file`: the path of a `checkpoint.cfdc` (or a Conv.ddd of the original Fortran solver) |
| Snapshots of the final fields | `output.write_tecplot_field_snapshots_at_end_of_run` |
| Time averages and Fourier amplitudes | `time_averaging.accumulate_time_averages_and_fourier_modes`, `time_averaging.fourier_angular_frequencies` |
| Which GPU solves which field | `gpu.temperature.gpu_index_that_holds_and_solves_this_field`, and the same for the other five fields |

Fields on different GPUs are solved at the same time, and spreading them lowers the memory each GPU needs. A GPU number that the
machine does not have stops the run with a CUDA error about an invalid device ordinal; `nvidia-smi -L` lists the GPUs.

**Writing the JSON**, for someone used to Fortran:

```text
Fortran                JSON
1.85D7                 1.85e7
1000.                  1000.0
.true.  .false.        true  false
'neumann'              "neumann"          (double quotes only)
! a comment            // a comment
```

Put a comma after every setting except the last in its section. `--check-config` points at the line of any slip.

Three switches mean the opposite of the original's Conv.dat, where 0 means "do it": `diagnostics.print_conservation_checks_to_terminal`
(Icheck), `temperature.solve_as_stationary_without_time_derivative` (Istat) and
`time_averaging.accumulate_time_averages_and_fourier_modes` (I_Fourier). In the JSON, `true` does it.

## 3. The results

While it runs, the screen shows every `numerics.print_every_n_steps` steps:

```text
  Istp=  1000   Time Step=     0.0001   Time=            0.1   End Time=            0.1
  RNSx= ...  RNSy= ...  RNSz= ...  RTmpr= ...  RDP= ...
```

Istp is the step count of this run; RNSx, RNSy and RNSz are the largest change of each velocity during the last step, RTmpr that of
the temperature, RDP the largest pressure correction. The run ends early when the largest of the first four falls below the
stopping value: the flow has stopped changing. It ends with the Nusselt number, the midplane Nusselt number, the kinetic energy,
the same two numbers for the flow averaged along y (2D), and MaxPsi_average, the largest magnitude of the y-averaged stream function.

The files, all in `output.output_directory`:

| File | Contents |
|---|---|
| `Conv.out` | The log of the run: the mesh, every progress report and the closing numbers. |
| `Serie.dat` | One line per step: time, kinetic energy, Nusselt number. |
| `History.dat` | One line per step: time, then the z velocity and temperature deviation at the probe cell (`history_probe.*`). |
| `checkpoint.cfdc` | The flow at the end, to continue from. `Conv.ddd` beside it is the same flow in the original's format. |
| `Psi_Yaverage.dat`, `Tmpr_Yaverage.dat` | The stream function and the temperature averaged along y (Tecplot text). |
| `Tmpr.dat`, `Vx.dat`, `Vy.dat`, `Vz.dat`, `Pres.dat`, `Potential.dat` | Tecplot snapshots of the final fields, if `output.write_tecplot_field_snapshots_at_end_of_run` is true. |
| `Tmpr_av.dat`, `Vx_av.dat`, `Vy_av.dat`, `Vz_av.dat`, `Amplitudes.dat` | The time averages and the Fourier amplitudes, with time averaging on. |

Other files may appear and be empty, as in the original. A second run in the same folder replaces the files, except that
`Serie.dat` and `History.dat` carry on. A checkpoint is written every `restart.write_checkpoint_every_this_many_time_steps`
steps and at the end; Ctrl-C writes none, so continue from the last one written.

## 4. Where it differs from the original

- The grid must be at least 2 in every direction: quasi-two-dimensional runs are not supported.
- Pressure and potential are determined only up to an additive constant, and the constant depends on the solver, so compare them
  by differences.
- The original has one boundary kind per axis. Here each wall has its own setting; give both walls of an axis the same kind to run
  the original's problem. A run with different kinds on the two walls has nothing in the original to compare with.
- Cpu.dat is wall-clock seconds, not CPU seconds.
- All arithmetic is in double precision, as in the original.

## 5. When something goes wrong

`Config error:` means the file has a mistake and the run did not start; `cfdSolver --check-config` lists all of them.
`Simulation error:` comes from the run itself.

| What you see | What to do |
|---|---|
| `cfdSolver: command not found` | Do the `export` line of section 1 again, or type the full path of `build/cfdSolver`. |
| `... is not a setting the program knows. Did you mean ...?` | A misspelt name. `cfdSolver --list-settings` has them all. |
| `... is required but missing from the config file` | The file lacks a setting. Copy it from `example_config.json`. |
| `Malformed JSON ... line 14` | A missing comma, a comma before a closing brace, a `D` exponent or a number like `1000.`: look at that line and the one above. |
| `invalid device ordinal` | The file asks for a GPU the machine does not have. Put every field on GPU 0. |
| `Simulation error: ...` with the word memory | The grid does not fit on one GPU. Spread the fields over more GPUs or use a smaller grid. |
| `restart: ... was written for a 8x8x8 grid, but this run's grid is ...` | Use the grid of the file, or set `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` to true. |
| A run ends after very few steps | The residuals fell below the stopping value, as usual when resuming from a settled flow. Set `numerics.stop_early_when_largest_residual_is_below` to 0. |
| Nothing is printed for a long time | On a large grid 1000 steps take minutes. `tail -f Conv.out` and `nvidia-smi` show that it is alive. |

If a message is not here, send Dov `Conv.out`, your JSON file and the message. If something you want to change is not in the file,
that is a missing setting: tell him rather than editing the code.
