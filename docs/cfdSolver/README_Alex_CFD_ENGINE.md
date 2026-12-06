# cfdSolver

The GPU version of your three-dimensional convection solver. You describe an experiment in one text file (JSON), run it, and read
the results. You never need to touch the C++ or CUDA.

## 1. Build it (once)

You need an NVIDIA GPU with its driver, the CUDA toolkit, CMake 3.24 or newer, and C, C++ and Fortran compilers. The first build
downloads a library, so it needs network access. From the project folder (the one holding `CMakeLists.txt`):

```sh
cmake -S . -B build
cmake --build build --config Release
export PATH="$PATH:$PWD/build"      # afterwards the name cfdSolver works in any folder
```

Check that it works, in a few seconds:

```sh
cd src/cfdSolver
cfdSolver --check-config exampleConfigs/basicTest.json
cfdSolver exampleConfigs/basicTest.json
```

This runs a tiny case on GPU 0 and writes its files into `basicTestOutput`.

## 2. Run your experiment

An experiment is one JSON file that gives every setting. Start from a copy of the default file for your computer, which is complete
and has a comment on every line, and change the values you want. A computer with one GPU starts from
`default_config_one_gpu_machine.json`, a computer with two GPUs from `default_config_two_gpu_machine.json`. Both are in
`src/cfdSolver/exampleConfigs`, and they differ only in which GPU holds which field:

```sh
mkdir -p ~/cfd_runs/first && cd ~/cfd_runs/first
cp /path/to/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json my_run.json   # or ..._one_gpu_machine.json
# edit my_run.json
cfdSolver --check-config my_run.json
cfdSolver --measure-speed my_run.json
cfdSolver my_run.json
```

`--check-config` runs nothing. It lists every mistake in the file at once, or else prints each setting with its value and ends with
what the run will need: the memory of each GPU beside what that GPU has free, the computer's memory, and the disk space, with every
file and its size. `--measure-speed` takes a few steps of the run on this computer, times them and says how long the whole run will
take; it writes nothing. A run writes its files into the folder named by `output.output_directory` (the default files use `./output`), so give each experiment a
folder of its own. The default files describe a 100 x 100 x 100 case; with the one-GPU file on a laptop GPU it takes about a
minute.

**Finding the setting you want:**

```sh
cfdSolver --explain restart        # documents every setting that mentions the word
cfdSolver --explain Iprint         # the same, found by a Fortran variable name of the original
cfdSolver --list-settings          # every setting with a one-line summary
```

The same documentation is in files. Beside this README, in `docs/cfdSolver`, `CONFIG_REFERENCE.md` describes every setting (what it
does, what values it takes, its default, and the Fortran variable it replaces) and `CONFIG_GUIDE.md` says where each line of the
original's Conv.dat went. The two default files in `src/cfdSolver/exampleConfigs` show every setting with its default (`cfdSolver --example-config one-gpu`
and `cfdSolver --example-config two-gpus` print them).

The settings you will change most:

| To change | Setting |
|---|---|
| The grid | `grid.grid_length_x`, `grid.grid_length_y`, `grid.grid_length_z` |
| The physics | `physics.grashof`, `physics.prandtl`, `physics.hartmann`, `physics.biot`, `physics.aspect_ratio`, `physics.width_ratio` |
| Grid spacing | `mesh.tanh_clustering_strength_for_all_axes` (with `mesh.tanh_clustering_strength_along_x_overriding_the_all_axes_value` and its y, z twins) and `mesh.apply_tanh_clustering_towards_walls` set the tanh clustering; `mesh.apply_sine_distortion_before_tanh_clustering`, `mesh.sine_distortion_amplitude_along_x` and `mesh.sine_distortion_number_of_waves_along_x` set the sine distortion (wavelength = axis length / number of waves). To use your own grid lines, name a text file in `mesh.read_grid_line_positions_from_this_file`: sections headed `x`, `y`, `z`, each listing 0, every grid line, and the axis length, increasing, `#` for comments; every other mesh setting is then ignored, and it cannot be combined with interpolating a restart onto this grid. `output.print_mesh_tables_to_conv_out` prints the resulting spacing |
| The walls | `temperature.boundary_x1` and `boundary_x2` (the walls at the smallest and the largest x), likewise `y1`, `y2`, `z1`, `z2`; `electric_potential.boundary_x1` and the rest are the same for the potential. Each is "dirichlet" or "neumann" |
| How long to run | `numerics.delta_t` is the total simulated time of the run; `numerics.time_step_size` is the time step |
| When to stop early | `numerics.stop_early_when_largest_residual_is_below` (0 never stops early) |
| How often to report | `numerics.print_every_n_steps` |
| Single or double precision | `numerics.floating_point_precision`: "double" (64-bit, what the original uses) or "single" (32-bit: about half the memory and the checkpoint size, about 7 digits instead of 16) |
| Memory and time | The grid and the precision decide them. `--check-config` adds up the memory and the disk, and `--measure-speed` times a few steps. The linear solvers are direct, so they have no tolerance or iteration limit to set |
| Continue a run | `restart.resume_from_this_restart_file`: the path of a `checkpoint.cfdc` (or a Conv.ddd of the original Fortran solver) |
| Start from fields of your own | `initial_conditions.read_initial_fields_from_this_file`: a text file that gives the value of every cell of any of the five fields (`#` for comments); a field that it leaves out starts from its constant. `--explain read_initial_fields_from_this_file` shows the format. It cannot be combined with `restart.resume_from_this_restart_file` |
| Snapshots of the final fields | `output.write_tecplot_field_snapshots_at_end_of_run` |
| Snapshots while the run is going | `output.write_tecplot_field_snapshots_every_this_many_time_steps`: a number of steps; after every step whose number is a multiple of it, the six Tecplot files go into a folder `snapshot_step_<n>` of their own, about 350 MB on a 100 x 100 x 100 grid; 0 writes none |
| Time averages and Fourier amplitudes | `time_averaging.accumulate_time_averages_and_fourier_modes`, `time_averaging.fourier_angular_frequencies` |
| Which GPU solves which field | The six `gpu.<field>.gpu_index_that_holds_and_solves_this_field` settings: see **Using two GPUs** below |
| Whether GPUs read each other's memory or copy it | `gpu.how_gpus_share_fields` (the default, "automatic", reads directly where the machine allows it and copies where it does not; this machine's two GPUs cannot read each other, so it copies) |

**Using two GPUs.** The default placement is the one that measured fastest on this machine's two GPUs (GPU 0 is the RTX 4080 SUPER and
GPU 1 the RTX 4070 Ti SUPER, both 16 GiB), so `default_config_two_gpu_machine.json`, and a file that leaves the GPU settings out, use it:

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
not have stops the run before it starts, with a message that names it; `nvidia-smi -L` lists the GPUs. In the placement above each GPU solves two fields by the
Thomas algorithm and one by eigendecomposition, and the GPUs need equal memory. Measured here, in double precision (each placement was timed once):

| Placement | 448 x 448 x 448, seconds per step |
|---|---|
| The block above, which is the default | 2.90 |
| The default of earlier versions (temperature, velocity_x, pressure on GPU 0; the rest on GPU 1) | 3.20 |
| Everything on GPU 0 | 3.47 |
| temperature, velocity_y, electric_potential on one GPU and the other three on the other (either way round): avoid | about 4.1 |

The largest cube that fits two 16 GiB GPUs, by `--check-config` (a size it calls tight is left out), is 544 in double precision and 704 in
single; the default of earlier versions managed 512 and 672. At 512 x 512 x 512 in double precision the default needs 11.1 GiB on each GPU (the earlier
one 12.1 and 11.1). CUDA keeps a few hundred MiB beyond what `--check-config` counts, so leave room; a single-precision grid above about 642 also needs
`restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint` set to false, because a record of Conv.ddd is limited to 2 GiB. Split only a grid that
does not fit one GPU or that is large: at 100 x 100 x 100 the split took 1.07 to 1.10 times as long as one GPU. To time the twelve placements that give each GPU one
eigendecomposition and two Thomas fields on your own grid, run `bash Tests/cfdSolver/gpu_placement_trial.sh 448` from the project folder (the number is the grid
length); `cfdSolver --measure-speed my_run.json` times any one file.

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
| `History_extra_1.dat`, `History_extra_2.dat`, and so on | One for each extra probe that the lists `history_probe.x_positions_of_extra_probes`, `history_probe.y_positions_of_extra_probes` and `history_probe.z_positions_of_extra_probes` give, in the form of `History.dat`. None unless the lists are filled in. |
| `checkpoint.cfdc` | The flow at the end, to continue from. `Conv.ddd` beside it is the same flow in the original's format. |
| `Psi_Yaverage.dat`, `Tmpr_Yaverage.dat` | The stream function and the temperature averaged along y (Tecplot text). |
| `Tmpr.dat`, `Vx.dat`, `Vy.dat`, `Vz.dat`, `Pres.dat`, `Potential.dat` | Tecplot snapshots of the final fields, if `output.write_tecplot_field_snapshots_at_end_of_run` is true. |
| `Tmpr_av.dat`, `Vx_av.dat`, `Vy_av.dat`, `Vz_av.dat`, `Amplitudes.dat` | The time averages and the Fourier amplitudes, with time averaging on. |

Other files may appear and be empty, as in the original. A second run in the same folder replaces the files, except that
`Serie.dat`, `History.dat` and the extra probes' History files carry on. A checkpoint is written every `restart.write_checkpoint_every_this_many_time_steps`
steps and at the end; Ctrl-C writes none, so continue from the last one written.

## 4. Where it differs from the original

- The grid must be at least 2 in every direction: quasi-two-dimensional runs are not supported.
- Pressure and potential are determined only up to an additive constant, and the constant depends on the solver, so compare them
  by differences.
- The original has one boundary kind per axis. Here each wall has its own setting; give both walls of an axis the same kind to run
  the original's problem. A run with different kinds on the two walls has nothing in the original to compare with.
- Cpu.dat is wall-clock seconds, not CPU seconds.
- The arithmetic is in double precision, as in the original, unless `numerics.floating_point_precision` is "single", which the original does not have.

## 5. When something goes wrong

`Config error:` means the file has a mistake and the run did not start; `cfdSolver --check-config` lists all of them.
`Simulation error:` comes from the run itself.

| What you see | What to do |
|---|---|
| `cfdSolver: command not found` | Do the `export` line of section 1 again, or type the full path of `build/cfdSolver`. |
| `... is not a setting the program knows. Did you mean ...?` | A misspelt name. `cfdSolver --list-settings` has them all. |
| `... is required but missing from the config file` | The file lacks a setting. Copy it from the default file for your computer (section 2). |
| `Malformed JSON ... line 14` | A missing comma, a comma before a closing brace, a `D` exponent or a number like `1000.`: look at that line and the one above. |
| `The configuration puts fields on GPU 1 (...), and this computer has 1 GPU, numbered 0.` | The file puts those fields on a GPU the machine does not have, as the two-GPU default does on a computer with one GPU. Start from `default_config_one_gpu_machine.json`, or set `gpu_index_that_holds_and_solves_this_field` of each field the message names to a GPU the machine has, such as 0. |
| `Simulation error: ...` with the word memory | The grid does not fit the GPU. Use the two-GPU placement of section 2, `numerics.floating_point_precision` "single", or a smaller grid. `--check-config` says beforehand how much each GPU needs. |
| `restart: ... was written for a 8x8x8 grid, but this run's grid is ...` | Use the grid of the file, or set `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs` to true. |
| A run ends after very few steps | The residuals fell below the stopping value, as usual when resuming from a settled flow. Set `numerics.stop_early_when_largest_residual_is_below` to 0. |
| Nothing is printed for a long time | On a large grid 1000 steps take minutes; `--measure-speed` says how many. `tail -f Conv.out` and `nvidia-smi` show that it is alive. |

If a message is not here, send Dov `Conv.out`, your JSON file and the message. If something you want to change is not in the file,
that is a missing setting: tell him rather than editing the code.
