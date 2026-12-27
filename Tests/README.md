# Tests

`Tests/` has the same folders as `src/`. To find the tests of a source file, look in the same folder of `Tests/` for a file named for it.

| Source file | Its tests |
|---|---|
| `src/deviceArrays/defFiles/Vec.cu` (and `headers/Vec.h`) | `Tests/deviceArrays/VecTest.cpp` |
| `src/deviceArrays/defFiles/sparse/SparseCSR.cpp` | `Tests/deviceArrays/sparse/SparseCSRTest.cpp` |
| `src/ODE/LyapunovExponent.h` | `Tests/ODE/LyapunovExponentTest.cu` |
| `src/ODE/TimeSequence.h` | `Tests/ODE/TimeSequenceTest.cu` |
| `src/cfdSolver/physics/Operators.cuh` | `Tests/cfdSolver/physics/OperatorsTest.cpp` and the other `Operators*Test.cpp` files there |

## Run the tests of one file or folder

```
bash Tests/run_tests_for.sh src/deviceArrays/defFiles/Vec.cu        # builds run_unit_tests, then runs the tests of Vec
bash Tests/run_tests_for.sh src/ODE                                 # every test of a folder
bash Tests/run_tests_for.sh Tests/deviceArrays/VecTest.cpp          # a test file by its own path
bash Tests/run_tests_for.sh deviceArrays/Mat deviceArrays/Vec       # several at once; the src/ and the extension are optional
bash Tests/run_tests_for.sh --list src/ODE                          # which test files, and how many tests each, without building or running
bash Tests/run_tests_for.sh --untested                              # source files that have no test file named for them
bash Tests/run_tests_for.sh --no-build src/ODE -- --gtest_repeat=3  # skip the build; what follows -- goes to run_unit_tests
```

For a source file that has no test file named for it, the script says so and lists the test files that include its header;
`--users` runs those. The build folder is `cmake-build-debug`; give another with `--build-dir DIR` or the `BUILD_DIR` variable.
Long output is easier to hand around in a file: add `> ForClaud.txt 2>&1`.

Without the script:

```
cmake --build cmake-build-debug --target run_unit_tests -j
cmake-build-debug/run_unit_tests --gtest_filter='VecCreate.*'      # one suite, from inside the build folder
ctest --test-dir cmake-build-debug -R VecCreate                    # the same through ctest
ctest --test-dir cmake-build-debug                                 # everything
```

The gtest suite names were not changed when the files moved, so earlier `--gtest_filter` and `ctest -R` commands still work.

## Rules for the layout

1. **Same folder as the source.** `src/<dir>/<Stem>.<ext>` is tested in `Tests/<dir>/<Stem>Test.cpp` (or `.cu`).
   The `headers/` and `defFiles/` folders of `src/deviceArrays` are left out: `src/deviceArrays/defFiles/sparse/SparseCSR.cpp`
   is tested in `Tests/deviceArrays/sparse/SparseCSRTest.cpp`.
2. **An aspect goes between the stem and `Test`.** When one source has several test files, or a test file covers one part of it,
   write the part in capitals: `MatGramSchmidtTest.cu`, `OperatorsBuoyancyTest.cpp`, `SimulationConfigSchemaTest.cpp`.
   The script finds `<Stem>Test.*` and `<Stem><Aspect>Test.*`.
3. **`.cu` only when the file needs nvcc** (device code or kernel launches); everything else is `.cpp`.
4. **Shared test helpers go in `Tests/common/`** and are included as `#include "common/MatrixAsserts.h"`.
   `Tests/` and `Tests/cfdSolver/` are include roots of `run_unit_tests`.
5. **A test file may cover a neighbour.** `EigenDecompThomasTest.cpp` also holds the tests that use `EigenDecomp3d`, because they
   share the same fixtures; `RunningTotalTest.cu` also covers `fields/FirstCellZero`. The header of each test file says what it covers.
6. **No change to `CMakeLists.txt` for a new test.** Every `.cpp` and `.cu` under `Tests/` is built into `run_unit_tests`, except
   `Tests/benchmarks/`, which is built as `run_benchmarks` and never runs under `ctest`
   (`cmake --build cmake-build-debug --target benchmark`). Keep scratch files that are not tests out of `Tests/`.

## Adding a test

Create `Tests/<dir>/<Stem>Test.cpp` next to where the source sits in `src/`, write the `TEST(Suite, Name)` bodies, and run
`bash Tests/run_tests_for.sh src/<dir>/<Stem>.<ext>`. CMake finds the file when it next configures (the glob is `CONFIGURE_DEPENDS`, so a plain build does it).

The tests build their device arrays with the convenience methods where they fit:
`Vec<T>::create(std::vector<T>, handle)`, `Mat<T>::create(std::vector<T>, rows, handle)`, `SquareMat<T>::create(std::vector<T>, handle)`,
`SimpleArray<T>::create(std::vector<T>, handle)`, `Singleton<T>::create(value, handle)`, `SparseCSR<R, I>::create(cols, values, rowOffsets, colInds, handle)`,
`createFilled(...)` for a constant, and `toHost(handle)` to read an array back, which waits for the copy. Buffers that are allocated once and refilled
(the benchmarks) still use `create(size, handle)` with `set` and `get`.
Write `std::vector<double>{3}`, not `{3}`: a bare `{3}` picks the `create(size_t length, ...)` overload and makes three elements.

## Where things are

* `Tests/common/`: `MatrixAsserts.h` (`expectMatrixNear`), `AxisDeltas.h` (`generateAxisDeltas`), `EigenSolverChecks.h` (`checkEigens`,
  `verifyEigenSolverIdentity`), `TextChecks.h` (`contains`, `flat`, `exactText`), `CapturedStreams.h` (`CapturedStdout`, `CapturedStderr`, `printedBy`), `FileText.h` (`textOf`, `bytesOf`, `lineCountOf`), `TemporaryFolder.h` (`TemporaryFolder`), `TemporaryFile.h` (`TemporaryFile`), `ThrownErrors.h` (`runtimeErrorOf`), `ProjectFiles.h` (`projectRoot`, `projectFilePath`; it finds the project folder as two levels above itself, so it stays in `Tests/common/`), `RandomNumbers.h` (`UnitRange`), `ArrayComparison.h` (`agree`, `cellsThatDiffer`, `largestRelativeDifference`), `TestSignals.h`, `TestEmbeddings.h` and `SeriesTestSettings.h` (the signals, delay embeddings and settings that the tests of `src/ODE/series` share; `TestSignals.cpp` makes the chaotic Lorenz and Roessler orbits with strict floating point, which CMakeLists.txt asks of the compiler for that one file, so that they are the same orbits on every computer, and `TestSignalsTest.cpp` says so if a compiler does not do as it is asked), `TestMain.cpp` (the `main` of `run_unit_tests`), `GPUScalarIntegrityEnvironment.cpp` (a global environment that checks, when the run ends, that the shared `GPUScalar` constants still hold their values).
* `Tests/ODE/PhasePortrait3dTest.cu` is the only test that needs VTK. Where VTK is missing, or with `-DBUILD_LORENZ_VIEWER=OFF`, CMake leaves out that one file and builds the rest.
* `Tests/cfdSolver/` mirrors `src/cfdSolver/` (`config/`, `fields/`, `lyapunov/`, `output/`, `physics/`, `resources/`, `setup/`). The files that exercise a whole run (`CfdSimulation*Test`, `Main*Test`, ...) sit at its top.
  These stay in `Tests/cfdSolver/` itself because other things point at them:
  * the helpers that the tests of several folders include: `CfdTestHelpers.h`, `CfdTestPhysicsHelpers.h`, `CfdTestCudaHelpers.cuh`, `FinishedRun.h`, `SameRun.h`, `CommandResult.h`, `ConfigInFolder.h`, `GoldenSupport.h`, `MarkdownTables.h`;
  * `golden_configs/` (named by `CFD_GOLDEN_CONFIG_DIR` in `CMakeLists.txt`);
  * `gpu_placement_trial.sh`, `multi_gpu_check.sh`, `check_largest_grid.py`, `check_speed_prediction.py` (their paths are printed in `src/cfdSolver/config/SimulationConfigSchema.cpp`, in `docs/cfdSolver/` and in the example configs);
  The helpers that the tests of one folder share sit in that folder: `config/ShippedDocuments.h`, `setup/CheckpointTestData.h`.
