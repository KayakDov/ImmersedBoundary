# seriesAnalysis — the dimension and the largest Lyapunov exponent of a recorded signal

Covers: `src/ODE/series/` and its tests, `Tests/ODE/series/`.

`seriesAnalysis` reads what a time-dependent program wrote (Alex's `History.dat` and `Serie.dat`: the time in the first column, one
signal in each column after it) and, for each signal, estimates from the recording alone

- the **correlation dimension** D2 of the attractor that the signal came from,
- how many delay coordinates unfold the orbit (**false nearest neighbours**), and
- the **largest Lyapunov exponent**.

It runs on the host, on all the cores, and needs no GPU.

## Run it

```
cmake --build cmake-build-debug --target seriesAnalysis
cmake-build-debug/seriesAnalysis Tests/ODE/History.dat 13000
```

The first argument is the file and the second the time to start at: rows before it are ignored, because the start of a run is a
transient that is not on the attractor. Output goes to the terminal; add `> ForClaud.txt 2>&1` to keep it.

| Option | Meaning |
|---|---|
| `--columns 1,2` | analyse these signals (the columns after the time, counted from 1); default all of them |
| `--windows K` | also analyse K consecutive windows of the record and its first 1/K, 2/K, … parts, to see whether the answers depend on its length |
| `--max-dim M` | the largest dimension of the delay vectors (default 10) |
| `--max-points N` | the most samples of the thinned signal that are used (default 100000) |
| `--delay T` | the delay between the coordinates of a vector, in the time of the file (default 1.5 × the time the autocorrelation takes to fall to 1/e) |
| `--delay-factor F` | the same as a multiple of that time instead of 1.5 |
| `--lyap-dim M` | the dimension of the vectors for the divergence rate (default: from the false neighbours and the correlation dimension) |
| `--fit-from T --fit-to T` | fit the divergence curve between these times (default: chosen from its shape) |
| `--curve` | list the divergence curves |
| `--threads N` | the number of threads (default: all the cores) |
| `--step-tolerance X` | how far a time step may be from the usual one, as a fraction of it (default 0.001) |

## The file

Numbers are separated by blanks or tabs. Fortran `E` and `D` exponents (`2.18E-002`, `1.5D-3`) and plain decimals can be mixed. Blank
lines and lines that begin with `#` or `!` are skipped. A number that is missing, malformed, `NaN` or infinite stops the run with the
byte of the file where it is.

- If the clock goes back (a restarted run appended to the same file, as in the sample `History.dat` of `Alex Code`), the later rows
  replace the earlier ones from the time they return to, and the program says that this happened.
- If the time steps are not even, the longest even stretch is analysed, and the program says which.
- A 200 MB file of 3 million rows is read in about 0.3 s.

## What it reports for each signal

1. **Level and time scale.** The mean, the standard deviation, how far the means of the two halves differ, and the time *T* the
   autocorrelation takes to fall to 1/e, with how many such times the record spans. Fewer than about 100 is too short for reliable
   estimates, and the program says so.
2. **Delay vectors.** From the signal *x* it builds vectors (*x*(*t*), *x*(*t* + τ), …, *x*(*t* + (*m* − 1)τ)) with τ = 1.5 *T*
   (Takens' theorem: for large enough *m* they trace the same attractor as the state of the system). The signal is thinned so that τ is
   about 10 samples, and pairs of vectors that are close in time are not compared (a Theiler window).
3. **Correlation dimension.** For each *m* from 1 to 10 it counts the pairs of vectors closer than *r* (Grassberger–Procaccia), finds
   the range of *r* in which the count grows as *r*^D2 with a steady slope, and reports D2 and how much it varied across that range.
   D2 of the system is the value at which D2(*m*) stops growing as *m* grows. If it never does, the signal is noise or the record is too short.
   A record of *N* independent points cannot show a dimension above 2 log₁₀ *N* (Ruelle); the report prints that limit.
4. **False nearest neighbours.** The percentage of nearest neighbours in dimension *m* that are not neighbours in dimension *m* + 1.
   The dimension at which it falls below 5 % is the number of coordinates needed to unfold the orbit.
5. **Largest Lyapunov exponent.** It follows pairs of vectors that start close together and averages the logarithm of their distance
   against time; the slope of the straight part is the exponent (Rosenstein, Kantz). It reports the exponent, the Lyapunov time 1/λ,
   and the part of the curve it fitted. Periodic and quasi-periodic signals give a curve that does not rise, and are reported as 0 (regular).
6. **A spread.** The exponent is found again with the delay a third shorter and a third longer and with one more dimension. **That
   spread, not the ± beside the exponent, is the honest measure of its uncertainty.**
7. **Notes** for anything that weakens the result: a record that is short, a signal that has not settled, a delay that was given.

## How far to trust it

- These are estimates from one recorded signal, not exact values. The largest exponent is good to 10–20 % at best.
- If the answers change with the start time, the run had not settled. A signal that drifts is reported with the advice to start later.
- Only the largest exponent is found, and no Kaplan–Yorke dimension. The full spectrum needs the equations: it is what
  `LyapunovExponent` and `AttractorDim` compute for a system that can be stepped.
- Noise does not saturate D2 and gives no straight part in the divergence curve. If D2 does not saturate and the false neighbours do
  not fall, the program reports no low-dimensional structure and no exponent.

## The ergodic hypothesis, and how to check it

For a chaotic system the average of a smooth function along one orbit equals its average over the attractor with respect to the
system's own invariant measure, for almost every starting point; this is the ergodic hypothesis. Every quantity above is such an
average: the correlation sum is the fraction of pairs of points of the orbit that are closer than *r*, and the exponent is the
average growth of a small separation along the orbit. That is what lets one long recording stand for the system.

It can be tested but not proved. `--windows K` cuts the record into K consecutive windows and also analyses its first 1/K, 2/K, …
parts. If D2 and the exponent agree across the windows and across the growing parts, within the spread printed for each, the answers do
not depend on the length of the interval. If they drift, the record is too short or has not settled, and a longer signal is needed.

```
cmake-build-debug/seriesAnalysis Tests/ODE/History.dat 13000 --windows 4
```

## Why this is not a `TimeSequence`, and what the GPU is for

`LyapunovExponent` and `AttractorDim` step a *perturbed copy* of the state through the dynamics with `nextPoint`. A recording is one
orbit with no dynamics, so it cannot be a `TimeSequence`; the estimators here work from the recording alone.

The signals are two or three numbers per time step. A kernel launch costs microseconds and the arithmetic nanoseconds, so a kernel per
step is limited by the launch, not the arithmetic, and on vectors this small a plain loop on the host is faster. This program is that
loop, written once for the few operations the analysis needs, rather than a host twin of every kernel in `deviceArrays`. The only work
that grows as the square of the length is counting pairs and finding nearest neighbours, and after thinning (`--max-points`) that is a
few seconds on the cores. A GPU would pay for a record of about a million thinned points or more, or for many windows and settings. Then the
right kernels are a pair-distance histogram and a nearest-neighbour search in `float` (the `double` rate of a laptop GPU is 1/64 of
the `float` rate), with the data kept on the device and only the histogram returned. Where the GPU does pay is the exponent of the CFD
solver itself, whose state is the full fields: `LyapunovExponent` on that.

## Checked against

The tests in `Tests/ODE/series/` generate signals whose answers are known and compare: Lorenz (λ = 0.9056, D2 ≈ 2.05), Rössler
(λ = 0.0714, D2 ≈ 2.0), a quasi-periodic signal, a sine (exponent 0) and noise (no saturation, no exponent). On a 600,000-row Lorenz
file in Fortran format the whole program gave D2 = 1.94 and 2.07 and λ = 0.886 and 0.903 for the two signals.

## Where the code is

| Source (`src/ODE/series/`) | Does | Tests (`Tests/ODE/series/`, same subfolders) |
|---|---|---|
| `input/RecordedSeries` | reads the file, restarts, even steps | `RecordedSeriesTest.cpp` |
| `embedding/SignalScales` | mean, deviation, time scale of a signal | `SignalScalesTest.cpp` |
| `embedding/DelayEmbedding` | the delay vectors, the delay, the thinning | `DelayEmbeddingTest.cpp` |
| `estimators/CorrelationDimension` | pair counts, scaling region, D2 and its saturation | `CorrelationDimensionTest.cpp` |
| `estimators/NeighborSearch.h`, `FalseNeighbors` | nearest neighbours, false neighbours | `NeighborSearchTest.cpp`, `FalseNeighborsTest.cpp` |
| `estimators/DivergenceRate` | the divergence curve and the exponent | `DivergenceRateTest.cpp` |
| `analysis/SeriesAnalyzer` | one signal from start to end, with its notes | `SeriesAnalyzerTest.cpp` |
| `analysis/SeriesReport` | the text of the report | `SeriesReportTest.cpp` |
| `cli/SeriesCommandLine`, `main.cpp` | the command line and the windows | `SeriesCommandLineTest.cpp` |
| `util/ParallelFor.h` | chunks of work on threads | `ParallelForTest.cpp` |
| `util/Moments.h`, `util/LeastSquares.h` | mean and deviation, and a straight line through points | used by the files above |

`Tests/common/TestSignals.h` makes the signals with known answers; `Tests/common/SeriesTestSettings.h` holds the quick settings. The Lorenz and Roessler orbits are made in `Tests/common/TestSignals.cpp`, which CMake compiles with strict floating point: a chaotic orbit magnifies rounding, so with fast or fused arithmetic (the Intel compiler's default) it would be another orbit on another computer, and a bound that a test puts on what the analysis finds in it would hold on one and fail on the next.
Run all of them with `bash Tests/run_tests_for.sh src/ODE/series`.
