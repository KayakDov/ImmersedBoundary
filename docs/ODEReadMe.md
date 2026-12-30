# ODE / Lyapunov module — API reference

Covers: `TimeSequence.h`, `ODE.h`, `ODE.cpp`, `Lorenz.cuh`, `Norm.h`,
`LyapunovExponent.h`, `AttractorDim.h`, `PhasePortrait3d.h`, and the tests
in `Tests/ODE/`.

A small set of classes for stepping GPU-resident ODE state forward in time,
estimating the top *n* Lyapunov exponents of the resulting trajectory, and
turning that spectrum into a Kaplan-Yorke attractor dimension. Everything
lives on the GPU; the host only enqueues work and reads the answer back once
at the end.

| Class | Role |
|---|---|
| `TimeSequence<Real>` | Abstract stepping rule, plus `Iterator`s that walk paths through it. |
| `ODE<Real>` | `TimeSequence` with a classical RK4 step; a subclass supplies `dxdt`. |
| `Lorenz<Real>` | Concrete worked example. |
| `Norm<Real>` | How the length of a deviation is measured. |
| `LyapunovExponent<Real>` | Top-*n* Lyapunov exponents by the deviation-vector method. |
| `AttractorDim<Real>` | Kaplan-Yorke dimension from a spectrum. |
| `PhasePortrait<Real>` | VTK window for drawing trajectories. |

## Example

The top three Lorenz exponents:

```cpp
Handles hands(3);
Lorenz<double> lorenz(0.005, hands[0]);

auto buffer = Mat<double>::create(3, LyapunovExponent<double>::bufferColumns(lorenz, 3), hands[0]);
auto singletons = Vec<double>::create(LyapunovExponent<double>::numSingletons(3), hands[0]);
LyapunovExponent<double> lyapunov(lorenz, buffer, singletons, hands);

auto start = Vec<double>::create(3, hands[0]);
double hostStart[3] = {1, 1, 1};
start.set(hostStart, hands[0]);

std::vector<double> exponents = lyapunov.compute(start, 2500, 20, 1e-8, 0.005);
// approximately {0.9056, 0, -14.57}
```

---

## `TimeSequence<Real>` — `TimeSequence.h`

A stepping rule for a system whose state lives on the GPU. The sequence
holds no path and no scratch memory of its own, so any number of paths can
walk the same system at the same time.

Anything a step needs besides the state (RK4's stage vectors, for example)
is supplied by the caller as `scratch`. `scratchColumns()` says how many
state-length columns one path needs.

```cpp
virtual size_t scratchColumns() const;                       // default 0

virtual void nextPoint(const Vec<Real>& currentPoint, Vec<Real> nextPoint,
                       Handle& hand, Mat<Real> scratch) const = 0;

virtual void advancePoint(Vec<Real> point, size_t steps,
                          Handle& hand, Mat<Real> scratch) const;   // default: nextPoint, steps times

Iterator iterator(Vec<Real> startingPoint, Handle& hand, Mat<Real> scratch) const;

void trajectory(Mat<Real>& points, Handle& hand, Mat<Real> scratch) const;
void pointAt(size_t t, const Vec<Real>& initialPoint, Vec<Real> result,
             Handle& hand, Mat<Real> scratch) const;
```

- **`scratchColumns`** — how many state-length scratch columns one path
  needs. Zero unless a subclass says otherwise.
- **`nextPoint`** — pure virtual. Computes one successor state.
  `currentPoint` and `nextPoint` have equal length and **may be the same
  storage**: `Iterator` steps in place, so every implementation must
  support that. Nothing is synchronized.
- **`advancePoint`** — advances `point` by `steps` steps, in place: `steps`
  calls of `nextPoint`, unless a sequence does better. A sequence whose step
  begins by putting the state into a solver and ends by taking it out, as the
  CFD solver's does, overrides it to do that once for all the steps and
  leaves the same point. `Iterator::advance` calls it.
- **`iterator`** — starts a path at `startingPoint`, advanced in place (the
  caller loses the original contents).
- **`trajectory`** — fills `points` column by column. Column 0 is the
  starting state and is preserved; each later column is the successor of the
  one before it.
- **`pointAt`** — the state after `t` steps, written to `result`, without
  keeping the intermediate states. `initialPoint` is preserved.

### `TimeSequence<Real>::Iterator`

One path through a sequence.

```cpp
void next();                  // one step, through nextPoint
void advance(size_t steps);   // several steps, through advancePoint
Vec<Real> point() const;      // current state, a view of the path's storage
Handle& handle() const;
```

Stepping is in place, so `point()` always refers to the same storage and
holds the latest state. Work is enqueued, not synchronized. Copying an
`Iterator` copies the references, not the path.

### Constrained systems

```cpp
protected:
    virtual void projection(Vec<Real>& v, Handle& hand) const;   // default: no-op
```

A derived class representing a constrained system (more coordinates than
true degrees of freedom, such as a divergence-free velocity field)
overrides `projection` to remove whatever part of `v` would violate the
constraint. `LyapunovExponent` calls it when it places the perturbed
points; an unconstrained system such as `Lorenz` never touches it.

---

## `ODE<Real>` — `ODE.h` / `ODE.cpp`

Extends `TimeSequence<Real>` with a classical 4-stage Runge-Kutta (RK4)
step for systems of the form dx/dt = f(t, x).

```cpp
ODE(Real stepSizeScalar, Handle& hand);

virtual void dxdt(Real t, const Vec<Real>& x, Vec<Real> dst, Vec<Real> addToX,
                  const Singleton<Real> scalarForAddToX, Handle& hand) const = 0;

void rungeKutta4(Real t, const Vec<Real>& x, Vec<Real> dst, Mat<Real> scratch, Handle& hand) const;
size_t scratchColumns() const override;                      // 3
void nextPoint(...) const override;                          // calls rungeKutta4
```

- **Constructor** — creates and uploads the four read-only step-size
  constants, and returns with them ready. `hand` is used only for that and
  is not stored. An `ODE` owns nothing that a step writes to, so it can be
  shared freely between paths.
- **`dxdt`** — pure virtual, the only thing a concrete subclass must
  supply. Computes `dst = f(x + scalarForAddToX * addToX)`. `x`, `addToX`
  and `dst` have the same length and do not overlap.
- **`rungeKutta4`** — the integrator. Four `dxdt` evaluations combined with
  weights 1/6, 1/3, 1/3, 1/6. `scratch` is exactly three columns, each as
  long as the state, overwritten by the call. **`x` and `dst` may alias**,
  whatever `dxdt` does: every `dxdt` call writes into `scratch`, never into
  `x` or `dst`, and the final combination is elementwise.
- **`scratchColumns`** — 3 (the running sum and two slopes).

---

## `Lorenz<Real>` — `Lorenz.cuh`

The classic chaotic Lorenz system, σ=10, ρ=28, β=8/3, whose largest
Lyapunov exponent is about 0.9056.

```cpp
explicit Lorenz(Real stepSize, Handle& handle);   // handle is used only during construction
```

The state always has length 3 (x, y, z), and `dxdt` computes

```
dx/dt = 10·(y − x)
dy/dt = x·(28 − z) − y
dz/dt = x·y − (8/3)·z
```

There is no explicit time dependence (`t` is unused), and no projection:
the system is unconstrained.

---

## `Norm<Real>` — `Norm.h`

How the length of a deviation vector is measured when working out how fast
it grew.

```cpp
virtual void measure(const Vec<Real>& src, Singleton<Real> result, Handle& handle) const;
const Norm<Real>& euclideanNorm<Real>();
```

| Class | Measures |
|---|---|
| `Norm` (via `euclideanNorm`) | The Euclidean norm over every entry: pass `euclideanNorm<Real>()` for it. |
| `Norm1d(dim)` | The absolute value of one entry. |
| `NormRows(first, count)` | The Euclidean norm over `count` consecutive entries starting at `first`. |

A norm only decides how growth is *measured*. Gram-Schmidt and the reset of
the perturbed points stay Euclidean. A pseudo-norm (one that ignores some
entries) must never measure a deviation as zero length.

---

## `LyapunovExponent<Real>` — `LyapunovExponent.h`

Estimates the *n* largest Lyapunov exponents of a `TimeSequence` with the
deviation-vector method, orthonormalizing the deviations by Gram-Schmidt
after every interval (Hartl, *Lyapunov exponents in constrained and
unconstrained ordinary differential equations*, 2003, Sec. II B 4).

Each interval advances a reference path from the state `x` and *n*
deviated paths from the points `y_i = x + ε q_i`, then orthonormalizes the
deviations `v_i = y_i − x`. The length of `v_i` just before it is
normalized is how far the *i*-th axis stretched, and the sum of
`ln(length / ε)` over the intervals, divided by the elapsed time, is the
*i*-th exponent. Each `y_i` is then reset to `x + ε q_i`. Column 0 is only
rescaled, so it follows the fastest-growing direction and gives the largest
exponent.

Nothing is allocated here. The caller supplies the workspace.

```cpp
static size_t bufferColumns(const TimeSequence<Real>& sequence, size_t numExponents);
static size_t numSingletons(size_t numExponents);

LyapunovExponent(TimeSequence<Real>& sequence, Mat<Real> buffer,
                 Vec<Real> singletons, Handles& hands);

std::vector<Real> compute(const Vec<Real>& initialPoint, size_t numIntervals,
                          size_t stepsPerInterval, Real epsilon,
                          Real dt, size_t warmupSteps,
                          const Norm<Real>& norm) const;
```

- **`bufferColumns`** — the number of columns `buffer` must have. One for
  `x`, *n* for the points `y_i`, then a shared region wide enough for
  either the *n* deviations or the stepping scratch of every path.
- **`numSingletons`** — `5n + 2` scalars: *n* Gram-Schmidt lengths, *n*
  measurements under the norm, *n* start lengths, *n* growth ratios, *n*
  running products, ε, and 1/T. This is also how the class knows *n*.
- **Constructor** — `sequence` is stored by reference. `buffer` has
  `bufferColumns()` columns, each as long as one state vector. `singletons`
  has `numSingletons(n)` entries. `hands` has exactly *n* handles, one per
  exponent. Throws `std::invalid_argument` if any of those counts is wrong.
  `sequence`, `buffer`, `singletons` and `hands` must all outlive the
  object. The row count of `buffer` can't be checked against the state
  length, so that stays on the caller.
- **`compute`** — starts the reference path at `initialPoint`, advances it
  `warmupSteps` steps (not counted toward the elapsed time), draws random
  deviations, orthonormalizes them, and runs `numIntervals` intervals of
  `stepsPerInterval` steps. `dt` is the integration step size; it only
  converts steps to physical time (give 1 for a discrete map). `warmupSteps`
  is 0 when no warm-up is wanted, and `norm` is `euclideanNorm<Real>()` for
  the plain Euclidean length. None of these has a default value. Returns the
  *n* exponents, largest first. Blocks until the work is done. The starting
  deviations are random but seeded by the exponent's index, so a run is
  reproducible. Throws `std::invalid_argument` for zero intervals or steps,
  and `std::runtime_error` if an exponent is not finite (the usual cause is
  a norm that measured a deviation as zero length).

### Ending early when the estimates settle

`measure` does what `compute` does, and says more about what it found. It takes a
`const SettlingRule*`, which is null to take every interval, and an observer, which is null
to tell nothing, and returns a `LyapunovEstimate<Real>`: the exponents, how many intervals
were taken, and, if there was a rule, for each exponent by how much its latest estimates
differ (`spread`) and whether they differ by less than the tolerance (`settled`).

```cpp
struct SettlingRule { size_t everyIntervals; size_t estimatesCompared; double tolerance; };

LyapunovEstimate<Real> measure(const Vec<Real>& initialPoint, size_t numIntervals,
                               size_t stepsPerInterval, Real epsilon, Real dt, size_t warmupSteps,
                               const Norm<Real>& norm, const LyapunovObserver<Real>* observer,
                               const SettlingRule* rule) const;
```

After every `everyIntervals` intervals the exponents that the intervals done give are read
(which makes the host wait for the GPUs) and kept, and the latest `estimatesCompared` of them are
compared. The measurement ends at the first look at which, for every exponent, the largest of
those estimates less the smallest is below `tolerance` (in the units of the exponents). So
`numIntervals` is then the most that it takes, and the earliest that it can end is after
`everyIntervals * estimatesCompared` intervals: a rule that needs more than `numIntervals` is
refused with `std::invalid_argument` before the warm-up begins. The class that keeps the estimates
is `SettledEstimates<Real>` in `SettledEstimates.h`, which needs no GPU.

The running products on the device fold in 1/T with T the time of all `numIntervals`, so an
estimate after fewer intervals is the logarithm of the product times `numIntervals / intervalsDone`.
In single precision each interval rounds twice, which puts about `5e-8 * numIntervals / sqrt(intervalsDone)`
of noise on an estimate, per unit of time: keep the tolerance well above it.

A cumulative average changes by less and less whether or not it has reached its value, and a flow
that stays in one part of its attractor looks settled for as long as it stays. For a flow whose
growth rates vary without a memory, the error of the last estimate is larger than the spread of the
latest ones by about `sqrt(intervalsDone / intervalsSpannedByTheWindow)`, so let the estimates that
are compared span a good part of the run.

### Choice of norm

Gram-Schmidt and the reset are always Euclidean, so every perturbation is
exactly ε long whatever the norm. A pseudo-norm *N* gives the reset
perturbation a length of its own, `ε N(q_i)`, so growth is measured against
that rather than against ε: the ratio is `ln(r_i N(q_i') / (ε N(q_i)))`,
where `r_i` is the Euclidean length Gram-Schmidt reports and `q_i'` the new
direction. Over a run the `N(q)` terms cancel in pairs, so the exponents
agree with the Euclidean ones up to the first and last terms. The Euclidean
norm takes the same path, where `N(q) = 1`.

### Why the answer stays on the device

Each interval's growth ratio is raised to the power 1/T (T is the total
elapsed time) and multiplied into a running product, all on the GPU. The
raw ratios do not fit in a double over a long run: Lorenz's third axis
shrinks by about e^-1.46 every interval of 0.1, and its product would
underflow to zero within a few hundred intervals. Raised to 1/T each ratio
stays near 1, the product ends at exp(λ_i), and the host reads it once and
takes the logarithm.

### Gram-Schmidt

The orthonormalization is `Mat::gramSchmidt(dst, lengths, inverseLengths, hands)`,
modified Gram-Schmidt with one column per handle. `lengths[i]` receives the
length column *i* had just before it was normalized, and `inverseLengths[i]`
its reciprocal. A zero-length column gives an infinite inverse, which is
what the "not finite" error above is reporting.

---

## `AttractorDim<Real>` — `AttractorDim.h`

The Kaplan-Yorke dimension

    D_KY = k + (λ_0 + … + λ_{k-1}) / |λ_k|

where *k* is the largest count of exponents whose sum is still non-negative.
It is 0 if the largest exponent is negative, and saturates at *n* if the
whole sum stays non-negative.

```cpp
static Real kaplanYorke(std::vector<Real> exponents);       // sorts them first

explicit AttractorDim(const LyapunovExponent<Real>& lyapunov);
Real compute(const Vec<Real>& initialPoint, size_t numIntervals, size_t stepsPerInterval,
             Real epsilon, Real dt, size_t warmupSteps,
             const Norm<Real>& norm) const;
```

`compute` runs `lyapunov.compute(...)` with the same arguments and applies
`kaplanYorke` to the result. `kaplanYorke` needs no GPU. For Lorenz,
(0.9056, 0, −14.5723) gives about 2.0621.

---

## `PhasePortrait<Real>` — `PhasePortrait3d.h`

Owns a VTK window for drawing one or more three-dimensional trajectories.

```cpp
explicit PhasePortrait(const char* title, double closeAfterSeconds);

void draw(const Mat<Real>& points, Handle& handle, XYZ<double> RGB);
void draw(const std::vector<Real>& xyz, XYZ<double> RGB);

void show();    // blocking
void clear();
```

- **`draw` (matrix)** — plots a trajectory already on the GPU (three rows,
  one point per column) with one bulk transfer. The matrix may be reused
  afterwards; VTK keeps its own copy. `handle` is the stream the
  trajectory is ready on.
- **`draw` (host vector)** — plots coordinates already on the host, as x, y,
  z of the first point, then of the second, and so on. Makes no CUDA
  call.
- **`show`** — starts the interaction loop and blocks until the window is
  closed by hand, or until `closeAfterSeconds` has passed if the
  constructor was given a positive value.
- **`clear`** — removes every curve without closing the window.

No argument has a default value. `closeAfterSeconds` is negative to keep the window open until it
is closed by hand; zero is refused. Both `draw` overloads refuse a curve of fewer than two points.
All methods must be called from the same GUI thread.

---

## Tests — `Tests/ODE/`

`LyapunovExponentTest.cu` holds the Lyapunov tests, `AttractorDimTest.cu` the attractor-dimension tests,
`NormTest.cu` the tests of the norms, `TimeSequenceTest.cu` the tests of how a path advances (`nextPoint` for every step, or `advancePoint` where a sequence does better), and
`PhasePortrait3dTest.cu` the portrait test, the only one that needs VTK. Run them with
`bash Tests/run_tests_for.sh src/ODE`.

| Test | What it checks |
|---|---|
| `ODETrajectory.CreatesLorenzCurve` | Smoke test: builds two Lorenz trajectories from nearby starts and draws them. |
| `ODELyapunov.ComputesLorenzLargestExponent` | λ₁ ≈ 0.9056 for a single exponent, under the Euclidean norm and under `Norm1d(0)`; 2500 intervals of 20 steps, h = 0.005, tolerance 0.08. |
| `ODELyapunov.ComputesLorenzTopThreeExponents` | The top three exponents: λ₁ ≈ 0.9056, λ₂ ≈ 0, descending order, and a sum equal to the trace of the Jacobian, −(σ + 1 + β) = −41/3. |
| `ODELyapunov.ComputesLorenzTopThreeExponentsUnderPseudoNorms` | The same, measuring growth with `Norm1d(0)` and `NormRows(0, 2)`; the trace check is loosened to 0.05. |
| `ODELyapunov.AMeasurementWithoutARuleTakesEveryIntervalAndSaysNothingOfSettling` | `measure` without a rule takes every interval and has no spreads or verdicts. |
| `ODELyapunov.ARuleThatFindsTheEstimatesSettledEndsTheMeasurementAtTheFirstLookThatDoes` | A rule that is met at its first full window ends the measurement there, with every exponent settled. |
| `ODELyapunov.TheExponentsOfAMeasurementThatEndedEarlyAreThoseOfAMeasurementThatLong` | The exponents of a measurement that ended early are those of a measurement of that many intervals. |
| `ODELyapunov.ARuleWhoseToleranceIsNeverMetTakesEveryIntervalAndSaysThatNoExponentSettled` | A tolerance that is never met takes every interval and flags every exponent. |
| `ODELyapunov.ARuleThatCannotSettleInTheIntervalsAskedForIsRefusedBeforeTheWarmUpBegins` | A rule that needs more intervals than are asked for is refused before anything is run. |
| `ODELyapunov.AnObserverIsToldOnlyUntilTheMeasurementEndsEarlyAndARuleThatNeedsEveryIntervalIsAllowed` | The observer is told up to the interval at which the measurement ended; a rule that needs all the intervals is allowed. |
| `ODESettledEstimates.*` | The 17 tests of `SettledEstimates`: rule validation, the window, strict "<", every number settling, spreads. No GPU. |
| `ODENorm.TheEuclideanNormIsTheLengthOfTheWholeVector` | `euclideanNorm` of (3, 4, 12) is 13. |
| `ODENorm.OneEntryIsMeasuredByItsAbsoluteValue` | `Norm1d(i)` of (−3, 4, −12) is 3, 4 and 12 for i = 0, 1, 2. |
| `ODENorm.OneEntryInSinglePrecisionIsMeasuredToo` | `Norm1d(1)` of (1, −2.5, 3) in `float` is 2.5. |
| `ODENorm.AWindowOfRowsIsMeasuredByItsEuclideanLength` | `NormRows(1, 2)` of (100, 3, 4, 100) is 5. |
| `ODENorm.AWindowOfOneRowIsMeasuredLikeThatRowAlone` | `NormRows(1, 1)` and `Norm1d(1)` of (100, −7, 100) agree. |
| `AttractorDimension.KaplanYorkeFromKnownSpectra` | `kaplanYorke` against spectra with known answers. No GPU. |
| `ODELyapunov.ComputesLorenzAttractorDimension` | `AttractorDim::compute` for Lorenz is about 2.06, within 0.05. |
| `ODELyapunov.DISABLED_ConvergenceStudy` | CSV tables of how the estimate converges with the time step, the number of intervals, and the starting point. |
| `ODELyapunov.DISABLED_ConvergenceSurface` | A 15×15 grid of error against (intervals, steps per interval). About three hours. |

The two disabled tests print a lot and are skipped by default. Run them
with

```
--gtest_also_run_disabled_tests --gtest_filter=ODELyapunov.DISABLED_ConvergenceStudy
```

### Showing the portrait

`ODETrajectory.CreatesLorenzCurve` opens the window only when the
environment variable `SHOW_LORENZ_PORTRAIT` is `1`. CMake sets it from its
`SHOW_LORENZ_PORTRAIT` option when the tests are run through `ctest`. A raw
binary run, or most IDE run configurations, leaves it unset and the window
is skipped.

The window opens in a separate process, started after both curves have been
computed and copied to the host, so the remaining tests keep running while
it is open. It closes itself after `LORENZ_WINDOW_SECONDS` seconds (CMake
sets it; 1 if unset), or stays open until closed by hand if that value is
negative. Where `fork` is unavailable the window opens in the test process
and blocks until it is closed.
