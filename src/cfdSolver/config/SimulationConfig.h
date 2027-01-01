/**
 * @file SimulationConfig.h
 * @ingroup cfd_solver
 * @brief The run's configuration, read from one JSON file.
 *
 * Replaces Conv.dat and the constants the original had compiled in. Member comments name the
 * original's variable. Three conventions differ from Conv.dat: boundary kinds are names, not 0/1;
 * switches the original inverted (Icheck, I_Fourier, Istat) are true when the feature is on; and
 * Iprint's sign, which meant "restart", is the separate restartFile.
 *
 * Every default is what the original did. A setting that Conv.dat holds has the value of the Conv.dat
 * the original ships with; a setting for something the original does without being asked (writing
 * Conv.ddd, printing the mesh tables) is on, and a setting for something its source has commented
 * out or never uses is off. The test AlexDefaultsTest in SimulationConfigSchemaAlexDefaultsTest.cpp states each default
 * beside the line of the original's source that decides it.
 *
 * The JSON file is the only interface the person who runs the solver has to it, so every setting
 * lives in one table (SimulationConfigSchema.h) that carries its name, the original's variable,
 * its range and its documentation. The loader, the error messages,
 * the generated reference manual and the annotated example file all come from that table.
 */

#ifndef CFDSOLVER_SIMULATIONCONFIG_H
#define CFDSOLVER_SIMULATIONCONFIG_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/cfdSolver/fields/BoundaryConditions.cuh"
#include "StartingValue.h"
#include "Sweep.h"


/// @brief Which file layout a restart file has.
enum class RestartFormat {
    DetectFromFile, ///< Look at the file to tell which of the two it is.
    Cfdc,           ///< This program's own checkpoint: a header, then raw arrays.
    AlexConvDdd     ///< The original's Conv.ddd: ten Fortran unformatted records and the clock.
};

/// @brief The floating-point type a run computes with.
enum class Precision {
    Double, ///< 64-bit numbers, which the original uses throughout.
    Single  ///< 32-bit numbers: about half the memory, and faster on GPUs that do 64-bit arithmetic slowly.
};

/// @return The word that a report uses for the precision: "double" or "single".
inline const char* precisionName(Precision precision) { return precision == Precision::Single ? "single" : "double"; }

/// @brief What the program does with a configuration file: program.what_to_do_with_this_file.
enum class WhatToDo {
    Run,             ///< Runs the simulation that the file describes; a file that gives the settings of lyapunov_exponents measures the Lyapunov exponents of that flow instead, and writes a file only if lyapunovProgressEvery asks for one.
    CheckSettings,   ///< Reads the file and lists every setting; if the file has no mistake, also says what the run needs, and times a few steps on this computer to say how long the run will take. Runs nothing and writes nothing.
    FindLargestGrid  ///< Says the largest grid that this computer's GPUs hold at this file's precision; runs nothing.
};

/// @brief How a GPU gets at the fields that another GPU holds.
enum class FieldSharing {
    Automatic, ///< Read the other GPU's memory directly where the GPUs allow it, and copy the fields over where they do not.
    Direct,    ///< Always read the other GPU's memory directly; a run on GPUs that cannot stops with an error before it starts.
    Copy       ///< Always copy the fields a GPU needs from the other GPU into its own memory first; works on every machine, takes more memory.
};

/**
 * @param sharing The setting that says how GPUs get at each other's fields.
 * @param gpusCanReadEachOther Whether every GPU that holds a field can read the memory of every other, which only the hardware tells.
 * @return Whether the fields are copied between GPUs: when the setting asks for copies, or leaves it to the hardware and the hardware cannot.
 */
inline bool copiesFields(FieldSharing sharing, bool gpusCanReadEachOther) {
    return sharing == FieldSharing::Copy || (sharing == FieldSharing::Automatic && !gpusCanReadEachOther);
}

/**
 * @ingroup cfd_solver
 * @brief Where and how one field is solved.
 */
struct FieldGpuConfig {
    int device = 0;                 ///< GPU index, numbered as nvidia-smi does.
    bool useThomasAlgorithm = true; ///< Thomas algorithm along y, in place of a full 3D eigendecomposition.
};

/// @brief The most extra history probes a run can have. Each keeps a file open for the whole run, and an operating system allows a program only so many open files, often about a thousand.
constexpr size_t kMaxExtraHistoryProbes = 100;

/// @brief The dotted name of the setting that lists the GPUs that the program uses, for runs at the same time or for the engines of one measurement, as the messages that name it write it.
constexpr const char* kUseGpusSetting = "program.use_gpus";

/// @brief What SimulationConfig::checkpointEvery holds when the file says false: no step is a multiple of it, so only the checkpoint at the end of the run is written.
constexpr int kNoCheckpointsWhileRunning = std::numeric_limits<int>::max();

/**
 * @ingroup cfd_solver
 * @brief What a measurement of the Lyapunov exponents is asked to do: the settings of lyapunov_exponents. Every member is absent until the file gives it, because how long a
 * measurement must be, and how small its perturbations, depend on the flow, and only the person who asks knows. The list of engines and the steps in single precision are the exceptions
 * that ask nothing: the list says where the measurement is done, and a file that leaves it out is measured by one solver, on the GPU that the gpu settings name; the steps say how the
 * warm-up is taken, and a file that leaves them out takes every step in the precision of the run; the two settings that say how estimates are compared, with
 * numerics.stop_early_when_largest_residual_is_below, say whether the measurement may end before its last interval, and a file that leaves them out takes every interval. How many
 * intervals there are is not here: it is numerics.total_time over the time of an interval (SimulationConfig::lyapunovIntervals()).
 */
struct LyapunovSettings {
    std::optional<int> numExponents;     ///< How many of the largest exponents to find.
    std::optional<int> stepsPerInterval; ///< Time steps of the configuration in one interval; each interval ends with the orthonormalization of the perturbations.
    std::optional<double> epsilon;       ///< The length of each perturbation in the Euclidean norm over every number of the state.
    std::optional<int> warmupSteps;      ///< Steps that the unperturbed path takes first, to reach the part of the flow the exponents are wanted for; their time is not measured.

    /// The GPU of each engine, where an engine is a complete solver with every field on its GPU, and the engines take the paths of the measurement between them; absent for one solver, on the GPU that the gpu settings name.
    std::optional<std::vector<int>> gpuOfEachEngine;

    /// Of the warm-up steps, how many are taken first in single precision, which is faster, before the rest of them and the measurement are taken in the precision of the run, which must be double; 0 takes none, which the file writes as false or 0.
    int singlePrecisionWarmupSteps = 0;

    /// The intervals between the estimates that are kept and compared; 0 when estimates are not compared, which the file writes as false or 0.
    int settleEveryIntervals = 0;

    /// How many of the latest estimates are compared; 0 when estimates are not compared, which the file writes as false or 0.
    int settleEstimatesCompared = 0;

    /// @return Whether the file gives both settings that say how estimates are compared, how often one is kept and how many are compared. They end a measurement early only with the number that says how little the estimates
    /// must differ by, which is numerics.stop_early_when_largest_residual_is_below (SimulationConfig::comparesEstimates()).
    bool givesHowToCompare() const { return settleEveryIntervals > 0 && settleEstimatesCompared > 0; }

    /// @return Whether the file gives either of the two settings that say how estimates are compared, which it must then give both of.
    bool givesSomeOfHowToCompare() const { return settleEveryIntervals > 0 || settleEstimatesCompared > 0; }

    /// @return Whether the file gives every setting, which a measurement needs.
    bool isComplete() const { return numExponents.has_value() && stepsPerInterval.has_value() && epsilon.has_value() && warmupSteps.has_value(); }

    /// @return Whether the file gives any setting: a file that gives some and not all of them is refused, so for a configuration that was loaded this is whether it measures the exponents.
    bool isAsked() const { return numExponents.has_value() || stepsPerInterval.has_value() || epsilon.has_value() || warmupSteps.has_value(); }

    /// @return How many solvers take the paths of the measurement: as many as the file lists, or one.
    size_t engines() const { return gpuOfEachEngine ? gpuOfEachEngine->size() : 1; }
};

/**
 * @ingroup cfd_solver
 * @brief Every setting of a run.
 */
struct SimulationConfig {
    WhatToDo whatToDo = WhatToDo::Run; ///< What the program does with the file; not in the original, which only ran. Only carryOutWhatTheFileSays() reads it: runSimulation() runs whatever it holds.
    LyapunovSettings lyapunov;         ///< What a measurement of the Lyapunov exponents measures; a configuration that gives every one of them is one that measures, whatever whatToDo says to do with it.
    int numberOfRuns = 1;              ///< How many runs, or measurements of the exponents, "run" makes at each point of the sweep, and that "check_settings" and the reports count: the number in brackets after program.what_to_do_with_this_file, as in run(8); not in the original.
    int runNumber = 1;                 ///< Which of the numberOfRuns runs at its point this is, counting from 1: the number that its seed is drawn from. Not a setting of the file: the program sets it on the copy of the configuration that each run gets.

    /// The GPU of each run that is made at the same time as the others: each GPU listed makes one run at a time, and takes the next run that has not begun when it has finished one. Absent for runs one after the other,
    /// each with the fields where the gpu settings put them. A GPU may be listed twice. This is program.use_gpus for a file that makes several runs; for one measurement of the exponents the loader moves the list to
    /// lyapunov.gpuOfEachEngine. Not in the original.
    std::optional<std::vector<int>> gpuOfEachRunAtTheSameTime;

    /// The constants of the physics that the file gives as a range, looped over: every point of the loops gets numberOfRuns runs. Each such constant holds the first value of its range here; the run of a point gets the values of its point.
    Sweep sweep;
    int sweepPoint = 1; ///< Which point of the sweep this run is at, counting from 1. Not a setting of the file: the program sets it, with the constants of the point, on the copy of the configuration that each run gets.

    XYZ<int> gridIntervals = XYZ<int>::fill(0); ///< Nx, Ny, Nz: grid intervals along x, y, z.

    double aspectRatio = 1.0; ///< AspRa: the cavity's x extent over its height.
    double widthRatio = 1.0;  ///< WidRa: the cavity's y extent over its height.
    double grashof = 0.0;     ///< Gr.
    double prandtl = 0.0;     ///< Prandtl.
    double hartmann = 0.0;    ///< Hartmann.

    /// ConvMain_3D_Q2D.f90 line 76, commented out in the original: DGr = DGr / Hartmann.
    bool divideGravitationalScaleByHartmann = false;

    /// ItMax of the original's Conv.dat has no member: the original reads it and never uses it, so a run ends at the end time or when the residuals are small.
    double epsConvergence = 1e-6; ///< EpsCnv: the run stops once every residual is below it; 0 never stops it, which the file writes as false or 0.
    double timeStep = 1e-4;       ///< Htime.
    double runDuration = 0.1;     ///< Time: the simulated time this run adds, numerics.total_time.
    double startUpTimeStep = 0.0; ///< numerics.start_up_time_step_size: the time step of the start-up, the first stretch of a fresh run; 0 for no start-up, which the file writes as false or 0. Not in the original.
    double startUpDuration = 0.0; ///< numerics.start_up_total_time: the simulated time of the start-up, which runDuration and the warm-up of a measurement do not count; 0 for none. Not in the original.
    int printEvery = 1000;        ///< Iterations between progress reports; Iprint's magnitude.
    Precision precision = Precision::Double; ///< The number type of the run. The original has only double precision.

    /// The original's commented-out `max(RDP, RNSx, RNSy, RNSz, RTmpr)` in Solution_time_Q2D.f90.
    bool includePressureCorrectionInConvergence = false;

    bool runConservationChecks = false;    ///< Icheck: print the conservation checks of check_3D.f90; the file gives this and conservationCheckEvery as one setting, false or the number of steps.
    int conservationCheckEvery = 1;        ///< Steps between checks; the original checks every step.

    bool temperatureStationary = false; ///< Istat: drops the temperature's time derivative.
    WallBoundaries temperatureBoundaries = WallBoundaries::fill(BoundaryKind::Dirichlet); ///< EVD_BCx, EVD_BCy, EVD_BCz (the original has one kind per axis; here each wall has its own).
    WallBoundaries potentialBoundaries = WallBoundaries::fill(BoundaryKind::Neumann);     ///< EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z (one kind per axis in the original; here each wall has its own).

    /// What a fresh start gives each field: by default the constants init_3D.f90 writes, and each may instead name a text file that gives every cell its own value, or be drawn at random.
    StartingValue initialTemperature{1e-6}; ///< The temperature's deviation from the conduction profile.
    XYZ<StartingValue> initialVelocity{StartingValue{10e-6}, StartingValue{1e-6}, StartingValue{1e-6}}; ///< init_3D.f90 writes 10.D-06, 1.D-06 and 1.D-06.
    StartingValue initialPressure{1e-6};
    std::optional<int> initialRandomSeed; ///< The seed that the random starting values are drawn from; required, and so not given a default, when any of them is random. Not in the original.

    bool timeAveragingEnabled = false; ///< I_Fourier: accumulate time averages and Fourier modes.

    /// Omega(1) to Omega(N_Fourier). The Conv.dat the original ships with has N_Fourier = 1 and Omega1 = 1.17114, so it reads that one frequency (its Omega2 line, 3.32, is beyond N_Fourier and never read). May be empty.
    std::vector<double> fourierFrequencies{1.17114};

    /// Where each field lives and how it is solved. The placement is the one measured fastest on two GPUs, and the one that gives them the same memory:
    /// velocity.x, velocity.z and electric_potential on GPU 0; temperature, velocity.y and pressure on GPU 1. A run on one GPU puts every field on GPU 0.
    FieldGpuConfig gpuTemperature{1, true};
    XYZ<FieldGpuConfig> gpuVelocity{FieldGpuConfig{0, true}, FieldGpuConfig{1, true}, FieldGpuConfig{0, true}}; ///< The three velocity components.
    FieldGpuConfig gpuPressure{1, false};
    FieldGpuConfig gpuPotential{0, false};
    FieldSharing fieldSharing = FieldSharing::Automatic; ///< How a GPU gets at the fields that another GPU holds; matters only when the fields are on more than one GPU.

    double meshStretchingFactor = 10.0; ///< Strength of the tanh clustering towards the walls, on every axis that has no value of its own.
    XYZ<std::optional<double>> meshStretchingFactorByAxis{std::nullopt, std::nullopt, std::nullopt}; ///< delta_x, delta_y, delta_z of MeshStretch.f90, where set.
    bool meshTanhClusteringEnabled = true;  ///< The tanh line of MeshStretch.f90, which the original leaves active.
    bool meshSineDistortionEnabled = false; ///< The commented `X = X - a * Sin(2 Pi X)` lines of MeshStretch.f90.
    XYZ<double> meshSineAmplitude = XYZ<double>::fill(0.12); ///< a, b, c of MeshStretch.f90.
    XYZ<int> meshSineWaves = XYZ<int>::fill(1); ///< Whole waves of the sine law along each axis; the original's commented `Sin(2 Pi X)` has one.
    std::optional<std::string> meshGridLinesFile; ///< A file of grid line positions that replaces every law above; absent to use the laws. Not in the original.

    /// Where History.dat samples the flow: i_x_write, j_y_write and k_z_write of Solution_time_Q2D.f90. An absent coordinate is the middle cell, (N+2)/2, as the original picks.
    XYZ<std::optional<double>> historyProbePosition{0.05, std::nullopt, std::nullopt};

    /// Further probes, each with a History file of its own: extra probe k is at entry k of each of the three lists. An empty list puts every extra probe at the middle cell along its axis; the lists that are not empty are as long as each other (crossCheck() requires it). Not in the original, which has the one probe above.
    XYZ<std::vector<double>> extraHistoryProbePositions{std::vector<double>{}, std::vector<double>{}, std::vector<double>{}};

    std::optional<std::string> restartFile; ///< Restart file to resume from; absent for a fresh start. Negative Iprint of Conv.dat, with Conv.ddd.
    RestartFormat restartFormat = RestartFormat::DetectFromFile; ///< Layout of restartFile.
    bool restartResetClock = false;         ///< The commented `Tstart = 0.d0` of init_3D.f90: resume with the clock at zero.
    bool interpolateRestartOntoThisGrid = false; ///< Accept a restartFile written for another grid and interpolate it onto this one, as Mesh_Intrp.f90 does.
    int checkpointEvery = 1000;             ///< Iterations between checkpoints; the original's Iprint, for Conv.ddd. kNoCheckpointsWhileRunning, which the file writes as false or 0, leaves only the checkpoint at the end.
    bool alsoWriteConvDdd = true;           ///< Write the original's Conv.ddd beside checkpoint.cfdc, at the same moments. On, as the original's Outp does it every Iprint steps and at the end.

    /// The folder the run writes its files into. It is not a setting of the file: the program makes the run's folder, output_1, output_2 and so on, and puts its name here; a run
    /// that something else starts, such as a test, names its own folder. The folder is made if it is missing. For a configuration that is only being checked it is the folder
    /// that the run's own folder would be made in, which is where the free disk space is measured.
    std::string outputDirectory = ".";
    bool writeSerieAndHistory = true; ///< Serie.dat and History.dat; costs two reductions and two probes per iteration. The file gives this and serieEvery as one setting, false or the number of steps.
    int serieEvery = 1;               ///< Steps between lines of Serie.dat and History.dat: the original's Nwrite, whose guard it comments out.
    bool writeFieldSnapshots = false; ///< Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat at the end of the run.
    int snapshotEvery = 0;            ///< The same six files, written into a folder of their own after every step whose number is a multiple of this; 0 writes none, which the file writes as false or 0. Not in the original.
    bool writeSteadyStateDdd = false; ///< The commented `Write (4)` lines of ConvMain_3D_Q2D.f90: SteadyState.ddd.
    bool writePressureAverage = false; ///< The commented Pres_av.dat write of Plot_Amplitude.
    bool writeCpuTime = false;         ///< Cpu.dat, which the original opens and never writes: the integration's wall-clock seconds. The "Time integration lasted" line goes to the screen whatever this says, as in the original.
    bool addConductionProfileToYAverage = false; ///< The commented Teta lines of Yaverage.f90.
    bool printInitialDiagnostics = true; ///< The "Initial: Nu= Ekin=" line of Solution_time_Q2D.f90, which the original prints on the screen at every run.
    int lyapunovProgressEvery = 0;       ///< For a measurement of the Lyapunov exponents: the intervals between the lines of Lyapunov.dat, which the measurement writes in a folder of its own as it goes; 0 writes no file and makes no folder, which the file writes as false or 0. Not in the original.
    bool printMeshTables = true;         ///< PrMesh's tables of prmesh.f90, which the original writes to Conv.out at every run.

    /// @return The extent of the cavity along x, y and z: the aspect ratio, the width ratio and 1, which is the height.
    XYZ<double> cavityLengths() const { return XYZ<double>(aspectRatio, widthRatio, 1.0); }

    /// @return The index of every GPU that holds a field, each once.
    std::set<int> fieldDevices() const {
        return {gpuTemperature.device, gpuVelocity.x.device, gpuVelocity.y.device, gpuVelocity.z.device, gpuPressure.device, gpuPotential.device};
    }

    /// @return A copy of this configuration whose numbers are of type `other`: only the precision changes.
    SimulationConfig withPrecision(Precision other) const {
        SimulationConfig copy = *this;
        copy.precision = other;
        return copy;
    }

    /// @return Whether a fresh run takes a start-up first: a stretch of simulated time at a smaller time step than the run's.
    bool hasStartUp() const { return startUpDuration > 0.0 && startUpTimeStep > 0.0; }

    /// @return The steps of the start-up, counted as a run counts its steps (stepsToCover()); 0 if there is no start-up.
    long long startUpSteps() const { return hasStartUp() ? stepsToCover(startUpDuration, startUpTimeStep) : 0; }

    /**
     * @brief Counts the steps of a run as the run counts them: one at least, and then until the clock has reached the end time.
     * @param duration Simulated time to add.
     * @param timeStep The time step.
     * @return How many steps that is for a clock that starts at zero and gains `timeStep` in double precision at every step.
     */
    static long long stepsToCover(double duration, double timeStep);

    /// @return A copy of this configuration without a start-up: only the start-up changes.
    SimulationConfig withoutStartUp() const {
        SimulationConfig copy = *this;
        copy.startUpTimeStep = copy.startUpDuration = 0.0;
        return copy;
    }

    /// @return A copy of this configuration that never stops early: it has no residual to stop below, and so compares no estimates, which the settings that compare them are given together with.
    SimulationConfig withoutEarlyStop() const {
        SimulationConfig copy = *this;
        copy.epsConvergence = 0.0;
        copy.lyapunov.settleEveryIntervals = copy.lyapunov.settleEstimatesCompared = 0;
        return copy;
    }

    /// @return A copy of this configuration that is its start-up: the start-up's time step and time are the time step and the time of the run, the run does not stop early and compares no estimates, writes no Conv.ddd beside its checkpoint, and no start-up comes before it.
    SimulationConfig forTheStartUp() const {
        SimulationConfig copy = withoutStartUp().withoutEarlyStop();
        copy.timeStep = startUpTimeStep;
        copy.runDuration = startUpDuration;
        copy.alsoWriteConvDdd = false;
        return copy;
    }

    /**
     * @param checkpoint The checkpoint that the start-up left, as the path that a restart file is named by.
     * @return A copy of this configuration that is the run after its start-up: no start-up, and a restart from `checkpoint`, with the clock it holds.
     */
    SimulationConfig afterTheStartUp(const std::string& checkpoint) const {
        SimulationConfig copy = withoutStartUp();
        copy.restartFile = checkpoint;
        copy.restartResetClock = false;
        return copy;
    }

    /// @return A copy of this configuration that writes its files into `folder`: only where the files go changes.
    SimulationConfig writingInto(const std::string& folder) const {
        SimulationConfig copy = *this;
        copy.outputDirectory = folder;
        return copy;
    }

    /// @return A copy of this configuration with every field on GPU `device`, each solved as this configuration says: only where the fields are changes.
    SimulationConfig withEveryFieldOn(int device) const {
        SimulationConfig copy = *this;
        for (FieldGpuConfig* field : {&copy.gpuTemperature, &copy.gpuVelocity.x, &copy.gpuVelocity.y, &copy.gpuVelocity.z, &copy.gpuPressure, &copy.gpuPotential}) field->device = device;
        return copy;
    }

    /// @return How many runs the file asks for in all: numberOfRuns at each point of the sweep; the most that a size can say if that is more.
    size_t totalRuns() const {
        const size_t starts = (size_t)std::max(numberOfRuns, 0), points = sweep.points();
        return starts != 0 && points > std::numeric_limits<size_t>::max() / starts ? std::numeric_limits<size_t>::max() : starts * points;
    }

    /// @return Which of the totalRuns() runs of the file this is, counting from 1: the runs of the first point come first, then those of the second, and so on.
    size_t overallRunNumber() const { return (size_t)(sweepPoint - 1) * (size_t)numberOfRuns + (size_t)runNumber; }

    /// @return How many runs are made at the same time: as many as the file lists GPUs for, or one.
    size_t runsAtTheSameTime() const { return gpuOfEachRunAtTheSameTime ? gpuOfEachRunAtTheSameTime->size() : 1; }

    /// @return Whether the file gives the settings of lyapunov_exponents, so that "run" measures the Lyapunov exponents of the flow in place of running it, and "check_settings" says what that takes.
    bool measuresLyapunovExponents() const { return lyapunov.isComplete(); }

    /// @return Whether a measurement of the Lyapunov exponents compares its estimates, and ends once they have settled: the file gives both settings that say how to compare them, and a number in
    /// numerics.stop_early_when_largest_residual_is_below, which for a measurement is how little the latest estimates may differ by.
    bool comparesEstimates() const { return epsConvergence > 0.0 && lyapunov.givesHowToCompare(); }

    /// @return The simulated time of one interval of a measurement: lyapunov.stepsPerInterval steps of the time step; 0 if the file does not give the steps.
    double lyapunovIntervalTime() const { return lyapunov.stepsPerInterval ? *lyapunov.stepsPerInterval * timeStep : 0.0; }

    /// @return What is wrong with numerics.total_time as the time of the intervals of a measurement, which must be a whole number of them, and at least one, in a sentence that names the nearest times that do
    /// not have it; nothing where it is fine, and where the file does not give an interval a time.
    std::string totalTimeProblem() const;

    /// @return How many intervals a measurement takes at most: numerics.total_time over the time of an interval, rounded to a whole number; 0 where the file does not give an interval a time. The
    /// loader refuses a total time that is not a whole number of intervals (totalTimeProblem()), so for a configuration that was loaded this is exact.
    size_t lyapunovIntervals() const;

    /// @return Whether a measurement of the Lyapunov exponents writes its progress to Lyapunov.dat as it goes, in a folder of its own.
    bool writesLyapunovProgress() const { return measuresLyapunovExponents() && lyapunovProgressEvery > 0; }

    /// @return The tanh clustering strength along `axis` (0 = x, 1 = y, 2 = z).
    double stretchingAlong(size_t axis) const {
        const std::optional<double>& own = meshStretchingFactorByAxis[axis];
        return own ? *own : meshStretchingFactor;
    }

    /// @return Whether the progress report is printed at step number `step`, counted from 1 at the first step of the run.
    bool reportsAtStep(int step) const { return step % printEvery == 0; }

    /// @return Whether anything uses the residuals of step number `step`: the stop test, which looks at every step while its threshold is above 0, and the progress report, which prints them at the steps that reportsAtStep() names.
    bool usesResidualsAtStep(int step) const { return epsConvergence > 0.0 || reportsAtStep(step); }

    /// @return How many extra history probes there are: the length of the longest of the three position lists. crossCheck() requires every list that is not empty to be that long.
    size_t extraHistoryProbeCount() const {
        return std::max({extraHistoryProbePositions.x.size(), extraHistoryProbePositions.y.size(), extraHistoryProbePositions.z.size()});
    }

    /**
     * @brief Reads a configuration file.
     *
     * The file may hold // and block comments. Every problem it has is collected and reported
     * together, each naming the setting and, for a misspelt name, the setting it probably meant.
     * @param path Path to the JSON file.
     * @return The configuration.
     * @throws std::runtime_error naming the offending settings if the file is missing, malformed or incomplete.
     */
    static SimulationConfig loadFromFile(const std::string& path);

    /**
     * @brief Reads a configuration from JSON text. loadFromFile() reads the file and calls this.
     * @param text The JSON.
     * @param source What to call the text in error messages, such as a file name.
     * @return The configuration.
     * @throws std::runtime_error naming the offending settings if the text is malformed or incomplete.
     */
    static SimulationConfig loadFromText(const std::string& text, const std::string& source);
};

/// @brief Carries the number type that withPrecisionOf() chooses, as `type`.
template<typename Real>
struct PrecisionTag {
    using type = Real;
};

/**
 * @ingroup cfd_solver
 * @brief Calls `action` with the number type that a configuration names, so that one piece of code serves both precisions.
 * @param config The configuration; its `precision` chooses the type.
 * @param action Takes a PrecisionTag<double> or a PrecisionTag<float>, usually as a generic lambda that reads the type as `typename decltype(tag)::type`.
 * It returns the same type in both cases.
 * @return What `action` returns.
 * @throws std::logic_error if the precision is neither double nor single.
 */
template<typename Action>
decltype(auto) withPrecisionOf(const SimulationConfig& config, Action&& action) {
    switch (config.precision) {
        case Precision::Double: return action(PrecisionTag<double>());
        case Precision::Single: return action(PrecisionTag<float>());
    }
    throw std::logic_error("withPrecisionOf: the precision is neither double nor single");
}

#endif //CFDSOLVER_SIMULATIONCONFIG_H
