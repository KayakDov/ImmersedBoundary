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
 * out or never uses is off. The test AlexDefaultsTest in test_alex_defaults.cpp states each default
 * beside the line of the original's source that decides it.
 *
 * The JSON file is the only interface the person who runs the solver has to it, so every setting
 * lives in one table (SimulationConfigSchema.h) that carries its long name, the names older files
 * used, the original's variable, its range and its documentation. The loader, the error messages,
 * the generated reference manual and the annotated example file all come from that table.
 */

#ifndef CFDSOLVER_SIMULATIONCONFIG_H
#define CFDSOLVER_SIMULATIONCONFIG_H

#include <algorithm>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "fields/BoundaryConditions.cuh"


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

/// @brief What the program does with a configuration file: program.what_to_do_with_this_file.
enum class WhatToDo {
    Run,          ///< Runs the simulation that the file describes.
    Check,        ///< Reads the file, lists every setting and what the run needs, and runs nothing.
    MeasureSpeed, ///< Takes a few steps on this computer, times them and says how long the run will take; writes nothing.
    FindLargestGrid ///< Says the largest grid that this computer's GPUs hold at this file's precision; runs nothing.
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

/**
 * @ingroup cfd_solver
 * @brief Every setting of a run.
 */
struct SimulationConfig {
    WhatToDo whatToDo = WhatToDo::Run; ///< What the program does with the file; not in the original, which only ran. Only carryOutWhatTheFileSays() reads it: runSimulation() runs whatever it holds.

    XYZ<int> gridIntervals = XYZ<int>(0, 0, 0); ///< Nx, Ny, Nz: grid intervals along x, y, z.

    double aspectRatio = 1.0; ///< AspRa: the cavity's x extent over its height.
    double widthRatio = 1.0;  ///< WidRa: the cavity's y extent over its height.
    double grashof = 0.0;     ///< Gr.
    double prandtl = 0.0;     ///< Prandtl.
    double hartmann = 0.0;    ///< Hartmann.

    /// ConvMain_3D_Q2D.f90 line 76, commented out in the original: DGr = DGr / Hartmann.
    bool divideGravitationalScaleByHartmann = false;

    double epsConvergence = 1e-6; ///< EpsCnv: the run stops once every residual is below it.
    int maxIterations = 9000;     ///< ItMax, 9000 in the original's Conv.dat. The original reads it and never uses it.
    bool enforceMaxIterations = false; ///< Whether maxIterations ends the run. Off, as in the original, which has no step limit; on is this program's addition.
    double timeStep = 1e-4;       ///< Htime.
    double runDuration = 0.1;     ///< Simulated time this run adds.
    int printEvery = 1000;        ///< Iterations between progress reports; Iprint's magnitude.
    Precision precision = Precision::Double; ///< The number type of the run. The original has only double precision.

    /// The original's commented-out `max(RDP, RNSx, RNSy, RNSz, RTmpr)` in Solution_time_Q2D.f90.
    bool includePressureCorrectionInConvergence = false;

    bool runConservationChecks = false;    ///< Icheck: print the conservation checks of check_3D.f90.
    int conservationCheckEvery = 1;        ///< Steps between checks; the original checks every step.

    bool temperatureStationary = false; ///< Istat: drops the temperature's time derivative.
    WallBoundaries temperatureBoundaries = WallBoundaries::fill(BoundaryKind::Dirichlet); ///< EVD_BCx, EVD_BCy, EVD_BCz (the original has one kind per axis; here each wall has its own).
    WallBoundaries potentialBoundaries = WallBoundaries::fill(BoundaryKind::Neumann);     ///< EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z (one kind per axis in the original; here each wall has its own).

    /// The constants init_3D.f90 gives a fresh start.
    double initialTemperature = 1e-6;
    double initialVelocityX = 10e-6; ///< init_3D.f90 writes 10.D-06.
    double initialVelocityY = 1e-6;
    double initialVelocityZ = 1e-6;
    double initialPressure = 1e-6;

    /// A text file that sets some or all of the starting fields cell by cell, in place of the constants above for the fields it sets; absent to start every field from the constants. Not in the original.
    std::optional<std::string> initialFieldsFile;

    bool timeAveragingEnabled = false; ///< I_Fourier: accumulate time averages and Fourier modes.

    /// Omega(1) to Omega(N_Fourier). The Conv.dat the original ships with has N_Fourier = 1 and Omega1 = 1.17114, so it reads that one frequency (its Omega2 line, 3.32, is beyond N_Fourier and never read). May be empty.
    std::vector<double> fourierFrequencies{1.17114};

    /// Where each field lives and how it is solved. The placement is the one measured fastest on two GPUs, and the one that gives them the same memory:
    /// velocity_x, velocity_z and electric_potential on GPU 0; temperature, velocity_y and pressure on GPU 1. A run on one GPU puts every field on GPU 0.
    FieldGpuConfig gpuTemperature{1, true};
    XYZ<FieldGpuConfig> gpuVelocity{FieldGpuConfig{0, true}, FieldGpuConfig{1, true}, FieldGpuConfig{0, true}}; ///< The three velocity components.
    FieldGpuConfig gpuPressure{1, false};
    FieldGpuConfig gpuPotential{0, false};
    FieldSharing fieldSharing = FieldSharing::Automatic; ///< How a GPU gets at the fields that another GPU holds; matters only when the fields are on more than one GPU.

    double meshStretchingFactor = 10.0; ///< Strength of the tanh clustering towards the walls, on every axis that has no value of its own.
    XYZ<std::optional<double>> meshStretchingFactorByAxis{std::nullopt, std::nullopt, std::nullopt}; ///< delta_x, delta_y, delta_z of MeshStretch.f90, where set.
    bool meshTanhClusteringEnabled = true;  ///< The tanh line of MeshStretch.f90, which the original leaves active.
    bool meshSineDistortionEnabled = false; ///< The commented `X = X - a * Sin(2 Pi X)` lines of MeshStretch.f90.
    XYZ<double> meshSineAmplitude{0.12, 0.12, 0.12}; ///< a, b, c of MeshStretch.f90.
    XYZ<int> meshSineWaves{1, 1, 1}; ///< Whole waves of the sine law along each axis; the original's commented `Sin(2 Pi X)` has one.
    std::optional<std::string> meshGridLinesFile; ///< A file of grid line positions that replaces every law above; absent to use the laws. Not in the original.

    /// Where History.dat samples the flow: i_x_write, j_y_write and k_z_write of Solution_time_Q2D.f90. An absent coordinate is the middle cell, (N+2)/2, as the original picks.
    XYZ<std::optional<double>> historyProbePosition{0.05, std::nullopt, std::nullopt};

    /// Further probes, each with a History file of its own: extra probe k is at entry k of each of the three lists. An empty list puts every extra probe at the middle cell along its axis; the lists that are not empty are as long as each other (crossCheck() requires it). Not in the original, which has the one probe above.
    XYZ<std::vector<double>> extraHistoryProbePositions{std::vector<double>{}, std::vector<double>{}, std::vector<double>{}};

    std::optional<std::string> restartFile; ///< Restart file to resume from; absent for a fresh start. Negative Iprint of Conv.dat, with Conv.ddd.
    RestartFormat restartFormat = RestartFormat::DetectFromFile; ///< Layout of restartFile.
    bool restartResetClock = false;         ///< The commented `Tstart = 0.d0` of init_3D.f90: resume with the clock at zero.
    bool interpolateRestartOntoThisGrid = false; ///< Accept a restartFile written for another grid and interpolate it onto this one, as Mesh_Intrp.f90 does.
    int checkpointEvery = 1000;             ///< Iterations between checkpoints; the original's Iprint, for Conv.ddd.
    bool alsoWriteConvDdd = true;           ///< Write the original's Conv.ddd beside checkpoint.cfdc, at the same moments. On, as the original's Outp does it every Iprint steps and at the end.

    /// The folder the run writes its files into. It is not a setting of the file: the program makes the run's folder, output_1, output_2 and so on, and puts its name here; a run
    /// that something else starts, such as a test, names its own folder. The folder is made if it is missing. For a configuration that is only being checked it is the folder
    /// that the run's own folder would be made in, which is where the free disk space is measured.
    std::string outputDirectory = ".";
    bool writeSerieAndHistory = true; ///< Serie.dat and History.dat; costs two reductions and two probes per iteration.
    int serieEvery = 1;               ///< Steps between lines of Serie.dat and History.dat: the original's Nwrite, whose guard it comments out.
    bool writeFieldSnapshots = false; ///< Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat at the end of the run.
    int snapshotEvery = 0;            ///< The same six files, written into a folder of their own after every step whose number is a multiple of this; 0 writes none. Not in the original.
    bool writeSteadyStateDdd = false; ///< The commented `Write (4)` lines of ConvMain_3D_Q2D.f90: SteadyState.ddd.
    bool writePressureAverage = false; ///< The commented Pres_av.dat write of Plot_Amplitude.
    bool writeCpuTime = false;         ///< Cpu.dat, which the original opens and never writes: the integration's wall-clock seconds. The "Time integration lasted" line goes to the screen whatever this says, as in the original.
    bool addConductionProfileToYAverage = false; ///< The commented Teta lines of Yaverage.f90.
    bool printInitialDiagnostics = true; ///< The "Initial: Nu= Ekin=" line of Solution_time_Q2D.f90, which the original prints on the screen at every run.
    bool printMeshTables = true;         ///< PrMesh's tables of prmesh.f90, which the original writes to Conv.out at every run.

    /// @return The index of every GPU that holds a field, each once.
    std::set<int> fieldDevices() const {
        return {gpuTemperature.device, gpuVelocity.x.device, gpuVelocity.y.device, gpuVelocity.z.device, gpuPressure.device, gpuPotential.device};
    }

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

#endif //CFDSOLVER_SIMULATIONCONFIG_H
