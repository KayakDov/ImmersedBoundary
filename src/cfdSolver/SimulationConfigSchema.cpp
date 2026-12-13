/**
 * @file SimulationConfigSchema.cpp
 * @ingroup cfd_solver
 * @brief The table of settings: every name, range and piece of documentation the JSON file has.
 *
 * Adding a setting is one entry here and one member in SimulationConfig. The loader, the checks, the
 * help commands and the generated documents pick it up with no further code.
 */

#include "SimulationConfigSchema.h"

#include "AxisNames.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>

namespace config_schema {

using nlohmann::json;

bool Range::contains(double value) const {
    if (lowest && (value < *lowest || (value == *lowest && !lowestIsAllowed))) return false;
    if (highest && (value > *highest || (value == *highest && !highestIsAllowed))) return false;
    return true;
}

std::string Range::describe() const {
    auto number = [](double value) {
        std::ostringstream text;
        text << value;
        return text.str();
    };
    if (lowest && highest) {
        return std::string("from ") + number(*lowest) + (lowestIsAllowed ? "" : " (not included)") + " to " + number(*highest) +
               (highestIsAllowed ? "" : " (not included)");
    }
    if (lowest) return lowestIsAllowed ? "at least " + number(*lowest) : "greater than " + number(*lowest);
    if (highest) return highestIsAllowed ? "at most " + number(*highest) : "less than " + number(*highest);
    return "";
}

namespace {

template<typename T>
struct IsOptional : std::false_type {};
template<typename T>
struct IsOptional<std::optional<T>> : std::true_type {};

/// @return The JSON kind a member of type `T` holds.
template<typename T>
constexpr ValueKind kindOf() {
    if constexpr (std::is_same_v<T, bool>) return ValueKind::Switch;
    else if constexpr (std::is_integral_v<T>) return ValueKind::WholeNumber;
    else if constexpr (std::is_floating_point_v<T>) return ValueKind::RealNumber;
    else if constexpr (std::is_same_v<T, std::string>) return ValueKind::Text;
    else {
        static_assert(std::is_same_v<T, std::vector<double>>, "a setting must be a number, switch, text, list of numbers or choice");
        return ValueKind::RealNumberList;
    }
}

/**
 * @brief Builds one Setting by chained calls, ending in bind() or bindChoice().
 */
class Entry {
public:
    /// @param section Dotted section path.
    /// @param name Long name.
    Entry(const std::string& section, const std::string& name) {
        setting_.section = section;
        setting_.name = name;
    }

    /// @brief Makes the setting required; `example` is what the example file shows for it.
    Entry& required(json example) {
        setting_.isRequired = true;
        setting_.exampleValue = std::move(example);
        exampleIsChosen_ = true;
        return *this;
    }

    /**
     * @brief Makes the example file show `value` instead of the default, because the default would not suit a first run.
     * @param value What the example shows.
     * @param reason One sentence on why; the example file prints it beside the setting when `value` is not the default.
     */
    Entry& exampleShows(json value, std::string reason) {
        setting_.exampleValue = std::move(value);
        setting_.exampleReason = std::move(reason);
        exampleIsChosen_ = true;
        return *this;
    }

    /**
     * @brief Makes the example file for a computer with one GPU show `value`, where the file for two GPUs shows the setting as it otherwise would.
     * @param value What the file for one GPU shows.
     * @param reason One sentence on why; that file prints it beside the setting when `value` is not the default.
     */
    Entry& exampleShowsOnOneGpu(json value, std::string reason) {
        setting_.exampleValueOnOneGpu = std::move(value);
        setting_.exampleReasonOnOneGpu = std::move(reason);
        return *this;
    }

    /// @brief Allows `value` and everything above it.
    Entry& atLeast(double value) {
        setting_.range.lowest = value;
        setting_.range.lowestIsAllowed = true;
        return *this;
    }

    /// @brief Allows everything above `value`, but not `value`.
    Entry& above(double value) {
        setting_.range.lowest = value;
        setting_.range.lowestIsAllowed = false;
        return *this;
    }

    /// @brief Allows `value` and everything below it.
    Entry& atMost(double value) {
        setting_.range.highest = value;
        setting_.range.highestIsAllowed = true;
        return *this;
    }

    /// @brief The original's variable and where Conv.dat or the source holds it.
    Entry& fortran(std::string text) {
        setting_.fortranOrigin = std::move(text);
        return *this;
    }

    /// @brief One sentence on what the setting does that its name and its Fortran origin do not say; left out when they say it all.
    Entry& summary(std::string text) {
        setting_.summary = std::move(text);
        return *this;
    }

    /// @brief What else a reader needs; paragraphs are separated by a blank line. Left out when there is nothing.
    Entry& details(std::string text) {
        setting_.details = std::move(text);
        return *this;
    }

    /// @brief What the setting costs in time or memory.
    Entry& cost(std::string text) {
        setting_.cost = std::move(text);
        return *this;
    }

    /// @brief Adds one legal value to a choice, with what choosing it does.
    Entry& option(std::string name, std::string meaning) {
        setting_.choices.push_back({std::move(name), std::move(meaning)});
        return *this;
    }

    /// @brief Adds one legal value to a choice whose name says what choosing it does, such as "dirichlet".
    Entry& plainOption(std::string name) {
        setting_.choices.push_back({std::move(name), ""});
        return *this;
    }

    /**
     * @brief Finishes a setting whose member is a number, switch, text, list of numbers, or an optional of one.
     * @param access Generic lambda `[](auto& config) -> auto& { return config.member; }`.
     * @return The setting.
     */
    template<typename Access>
    Setting bind(Access access) {
        using Member = std::decay_t<decltype(access(std::declval<SimulationConfig&>()))>;
        if constexpr (IsOptional<Member>::value) {
            setting_.kind = kindOf<typename Member::value_type>();
            setting_.mayBeNull = true;
        } else {
            setting_.kind = kindOf<Member>();
        }
        setting_.assign = [access](SimulationConfig& config, const json& value) {
            if constexpr (IsOptional<Member>::value) {
                if (value.is_null()) access(config).reset();
                else access(config) = value.get<typename Member::value_type>();
            } else {
                access(config) = value.get<Member>();
            }
        };
        setting_.valueOf = [access](const SimulationConfig& config) -> json {
            const Member& member = access(config);
            if constexpr (IsOptional<Member>::value) return member ? json(*member) : json(nullptr);
            else return json(member);
        };
        return finish();
    }

    /**
     * @brief Finishes a setting whose member is an enum.
     * @param access Generic lambda returning the member.
     * @param values The enum value of each option added, in the order added.
     * @return The setting.
     */
    template<typename Enum, typename Access>
    Setting bindChoice(Access access, std::vector<Enum> values) {
        setting_.kind = ValueKind::Choice;
        std::vector<std::string> names;
        for (const ChoiceOption& option : setting_.choices) names.push_back(option.name);
        if (names.size() != values.size()) throw std::logic_error("choice " + setting_.path() + " has options and values that differ in number");
        setting_.assign = [access, names, values](SimulationConfig& config, const json& value) {
            const std::string name = value.get<std::string>();
            for (size_t i = 0; i < names.size(); ++i) {
                if (names[i] == name) {
                    access(config) = values[i];
                    return;
                }
            }
            throw std::logic_error("choice \"" + name + "\" is not in the table");
        };
        setting_.valueOf = [access, names, values](const SimulationConfig& config) -> json {
            const Enum current = access(config);
            for (size_t i = 0; i < names.size(); ++i)
                if (values[i] == current) return json(names[i]);
            throw std::logic_error("the configuration holds a choice that is not in the table");
        };
        return finish();
    }

private:
    /// @return The setting, its example value filled in from the default if the setting did not choose one.
    Setting finish() {
        if (!exampleIsChosen_) setting_.exampleValue = setting_.valueOf(SimulationConfig{});
        return setting_;
    }

    Setting setting_;
    bool exampleIsChosen_ = false; ///< Whether `required` or `exampleShows` set the example value.
};

/// @brief The sections, in presentation order. A section whose title says what it is for has no description.
std::vector<SectionInfo> buildSections() {
    return {
        {"program", "What the program does with this file", ""},
        {"grid_length", "Grid",
         "Each is the number of grid intervals along its axis. Nz = 1, the original's quasi-two-dimensional run, is not supported. Only the memory "
         "of the GPUs limits the grid, not limits fixed when compiling like the original's Nxx = 200, Nyy = 1000 and Nzz = 200."},
        {"physics", "Physical problem", ""},
        {"numerics", "Time stepping and stopping", ""},
        {"initial_conditions", "Values of a fresh start",
         "These constants and those of initial_velocity_everywhere are used only by a run that starts fresh, and for a field only if "
         "read_initial_fields_from_this_file does not set it. A run that resumes takes every field from its restart file, so it ignores them "
         "and cannot also name a file here."},
        {"initial_velocity_everywhere", "Velocity of a fresh start", ""},
        {"temperature", "Temperature equation", ""},
        {"temperature_boundary", "Temperature at the walls",
         "The original gives one value per axis, EVD_BCx, EVD_BCy or EVD_BCz, to both walls of the axis."},
        {"electric_potential_boundary", "Electric potential at the walls",
         "The original gives one value per axis, EVD_Pot_X, EVD_Pot_Y or EVD_Pot_Z, to both walls of the axis."},
        {"mesh", "Mesh spacing", ""},
        {"mesh_tanh_clustering_strength_per_axis", "Mesh: tanh clustering strength of one axis", ""},
        {"mesh_sine_distortion_amplitude", "Mesh: sine law amplitude", ""},
        {"mesh_sine_distortion_number_of_waves", "Mesh: sine law waves", ""},
        {"time_averaging", "Time averages and Fourier modes", ""},
        {"diagnostics", "Checks and diagnostics", "None of them changes the solution."},
        {"history_probe_position", "History probe",
         "The probe is the grid cell whose centre is nearest the position, not counting the cells at the walls. Positions are in the units of the "
         "cavity: 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. A null position is the middle cell, number (N+2)/2 "
         "of the grid along that axis, where the original puts the probe along y and z.\n\n"
         "The temperature is read at the centre of the cell and the z velocity at the face above it, as the original reads both with the one "
         "index. The top cell has no face above it, so a probe whose nearest cell is the top one reads the z velocity of the face below it."},
        {"history_probe_extra_positions", "Extra history probes",
         "Entry k of the lists x, y and z is the position of extra probe k, which writes History_extra_k.dat in the form of History.dat. The lists "
         "that are not empty must be equally long. An empty list puts every extra probe at the middle cell along its axis; unlike "
         "history_probe_position, an extra probe has no x = 0.05."},
        {"restart", "Restart and checkpoints", ""},
        {"output", "Output files", ""},
        {"gpu", "GPU placement",
         "Fields on different GPUs are solved at the same time. A GPU that the computer lacks stops the run before it starts.\n\n"
         "The placement that measured fastest on two GPUs gives each GPU two fields solved by the Thomas algorithm and one by "
         "eigendecomposition, which also gives them the same memory. At 448 x 448 x 448 in double precision, one run of each, it took 2.90 s "
         "per step, against 3.20 s for temperature, velocity.x and pressure on GPU 0 with the rest on GPU 1, 3.47 s on one GPU, and about "
         "4.1 s for {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure} in either order: avoid that "
         "split. "
         "`bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on your machine, and program.what_to_do_with_this_file set to "
         "\"measure_speed\" times any one. At small grids a run that fits on one GPU is faster there (the split took 1.07 to 1.10 times as long "
         "at 100 x 100 x 100): split only a large grid or one that does not fit."},
        {"gpu.temperature", "GPU: temperature", ""},
        {"gpu.velocity", "GPU: velocity", ""},
        {"gpu.velocity.x", "GPU: x velocity", ""},
        {"gpu.velocity.y", "GPU: y velocity", ""},
        {"gpu.velocity.z", "GPU: z velocity", ""},
        {"gpu.pressure", "GPU: pressure", ""},
        {"gpu.electric_potential", "GPU: electric potential", ""},
    };
}

/**
 * @brief Adds gpu.how_gpus_share_fields, which says whether a field is read across GPUs directly or through a copy.
 */
void addFieldSharingSetting(std::vector<Setting>& settings) {
    settings.push_back(
        Entry("gpu", "how_gpus_share_fields")
            .option("automatic", "Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.")
            .option("direct", "Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.")
            .option("copy", "Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.")
            .exampleShows("automatic", "The solver finds out what the machine allows.")
            .details("Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory (GeForce cards "
                     "often cannot, and some motherboards' chipsets do not allow it): `nvidia-smi topo -p2p r` shows OK between two GPUs that can "
                     "and something else, such as CNS (chipset not supported), between two that cannot.\n\n"
                     "With \"copy\", and with \"automatic\" on such a machine, each field a GPU needs is copied into that GPU's own memory just "
                     "before it is read and dropped when the step no longer needs it; the results are the same either way. The copies cost GPU "
                     "memory, about three fields' worth on GPU 0 and two on GPU 1 in the default placement (\"check\" counts it), and time, about "
                     "eight copies through the computer's memory in each step.")
            .fortran("None.")
            .bindChoice<FieldSharing>([](auto& c) -> auto& { return c.fieldSharing; },
                                      {FieldSharing::Automatic, FieldSharing::Direct, FieldSharing::Copy}));
}

/**
 * @param originalUsesThomas Whether the original solves the field with its Thomas routine. The fields it solves by full eigendecomposition, the
 * pressure and the electric potential, are determined only up to a constant.
 * @param fieldName The field as the documentation calls it.
 * @return What a reader needs to know about solving a field with the Thomas algorithm along y.
 */
std::string thomasDetails(bool originalUsesThomas, const std::string& fieldName) {
    const std::string axes = "Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.";
    if (originalUsesThomas) return axes;
    return axes + " The two ways choose different constants, so the " + fieldName + " written with the other setting differs by a uniform offset.";
}

/**
 * @brief Adds the two settings that place one field on a GPU.
 * @param settings The table being built.
 * @param section The field's section, such as "gpu.pressure".
 * @param fieldName The field as the documentation calls it.
 * @param fortranSolver What kind of equation the field's solve is.
 * @param originalUsesThomas Whether the original solves this field with its Thomas routine, which is then this setting's default.
 * @param originalCall The call in the original's source that solves this field.
 * @param device Access to the member that holds the GPU's index.
 * @param thomas Access to the member that holds the choice of algorithm.
 */
template<typename DeviceAccess, typename ThomasAccess>
void addGpuSettings(std::vector<Setting>& settings, const std::string& section, const std::string& fieldName, const std::string& fortranSolver,
                    bool originalUsesThomas, const std::string& originalCall, DeviceAccess device, ThomasAccess thomas) {
    settings.push_back(
        Entry(section, "gpu_index_that_holds_and_solves_this_field")
            .atLeast(0)
            .exampleShowsOnOneGpu(0, "A computer with one GPU needs every field on GPU 0.")
            .summary("Numbered as nvidia-smi numbers them.")
            .fortran("None.")
            .bind(device));
    settings.push_back(
        Entry(section, "use_thomas_algorithm_instead_of_eigendecomposition_along_y")
            .summary("Solve the " + fieldName + "'s " + fortranSolver + " with the Thomas algorithm along y.")
            .details(thomasDetails(originalUsesThomas, fieldName))
            .fortran(originalCall)
            .bind(thomas));
}

/// @brief Builds the table.
std::vector<Setting> buildSettings() {
    std::vector<Setting> settings;
    auto add = [&settings](Setting setting) { settings.push_back(std::move(setting)); };

    // ---------------------------------------------------------------- program
    add(Entry("program", "what_to_do_with_this_file")
            .option("run", "Runs the simulation that the file describes.")
            .option("check", "Lists every setting's value and every mistake in the file at once, and says what the run will need (memory on each GPU "
                             "and of the computer, disk space, time steps) beside what this computer has. Runs nothing.")
            .option("measure_speed", "Times a few steps on this computer and says how long the whole run will take. Needs the GPUs that the file names. "
                                     "Writes nothing.")
            .option("find_largest_grid", "Says the largest grid that this computer's GPUs hold with this file's settings, in the proportions of "
                                         "grid_length.x, .y and .z and leaving a tenth of each GPU's memory free. Writes nothing.")
            .cost("\"check\" takes no time to speak of. \"measure_speed\" takes as long as a few steps and the setting up that every run does.")
            .fortran("None.")
            .bindChoice<WhatToDo>([](auto& c) -> auto& { return c.whatToDo; }, {WhatToDo::Run, WhatToDo::Check, WhatToDo::MeasureSpeed, WhatToDo::FindLargestGrid}));

    // ---------------------------------------------------------------- grid
    add(Entry("grid_length", "x").required(100).atLeast(2)
            .fortran("Nx, Conv.dat")
            .bind([](auto& c) -> auto& { return c.gridIntervals.x; }));
    add(Entry("grid_length", "y").required(100).atLeast(2)
            .fortran("Ny, Conv.dat")
            .bind([](auto& c) -> auto& { return c.gridIntervals.y; }));
    add(Entry("grid_length", "z").required(100).atLeast(2)
            .fortran("Nz, Conv.dat")
            .bind([](auto& c) -> auto& { return c.gridIntervals.z; }));

    // ------------------------------------------------------------- physics
    add(Entry("physics", "aspect_ratio").required(1.0).above(0)
            .fortran("AspRa, Conv.dat")
            .bind([](auto& c) -> auto& { return c.aspectRatio; }));
    add(Entry("physics", "width_ratio").required(1.0).above(0)
            .fortran("WidRa, Conv.dat")
            .bind([](auto& c) -> auto& { return c.widthRatio; }));
    add(Entry("physics", "grashof").required(1.85185185e7).above(0)
            .fortran("Gr, Conv.dat")
            .bind([](auto& c) -> auto& { return c.grashof; }));
    add(Entry("physics", "prandtl").required(0.054).atLeast(0)
            .details("When it is exactly 0 the temperature solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.")
            .fortran("Prandtl, Conv.dat")
            .bind([](auto& c) -> auto& { return c.prandtl; }));
    add(Entry("physics", "hartmann").required(1000.0).atLeast(0)
            .fortran("Hartmann, Conv.dat")
            .bind([](auto& c) -> auto& { return c.hartmann; }));
    add(Entry("physics", "divide_gravitational_scale_by_hartmann_number")
            .summary("Use g = 1/(Hartmann sqrt(Gr)) in place of 1/sqrt(Gr), as the original's commented-out line would.")
            .details("It applies wherever the original uses DGr: the Helmholtz shifts, the buoyancy coefficient Bu_Gr, the electromagnetic coefficient and "
                     "the stream function's scale. The time is then measured in a different unit, so a given time step and run duration cover a "
                     "different physical interval and the results change. Needs hartmann above 0.")
            .fortran("`DGr = DGr / Hartmann`, commented out at ConvMain_3D_Q2D.f90:76")
            .bind([](auto& c) -> auto& { return c.divideGravitationalScaleByHartmann; }));

    // ------------------------------------------------------------ numerics
    add(Entry("numerics", "time_step_size").above(0)
            .details("The time scheme is second-order backward (BDF2), whose coefficient 1.5 is the original's Ckor; it is not a setting.")
            .fortran("Htime, Conv.dat")
            .bind([](auto& c) -> auto& { return c.timeStep; }));
    add(Entry("numerics", "total_time").required(0.1).atLeast(0)
            .details("An interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, so a restart adds this much to "
                     "the file's clock. The number of steps is this divided by time_step_size, give or take a step.")
            .fortran("Time, Conv.dat")
            .bind([](auto& c) -> auto& { return c.runDuration; }));
    add(Entry("numerics", "stop_early_when_largest_residual_is_below").atLeast(0)
            .details("The residuals are the relative change of a field over a step: RNSx, RNSy and RNSz for the three velocity components and RTmpr for "
                     "the temperature. The run ends once the largest is below this value. 0 never stops early.")
            .cost("Five reductions over the fields, and the copy of their results to the host, at every step while this is above 0. At 0 they "
                  "are made only at the steps that print a progress report.")
            .fortran("EpsCnv, Conv.dat")
            .bind([](auto& c) -> auto& { return c.epsConvergence; }));
    add(Entry("numerics", "include_pressure_correction_residual_in_stop_test")
            .details("RDP, the relative change of the pressure correction over a step, then joins RNSx, RNSy, RNSz and RTmpr in the test.")
            .fortran("The comment at the end of line 107 of Solution_time_Q2D.f90")
            .bind([](auto& c) -> auto& { return c.includePressureCorrectionInConvergence; }));
    add(Entry("numerics", "print_every_n_steps").atLeast(1)
            .summary("The report goes to Conv.out as well as the terminal.")
            .fortran("Iprint, Conv.dat (its magnitude)")
            .bind([](auto& c) -> auto& { return c.printEvery; }));

    add(Entry("numerics", "floating_point_precision")
            .option("double", "64-bit numbers, as the original uses everywhere.")
            .option("single", "32-bit numbers, about 7 significant digits instead of about 16. About half the memory, and much faster on GPUs that do "
                              "64-bit arithmetic slowly, as most graphics cards do, but less accurate.")
            .details("Rounding errors of about one part in ten million enter every step, so the residuals cannot be expected to fall much below "
                     "1e-6 (a stop_early_when_largest_residual_is_below near or below that may never be reached), the conservation checks show "
                     "errors of that size, and a flow that is sensitive to small disturbances, such as one at a high Grashof number or over a long "
                     "run, can drift away from the double precision result. A mesh with very narrow cells, such as the strong clustering of the "
                     "original's mesh settings, can cost more digits, because the narrowest cells make the equations for the pressure and the "
                     "temperature stiffer. Compare both precisions on a coarse grid or a short time before relying on single precision.\n\n"
                     "The mesh, the clock and the Fourier angles are computed in double precision whatever this setting says (a 32-bit clock stops "
                     "advancing correctly once the step is small next to the time), so both precisions run on the same mesh to 7 digits. Conv.ddd "
                     "always holds 8-byte numbers, as the original reads it.\n\n"
                     "checkpoint.cfdc is written in the run's precision, and a run of either precision can resume from a checkpoint of the other: "
                     "the numbers are converted when the file is read. A single precision checkpoint holds its clock in 32 bits too, so a run "
                     "resumed from it starts its clock right to about 7 digits.")
            .fortran("None. The original is double precision only.")
            .bindChoice<Precision>([](auto& c) -> auto& { return c.precision; }, {Precision::Double, Precision::Single}));

    // ----------------------------------------------------- initial conditions
    add(Entry("initial_conditions", "initial_temperature_deviation_everywhere")
            .fortran("`Tmpr = 1.D-06` in init_3D.f90")
            .bind([](auto& c) -> auto& { return c.initialTemperature; }));
    add(Entry("initial_velocity_everywhere", "x")
            .fortran("`VMx = 10.D-06` in init_3D.f90")
            .bind([](auto& c) -> auto& { return c.initialVelocityX; }));
    add(Entry("initial_velocity_everywhere", "y")
            .fortran("`VMy = 1.D-06` in init_3D.f90")
            .bind([](auto& c) -> auto& { return c.initialVelocityY; }));
    add(Entry("initial_velocity_everywhere", "z")
            .fortran("`VMz = 1.D-06` in init_3D.f90")
            .bind([](auto& c) -> auto& { return c.initialVelocityZ; }));
    add(Entry("initial_conditions", "initial_pressure_everywhere")
            .fortran("`Prs = 1.D-06` in init_3D.f90")
            .bind([](auto& c) -> auto& { return c.initialPressure; }));
    add(Entry("initial_conditions", "read_initial_fields_from_this_file")
            .summary("A text file that gives some or all of the fields cell by cell; null starts every field from the constants.")
            .details("Each field that the file sets replaces the constant of that field; a field that the file leaves out starts from its constant. "
                     "The file cannot be combined with restart.resume_from_this_restart_file, which already holds every field, and the program "
                     "refuses the combination.\n\n"
                     "The file has a section for each field it sets: the field's name, then one value for each cell inside the walls, on the same "
                     "line or the lines after it, separated by spaces, tabs, commas or line ends. The names are temperature_deviation, x_velocity, "
                     "y_velocity, z_velocity and pressure, in any case of letters; the original's variable names are accepted too (tmpr, vmx, vmy, "
                     "vmz and prs), and so are velocity.x, velocity.y and velocity.z. The sections come in any order, each at most once. A # begins "
                     "a comment that runs to the end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06.\n\n"
                     "The values run with x fastest, then y, then z, as the original's arrays do. With Nx, Ny and Nz the grid_length.x, "
                     "grid_length.y and grid_length.z of this run, the temperature deviation and the pressure have a value at the centre of each "
                     "of (Nx+1) x (Ny+1) x (Nz+1) cells. A velocity component has one value fewer along its own axis, because it lives on the faces "
                     "between the cells: the x velocity has Nx x (Ny+1) x (Nz+1) values, the y velocity (Nx+1) x Ny x (Nz+1), and the z velocity "
                     "(Nx+1) x (Ny+1) x Nz. Number the grid lines along an axis from 0 at the wall where the axis begins, as the file of "
                     "mesh.read_grid_line_positions_from_this_file does: then the k-th value along an axis, counting from 1, lies at the centre of "
                     "the cell between grid lines k-1 and k, except for a velocity component along its own axis, whose k-th value lies on grid "
                     "line k. The mesh tables that Conv.out holds (output.print_mesh_tables_to_conv_out) give the positions. The wall layers of "
                     "the original's arrays are not in the file; the velocity on the faces at the walls is zero.\n\n"
                     "The temperature is the deviation from the conduction profile 1 - x/aspect_ratio, with x the position of the cell centre, as "
                     "the original's Tmpr is: to start from a temperature T, give T - (1 - x/aspect_ratio) at each cell. The pressure enters the "
                     "first step through its gradient, so give a pressure that goes with the velocity you give, or leave it out. Both time levels "
                     "that the second-order scheme keeps start from the file's values. The velocity need not be free of divergence: the pressure "
                     "correction of every step makes it so, as with the original's constants.\n\n"
                     "The program reads the file when it loads the configuration, so \"check\" (program.what_to_do_with_this_file) reports a word "
                     "that is neither a number nor a field's name, a value that is not a finite number, a field that is given twice, and a field "
                     "with too many or too few values, naming the number that the grid needs and the line the trouble is on. In single precision "
                     "(numerics.floating_point_precision) the values are rounded to 32 bits as they are read, and a number too large for 32 bits "
                     "is refused.\n\n"
                     "Example, on a grid of 2 x 1 x 1 intervals, which is smaller than the program accepts and used only to keep the example "
                     "short. The temperature deviation has 3 x 2 x 2 = 12 values and the x velocity has 2 x 2 x 2 = 8:\n\n"
                     "    # the temperature deviation, with x running fastest\n"
                     "    temperature_deviation\n"
                     "      0.001 0.002 0.003   # y = 1, z = 1\n"
                     "      0.004 0.005 0.006   # y = 2, z = 1\n"
                     "      0.007 0.008 0.009   # y = 1, z = 2\n"
                     "      0.010 0.011 0.012   # y = 2, z = 2\n"
                     "    x_velocity\n"
                     "      0 0 0 0 0 0 0 0")
            .cost("The file is read twice, to check it when the configuration is loaded and at the start of the run: about a second for the five "
                  "fields of a 100 x 100 x 100 grid. Host memory: the fields that the file sets, in the run's precision, until they are copied to "
                  "the GPUs.")
            .fortran("None.")
            .bind([](auto& c) -> auto& { return c.initialFieldsFile; }));

    // --------------------------------------------------------- temperature
    add(Entry("temperature", "solve_as_stationary_without_time_derivative")
            .fortran("Istat, Conv.dat (inverted: Istat = 0 is true here)")
            .bind([](auto& c) -> auto& { return c.temperatureStationary; }));
    const XYZ<const char*> temperatureWallFortran("EVD_BCx", "EVD_BCy", "EVD_BCz");
    const XYZ<const char*> potentialWallFortran("EVD_Pot_X", "EVD_Pot_Y", "EVD_Pot_Z");
    /**
     * Each axis has two walls, named x1 and x2 (y1 and y2, z1 and z2): 1 is the wall at the smallest coordinate and 2 the one at the
     * largest.
     */
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::string letter = std::string(axisLetters[axis]);
        for (size_t end = 0; end < 2; ++end) {
            const std::string wall = letter + std::to_string(end + 1);
            const std::string which = end == 0 ? "smallest" : "largest";
            add(Entry("temperature_boundary", wall)
                    .required(axis == 0 ? "dirichlet" : "neumann")
                    .plainOption("dirichlet")
                    .plainOption("neumann")
                    .summary("The wall at the " + which + " " + letter + ".")
                    .fortran(std::string(temperatureWallFortran[axis]) + ", Conv.dat (0 is dirichlet, 1 is neumann)")
                    .bindChoice<BoundaryKind>([axis, end](auto& c) -> auto& { return (end == 0 ? c.temperatureBoundaries.low : c.temperatureBoundaries.high)[axis]; },
                                              {BoundaryKind::Dirichlet, BoundaryKind::Neumann}));
        }
    }

    // ------------------------------------------------------ electric potential
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::string letter = std::string(axisLetters[axis]);
        for (size_t end = 0; end < 2; ++end) {
            const std::string wall = letter + std::to_string(end + 1);
            const std::string which = end == 0 ? "smallest" : "largest";
            add(Entry("electric_potential_boundary", wall)
                    .required("neumann")
                    .plainOption("dirichlet")
                    .plainOption("neumann")
                    .summary("The wall at the " + which + " " + letter + ".")
                    .fortran(std::string(potentialWallFortran[axis]) + ", Conv.dat (0 is dirichlet, 1 is neumann)")
                    .bindChoice<BoundaryKind>([axis, end](auto& c) -> auto& { return (end == 0 ? c.potentialBoundaries.low : c.potentialBoundaries.high)[axis]; },
                                              {BoundaryKind::Dirichlet, BoundaryKind::Neumann}));
        }
    }

    // ---------------------------------------------------------------- mesh
    add(Entry("mesh", "tanh_clustering_strength_for_all_axes").above(0)
            .details("One axis can have a strength of its own in mesh_tanh_clustering_strength_per_axis.")
            .fortran("delta_x, delta_y, delta_z in MeshStretch.f90 (all 10)")
            .bind([](auto& c) -> auto& { return c.meshStretchingFactor; }));

    const std::vector<std::pair<const char*, const char*>> deltaNames{{"x", "delta_x"}, {"y", "delta_y"}, {"z", "delta_z"}};
    for (size_t axis = 0; axis < 3; ++axis) {
        add(Entry("mesh_tanh_clustering_strength_per_axis", deltaNames[axis].first)
                .above(0)
                .summary("null uses mesh.tanh_clustering_strength_for_all_axes.")
                .fortran(std::string(deltaNames[axis].second) + " in MeshStretch.f90 (10)")
                .bind([axis](auto& c) -> auto& { return c.meshStretchingFactorByAxis[axis]; }));
    }
    add(Entry("mesh", "apply_tanh_clustering_towards_walls")
            .details("Off leaves the lines uniformly spaced, or spaced by the sine law (apply_sine_distortion_before_tanh_clustering) if that is on, "
                     "and ignores every tanh clustering strength.")
            .fortran("The `X = 0.5d0 + 0.5d0 * tanh(...)` lines of MeshStretch.f90, active in the original")
            .bind([](auto& c) -> auto& { return c.meshTanhClusteringEnabled; }));
    add(Entry("mesh", "apply_sine_distortion_before_tanh_clustering")
            .details("The sine law is applied to the uniformly spaced lines before the tanh law, as the position of the commented lines implies. A "
                     "positive amplitude crowds the lines towards the ends of the axis.")
            .fortran("The commented `X = X - a * Sin( 2.D0 * Pi * X )` lines of MeshStretch.f90")
            .bind([](auto& c) -> auto& { return c.meshSineDistortionEnabled; }));
    for (size_t axis = 0; axis < 3; ++axis) {
        const XYZ<const char*> constants("a", "b", "c");
        add(Entry("mesh_sine_distortion_amplitude", std::string(axisLetters[axis]))
                .summary("Used only when the sine law is on.")
                .details("The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the "
                         "file is rejected.")
                .fortran(std::string(constants[axis]) + " = 0.12D0 in MeshStretch.f90")
                .bind([axis](auto& c) -> auto& { return c.meshSineAmplitude[axis]; }));
    }
    for (size_t axis = 0; axis < 3; ++axis) {
        add(Entry("mesh_sine_distortion_number_of_waves", std::string(axisLetters[axis]))
                .atLeast(1)
                .summary("Used only when the sine law is on.")
                .fortran("None. The commented line of MeshStretch.f90 has one wave.")
                .bind([axis](auto& c) -> auto& { return c.meshSineWaves[axis]; }));
    }
    add(Entry("mesh", "read_grid_line_positions_from_this_file")
            .summary("Overrides every other setting of this section. null uses them.")
            .details("The file has a section for each axis, which begins with a line that holds the axis's letter, x, y or z. The positions of that axis "
                     "follow, in increasing order, separated by spaces, commas or line ends: the original's X, Y or Z, which are the cell corners "
                     "including both walls. The first is 0, the last is the length of the axis (physics.aspect_ratio along x, physics.width_ratio "
                     "along y, 1 along z), and there are intervals + 2 of them, where the intervals are grid_length.x, grid_length.y or "
                     "grid_length.z. A # begins a comment. The program checks all of this when it reads the file, and \"check\" "
                     "(program.what_to_do_with_this_file) does so too.\n\n"
                     "Restarting with another grid (restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs) is not available with "
                     "this setting, because the lines of the file's own grid are not known.")
            .fortran("None.")
            .bind([](auto& c) -> auto& { return c.meshGridLinesFile; }));

    // ------------------------------------------------------- time averaging
    add(Entry("time_averaging", "accumulate_time_averages_and_fourier_modes")
            .details("When the run ends the program writes Amplitudes.dat (the mean temperature and the cosine and sine amplitudes, as Tecplot points), "
                     "Average_velocity.ddd (the five averaged fields as unformatted records), Tmpr_av.dat, Vx_av.dat, Vy_av.dat and Vz_av.dat. As in "
                     "the original, the three velocity files hold the final instantaneous velocity and not its average, whatever their names say. "
                     "The Nusselt number, kinetic energy and y-average reported at the end of the run then describe the averaged flow.")
            .cost("Several extra passes over the fields every step, and extra N^3 buffers for the sums.")
            .fortran("I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)")
            .bind([](auto& c) -> auto& { return c.timeAveragingEnabled; }));
    add(Entry("time_averaging", "fourier_angular_frequencies")
            .exampleShows(json::array({1.17114, 3.32}), "Both frequencies of the Conv.dat that the original ships with, to show the form of a list of "
                          "several; its N_Fourier is 1, so the original reads only the first. They matter only while time averaging is on.")
            .summary("May be empty.")
            .details("One cosine and one sine amplitude per entry; N_Fourier is the length of the list. The default is the one frequency that the "
                     "original reads from its shipped Conv.dat: its N_Fourier is 1, so it reads Omega1 = 1.17114, and the Omega2 = 3.32 below it is "
                     "never read. The original can name at most three (its Title array stops at Omega3); this program takes any number, each of "
                     "which costs two more buffers of the size of the temperature. The list is used only while "
                     "accumulate_time_averages_and_fourier_modes is on.")
            .fortran("N_Fourier and Omega(i), Conv.dat")
            .bind([](auto& c) -> auto& { return c.fourierFrequencies; }));

    // --------------------------------------------------------- diagnostics
    add(Entry("diagnostics", "print_conservation_checks_to_terminal")
            .details("The program runs the original's Check routine in each step, after the velocity has been corrected and the pressure updated, and "
                     "before the step's results become the current flow, and prints its six groups of lines to the terminal. Like the original, it "
                     "does not write them to Conv.out. Everything except the divergence is measured on the level the step started from (its velocity "
                     "and temperature) together with the pressure after this step's update; the divergence is that of the new velocity, as in the "
                     "original.\n\n"
                     "Differences from the original: the first line, ` Div=`, is written with 15 significant digits, because the original's layout "
                     "there depends on the Fortran compiler; the other lines use the original's own formats (G15.8). Where several cells tie for the "
                     "largest divergence, the first in the order of i, then j, then k is reported, and if the divergence is zero everywhere the cell "
                     "is printed as 0 0 0 (the original prints whatever its unset variables hold). If a value in the flow is NaN, the divergence "
                     "lines and the sums show NaN.")
            .cost("A handful of passes over the grid on the GPU that holds the temperature, and a wait for the GPU, at each check. "
                  "conservation_check_every_this_many_time_steps checks less often.")
            .fortran("Icheck, Conv.dat (inverted: Icheck = 0 is true here); the Check subroutine of check_3D.f90 and the routines it calls "
                     "(FDdiv, GradPx/y/z, VgrTmp, VgrdVx/y/z)")
            .bind([](auto& c) -> auto& { return c.runConservationChecks; }));
    add(Entry("diagnostics", "conservation_check_every_this_many_time_steps").atLeast(1)
            .summary("Used only when the checks are on.")
            .details("With n, the checks run at the steps whose number is a multiple of n, counting from 1 at the first step of this run and not from "
                     "the clock of a restart file: 10 checks steps 10, 20, 30 and so on. A larger n prints fewer lines and saves the wait for the "
                     "GPU that each check makes.")
            .fortran("None. The original checks at every step.")
            .bind([](auto& c) -> auto& { return c.conservationCheckEvery; }));

    // -------------------------------------------------------- history probe
    const XYZ<const char*> probeFortran("i_x_write, the cell centre nearest x = 0.05 (`MinLoc(abs(X12(1:Nx1) - 0.05D0))`)",
                                        "j_y_write = Ny2 / 2", "k_z_write = Nz2 / 2");
    for (size_t axis = 0; axis < 3; ++axis) {
        add(Entry("history_probe_position", std::string(axisLetters[axis]))
                .atLeast(0)
                .fortran(std::string(probeFortran[axis]) + " in Solution_time_Q2D.f90")
                .bind([axis](auto& c) -> auto& { return c.historyProbePosition[axis]; }));
    }

    const std::string maxExtraProbes = std::to_string(kMaxExtraHistoryProbes);
    const std::string extraProbesNote =
        "For example, history_probe_extra_positions.x = [0.2, 0.5] with history_probe_extra_positions.z = [0.1, 0.9] puts probe 1 at x = 0.2, "
        "z = 0.1 and probe 2 at x = 0.5, z = 0.9, both at the middle of y, because the list for y is empty. Each probe is found and read as "
        "history_probe_position.x, .y and .z describe, and must lie inside the cavity. The files are written exactly when History.dat is: "
        "while output.write_serie_dat_and_history_dat is on, and at the steps that "
        "output.write_serie_dat_and_history_dat_every_this_many_time_steps chooses. At the start of a run the terminal and Conv.out say which "
        "cell every probe, History.dat's too, reads, and where its centre is.\n\n"
        "At most " + maxExtraProbes + " extra probes are allowed, because each keeps its file open for the whole run and an operating "
        "system allows a program only so many open files. Every file is opened at the start of the run, so a mistake shows then and not after "
        "hours of computing.";
    for (size_t axis = 0; axis < 3; ++axis) {
        Entry probes("history_probe_extra_positions", std::string(axisLetters[axis]));
        if (axis == 0)
            probes.details(extraProbesNote)
                .cost("Two single-number copies from the GPUs per extra probe in every recorded step, made together with the reads of History.dat "
                      "and Serie.dat, and one line of text in its file: independent of the grid, and no array.");
        add(probes.fortran("None.").bind([axis](auto& c) -> auto& { return c.extraHistoryProbePositions[axis]; }));
    }

    // ------------------------------------------------------------- restart
    add(Entry("restart", "resume_from_this_restart_file")
            .summary("null starts a fresh run.")
            .details("The program never looks for a checkpoint by itself. To continue an earlier run, name its checkpoint, which is in that run's "
                     "output folder, for example output_3/checkpoint.cfdc. The resumed run writes into a new folder of its own, so the earlier "
                     "run's files stay as they were.\n\n"
                     "Two kinds of file can be named: this program's checkpoint.cfdc, and the original's Conv.ddd, which is read directly, so a run "
                     "that the Fortran solver began can be carried on here. The kind, and whether the numbers are double or single precision, is "
                     "worked out from the file; restart_file_format can name the kind to make the program check. The file's grid must be this "
                     "run's grid unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. A Conv.ddd with only the first five "
                     "of its ten records is read as the original's Init reads it: the previous level is the current one and the clock is 0.")
            .cost("The whole file is read into host memory once and copied to the GPUs: about nine arrays of the file's grid. With "
                  "interpolation the new grid's five arrays are held as well.")
            .fortran("A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)")
            .bind([](auto& c) -> auto& { return c.restartFile; }));
    add(Entry("restart", "restart_file_format")
            .option("detect_from_the_file_itself", "Decides from the file: this program's checkpoint starts with a mark that Conv.ddd cannot have.")
            .option("this_programs_checkpoint", "The file must be a checkpoint.cfdc of this program; the program stops if it is not.")
            .option("original_fortran_conv_ddd", "The file must be the original's Conv.ddd; the program stops if it is not.")
            .fortran("None. The original read only Conv.ddd.")
            .bindChoice<RestartFormat>([](auto& c) -> auto& { return c.restartFormat; },
                                       {RestartFormat::DetectFromFile, RestartFormat::Cfdc, RestartFormat::AlexConvDdd}));
    add(Entry("restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")
            .details("The interpolation is done at start-up, as the original's Mesh_Intrp does it, and is trilinear. The file's grid is found from "
                     "the file itself. With this off, a file of another grid stops the run at the start with a message that names both grids; with "
                     "it on and the same grid, nothing is interpolated. As in Mesh_Intrp, the previous time level is set equal to the interpolated "
                     "current level, the clock starts at 0, and the pressure is set to 0 wherever it is below 1e-10 in size.\n\n"
                     "The program assumes the file's run had the same cavity shape and mesh settings as this one, with only the number of grid "
                     "intervals changed, and nothing detects otherwise. (Mesh_Intrp has its own copy of the grid-line law, with the clustering "
                     "strength typed in as 13; here the file's grid lines are those that this run's physics.aspect_ratio, physics.width_ratio "
                     "and mesh.* settings give for the file's number of intervals.)\n\n"
                     "One difference from Mesh_Intrp: a pressure point nearer a wall than the file's first or last pressure cell centre, which "
                     "happens when the new grid is finer, is extrapolated from the file's two nearest cells. The original's search for the cell "
                     "runs past the end of its arrays for such a point near the first wall, so what it gives there depends on what memory holds.")
            .cost("Each cell of the new grid is visited once for each of the five fields, at the start: a few seconds for a grid of 10^8 "
                  "cells. Host memory: the file's arrays and the new grid's five.")
            .fortran("Mesh_Intrp.f90, which is run before the solver on a new grid")
            .bind([](auto& c) -> auto& { return c.interpolateRestartOntoThisGrid; }));
    add(Entry("restart", "reset_clock_to_zero_after_reading")
            .details("The run then ends numerics.total_time after 0. It is not needed with "
                     "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs, which restarts the clock by itself.")
            .fortran("The commented `Tstart = 0.d0` after the restart reads in init_3D.f90")
            .bind([](auto& c) -> auto& { return c.restartResetClock; }));
    add(Entry("restart", "write_checkpoint_every_this_many_time_steps").atLeast(1)
            .details("A checkpoint is the file checkpoint.cfdc of the output folder; one is also written when the run ends. Each replaces the last, "
                     "and is moved into place only when it is complete, so a power cut or a full disk during the write leaves the previous one as "
                     "it was. Conv.ddd, if it is on, is written at the same moments.")
            .cost("One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.")
            .fortran("Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps")
            .bind([](auto& c) -> auto& { return c.checkpointEvery; }));
    add(Entry("restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint")
            .details("Turn it off to write only checkpoint.cfdc, which saves the second file.\n\n"
                     "Conv.ddd goes into the output folder, laid out as the original's Outp lays it out, so that the Fortran solver can carry the "
                     "run on: put it in the Fortran solver's folder, give Iprint a negative value in Conv.dat, and name the same grid there. It "
                     "holds ten unformatted records: the x, y and z velocity, the temperature and the pressure, then the previous level's four, "
                     "then the clock. The arrays carry the wall layers that the original's do, holding what its EVDbounds leaves there. The "
                     "numbers are always double precision, even when this program computes in single, and in the byte order of this computer. "
                     "Each write replaces the previous Conv.ddd once the new one is complete.\n\n"
                     "An array larger than 2 GiB cannot be written, because Fortran splits such a record in a way this program does not reproduce. "
                     "A grid with such an array (about 640 intervals along each axis) is refused when the configuration is read, with a message "
                     "that names this setting, so that the run does not fail at its first checkpoint. Turn this off for such a grid.")
            .cost("One more array of the grid at a time is built in host memory. The file is about as large as the checkpoint, and twice as large "
                  "in single precision, because it is always double: about 78 MB per checkpoint for a 100 x 100 x 100 grid.")
            .fortran("Outp (outp_3D.f90), which writes Conv.ddd, unit 3, every Iprint steps and at the end")
            .bind([](auto& c) -> auto& { return c.alsoWriteConvDdd; }));

    // -------------------------------------------------------------- output
    add(Entry("output", "write_serie_dat_and_history_dat")
            .cost("Two reductions and two probe reads, then a wait for the GPU, every step.")
            .fortran("Write (25) and Write (26) in Solution_time_Q2D.f90")
            .bind([](auto& c) -> auto& { return c.writeSerieAndHistory; }));
    add(Entry("output", "write_serie_dat_and_history_dat_every_this_many_time_steps").atLeast(1)
            .details("The original's guard would also have skipped the time-average sums on the steps it skips, which makes the averages wrong; "
                     "this program keeps summing at every step.")
            .fortran("Nwrite = 1 and the commented guard in Solution_time_Q2D.f90")
            .bind([](auto& c) -> auto& { return c.serieEvery; }));
    add(Entry("output", "write_wall_clock_seconds_to_cpu_dat")
            .details("The original opens Cpu.dat and never writes to it. Turning this on writes one line, the seconds that the time loop took by "
                     "the wall clock, which includes everything the GPUs did (the original would have measured CPU time). The line ` Time "
                     "integration lasted ... seconds` goes to the terminal at every run, whatever this setting says, as in the original, and not "
                     "to Conv.out.")
            .fortran("Open (77, file='Cpu.dat') in ConvMain_3D_Q2D.f90, which nothing writes to; the `Time integration lasted` screen line is in Solution_time_Q2D.f90")
            .bind([](auto& c) -> auto& { return c.writeCpuTime; }));
    add(Entry("output", "print_initial_nusselt_and_kinetic_energy")
            .cost("Two reductions and a wait for the GPU, once.")
            .fortran("`Write (*,*) ' Initial: Nu=', Nusselt(), '   Ekin=', Ekinem()` in Solution_time_Q2D.f90")
            .bind([](auto& c) -> auto& { return c.printInitialDiagnostics; }));
    add(Entry("output", "write_tecplot_field_snapshots_at_end_of_run")
            .summary("Write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat when the run ends.")
            .details("The files are Tecplot point files of the whole fields, with the conduction profile added to the temperature and the wall "
                     "values included.")
            .cost("One host copy of every field, and file writing, at the end of the run.")
            .fortran("The commented `Call Point_Write` lines after label 880 of Solution_time_Q2D.f90")
            .bind([](auto& c) -> auto& { return c.writeFieldSnapshots; }));
    add(Entry("output", "write_tecplot_field_snapshots_every_this_many_time_steps").atLeast(0)
            .summary("The six files of write_tecplot_field_snapshots_at_end_of_run into a new folder every this many steps; 0 writes none.")
            .details("A snapshot follows each step whose number is a multiple of this setting. The folders are named snapshot_step_ and the "
                     "number in eight digits, such as snapshot_step_00000500, and are in the run's output folder. Steps are numbered as the Istp of "
                     "the progress lines is: a run from rest counts from 1, and a run that resumes continues the count from its file's clock "
                     "(the clock divided by numerics.time_step_size, rounded). With 500 here, a run that resumes at step 730 writes its first "
                     "snapshot after step 1000. The terminal and Conv.out say, for each snapshot, the step, the clock and the folder. The files "
                     "of write_tecplot_field_snapshots_at_end_of_run stay in the output folder, beside the snapshot folders.")
            .cost("Each snapshot copies every field to the host, waits for the files to be written, and writes about 54 bytes for each grid point of "
                  "each of the six fields: about 350 MB for a 100 x 100 x 100 grid. A snapshot every 100 steps of a run of 100000 steps on that grid "
                  "is about 350 GB. If the disk fills, the run stops with a message that names the file that could not be written completely.")
            .fortran("None. The original writes these files only after the time loop.")
            .bind([](auto& c) -> auto& { return c.snapshotEvery; }));
    add(Entry("output", "write_steady_state_ddd_at_end_of_run")
            .details("The file holds five Fortran unformatted records, each a whole array with x varying fastest: the x velocity, the y velocity, "
                     "the z velocity, the temperature and the pressure. The velocities and the temperature carry one layer of wall values on every "
                     "side; the pressure holds its cells only. The numbers are 8 bytes each in a double-precision run and 4 in a single-precision "
                     "one, and every record is framed by 4-byte length markers, as gfortran writes them.\n\n"
                     "The file holds the flow as it is when the solver returns: with time averaging on, the averaged velocity, temperature and "
                     "pressure, not the last instantaneous ones (those are in the checkpoint). The original's averaging routine adds the conduction "
                     "profile to the temperature when it finishes, so with time averaging on the temperature record is the full temperature, and "
                     "with it off the deviation from the conduction profile. The original never reads this file; to restart a run use "
                     "restart.resume_from_this_restart_file.")
            .cost("One copy of every field to the host and about five N^3 numbers written, once, at the end of the run.")
            .fortran("`Open (4, file='SteadyState.ddd')` in ConvMain_3D_Q2D.f90 and the five commented `Write (4)` lines after `Call Solution_time`")
            .bind([](auto& c) -> auto& { return c.writeSteadyStateDdd; }));
    add(Entry("output", "write_pres_av_dat_pressure_average")
            .summary("Needs time averaging.")
            .details("Pres_av.dat is a Tecplot point file with one line per grid cell, at the cell centre and with no wall layer. The program stops "
                     "at start-up with an explanation if time_averaging.accumulate_time_averages_and_fourier_modes is off, because there is no "
                     "average then.")
            .cost("One copy of the pressure to the host, and N^3 lines of text, once, at the end of the run.")
            .fortran("`Open (61, file='Pres_av.dat')` in ConvMain_3D_Q2D.f90 and the commented `Call Point_Write (... 61, 'Prs       ')` in Plot_Amplitude")
            .bind([](auto& c) -> auto& { return c.writePressureAverage; }));
    add(Entry("output", "add_conduction_profile_to_y_averaged_temperature")
            .summary("Tmpr_Yaverage.dat then shows the full temperature.")
            .details("Tmpr_Yaverage.dat then holds the full temperature, hot wall 1 to cold wall 0, instead of the deviation from the conduction "
                     "profile 1 - x / aspect ratio. The 2D Nusselt number printed at the end goes up by exactly 1 / aspect ratio (by 1 for a cube), "
                     "as in the original with the lines restored. The stream function, Psi_Yaverage.dat and the 2D kinetic energy do not change. "
                     "Leave it off for a 2D Nusselt number that agrees with the 3D one.")
            .fortran("The three commented lines `Tr(0:Nx2,k) = Tr(0:Nx2,k) + Teta(0:Nx2, Ny2/2, k)` in Average_flow, Yaverage.f90")
            .bind([](auto& c) -> auto& { return c.addConductionProfileToYAverage; }));
    add(Entry("output", "print_mesh_tables_to_conv_out")
            .details("The tables are N + 3 lines long per axis and go to Conv.out only, not to the terminal. As in the original, the z table carries "
                     "y's labels (`Y=`, `Hy12=`, `Y12=`, `HPy=`), because the original prints it with the y formats. Where a position is zero to "
                     "rounding, the original shows the leftover rounding (for example `0.9109E-16`) and this program shows exactly 0.000, "
                     "because the leftover depends on the maths library the program is built with.")
            .fortran("Subroutine PrMesh of prmesh.f90, called from Solution_time_Q2D.f90")
            .bind([](auto& c) -> auto& { return c.printMeshTables; }));

    // ------------------------------------------------------------------ gpu
    addFieldSharingSetting(settings);
    addGpuSettings(settings, "gpu.temperature", "temperature", "Helmholtz equation", true,
                   "The `EVD_Thomas (TmpNew ...` call in time_step_Q2D.f90",
                   [](auto& c) -> auto& { return c.gpuTemperature.device; }, [](auto& c) -> auto& { return c.gpuTemperature.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.velocity.x", "x velocity", "Helmholtz equation", true,
                   "The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90",
                   [](auto& c) -> auto& { return c.gpuVelocity.x.device; }, [](auto& c) -> auto& { return c.gpuVelocity.x.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.velocity.y", "y velocity", "Helmholtz equation", true,
                   "The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90",
                   [](auto& c) -> auto& { return c.gpuVelocity.y.device; }, [](auto& c) -> auto& { return c.gpuVelocity.y.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.velocity.z", "z velocity", "Helmholtz equation", true,
                   "The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90",
                   [](auto& c) -> auto& { return c.gpuVelocity.z.device; }, [](auto& c) -> auto& { return c.gpuVelocity.z.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.pressure", "pressure", "Poisson equation", false,
                   "The `EVDmethod (Dprs ...` call in time_step_Q2D.f90, with the `EVD_Thomas (Dprs ...` call beside it commented out",
                   [](auto& c) -> auto& { return c.gpuPressure.device; }, [](auto& c) -> auto& { return c.gpuPressure.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.electric_potential", "electric potential", "Poisson equation", false,
                   "The `EVDmethod (Potential ...` call in Get_Potential of EM_forcing.f90, with the `EVD_Thomas (Potential ...` call beside it commented out",
                   [](auto& c) -> auto& { return c.gpuPotential.device; }, [](auto& c) -> auto& { return c.gpuPotential.useThomasAlgorithm; });
    return settings;
}

/// @return `text` in lower case.
std::string lowerCase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return text;
}

/// @return The edit distance between two strings.
size_t editDistance(const std::string& a, const std::string& b) {
    std::vector<size_t> previous(b.size() + 1), current(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) previous[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        current[0] = i;
        for (size_t j = 1; j <= b.size(); ++j)
            current[j] = std::min({previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
        std::swap(previous, current);
    }
    return previous[b.size()];
}

/// @return The words of an underscore-separated name.
std::set<std::string> wordsOf(const std::string& name) {
    std::set<std::string> words;
    std::string word;
    for (char c : name + "_") {
        if (c == '_' || c == '.') {
            if (!word.empty()) words.insert(lowerCase(word));
            word.clear();
        } else {
            word += c;
        }
    }
    return words;
}

} // namespace

const std::vector<Setting>& allSettings() {
    static const std::vector<Setting> settings = buildSettings();
    return settings;
}

const std::vector<SectionInfo>& allSections() {
    static const std::vector<SectionInfo> sections = buildSections();
    return sections;
}

const SectionInfo* findSection(const std::string& path) {
    for (const SectionInfo& section : allSections())
        if (section.path == path) return &section;
    return nullptr;
}

const Setting* findSetting(const std::string& section, const std::string& key) {
    for (const Setting& setting : allSettings())
        if (setting.section == section && setting.name == key) return &setting;
    return nullptr;
}

std::vector<std::string> closestNames(const std::string& wanted, const std::vector<std::string>& candidates) {
    const std::string target = lowerCase(wanted);
    const std::set<std::string> targetWords = wordsOf(target);
    std::vector<std::pair<double, std::string>> scored;
    for (const std::string& candidate : candidates) {
        const std::string name = lowerCase(candidate);
        const double longest = (double)std::max(target.size(), name.size());
        double score = longest == 0 ? 0.0 : 1.0 - (double)editDistance(target, name) / longest;
        const std::set<std::string> nameWords = wordsOf(name);
        size_t shared = 0;
        for (const std::string& word : targetWords) shared += nameWords.count(word);
        if (!targetWords.empty() && !nameWords.empty())
            score = std::max(score, (double)shared / (double)std::max(targetWords.size(), nameWords.size()) * 0.9);
        const bool oneContainsTheOther = (target.size() >= 3 && name.find(target) != std::string::npos) || (name.size() >= 3 && target.find(name) != std::string::npos);
        if (oneContainsTheOther) score = std::max(score, 0.8);
        if (score >= 0.5) scored.emplace_back(score, candidate);
    }
    std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> best;
    for (size_t i = 0; i < scored.size() && i < 3; ++i) best.push_back(scored[i].second);
    return best;
}

} // namespace config_schema
