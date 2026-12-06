/**
 * @file test_alex_defaults.cpp
 * @brief GoogleTest suite stating, for every setting of the JSON file, what Alex's original Fortran program does about it, and
 * checking that the setting's default is that.
 *
 * The aim is that a file which says nothing about a setting makes this program do what the original does, so that Alex, who edits
 * the JSON file and nothing else, gets his program unless he asks for something else. The original has no defaults as such: its
 * numbers sit in Conv.dat, and its other choices are what its source does or has commented out. So there are three kinds of
 * setting, and the table below places each setting in one of them, with the line of the original that decides it:
 *
 *  - the original reads it from Conv.dat and a file need not give it: the default is what the Conv.dat the original ships with holds;
 *  - the original has no Conv.dat entry for it, and its source either does the thing without being asked (the default is on) or
 *    has the code commented out or never uses it (the default is off);
 *  - the original has no such setting at all (where a GPU is, say), and the setting says so in its documentation.
 *
 * A setting that Conv.dat must give, the grid and the physics, has no default; the example file shows the shipped Conv.dat's
 * value of each.
 *
 * The Conv.dat below is the one in CFDSolverOrig, and the file names and line numbers are those of CFDSolverOrig/src. If the
 * original changes, the copy and the table change with it, and this suite then says which default is no longer its.
 */
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "MarkdownTables.h"
#include "SimulationConfigSchema.h"

using config_schema::Setting;
using nlohmann::json;

namespace {

/// The Conv.dat that CFDSolverOrig ships with, without the blanks that end some of its lines.
const char* const kOriginalConvDat = R"CONV(1.0                   Aspect ratio
1.0                  Width ratio
1.85185185D+07                Grashof number
0.0                   Biot number
0.054                  Prandtl number
1000.                  Hartmann number
100                    Nx
100                    Ny
100                    Nz
0.0000001               Eps
0.000001                EpsCnv
9000                  ItMax
0.0001                   Htime
0.1                   Time
1000                  Iprint (I5) (<0 - read initial data from file)
  1                 Icheck (=0, if check)
  0                 Iexcl  (<0 - only temperrature, >0 - only fluid flow)
  1                 Istat (0 - stationary equation for temperature, 1 - time-dependent))
  0                 EVD_BCx (0 - Dirichlet, 1 - Neumann)
  1                 EVD_BCy (0 - Dirichlet, 1 - Neumann)
  1                 EVD_BCz (0 - Dirichlet, 1 - Neumann)
  1                 EVD_Pot (0 - Dirichlet, 1 - Neumann)
  1
  1
 20                 Number of CPUs
  1                 I_Fourier (0 - make fourier integrals)
  1                 N_Fourier (number of Fourier modes)
1.17114                Omega1 (first fourier frequency)
3.32                Omega2 (second Fourier frequency)
)CONV";

/// The numbers of a Conv.dat, read as ConvMain_3D_Q2D.f90 reads them.
class ConvDat {
public:
    /**
     * @brief Reads the variables of lines 51 to 62 of ConvMain_3D_Q2D.f90 in the order its Read statements take them, one to a line, and keeps the lines after N_Fourier.
     * @param text The text of the file.
     * @throws std::runtime_error if a line is missing or does not begin with a number.
     */
    explicit ConvDat(const std::string& text) {
        static const char* const readOrder[] = {"AspRa", "WidRa", "Gr", "Bi", "Prandtl", "Hartmann", "Nx", "Ny", "Nz", "Eps", "EpsCnv", "ItMax",
                                                "Htime", "Time", "Iprint", "Icheck", "Iexcl", "Istat", "EVD_BCx", "EVD_BCy", "EVD_BCz",
                                                "EVD_Pot_X", "EVD_Pot_Y", "EVD_Pot_Z", "Ncpus", "I_Fourier", "N_Fourier"};
        std::istringstream lines(text);
        std::string line;
        for (const char* name : readOrder) {
            if (!std::getline(lines, line)) throw std::runtime_error(std::string("Conv.dat has no line for ") + name);
            variables_[name] = numberAtStartOf(line);
        }
        while (std::getline(lines, line)) omegaLines_.push_back(numberAtStartOf(line));
    }

    /// @return The value the file gives the variable `name`.
    double operator()(const std::string& name) const { return variables_.at(name); }

    /// @return The numbers on the lines after N_Fourier: the ones Omega(i) would be read from.
    const std::vector<double>& omegaLines() const { return omegaLines_; }

    /// @return The name of every variable the file gives, in the original's spelling.
    std::set<std::string> names() const {
        std::set<std::string> result;
        for (const auto& entry : variables_) result.insert(entry.first);
        return result;
    }

private:
    /// @return The number that begins `line`, with Fortran's D for the exponent allowed.
    static double numberAtStartOf(std::string line) {
        const size_t first = line.find_first_not_of(' ');
        if (first == std::string::npos) throw std::runtime_error("a line of Conv.dat is blank");
        std::string token = line.substr(first, line.find(' ', first) - first);
        for (char& c : token)
            if (c == 'D' || c == 'd') c = 'e';
        return std::stod(token);
    }

    std::map<std::string, double> variables_;
    std::vector<double> omegaLines_;
};

/// @brief What the original does about one setting, and where its source says so.
struct Row {
    /// @brief How the original decides the setting.
    enum class Kind {
        ReadFromConvDat,      ///< Conv.dat holds it and a file need not give it: the default is the value in the shipped Conv.dat.
        DecidedBySource,      ///< The source does it (on) or has it commented out or unused (off): the default is that.
        MustBeGiven,          ///< Conv.dat must hold it, so the file must give it: no default, and the example shows the shipped value.
        NothingLikeItThere    ///< The original has no such setting: the default is this program's own, and the documentation says "None".
    };

    std::string path;                               ///< The setting's dotted path.
    Kind kind;                                      ///< How the original decides it.
    std::function<json(const ConvDat&)> value;      ///< What the original does or reads, as the JSON the setting holds.
    std::string source;                             ///< The line or lines of the original that decide it.
    std::vector<std::string> convDatVariables;      ///< The variables of Conv.dat that the value comes from.
    std::function<json(const ConvDat&)> shownByExample; ///< What the example file shows, if that differs from `value`; empty if it is the same.
};

/// @return A value that does not come from Conv.dat.
std::function<json(const ConvDat&)> constant(const json& value) {
    return [value](const ConvDat&) { return value; };
}

/// @return What Conv.dat holds as `name`.
std::function<json(const ConvDat&)> convDat(const std::string& name) {
    return [name](const ConvDat& conv) { return json(conv(name)); };
}

/// @return What Conv.dat holds as `name`, as a whole number.
std::function<json(const ConvDat&)> convDatWholeNumber(const std::string& name) {
    return [name](const ConvDat& conv) { return json((long long)conv(name)); };
}

/// @return The name of the boundary kind that a Conv.dat 0 or 1 stands for.
std::function<json(const ConvDat&)> boundaryKindOf(const std::string& name) {
    return [name](const ConvDat& conv) {
        const double code = conv(name);
        if (code != 0.0 && code != 1.0) throw std::runtime_error(name + " is neither 0 nor 1");
        return json(code == 0.0 ? "dirichlet" : "neumann");
    };
}

/// @return Whether the Conv.dat variable `name` is 0, which for Icheck, Istat and I_Fourier means that the feature is on, as the JSON switch holds it.
std::function<json(const ConvDat&)> onWhenZero(const std::string& name) {
    return [name](const ConvDat& conv) { return json(conv(name) == 0.0); };
}

/// @return The table of every setting, in the order of the documentation.
std::vector<Row> theOriginalsBehaviour() {
    using Kind = Row::Kind;
    const std::string time = "Solution_time_Q2D.f90";
    const std::string main = "ConvMain_3D_Q2D.f90";
    const std::string step = "time_step_Q2D.f90";
    const std::string mesh = "MeshStretch.f90";
    const std::string init = "init_3D.f90";
    return {
        {"grid.grid_length_x", Kind::MustBeGiven, convDatWholeNumber("Nx"), main + ":52 reads Nx from Conv.dat", {"Nx"}, {}},
        {"grid.grid_length_y", Kind::MustBeGiven, convDatWholeNumber("Ny"), main + ":52 reads Ny from Conv.dat", {"Ny"}, {}},
        {"grid.grid_length_z", Kind::MustBeGiven, convDatWholeNumber("Nz"), main + ":52 reads Nz from Conv.dat", {"Nz"}, {}},

        {"physics.aspect_ratio", Kind::MustBeGiven, convDat("AspRa"), main + ":51 reads AspRa from Conv.dat", {"AspRa"}, {}},
        {"physics.width_ratio", Kind::MustBeGiven, convDat("WidRa"), main + ":51 reads WidRa from Conv.dat", {"WidRa"}, {}},
        {"physics.grashof", Kind::MustBeGiven, convDat("Gr"), main + ":51 reads Gr from Conv.dat", {"Gr"}, {}},
        {"physics.biot", Kind::MustBeGiven, convDat("Bi"), main + ":51 reads Bi from Conv.dat", {"Bi"}, {}},
        {"physics.prandtl", Kind::MustBeGiven, convDat("Prandtl"), main + ":51 reads Prandtl from Conv.dat", {"Prandtl"}, {}},
        {"physics.hartmann", Kind::MustBeGiven, convDat("Hartmann"), main + ":51 reads Hartmann from Conv.dat", {"Hartmann"}, {}},
        {"physics.divide_gravitational_scale_by_hartmann_number", Kind::DecidedBySource, constant(false),
         main + ":76 `DGr = DGr / Hartmann` is a comment", {}, {}},

        {"numerics.time_step_size", Kind::ReadFromConvDat, convDat("Htime"), main + ":55 reads Htime from Conv.dat", {"Htime"}, {}},
        {"numerics.delta_t", Kind::MustBeGiven, convDat("Time"), main + ":55 reads Time from Conv.dat", {"Time"}, {}},
        {"numerics.stop_early_when_largest_residual_is_below", Kind::ReadFromConvDat, convDat("EpsCnv"),
         main + ":53 reads EpsCnv from Conv.dat; " + time + ":109 stops once the largest residual is below it", {"EpsCnv"}, {}},
        {"numerics.include_pressure_correction_residual_in_stop_test", Kind::DecidedBySource, constant(false),
         time + ":107 tests max(RNSx, RNSy, RNSz, RTmpr); the variant with RDP is a comment", {}, {}},
        {"numerics.maximum_number_of_time_steps", Kind::ReadFromConvDat, convDatWholeNumber("ItMax"),
         main + ":54 reads ItMax from Conv.dat", {"ItMax"}, {}},
        {"numerics.stop_run_when_maximum_number_of_time_steps_is_reached", Kind::DecidedBySource, constant(false),
         main + ":54 reads ItMax and lines 67 and 72 print it; " + time + ":109 and :111 are the only two ways out of the time loop and neither looks at it", {}, {}},
        {"numerics.eps_value_not_used_by_the_solver", Kind::ReadFromConvDat, convDat("Eps"),
         main + ":53 reads Eps from Conv.dat; lines 67 and 72 print it and nothing uses it", {"Eps"}, {}},
        {"numerics.print_every_n_steps", Kind::ReadFromConvDat, convDatWholeNumber("Iprint"),
         main + ":56 reads Iprint from Conv.dat; " + time + ":93 to :103 print every Iprint steps", {"Iprint"}, {}},
        {"numerics.floating_point_precision", Kind::NothingLikeItThere, constant("double"),
         "the original is double precision throughout (constants like 1.85D7) and has no single precision mode", {}, {}},

        {"initial_conditions.initial_temperature_deviation_everywhere", Kind::DecidedBySource, constant(1e-6), init + ":45 `Tmpr = 1.D-06`", {}, {}},
        {"initial_conditions.initial_x_velocity_everywhere", Kind::DecidedBySource, constant(10e-6), init + ":41 `VMx = 10.D-06`", {}, {}},
        {"initial_conditions.initial_y_velocity_everywhere", Kind::DecidedBySource, constant(1e-6), init + ":42 `VMy = 1.D-06`", {}, {}},
        {"initial_conditions.initial_z_velocity_everywhere", Kind::DecidedBySource, constant(1e-6), init + ":43 `VMz = 1.D-06`", {}, {}},
        {"initial_conditions.initial_pressure_everywhere", Kind::DecidedBySource, constant(1e-6), init + ":44 `Prs = 1.D-06`", {}, {}},
        {"initial_conditions.read_initial_fields_from_this_file", Kind::NothingLikeItThere, constant(nullptr),
         "the original starts from the constants above, or from Conv.ddd, and cannot read a field cell by cell from a text file", {}, {}},

        {"temperature.solve_as_stationary_without_time_derivative", Kind::ReadFromConvDat, onWhenZero("Istat"),
         main + ":57 reads Istat from Conv.dat; :92 to :96 take the stationary equation when Istat is 0", {"Istat"}, {}},
        {"temperature.boundary_x1", Kind::MustBeGiven, boundaryKindOf("EVD_BCx"), main + ":58 reads EVD_BCx from Conv.dat", {"EVD_BCx"}, {}},
        {"temperature.boundary_x2", Kind::MustBeGiven, boundaryKindOf("EVD_BCx"), main + ":58 reads EVD_BCx from Conv.dat", {"EVD_BCx"}, {}},
        {"temperature.boundary_y1", Kind::MustBeGiven, boundaryKindOf("EVD_BCy"), main + ":58 reads EVD_BCy from Conv.dat", {"EVD_BCy"}, {}},
        {"temperature.boundary_y2", Kind::MustBeGiven, boundaryKindOf("EVD_BCy"), main + ":58 reads EVD_BCy from Conv.dat", {"EVD_BCy"}, {}},
        {"temperature.boundary_z1", Kind::MustBeGiven, boundaryKindOf("EVD_BCz"), main + ":58 reads EVD_BCz from Conv.dat", {"EVD_BCz"}, {}},
        {"temperature.boundary_z2", Kind::MustBeGiven, boundaryKindOf("EVD_BCz"), main + ":58 reads EVD_BCz from Conv.dat", {"EVD_BCz"}, {}},

        {"electric_potential.boundary_x1", Kind::MustBeGiven, boundaryKindOf("EVD_Pot_X"), main + ":59 reads EVD_Pot_X from Conv.dat", {"EVD_Pot_X"}, {}},
        {"electric_potential.boundary_x2", Kind::MustBeGiven, boundaryKindOf("EVD_Pot_X"), main + ":59 reads EVD_Pot_X from Conv.dat", {"EVD_Pot_X"}, {}},
        {"electric_potential.boundary_y1", Kind::MustBeGiven, boundaryKindOf("EVD_Pot_Y"), main + ":59 reads EVD_Pot_Y from Conv.dat", {"EVD_Pot_Y"}, {}},
        {"electric_potential.boundary_y2", Kind::MustBeGiven, boundaryKindOf("EVD_Pot_Y"), main + ":59 reads EVD_Pot_Y from Conv.dat", {"EVD_Pot_Y"}, {}},
        {"electric_potential.boundary_z1", Kind::MustBeGiven, boundaryKindOf("EVD_Pot_Z"), main + ":59 reads EVD_Pot_Z from Conv.dat", {"EVD_Pot_Z"}, {}},
        {"electric_potential.boundary_z2", Kind::MustBeGiven, boundaryKindOf("EVD_Pot_Z"), main + ":59 reads EVD_Pot_Z from Conv.dat", {"EVD_Pot_Z"}, {}},

        {"mesh.tanh_clustering_strength_for_all_axes", Kind::DecidedBySource, constant(10.0), mesh + ":22 `s = 10.d0` and :24 to :26 give it to delta_x, delta_y and delta_z", {}, {}},
        {"mesh.tanh_clustering_strength_along_x_overriding_the_all_axes_value", Kind::DecidedBySource, constant(nullptr), mesh + ":24 `delta_x = s`: no axis has a value of its own", {}, {}},
        {"mesh.tanh_clustering_strength_along_y_overriding_the_all_axes_value", Kind::DecidedBySource, constant(nullptr), mesh + ":25 `delta_y = s`: no axis has a value of its own", {}, {}},
        {"mesh.tanh_clustering_strength_along_z_overriding_the_all_axes_value", Kind::DecidedBySource, constant(nullptr), mesh + ":26 `delta_z = s`: no axis has a value of its own", {}, {}},
        {"mesh.apply_tanh_clustering_towards_walls", Kind::DecidedBySource, constant(true), mesh + ":40, :74 and :107 are the tanh lines, and they are active", {}, {}},
        {"mesh.apply_sine_distortion_before_tanh_clustering", Kind::DecidedBySource, constant(false), mesh + ":38, :72 and :105 are the sine lines, and they are comments", {}, {}},
        {"mesh.sine_distortion_amplitude_along_x", Kind::DecidedBySource, constant(0.12), mesh + ":18 `a = 0.12D0`", {}, {}},
        {"mesh.sine_distortion_amplitude_along_y", Kind::DecidedBySource, constant(0.12), mesh + ":19 `b = 0.12D0`", {}, {}},
        {"mesh.sine_distortion_amplitude_along_z", Kind::DecidedBySource, constant(0.12), mesh + ":20 `c = 0.12D0`", {}, {}},
        {"mesh.sine_distortion_number_of_waves_along_x", Kind::NothingLikeItThere, constant(1), "the commented sine line has one wave, Sin(2 Pi X), and no setting for another", {}, {}},
        {"mesh.sine_distortion_number_of_waves_along_y", Kind::NothingLikeItThere, constant(1), "the commented sine line has one wave, Sin(2 Pi Y), and no setting for another", {}, {}},
        {"mesh.sine_distortion_number_of_waves_along_z", Kind::NothingLikeItThere, constant(1), "the commented sine line has one wave, Sin(2 Pi Z), and no setting for another", {}, {}},
        {"mesh.read_grid_line_positions_from_this_file", Kind::NothingLikeItThere, constant(nullptr), "the original builds its mesh with the tanh law and cannot read one", {}, {}},

        {"time_averaging.accumulate_time_averages_and_fourier_modes", Kind::ReadFromConvDat, onWhenZero("I_Fourier"),
         main + ":62 reads I_Fourier from Conv.dat; " + time + ":88 and :130 act only when it is 0", {"I_Fourier"}, {}},
        {"time_averaging.fourier_angular_frequencies", Kind::ReadFromConvDat,
         [](const ConvDat& conv) {
             json frequencies = json::array();
             for (int i = 0; i < (int)conv("N_Fourier"); ++i) frequencies.push_back(conv.omegaLines().at(i));
             return frequencies;
         },
         main + ":62 reads N_Fourier from Conv.dat and :148 to :152 read Omega(1) to Omega(N_Fourier) from the lines after it, when I_Fourier is 0",
         {"N_Fourier"},
         [](const ConvDat& conv) { return json(conv.omegaLines()); }},

        {"diagnostics.print_conservation_checks_to_terminal", Kind::ReadFromConvDat, onWhenZero("Icheck"),
         main + ":57 reads Icheck from Conv.dat; " + step + ":199 `If (Icheck .EQ. 0) Call Check`", {"Icheck"}, {}},
        {"diagnostics.conservation_check_every_this_many_time_steps", Kind::DecidedBySource, constant(1),
         step + ":199 is in the step, so the check runs at every step", {}, {}},
        {"diagnostics.equation_selection_iexcl_not_used_by_the_solver", Kind::ReadFromConvDat,
         [](const ConvDat& conv) {
             if (conv("Iexcl") != 0.0) throw std::runtime_error("the table knows only the Iexcl = 0 of the shipped Conv.dat");
             return json("full");
         },
         main + ":57 reads Iexcl from Conv.dat; :101 to :110 print a message about it and nothing else uses it", {"Iexcl"}, {}},

        {"history_probe.x_position_of_probe", Kind::DecidedBySource, constant(0.05), time + ":37 takes the cell centre nearest x = 0.05", {}, {}},
        {"history_probe.y_position_of_probe", Kind::DecidedBySource, constant(nullptr), time + ":35 `j_y_write = Ny2 / 2`: the middle cell", {}, {}},
        {"history_probe.z_position_of_probe", Kind::DecidedBySource, constant(nullptr), time + ":34 `k_z_write = Nz2 / 2`: the middle cell", {}, {}},
        {"history_probe.x_positions_of_extra_probes", Kind::NothingLikeItThere, constant(json::array()),
         "the original has the one probe, which the three settings above decide, and no way to ask for more", {}, {}},
        {"history_probe.y_positions_of_extra_probes", Kind::NothingLikeItThere, constant(json::array()),
         "the original has the one probe, which the three settings above decide, and no way to ask for more", {}, {}},
        {"history_probe.z_positions_of_extra_probes", Kind::NothingLikeItThere, constant(json::array()),
         "the original has the one probe, which the three settings above decide, and no way to ask for more", {}, {}},

        {"restart.resume_from_this_restart_file", Kind::ReadFromConvDat,
         [](const ConvDat& conv) {
             if (conv("Iprint") < 0.0) throw std::runtime_error("the table knows only the positive Iprint of the shipped Conv.dat");
             return json(nullptr);
         },
         init + ":17 reads the restart file only when Iprint is negative, and the shipped Conv.dat's is positive", {"Iprint"}, {}},
        {"restart.restart_file_format", Kind::NothingLikeItThere, constant("detect_from_the_file_itself"), "the original reads only Conv.ddd, with no format to choose", {}, {}},
        {"restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs", Kind::DecidedBySource, constant(false),
         "Mesh_Intrp.f90 is a separate program, run by hand; " + main + " never interpolates", {}, {}},
        {"restart.reset_clock_to_zero_after_reading", Kind::DecidedBySource, constant(false), init + ":35 `Tstart = 0.d0` after the restart reads is a comment", {}, {}},
        {"restart.write_checkpoint_every_this_many_time_steps", Kind::ReadFromConvDat, convDatWholeNumber("Iprint"),
         time + ":93 to :98 call Outp, which rewrites Conv.ddd, every Iprint steps", {"Iprint"}, {}},
        {"restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint", Kind::DecidedBySource, constant(true),
         "outp_3D.f90:16 to :29 write Conv.ddd, and " + time + ":98 and :119 call it every Iprint steps and at the end", {}, {}},

        {"output.output_directory", Kind::NothingLikeItThere, constant("."), "the original opens its files by name alone, so they go into the folder it is run from", {}, {}},
        {"output.write_serie_dat_and_history_dat", Kind::DecidedBySource, constant(true), time + ":85 and :86 write Serie.dat and History.dat", {}, {}},
        {"output.write_serie_dat_and_history_dat_every_this_many_time_steps", Kind::DecidedBySource, constant(1),
         time + ":27 `Nwrite = 1` and its guard at :82 is a comment, so every step is written", {}, {}},
        {"output.write_wall_clock_seconds_to_cpu_dat", Kind::DecidedBySource, constant(false), main + ":45 opens Cpu.dat and nothing writes to unit 77", {}, {}},
        {"output.print_initial_nusselt_and_kinetic_energy", Kind::DecidedBySource, constant(true), time + ":60 prints Initial: Nu= and Ekin=", {}, {}},
        {"output.write_tecplot_field_snapshots_at_end_of_run", Kind::DecidedBySource, constant(false), time + ":122 to :128 are comments", {}, {}},
        {"output.write_tecplot_field_snapshots_every_this_many_time_steps", Kind::NothingLikeItThere, constant(0), "the original writes its six field files once, after the time loop, and those lines are comments", {}, {}},
        {"output.write_steady_state_ddd_at_end_of_run", Kind::DecidedBySource, constant(false), main + ":162 to :166 `Write (4)` are comments", {}, {}},
        {"output.write_pres_av_dat_pressure_average", Kind::DecidedBySource, constant(false), time + ":211 `Call Point_Write (... 61, 'Prs')` is a comment", {}, {}},
        {"output.add_conduction_profile_to_y_averaged_temperature", Kind::DecidedBySource, constant(false), "Yaverage.f90:25 to :27 are comments", {}, {}},
        {"output.print_mesh_tables_to_conv_out", Kind::DecidedBySource, constant(true), time + ":32 `Call PrMesh`", {}, {}},
        {"output.append_to_an_existing_conv_out_instead_of_replacing_it", Kind::DecidedBySource, constant(false),
         main + ":26 opens Conv.out with status='unknown' and no position='append', so each run replaces it; :43 to :45 open Serie.dat, History.dat and Cpu.dat for appending", {}, {}},

        {"gpu.temperature.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(1), "the original ran on the CPU", {}, {}},
        {"gpu.temperature.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":46 `Call EVD_Thomas (TmpNew`", {}, {}},
        {"gpu.velocity_x.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(0), "the original ran on the CPU", {}, {}},
        {"gpu.velocity_x.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":106 `Call EVD_Thomas (VMxNew`", {}, {}},
        {"gpu.velocity_y.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(1), "the original ran on the CPU", {}, {}},
        {"gpu.velocity_y.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":115 `Call EVD_Thomas (VMyNew`", {}, {}},
        {"gpu.velocity_z.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(0), "the original ran on the CPU", {}, {}},
        {"gpu.velocity_z.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":124 `Call EVD_Thomas (VMzNew`", {}, {}},
        {"gpu.how_gpus_share_fields", Kind::NothingLikeItThere, constant("automatic"), "the original ran on the CPU", {}, {}},
        {"gpu.pressure.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(1), "the original ran on the CPU", {}, {}},
        {"gpu.pressure.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(false), step + ":157 `Call EVDmethod (Dprs`, with the EVD_Thomas call at :150 a comment", {}, {}},
        {"gpu.electric_potential.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(0), "the original ran on the CPU", {}, {}},
        {"gpu.electric_potential.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(false),
         "EM_forcing.f90:30 `Call EVDmethod (Potential`, with the EVD_Thomas call at :36 a comment", {}, {}},
    };
}

/// @return The setting with the dotted path `path`, or nullptr.
const Setting* settingAt(const std::string& path) {
    for (const Setting& setting : config_schema::allSettings())
        if (setting.path() == path) return &setting;
    return nullptr;
}

/// @return The path of a file that ships in cfdSolver's source folder, found from the place of this test file, which is two folders below the project root.
std::string shippedFilePath(const std::string& name) {
    return (std::filesystem::path(__FILE__).parent_path() / ".." / ".." / "src" / "cfdSolver" / name).lexically_normal().string();
}

/// @return The path of a document of cfdSolver, which ships in the folder docs/cfdSolver of the project, found from the place of this test file, which is two folders below the project root.
std::string solverDocumentPath(const std::string& name) {
    return (std::filesystem::path(__FILE__).parent_path() / ".." / ".." / "docs" / "cfdSolver" / name).lexically_normal().string();
}

/// @return Everything in the file, or a message saying that it cannot be opened.
std::string wholeFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "COULD NOT OPEN " + path;
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// @return The path of the default configuration for `machine`, which ships in the folder exampleConfigs of cfdSolver's source folder.
std::string shippedExampleFilePath(config_schema::ExampleFor machine) { return shippedFilePath("exampleConfigs/" + config_schema::exampleFileName(machine)); }

/// @return The two kinds of computer that a default configuration is written for.
std::vector<config_schema::ExampleFor> bothMachines() { return {config_schema::ExampleFor::OneGpu, config_schema::ExampleFor::TwoGpus}; }

/// Checks that the default configuration for `machine` holds, for every setting that Conv.dat holds, the number that the original's Conv.dat holds.
void expectTheFileShowsTheValuesOfTheConvDat(config_schema::ExampleFor machine) {
    const std::string fileName = config_schema::exampleFileName(machine);
    const std::string text = wholeFile(shippedExampleFilePath(machine));
    ASSERT_NE(text.rfind("COULD NOT OPEN", 0), 0u) << text;
    const config_schema::LoadedConfig example = config_schema::loadConfig(text, fileName);
    const ConvDat conv(kOriginalConvDat);
    int compared = 0;
    for (const Row& row : theOriginalsBehaviour()) {
        if (row.convDatVariables.empty()) continue;
        const Setting* setting = settingAt(row.path);
        ASSERT_NE(setting, nullptr) << row.path;
        const json shown = setting->valueOf(example.config);
        const json expected = row.shownByExample ? row.shownByExample(conv) : row.value(conv);
        EXPECT_EQ(shown, expected) << row.path << " in " << fileName << " is not what the original's Conv.dat holds: " << row.source;
        EXPECT_TRUE(example.settingsGivenByFile.count(row.path)) << row.path << " is missing from " << fileName;
        ++compared;
    }
    EXPECT_GE(compared, 25);
}

} // namespace

TEST(AlexDefaultsTest, TheConvDatTheOriginalShipsIsReadAsItsSourceReadsIt) {
    const ConvDat conv(kOriginalConvDat);
    EXPECT_EQ(conv("Nx"), 100);
    EXPECT_EQ(conv("Ny"), 100);
    EXPECT_EQ(conv("Nz"), 100);
    EXPECT_EQ(conv("Gr"), 18518518.5) << "1.85185185D+07, with Fortran's D";
    EXPECT_EQ(conv("Hartmann"), 1000.0);
    EXPECT_EQ(conv("Htime"), 0.0001);
    EXPECT_EQ(conv("Time"), 0.1);
    EXPECT_EQ(conv("EpsCnv"), 0.000001);
    EXPECT_EQ(conv("Eps"), 0.0000001);
    EXPECT_EQ(conv("ItMax"), 9000);
    EXPECT_EQ(conv("Iprint"), 1000);
    EXPECT_EQ(conv("Icheck"), 1);
    EXPECT_EQ(conv("Istat"), 1);
    EXPECT_EQ(conv("EVD_BCx"), 0);
    EXPECT_EQ(conv("EVD_BCy"), 1);
    EXPECT_EQ(conv("EVD_BCz"), 1);
    EXPECT_EQ(conv("EVD_Pot_X"), 1);
    EXPECT_EQ(conv("EVD_Pot_Y"), 1);
    EXPECT_EQ(conv("EVD_Pot_Z"), 1);
    EXPECT_EQ(conv("Ncpus"), 20);
    EXPECT_EQ(conv("I_Fourier"), 1) << "1 means the Fourier integrals are not made";
    EXPECT_EQ(conv("N_Fourier"), 1);
    EXPECT_EQ(conv.omegaLines(), (std::vector<double>{1.17114, 3.32}));
}

/**
 * Every setting is placed in one of the original's three ways of deciding things, exactly once, and every variable that Conv.dat
 * gives has a setting except the number of CPUs, which has no meaning on a GPU.
 */
TEST(AlexDefaultsTest, EverySettingIsPlacedExactlyOnceAndEveryConvDatVariableHasASetting) {
    std::set<std::string> placed;
    for (const Row& row : theOriginalsBehaviour()) {
        EXPECT_TRUE(placed.insert(row.path).second) << row.path << " is in the table twice";
        EXPECT_NE(settingAt(row.path), nullptr) << row.path << " is in the table but is not a setting";
        EXPECT_FALSE(row.source.empty()) << row.path << " names no line of the original";
    }
    for (const Setting& setting : config_schema::allSettings()) EXPECT_TRUE(placed.count(setting.path())) << setting.path() << " is not in the table of what the original does";

    std::set<std::string> covered{"Ncpus"};
    for (const Row& row : theOriginalsBehaviour())
        for (const std::string& variable : row.convDatVariables) covered.insert(variable);
    EXPECT_EQ(covered, ConvDat(kOriginalConvDat).names()) << "a variable that Conv.dat gives has no setting, or the table names one it does not give";
}

TEST(AlexDefaultsTest, EveryDefaultIsWhatTheOriginalDoes) {
    const ConvDat conv(kOriginalConvDat);
    const SimulationConfig defaults;
    int checked = 0;
    for (const Row& row : theOriginalsBehaviour()) {
        if (row.kind == Row::Kind::MustBeGiven) continue;
        const Setting* setting = settingAt(row.path);
        ASSERT_NE(setting, nullptr) << row.path;
        EXPECT_FALSE(setting->isRequired) << row.path << " has a default in the original, so a file need not give it";
        EXPECT_EQ(setting->valueOf(defaults), row.value(conv)) << row.path << " defaults to something the original does not do: " << row.source;
        ++checked;
    }
    EXPECT_GE(checked, 55);
}

TEST(AlexDefaultsTest, ASettingThatConvDatMustGiveIsRequiredAndHasNoDefault) {
    int required = 0;
    for (const Row& row : theOriginalsBehaviour()) {
        const Setting* setting = settingAt(row.path);
        ASSERT_NE(setting, nullptr) << row.path;
        EXPECT_EQ(setting->isRequired, row.kind == Row::Kind::MustBeGiven) << row.path << ": " << row.source;
        required += setting->isRequired;
    }
    EXPECT_EQ(required, 22) << "the grid, the six physical numbers, the time to advance, and the twelve boundary kinds";
}

TEST(AlexDefaultsTest, ASettingThatTheOriginalHasNothingLikeSaysSoInItsDocumentation) {
    for (const Row& row : theOriginalsBehaviour()) {
        if (row.kind != Row::Kind::NothingLikeItThere) continue;
        const Setting* setting = settingAt(row.path);
        ASSERT_NE(setting, nullptr) << row.path;
        EXPECT_EQ(setting->fortranOrigin.rfind("None", 0), 0u) << row.path << " is documented as replacing: " << setting->fortranOrigin;
    }
    const Setting* stepLimit = settingAt("numerics.stop_run_when_maximum_number_of_time_steps_is_reached");
    ASSERT_NE(stepLimit, nullptr);
    EXPECT_EQ(stepLimit->fortranOrigin.rfind("None", 0), 0u) << "the original has no step limit, so the switch for one is new";
}

/**
 * The default configurations are what Alex copies and edits, so each number in them is the number of the Conv.dat he has been running with,
 * for every setting that Conv.dat holds, whether his computer has one GPU or two. The one place where a file shows more than the original
 * would use is the list of Fourier frequencies: it gives both Omega lines of the Conv.dat, although the N_Fourier of 1 makes the original
 * read only the first; the file says so beside the list.
 */
TEST(AlexDefaultsTest, TheDefaultConfigFilesShowTheValuesOfTheConvDatTheOriginalShips) {
    for (config_schema::ExampleFor machine : bothMachines()) expectTheFileShowsTheValuesOfTheConvDat(machine);
}

/**
 * exampleConfigs/basicTest.json is the file the README sends Alex to for a first trial. Like every file that ships, it gives every setting,
 * and it differs from the default configuration for one GPU, which every computer can run, only in the numbers that make the case tiny and
 * put its files in a folder of their own.
 */
TEST(AlexDefaultsTest, TheBasicTestFileGivesEverySettingAndOnlyShrinksTheCase) {
    const std::string text = wholeFile(shippedFilePath("exampleConfigs/basicTest.json"));
    ASSERT_NE(text.rfind("COULD NOT OPEN", 0), 0u) << text;
    const config_schema::LoadedConfig basic = config_schema::loadConfig(text, "exampleConfigs/basicTest.json");
    const std::string oneGpuFile = config_schema::exampleFileName(config_schema::ExampleFor::OneGpu);
    const config_schema::LoadedConfig example = config_schema::loadConfig(wholeFile(shippedExampleFilePath(config_schema::ExampleFor::OneGpu)), oneGpuFile);
    std::set<std::string> everySetting;
    for (const Setting& setting : config_schema::allSettings()) everySetting.insert(setting.path());
    EXPECT_EQ(basic.settingsGivenByFile, everySetting) << "basicTest.json must give every setting";
    const std::set<std::string> shrunk = {"grid.grid_length_x", "grid.grid_length_y", "grid.grid_length_z", "physics.grashof", "physics.hartmann",
                                          "numerics.delta_t", "numerics.stop_early_when_largest_residual_is_below", "numerics.print_every_n_steps",
                                          "output.output_directory"};
    for (const Setting& setting : config_schema::allSettings()) {
        if (shrunk.count(setting.path())) {
            EXPECT_NE(setting.valueOf(basic.config), setting.valueOf(example.config)) << setting.path();
        } else {
            EXPECT_EQ(setting.valueOf(basic.config), setting.valueOf(example.config)) << setting.path();
        }
    }
    EXPECT_EQ(basic.config.fieldDevices(), std::set<int>{0}) << "the trial would not run on a machine with one GPU";
}

/**
 * The guide has a table of the lines of Conv.dat, in the original's own spelling, and says where each went. Every variable that the
 * shipped Conv.dat gives has a row of its own in that table, in the first column, and the row names the setting that it became. A
 * sentence elsewhere in the guide that happens to use the name does not stand in for the row.
 */
TEST(AlexDefaultsTest, TheGuideSaysWhereEveryLineOfConvDatWent) {
    const std::string guide = wholeFile(solverDocumentPath("CONFIG_GUIDE.md"));
    ASSERT_NE(guide.rfind("COULD NOT OPEN", 0), 0u) << guide;
    for (const std::string& variable : ConvDat(kOriginalConvDat).names())
        EXPECT_FALSE(markdown_tables::rowsWhoseFirstCellContains(guide, "`" + variable + "`").empty())
            << "the guide's table of Conv.dat has no row for " << variable;
    for (const Row& row : theOriginalsBehaviour()) {
        if (row.convDatVariables.empty()) continue;
        bool rowNamesTheSetting = false;
        for (const std::string& tableRow : markdown_tables::rowsWhoseFirstCellContains(guide, "`" + row.convDatVariables.front() + "`"))
            rowNamesTheSetting = rowNamesTheSetting || tableRow.find("`" + row.path + "`") != std::string::npos;
        EXPECT_TRUE(rowNamesTheSetting) << "the guide's row for " << row.convDatVariables.front() << " does not say that it became " << row.path;
    }
}
