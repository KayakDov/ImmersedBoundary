/**
 * @file RunLog.cpp
 * @ingroup cfd_solver
 * @brief Implementation of RunLog.
 */

#include "RunLog.h"

#include <cstdarg>
#include <filesystem>

namespace {

/// @brief Files the original always opens. Most stay empty, and the "_av" ones fill only when time averaging is on. Like the original, which opens them without writing to them, the run leaves whatever an earlier run put in them.
constexpr const char* kLegacyFiles[] = {"SteadyState.ddd", "Cpu.dat", "Tmpr.dat", "Pres.dat", "Vx.dat", "Vy.dat", "Vz.dat",
                                        "Potential.dat", "Tmpr_av.dat", "Pres_av.dat", "Vx_av.dat", "Vy_av.dat", "Vz_av.dat"};

/// @return `directory` without a trailing slash, created if missing.
std::string createDirectory(const std::string& directory) {
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) throw std::runtime_error("cfdSolver: could not create output directory " + directory + ": " + error.message());
    return !directory.empty() && directory.back() == '/' ? directory.substr(0, directory.size() - 1) : directory;
}

/// @brief Appends "a b c" with 15 significant digits to a file and flushes it.
void appendTriple(std::FILE* file, double first, double second, double third) {
    std::fprintf(file, "%.15g %.15g %.15g\n", first, second, third);
    std::fflush(file);
}

} // namespace

RunLog::RunLog(const SimulationConfig& config) : directory_(createDirectory(config.outputDirectory)) {
    if (config.writeSerieAndHistory) openSerieAndHistory(config);
    openConvOut(config);
    if (config.writeCpuTime) cpu_ = openFile(path("Cpu.dat"), "a");
    openLegacyFiles(config);
}

void RunLog::openSerieAndHistory(const SimulationConfig& config) {
    serie_ = openFile(path("Serie.dat"), "a");
    history_ = openFile(path("History.dat"), "a");
    for (size_t probe = 0; probe < config.extraHistoryProbeCount(); ++probe)
        extraHistory_.push_back(openFile(path(extraHistoryFileName(probe).c_str()), "a"));
}

void RunLog::openConvOut(const SimulationConfig& config) {
    convOut_ = openFile(path("Conv.out"), "w");
    std::fprintf(convOut_.get(), "cfdSolver run: Nx=%d Ny=%d Nz=%d  AspRa=%.8g WidRa=%.8g Gr=%.8g Prandtl=%.8g Hartmann=%.8g\n",
                 config.gridIntervals.x, config.gridIntervals.y, config.gridIntervals.z, config.aspectRatio, config.widthRatio, config.grashof, config.prandtl, config.hartmann);
    std::fflush(convOut_.get());
}

void RunLog::openLegacyFiles(const SimulationConfig& config) {
    for (const char* name : kLegacyFiles) {
        if (config.writeCpuTime && std::string(name) == "Cpu.dat") continue;
        openFile(path(name), "a");
    }
}

std::string RunLog::path(const char* filename) const { return directory_ + "/" + filename; }

std::string RunLog::extraHistoryFileName(size_t probe) { return "History_extra_" + std::to_string(probe + 1) + ".dat"; }

void RunLog::appendSerie(double time, double kineticEnergy, double nusselt) { appendTriple(serie_.get(), time, kineticEnergy, nusselt); }

void RunLog::appendHistory(double time, double velocityZ, double temperature) { appendTriple(history_.get(), time, velocityZ, temperature); }

void RunLog::appendExtraHistory(size_t probe, double time, double velocityZ, double temperature) {
    appendTriple(extraHistory_.at(probe).get(), time, velocityZ, temperature);
}

void RunLog::appendCpuSeconds(double seconds) {
    std::fprintf(cpu_.get(), "%.9g\n", seconds);
    std::fflush(cpu_.get());
}

void RunLog::console(const char* format, ...) const {
    std::va_list arguments;
    va_start(arguments, format);
    std::vprintf(format, arguments);
    va_end(arguments);
}

void RunLog::reportToFileOnly(const char* format, ...) const {
    std::va_list arguments;
    va_start(arguments, format);
    std::vfprintf(convOut_.get(), format, arguments);
    std::fflush(convOut_.get());
    va_end(arguments);
}

void RunLog::report(const char* format, ...) const {
    std::va_list toConsole, toFile;
    va_start(toConsole, format);
    va_copy(toFile, toConsole);
    std::vprintf(format, toConsole);
    std::vfprintf(convOut_.get(), format, toFile);
    std::fflush(convOut_.get());
    va_end(toFile);
    va_end(toConsole);
}
