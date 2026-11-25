/**
 * @file CheckpointIO.h
 * @ingroup cfd_solver
 * @brief This program's own restart file, checkpoint.cfdc. Port of the restart branch of init_3D.f90 and of Outp (outp_3D.f90).
 *
 * A checkpoint holds what the original saved: temperature and the three velocity components at
 * the current and the old time level, the pressure, and the elapsed time. The format is this
 * program's own: a header, then the current temperature and velocity, the pressure, the old
 * temperature and velocity, and the time, every array as raw bytes with the cells inside the
 * walls only. The original's own file, Conv.ddd, is read and written by ConvDdd.
 *
 * The header names the grid but not the size of a number. A file is complete only in one size,
 * so its length says whether it holds double or single precision numbers, and a run of either
 * precision can read it.
 */

#ifndef CFDSOLVER_CHECKPOINTIO_H
#define CFDSOLVER_CHECKPOINTIO_H

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../fields/HostField.h"
#include "ReplacingWrite.h"

template<typename Real> struct FlowFields;

constexpr uint32_t kCheckpointMagic = 0x43464443; ///< ASCII "CFDC".

/**
 * @ingroup cfd_solver
 * @brief What a checkpoint file starts with.
 */
struct CheckpointHeader {
    uint32_t magic;     ///< kCheckpointMagic.
    XYZ<int32_t> intervals; ///< Grid intervals (x, y, z) the checkpoint was written for.
};

static_assert(sizeof(CheckpointHeader) == 16, "a checkpoint's header is four 32-bit numbers: the magic number and the three grid intervals");

/**
 * @ingroup cfd_solver
 * @brief What a checkpoint's header and length say about it, without reading its arrays.
 */
struct CheckpointFileInfo {
    XYZ<int> intervals;  ///< Grid intervals the checkpoint was written for.
    int bytesPerNumber;  ///< 8 for double precision, 4 for single; 0 if the file's length fits neither, which means it is damaged.
};

/**
 * @ingroup cfd_solver
 * @brief Everything a checkpoint holds, in host memory.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct CheckpointData {
    HostFlow<Real> current;   ///< Temperature and velocity at the current time level.
    HostField<Real> pressure; ///< Cell-centred.
    HostFlow<Real> old;       ///< Temperature and velocity at the old time level.
    Real elapsedTime;         ///< Simulated time so far.

    /// @return Zeros with the extents `grid` gives each field, at time zero.
    static CheckpointData zeros(const StaggeredGrid& grid) {
        const HostFlow<Real> flow = HostFlow<Real>::zeros(grid);
        return {flow, HostField<Real>::zeros(grid.cellCentred()), flow, Real(0)};
    }

    /// @brief Calls `visit(label, array)` on every array, in the order the file holds them.
    template<typename Visitor>
    void forEachArray(Visitor visit) { visitArrays(*this, visit); }

    /// @brief Calls `visit(label, array)` on every array of a checkpoint that must not change.
    template<typename Visitor>
    void forEachArray(Visitor visit) const { visitArrays(*this, visit); }

    /// @return The same data with every number converted to `To`.
    template<typename To>
    CheckpointData<To> convertedTo() const {
        return {convertedFlow<To>(current), convertedField<To>(pressure), convertedFlow<To>(old), (To)elapsedTime};
    }

private:
    template<typename To>
    static HostField<To> convertedField(const HostField<Real>& field) {
        HostField<To> converted{std::vector<To>(field.cells.size()), field.extents};
        std::transform(field.cells.begin(), field.cells.end(), converted.cells.begin(), [](Real value) { return (To)value; });
        return converted;
    }

    template<typename To>
    static HostFlow<To> convertedFlow(const HostFlow<Real>& flow) {
        return {convertedField<To>(flow.temperature),
                {convertedField<To>(flow.velocity[0]), convertedField<To>(flow.velocity[1]), convertedField<To>(flow.velocity[2])}};
    }

    template<typename Self, typename Visitor>
    static void visitArrays(Self& self, Visitor& visit) {
        visit("Temperature (current)", self.current.temperature);
        visit("Vx (current)", self.current.velocity[0]);
        visit("Vy (current)", self.current.velocity[1]);
        visit("Vz (current)", self.current.velocity[2]);
        visit("Pressure", self.pressure);
        visit("Temperature (old)", self.old.temperature);
        visit("Vx (old)", self.old.velocity[0]);
        visit("Vy (old)", self.old.velocity[1]);
        visit("Vz (old)", self.old.velocity[2]);
    }
};

/**
 * @ingroup cfd_solver
 * @brief Writes and reads checkpoints.
 */
class CheckpointIO {
public:
    /**
     * @brief Copies the flow from the GPUs to the host, after everything launched on its streams.
     * @param fields The flow.
     * @param elapsedTime Simulated time so far.
     * @return The flow at both time levels, the pressure and the time.
     */
    template<typename Real>
    static CheckpointData<Real> download(const FlowFields<Real>& fields, Real elapsedTime);

    /**
     * @brief Writes a checkpoint from host data.
     *
     * The file is written beside its final name and moved over it when complete, so an interruption
     * leaves the previous checkpoint in place.
     * @param path The file to write.
     * @param grid The run's grid, which `data`'s arrays must fit.
     * @param data What to save.
     * @throws std::runtime_error if the file cannot be written.
     */
    template<typename Real>
    static void writeData(const std::string& path, const StaggeredGrid& grid, const CheckpointData<Real>& data) {
        writeReplacing(path, [&](std::ofstream& out) {
            const CheckpointHeader header{kCheckpointMagic, grid.intervals};
            writeValues(out, &header, 1);
            data.forEachArray([&](const char*, const HostField<Real>& array) { writeValues(out, array.cells.data(), array.cells.size()); });
            writeValues(out, &data.elapsedTime, 1);
        });
    }

    /**
     * @brief Reads a checkpoint written for this run's grid into host data.
     *
     * A file of the other precision is converted: a double precision run can resume from a single
     * precision checkpoint and the reverse.
     * @param path The file to read.
     * @param grid The run's grid; must match the checkpoint's.
     * @return What the file holds.
     * @throws std::runtime_error if the file is missing, malformed, cut short or written for another grid.
     */
    template<typename Real>
    static CheckpointData<Real> readData(const std::string& path, const StaggeredGrid& grid) {
        std::ifstream in = openChecked(path, grid.intervals);
        const uint64_t size = std::filesystem::file_size(path);
        using Other = std::conditional_t<sizeof(Real) == 8, float, double>;
        const int ownBytes = (int)sizeof(Real);
        const int otherBytes = (int)sizeof(Other);
        if (size != sizeInBytes(grid, ownBytes) && size == sizeInBytes(grid, otherBytes))
            return readArrays<Other>(in, path, grid).template convertedTo<Real>();
        if (size > sizeInBytes(grid, ownBytes))
            throw std::runtime_error("CheckpointIO: " + path + " holds " + std::to_string(size) + " bytes, but a checkpoint for a " +
                                     gridName(grid.intervals) + " grid is " + std::to_string(sizeInBytes(grid, 8)) + " bytes in double precision or " +
                                     std::to_string(sizeInBytes(grid, 4)) + " in single precision; the file is damaged or was not written by this program");
        return readArrays<Real>(in, path, grid);
    }

    /**
     * @brief Reads a checkpoint whatever grid it was written for.
     * @param path The file to read.
     * @return What the file holds, on the grid its header names.
     * @throws std::runtime_error if the file is missing, malformed or cut short.
     */
    template<typename Real>
    static CheckpointData<Real> readDataOfAnyGrid(const std::string& path) {
        const CheckpointFileInfo info = inspect(path);
        if (info.bytesPerNumber == 0)
            throw std::runtime_error("CheckpointIO: " + path + " holds " + std::to_string(std::filesystem::file_size(path)) +
                                     " bytes, but a checkpoint for a " + gridName(info.intervals) + " grid, which its header names, is " +
                                     std::to_string(sizeInBytes(StaggeredGrid(info.intervals), 8)) + " bytes in double precision or " +
                                     std::to_string(sizeInBytes(StaggeredGrid(info.intervals), 4)) +
                                     " in single precision; the file is damaged or was cut short");
        return readData<Real>(path, StaggeredGrid(info.intervals));
    }

    /**
     * @brief Reads a checkpoint's header and measures its length, without reading the arrays.
     * @param path The file.
     * @return The grid the header names, and the number size the length fits.
     * @throws std::runtime_error if the file is missing or does not start like a checkpoint.
     */
    static CheckpointFileInfo inspect(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("CheckpointIO: could not open " + path + " for reading");
        CheckpointHeader header{0, XYZ<int32_t>(0, 0, 0)};
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!in || header.magic != kCheckpointMagic) throw std::runtime_error("CheckpointIO: " + path + " is not a valid checkpoint file");
        if (header.intervals.x < 1 || header.intervals.y < 1 || header.intervals.z < 1)
            throw std::runtime_error("CheckpointIO: " + path + " is not a valid checkpoint file: its header names the grid " +
                                     gridName(XYZ<int>(header.intervals.x, header.intervals.y, header.intervals.z)));
        const StaggeredGrid grid(XYZ<int>(header.intervals.x, header.intervals.y, header.intervals.z));
        const uint64_t size = std::filesystem::file_size(path);
        const int bytes = size == sizeInBytes(grid, 8) ? 8 : (size == sizeInBytes(grid, 4) ? 4 : 0);
        return {grid.intervals, bytes};
    }

    /**
     * @param grid The grid a checkpoint is written for.
     * @param bytesPerNumber 8 or 4.
     * @return The length in bytes of a complete checkpoint: the header, the nine arrays and the time.
     */
    static uint64_t sizeInBytes(const StaggeredGrid& grid, int bytesPerNumber) {
        const auto cells = [](const XYZ<int>& extents) { return (uint64_t)extents.x * (uint64_t)extents.y * (uint64_t)extents.z; };
        const uint64_t numbers = 3 * cells(grid.cellCentred()) + 2 * (cells(grid.velocity(0)) + cells(grid.velocity(1)) + cells(grid.velocity(2))) + 1;
        return sizeof(CheckpointHeader) + numbers * (uint64_t)bytesPerNumber;
    }

private:
    /**
     * @brief Reads the arrays and the time that follow the header, in the number size `Stored`.
     * @param in The file, positioned after the header.
     * @param path The file's path, for error messages.
     * @param grid The grid the arrays are for.
     * @return The data.
     * @throws std::runtime_error if the file ends early.
     */
    template<typename Stored>
    static CheckpointData<Stored> readArrays(std::ifstream& in, const std::string& path, const StaggeredGrid& grid) {
        CheckpointData<Stored> data = CheckpointData<Stored>::zeros(grid);
        data.forEachArray([&](const char* label, HostField<Stored>& array) {
            readValues(in, array.cells.data(), array.cells.size(), path, label);
        });
        readValues(in, &data.elapsedTime, 1, path, "elapsed time");
        return data;
    }

    /// @brief Writes `count` values as raw bytes.
    template<typename Value>
    static void writeValues(std::ofstream& out, const Value* values, size_t count) {
        out.write(reinterpret_cast<const char*>(values), (std::streamsize)(count * sizeof(Value)));
    }

    /**
     * @brief Reads `count` values from raw bytes.
     * @param in The open file.
     * @param values Where the values go.
     * @param count How many to read.
     * @param path The file's path, for the error message.
     * @param label What is being read, for the error message.
     * @throws std::runtime_error if the file ends early.
     */
    template<typename Value>
    static void readValues(std::ifstream& in, Value* values, size_t count, const std::string& path, const char* label) {
        in.read(reinterpret_cast<char*>(values), (std::streamsize)(count * sizeof(Value)));
        if (!in) throw std::runtime_error("CheckpointIO: failed reading '" + std::string(label) + "' from " + path + " -- file truncated or corrupt");
    }

    /// @brief Opens a checkpoint and checks its header. @return The file, positioned at the first array.
    static std::ifstream openChecked(const std::string& path, const XYZ<int>& expected) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("CheckpointIO: could not open " + path + " for reading");
        CheckpointHeader header{0, XYZ<int32_t>(0, 0, 0)};
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!in || header.magic != kCheckpointMagic) throw std::runtime_error("CheckpointIO: " + path + " is not a valid checkpoint file");
        if (header.intervals.x != expected.x || header.intervals.y != expected.y || header.intervals.z != expected.z)
            throw std::runtime_error("CheckpointIO: " + path + " was written for a " + gridName(XYZ<int>(header.intervals.x, header.intervals.y, header.intervals.z)) +
                                     " grid, but this simulation is configured for " + gridName(expected));
        return in;
    }

    /// @return A grid size as text, such as "30x20x40".
    static std::string gridName(const XYZ<int>& intervals) {
        return std::to_string(intervals.x) + "x" + std::to_string(intervals.y) + "x" + std::to_string(intervals.z);
    }
};

#endif //CFDSOLVER_CHECKPOINTIO_H
