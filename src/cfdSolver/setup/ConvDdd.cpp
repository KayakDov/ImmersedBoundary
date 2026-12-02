/**
 * @file ConvDdd.cpp
 * @ingroup cfd_solver
 * @brief Implementation of ConvDdd.
 */

#include "ConvDdd.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

/// @brief Where one Fortran record's numbers lie in the file.
struct Record {
    uint64_t dataStart; ///< Offset of the first byte after the opening marker.
    uint64_t bytes;     ///< Length of the record, as its markers state.
};

/// @return The largest grid interval count the reader accepts, which keeps every size below in 64 bits however damaged the file is.
constexpr uint64_t kMostIntervals = 1u << 20;

/// @return The cells of an array with these extents.
uint64_t cellCount(const XYZ<int>& extents) { return (uint64_t)extents.x * (uint64_t)extents.y * (uint64_t)extents.z; }

/// @return The 4 bytes of `value` in the opposite order.
uint32_t byteSwapped(uint32_t value) {
    return (value >> 24) | ((value >> 8) & 0x0000FF00u) | ((value << 8) & 0x00FF0000u) | (value << 24);
}

/// @return The 4-byte record marker at offset `at`, in this computer's byte order.
uint32_t readMarker(std::ifstream& in, uint64_t at, const std::string& path) {
    uint32_t marker = 0;
    in.clear();
    in.seekg((std::streamoff)at);
    in.read(reinterpret_cast<char*>(&marker), sizeof(marker));
    if (!in) throw std::runtime_error("ConvDdd: could not read " + path + " at byte " + std::to_string(at));
    return marker;
}

/// @return The extents of the first five records, which are the x, y and z velocity, the temperature and the pressure. Only the pressure has no wall layers.
std::array<XYZ<int>, 5> recordExtents(const XYZ<int>& intervals) {
    const StaggeredGrid grid(intervals);
    return {ghost_layers::paddedExtents(grid.velocity(0)), ghost_layers::paddedExtents(grid.velocity(1)),
            ghost_layers::paddedExtents(grid.velocity(2)), ghost_layers::paddedExtents(grid.cellCentred()), grid.cellCentred()};
}

/**
 * @brief Says why a file's first record could not be read, as plainly as the evidence allows.
 * @param in The open file.
 * @param path The file's path.
 * @param fileSize The file's length in bytes.
 * @param marker The first four bytes of the file, read as a number.
 * @return The message.
 */
std::string explainFirstRecord(std::ifstream& in, const std::string& path, uint64_t fileSize, uint32_t marker) {
    const uint32_t swapped = byteSwapped(marker);
    if (swapped != marker && 8 + (uint64_t)swapped <= fileSize && readMarker(in, 4 + (uint64_t)swapped, path) == marker)
        return "ConvDdd: " + path + " was written with the opposite byte order (big-endian); this program reads files in the byte order of "
               "this computer. Write the file again on a computer of this kind, or with the original compiled for it.";
    const std::string notFortran = "ConvDdd: " + path + " is not a Fortran unformatted file: its first 4 bytes, taken as the length of the first record, say " +
                                   std::to_string(marker) + " bytes, which does not fit in a file of " + std::to_string(fileSize) + " bytes with markers at both ends.";
    if (marker < 0x80000000u) return notFortran;
    return notFortran + " (If the file is the original's Conv.ddd of a grid so fine that an array is over 2 GiB, Fortran has stored that array in pieces, "
                        "whose markers look like this; this program does not read those. Use the checkpoint format (checkpoint.cfdc) for a grid that large.)";
}

/**
 * @brief Finds every record by walking the markers, without reading the numbers.
 * @param in The open file.
 * @param path The file's path.
 * @param fileSize The file's length in bytes.
 * @return Where each record's numbers lie.
 * @throws std::runtime_error if a marker is missing, does not match its partner, or the file ends in the middle of a record.
 */
std::vector<Record> findRecords(std::ifstream& in, const std::string& path, uint64_t fileSize) {
    std::vector<Record> records;
    uint64_t at = 0;
    while (at < fileSize) {
        const std::string name = "record " + std::to_string(records.size() + 1);
        if (fileSize - at < 4)
            throw std::runtime_error("ConvDdd: " + path + " has " + std::to_string(fileSize - at) + " stray bytes where " + name + " should start.");
        const uint32_t length = readMarker(in, at, path);
        if (length >= 0x80000000u) {
            if (records.empty()) throw std::runtime_error(explainFirstRecord(in, path, fileSize, length));
            throw std::runtime_error("ConvDdd: " + path + " holds a record split into pieces, as Fortran does for a record over 2 GiB, which this program does not read; " +
                                     name + " starts with the marker " + std::to_string(length) + ". Use the checkpoint format (checkpoint.cfdc) for a grid this large.");
        }
        const bool fits = fileSize - at >= 8 + (uint64_t)length;
        if (!fits && records.empty()) throw std::runtime_error(explainFirstRecord(in, path, fileSize, length));
        if (!fits)
            throw std::runtime_error("ConvDdd: " + path + " ends in the middle of " + name + ": its marker promises " + std::to_string(length) +
                                     " bytes and only " + std::to_string(fileSize - at - 4) + " remain. The file was probably cut short while being written.");
        const uint32_t closing = readMarker(in, at + 4 + length, path);
        if (closing != length) {
            if (records.empty()) throw std::runtime_error(explainFirstRecord(in, path, fileSize, length));
            throw std::runtime_error("ConvDdd: " + name + " of " + path + " opens with the length " + std::to_string(length) + " and closes with " +
                                     std::to_string(closing) + "; the file is damaged or is not a Fortran unformatted file.");
        }
        records.push_back({at + 4, length});
        at += 8 + (uint64_t)length;
    }
    return records;
}

/**
 * @brief Reads one record's numbers into `field`, whose size must be that of the record.
 * @throws std::runtime_error if the file cannot be read, which after the markers have been walked means it changed meanwhile.
 */
void readRecord(std::ifstream& in, const std::string& path, const Record& record, HostField<double>& field) {
    in.clear();
    in.seekg((std::streamoff)record.dataStart);
    in.read(reinterpret_cast<char*>(field.cells.data()), (std::streamsize)record.bytes);
    if (!in) throw std::runtime_error("ConvDdd: reading the numbers of " + path + " failed; the file may have changed while it was read.");
}

/**
 * @brief Fails if an array cannot be one Fortran record.
 * @param bytes The array's length in bytes.
 * @param name What the array is, for the message.
 * @throws std::runtime_error if `bytes` is more than a record can hold.
 */
void requireFitsInOneRecord(uint64_t bytes, const char* name) {
    if (bytes > ConvDdd::kLargestRecordBytes)
        throw std::runtime_error(std::string("ConvDdd: the ") + name + " array is " + std::to_string(bytes) +
                                 " bytes, more than the original's file format can hold in one record (Fortran splits such records, which this program does not "
                                 "write). Write the checkpoint format (checkpoint.cfdc) for a grid this large.");
}

/// @brief Writes one Fortran record: the length, the numbers, the length again.
void writeRecord(std::ofstream& out, const HostField<double>& field, const char* name) {
    const uint64_t bytes = (uint64_t)field.cells.size() * sizeof(double);
    requireFitsInOneRecord(bytes, name);
    const uint32_t marker = (uint32_t)bytes;
    out.write(reinterpret_cast<const char*>(&marker), sizeof(marker));
    out.write(reinterpret_cast<const char*>(field.cells.data()), (std::streamsize)bytes);
    out.write(reinterpret_cast<const char*>(&marker), sizeof(marker));
}

} // namespace

uint64_t ConvDdd::largestRecordBytes(const XYZ<int>& intervals) {
    uint64_t most = 0;
    for (const XYZ<int>& extents : recordExtents(intervals)) most = std::max(most, cellCount(extents) * (uint64_t)sizeof(double));
    return most;
}

uint64_t ConvDdd::fileBytes(const XYZ<int>& intervals) {
    constexpr uint64_t markersOfOneRecord = 2 * sizeof(uint32_t);
    const std::array<XYZ<int>, 5> extents = recordExtents(intervals);
    uint64_t bytes = markersOfOneRecord + sizeof(double);
    for (size_t record = 0; record < extents.size(); ++record) {
        const uint64_t oneRecord = markersOfOneRecord + cellCount(extents[record]) * sizeof(double);
        const bool isRepeatedForTheOldLevel = record < 4;
        bytes += isRepeatedForTheOldLevel ? 2 * oneRecord : oneRecord;
    }
    return bytes;
}

std::optional<XYZ<int>> ConvDdd::gridOfRecordSizes(const std::array<uint64_t, 5>& recordBytes) {
    std::array<uint64_t, 5> numbers{};
    for (size_t i = 0; i < 5; ++i) {
        if (recordBytes[i] % sizeof(double) != 0) return std::nullopt;
        numbers[i] = recordBytes[i] / sizeof(double);
    }
    const uint64_t temperature = numbers[3];
    if (temperature == 0 || numbers[0] >= temperature || numbers[1] >= temperature || numbers[2] >= temperature) return std::nullopt;
    const XYZ<uint64_t> perSide(temperature - numbers[0], temperature - numbers[1], temperature - numbers[2]);
    XYZ<uint64_t> cellsAlong(0, 0, 0);
    for (size_t axis = 0; axis < 3; ++axis) {
        if (temperature % perSide[axis] != 0) return std::nullopt;
        cellsAlong[axis] = temperature / perSide[axis];
        if (cellsAlong[axis] < 4 || cellsAlong[axis] > kMostIntervals) return std::nullopt;
    }
    const XYZ<int> intervals((int)(cellsAlong.x - 3), (int)(cellsAlong.y - 3), (int)(cellsAlong.z - 3));
    const std::array<XYZ<int>, 5> extents = recordExtents(intervals);
    for (size_t i = 0; i < 5; ++i)
        if (cellCount(extents[i]) != numbers[i]) return std::nullopt;
    return intervals;
}

ConvDdd::Contents ConvDdd::read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("ConvDdd: could not open " + path + " for reading");
    in.seekg(0, std::ios::end);
    const uint64_t fileSize = (uint64_t)in.tellg();
    if (fileSize == 0) throw std::runtime_error("ConvDdd: " + path + " is empty");
    const std::vector<Record> records = findRecords(in, path, fileSize);
    if (records.size() != 5 && records.size() != 10)
        throw std::runtime_error("ConvDdd: " + path + " holds " + std::to_string(records.size()) +
                                 " records. A complete Conv.ddd holds 10: the x, y and z velocity, the temperature and the pressure, then the old "
                                 "x, y and z velocity and temperature, then the clock. One that holds 5 has the flow only. Any other count means the "
                                 "file was cut short or is not a Conv.ddd.");

    const std::array<uint64_t, 5> flowBytes = {records[0].bytes, records[1].bytes, records[2].bytes, records[3].bytes, records[4].bytes};
    const std::optional<XYZ<int>> grid = gridOfRecordSizes(flowBytes);
    if (!grid)
        throw std::runtime_error("ConvDdd: the first five records of " + path + " hold " + std::to_string(flowBytes[0]) + ", " + std::to_string(flowBytes[1]) +
                                 ", " + std::to_string(flowBytes[2]) + ", " + std::to_string(flowBytes[3]) + " and " + std::to_string(flowBytes[4]) +
                                 " bytes, which no grid of the original's arrays gives. The numbers must be 8 bytes each (double precision), "
                                 "laid out as the original's Outp writes them.");
    const std::array<XYZ<int>, 5> extents = recordExtents(*grid);

    const auto readFlow = [&](size_t firstRecord) {
        HostFlow<double> flow{HostField<double>::zeros(extents[3]),
                              {HostField<double>::zeros(extents[0]), HostField<double>::zeros(extents[1]), HostField<double>::zeros(extents[2])}};
        for (size_t axis = 0; axis < 3; ++axis) readRecord(in, path, records[firstRecord + axis], flow.velocity[axis]);
        readRecord(in, path, records[firstRecord + 3], flow.temperature);
        return flow;
    };
    HostFlow<double> current = readFlow(0);
    HostField<double> pressure = HostField<double>::zeros(extents[4]);
    readRecord(in, path, records[4], pressure);
    std::optional<HostFlow<double>> old;
    double clock = 0.0;
    if (records.size() == 10) {
        const std::array<const char*, 4> names = {"x velocity", "y velocity", "z velocity", "temperature"};
        for (size_t i = 0; i < 4; ++i)
            if (records[5 + i].bytes != records[i].bytes)
                throw std::runtime_error("ConvDdd: record " + std::to_string(6 + i) + " of " + path + ", the old " + names[i] + ", holds " + std::to_string(records[5 + i].bytes) +
                                         " bytes but the current " + names[i] + " holds " + std::to_string(records[i].bytes) + ".");
        if (records[9].bytes != sizeof(double))
            throw std::runtime_error("ConvDdd: record 10 of " + path + ", the clock, holds " + std::to_string(records[9].bytes) + " bytes, not one 8-byte number.");
        old = readFlow(5);
        HostField<double> clockRecord = HostField<double>::zeros(XYZ<int>(1, 1, 1));
        readRecord(in, path, records[9], clockRecord);
        clock = clockRecord.cells[0];
    }
    return Contents{*grid, std::move(current), std::move(pressure), std::move(old), records.size() == 10, clock};
}

template<typename Real>
void ConvDdd::write(const std::string& path, const WallBoundaries& temperatureBoundaries, const CheckpointData<Real>& data) {
    const auto paddedBytes = [](const XYZ<int>& extents) { return cellCount(ghost_layers::paddedExtents(extents)) * sizeof(double); };
    requireFitsInOneRecord(paddedBytes(data.current.temperature.extents), "temperature");
    const XYZ<const char*> velocityNames("x velocity", "y velocity", "z velocity");
    for (size_t axis = 0; axis < 3; ++axis) requireFitsInOneRecord(paddedBytes(data.current.velocity[axis].extents), velocityNames[axis]);
    requireFitsInOneRecord(cellCount(data.pressure.extents) * sizeof(double), "pressure");
    writeReplacing(path, [&](std::ofstream& out) {
        const auto writeVelocities = [&](const HostFlow<Real>& flow) {
            for (size_t axis = 0; axis < 3; ++axis) writeRecord(out, ghost_layers::velocityWithWalls(flow.velocity[axis]), velocityNames[axis]);
        };
        const auto writeTemperature = [&](const HostField<Real>& temperature) {
            writeRecord(out, ghost_layers::temperatureWithWalls(temperature, temperatureBoundaries), "temperature");
        };
        writeVelocities(data.current);
        writeTemperature(data.current.temperature);
        HostField<double> pressure = HostField<double>::zeros(data.pressure.extents);
        std::transform(data.pressure.cells.begin(), data.pressure.cells.end(), pressure.cells.begin(), [](Real value) { return (double)value; });
        writeRecord(out, pressure, "pressure");
        writeVelocities(data.old);
        writeTemperature(data.old.temperature);
        writeRecord(out, HostField<double>{{(double)data.elapsedTime}, XYZ<int>(1, 1, 1)}, "clock");
    });
}

template void ConvDdd::write<double>(const std::string&, const WallBoundaries&, const CheckpointData<double>&);
template void ConvDdd::write<float>(const std::string&, const WallBoundaries&, const CheckpointData<float>&);
