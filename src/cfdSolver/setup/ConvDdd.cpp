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

#include "../config/PlainText.h"

namespace {

/// @brief Where one Fortran record's numbers lie in the file.
struct Record {
    uint64_t dataStart; ///< Offset of the first byte after the opening marker.
    uint64_t bytes;     ///< Length of the record, as its markers state.
};

/// @return The largest grid interval count the reader accepts, which keeps every size below in 64 bits however damaged the file is.
constexpr uint64_t kMostIntervals = 1u << 20;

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

/// @return Whether the file holds, after a first record that has the marker `marker` read the other way round, the same marker: it was written in the other byte order.
bool looksWrittenInTheOtherByteOrder(std::ifstream& in, const std::string& path, uint64_t fileSize, uint32_t marker) {
    const uint32_t swapped = byteSwapped(marker);
    return swapped != marker && 8 + (uint64_t)swapped <= fileSize && readMarker(in, 4 + (uint64_t)swapped, path) == marker;
}

/// @return The message for a file that was written in the opposite byte order.
std::string oppositeByteOrderMessage(const std::string& path) {
    return "ConvDdd: " + path + " was written with the opposite byte order (big-endian); this program reads files in the byte order of "
           "this computer. Write the file again on a computer of this kind, or with the original compiled for it.";
}

/// @return The message for a file whose first marker is not the length of a first record.
std::string notFortranMessage(const std::string& path, uint64_t fileSize, uint32_t marker) {
    return "ConvDdd: " + path + " is not a Fortran unformatted file: its first 4 bytes, taken as the length of the first record, say " +
           std::to_string(marker) + " bytes, which does not fit in a file of " + std::to_string(fileSize) + " bytes with markers at both ends.";
}

/// @return What to add to the message about a first marker that is over 2 GiB, which may be the marker of a record that Fortran has split.
std::string splitRecordHint() {
    return " (If the file is the original's Conv.ddd of a grid so fine that an array is over 2 GiB, Fortran has stored that array in pieces, "
           "whose markers look like this; this program does not read those. Use the checkpoint format (checkpoint.cfdc) for a grid that large.)";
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
    if (looksWrittenInTheOtherByteOrder(in, path, fileSize, marker)) return oppositeByteOrderMessage(path);
    const std::string notFortran = notFortranMessage(path, fileSize, marker);
    return marker < 0x80000000u ? notFortran : notFortran + splitRecordHint();
}

/// @brief Walks the markers of a file to find every record, without reading the numbers.
class RecordWalker {
public:
    /**
     * @param in The open file.
     * @param path The file's path.
     * @param fileSize The file's length in bytes.
     */
    RecordWalker(std::ifstream& in, const std::string& path, uint64_t fileSize) : in_(in), path_(path), fileSize_(fileSize) {}

    /**
     * @return Where each record's numbers lie.
     * @throws std::runtime_error if a marker is missing, does not match its partner, or the file ends in the middle of a record.
     */
    std::vector<Record> walk() {
        uint64_t at = 0;
        while (at < fileSize_) {
            records_.push_back(recordAt(at));
            at += 8 + records_.back().bytes;
        }
        return records_;
    }

private:
    /// @return The record whose opening marker lies at byte `at`.
    Record recordAt(uint64_t at) const {
        requireRoomForAMarker(at);
        const uint32_t length = readMarker(in_, at, path_);
        requireNotInPieces(length);
        requireWholeRecord(at, length);
        requireClosingMarkerToMatch(at, length);
        return {at + 4, length};
    }

    /// @return The name of the record that is found next, such as "record 3".
    std::string nextName() const { return "record " + std::to_string(records_.size() + 1); }

    /// @brief Throws the explanation of a first record that cannot be read if the record is the first, and otherwise `whatIsWrongLater`.
    [[noreturn]] void failAtRecord(uint32_t length, const std::string& whatIsWrongLater) const {
        if (records_.empty()) throw std::runtime_error(explainFirstRecord(in_, path_, fileSize_, length));
        throw std::runtime_error(whatIsWrongLater);
    }

    /// @brief Requires at least four bytes to be left at `at` for the opening marker of the next record.
    void requireRoomForAMarker(uint64_t at) const {
        if (fileSize_ - at < 4)
            throw std::runtime_error("ConvDdd: " + path_ + " has " + std::to_string(fileSize_ - at) + " stray bytes where " + nextName() + " should start.");
    }

    /// @brief Requires the record of the length `length` not to be a piece of a record that Fortran has split, which it does for one over 2 GiB.
    void requireNotInPieces(uint32_t length) const {
        if (length < 0x80000000u) return;
        failAtRecord(length, "ConvDdd: " + path_ + " holds a record split into pieces, as Fortran does for a record over 2 GiB, which this program does not read; " +
                             nextName() + " starts with the marker " + std::to_string(length) + ". Use the checkpoint format (checkpoint.cfdc) for a grid this large.");
    }

    /// @brief Requires the record that begins at `at` and has the length `length` to lie in the file, with both its markers.
    void requireWholeRecord(uint64_t at, uint32_t length) const {
        if (fileSize_ - at >= 8 + (uint64_t)length) return;
        failAtRecord(length, "ConvDdd: " + path_ + " ends in the middle of " + nextName() + ": its marker promises " + std::to_string(length) +
                             " bytes and only " + std::to_string(fileSize_ - at - 4) + " remain. The file was probably cut short while being written.");
    }

    /// @brief Requires the closing marker of the record that begins at `at` to hold the length `length`, as its opening marker does.
    void requireClosingMarkerToMatch(uint64_t at, uint32_t length) const {
        const uint32_t closing = readMarker(in_, at + 4 + length, path_);
        if (closing != length)
            failAtRecord(length, "ConvDdd: " + nextName() + " of " + path_ + " opens with the length " + std::to_string(length) + " and closes with " +
                                 std::to_string(closing) + "; the file is damaged or is not a Fortran unformatted file.");
    }

    std::ifstream& in_;          ///< The open file.
    const std::string& path_;    ///< The file's path, which the messages name.
    uint64_t fileSize_;          ///< The file's length in bytes.
    std::vector<Record> records_; ///< The records found so far.
};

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

/// @return The number of 8-byte numbers that each of the five records holds, if each holds a whole number of them.
std::optional<std::array<uint64_t, 5>> numbersInRecords(const std::array<uint64_t, 5>& recordBytes) {
    std::array<uint64_t, 5> numbers{};
    for (size_t i = 0; i < 5; ++i) {
        if (recordBytes[i] % sizeof(double) != 0) return std::nullopt;
        numbers[i] = recordBytes[i] / sizeof(double);
    }
    return numbers;
}

/// @return Whether every velocity record holds fewer numbers than the temperature record, which has the most, and the temperature record holds some.
bool velocityRecordsAreShorterThanTheTemperature(const std::array<uint64_t, 5>& numbers) {
    const uint64_t temperature = numbers[3];
    return temperature != 0 && numbers[0] < temperature && numbers[1] < temperature && numbers[2] < temperature;
}

/// @return The cells along an axis, with their three layers of walls, if the temperature record of `temperature` numbers is a whole number of times the `perSide` numbers that a layer of walls adds, and not too many.
std::optional<uint64_t> cellsAlongOneAxis(uint64_t temperature, uint64_t perSide) {
    if (temperature % perSide != 0) return std::nullopt;
    const uint64_t cells = temperature / perSide;
    if (cells < 4 || cells > kMostIntervals) return std::nullopt;
    return cells;
}

/// @return The cells along each axis, with their layers of walls, that the five record sizes belong to, if they belong to cells along every axis.
std::optional<XYZ<uint64_t>> cellsAlongEachAxis(const std::array<uint64_t, 5>& numbers) {
    if (!velocityRecordsAreShorterThanTheTemperature(numbers)) return std::nullopt;
    const uint64_t temperature = numbers[3];
    const std::optional<uint64_t> x = cellsAlongOneAxis(temperature, temperature - numbers[0]);
    const std::optional<uint64_t> y = cellsAlongOneAxis(temperature, temperature - numbers[1]);
    const std::optional<uint64_t> z = cellsAlongOneAxis(temperature, temperature - numbers[2]);
    if (!x || !y || !z) return std::nullopt;
    return XYZ<uint64_t>(*x, *y, *z);
}

/// @return Whether the five records of a file that holds `numbers` numbers are the arrays of the grid of `intervals` intervals.
bool recordsHoldTheArraysOf(const XYZ<int>& intervals, const std::array<uint64_t, 5>& numbers) {
    const std::array<XYZ<int>, 5> extents = recordExtents(intervals);
    for (size_t i = 0; i < 5; ++i)
        if (cellCount(extents[i]) != numbers[i]) return false;
    return true;
}

/// @brief A Conv.ddd that is open for reading, whose records have been found and whose grid is known.
class OpenConvDdd {
public:
    /**
     * @param path The file.
     * @throws std::runtime_error if the file cannot be opened or is empty; is not a Fortran unformatted file; holds a number of records other than 5 and 10; or has record sizes that fit no grid.
     */
    explicit OpenConvDdd(const std::string& path) : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("ConvDdd: could not open " + path_ + " for reading");
        records_ = RecordWalker(in_, path_, sizeOfTheFile()).walk();
        requireFiveOrTenRecords();
        grid_ = gridOfTheFirstFiveRecords();
    }

    /// @return The grid intervals that the record sizes imply.
    const XYZ<int>& grid() const { return grid_; }

    /// @return Whether the file holds all ten records, which include the old time level and the clock.
    bool isComplete() const { return records_.size() == 10; }

    /// @return The velocity along x, y and z and then the temperature, which the four records from `firstRecord` hold.
    HostFlow<double> flowFrom(size_t firstRecord) {
        const std::array<XYZ<int>, 5> extents = recordExtents(grid_);
        HostFlow<double> flow{HostField<double>::zeros(extents[3]),
                              {HostField<double>::zeros(extents[0]), HostField<double>::zeros(extents[1]), HostField<double>::zeros(extents[2])}};
        for (size_t axis = 0; axis < 3; ++axis) readRecord(in_, path_, records_[firstRecord + axis], flow.velocity[axis]);
        readRecord(in_, path_, records_[firstRecord + 3], flow.temperature);
        return flow;
    }

    /// @return The pressure, which the fifth record holds.
    HostField<double> pressure() {
        HostField<double> pressure = HostField<double>::zeros(recordExtents(grid_)[4]);
        readRecord(in_, path_, records_[4], pressure);
        return pressure;
    }

    /// @return The clock, which the tenth record holds.
    double clock() {
        HostField<double> clock = HostField<double>::zeros(XYZ<int>::fill(1));
        readRecord(in_, path_, records_[9], clock);
        return clock.cells[0];
    }

    /// @brief Requires each old array to be as large as its current one, and the clock to be one number.
    /// @throws std::runtime_error if one is not.
    void requireOldLevelAndClockToFit() const {
        const std::array<const char*, 4> names = {"x velocity", "y velocity", "z velocity", "temperature"};
        for (size_t i = 0; i < 4; ++i) requireOldArrayAsLargeAsTheCurrent(i, names[i]);
        if (records_[9].bytes != sizeof(double))
            throw std::runtime_error("ConvDdd: record 10 of " + path_ + ", the clock, holds " + std::to_string(records_[9].bytes) + " bytes, not one 8-byte number.");
    }

private:
    /// @return The length of the file in bytes.
    /// @throws std::runtime_error if it is empty.
    uint64_t sizeOfTheFile() {
        in_.seekg(0, std::ios::end);
        const uint64_t fileSize = (uint64_t)in_.tellg();
        if (fileSize == 0) throw std::runtime_error("ConvDdd: " + path_ + " is empty");
        return fileSize;
    }

    /// @brief Requires the file to hold the flow, or the flow, the old level and the clock.
    void requireFiveOrTenRecords() const {
        if (records_.size() == 5 || records_.size() == 10) return;
        throw std::runtime_error("ConvDdd: " + path_ + " holds " + std::to_string(records_.size()) +
                                 " records. A complete Conv.ddd holds 10: the x, y and z velocity, the temperature and the pressure, then the old "
                                 "x, y and z velocity and temperature, then the clock. One that holds 5 has the flow only. Any other count means the "
                                 "file was cut short or is not a Conv.ddd.");
    }

    /// @return The grid that the sizes of the first five records belong to.
    /// @throws std::runtime_error if no grid of the original's arrays has those sizes.
    XYZ<int> gridOfTheFirstFiveRecords() const {
        const std::array<uint64_t, 5> bytes = {records_[0].bytes, records_[1].bytes, records_[2].bytes, records_[3].bytes, records_[4].bytes};
        if (const std::optional<XYZ<int>> grid = ConvDdd::gridOfRecordSizes(bytes)) return *grid;
        throw std::runtime_error("ConvDdd: the first five records of " + path_ + " hold " + plain_text::listedWithAnd(plain_text::numbersAsText(bytes)) +
                                 " bytes, which no grid of the original's arrays gives. The numbers must be 8 bytes each (double precision), "
                                 "laid out as the original's Outp writes them.");
    }

    /// @brief Requires the old array `which` (0 to 3, counting the velocity along x, y and z and then the temperature) to be as large as the current one.
    void requireOldArrayAsLargeAsTheCurrent(size_t which, const char* name) const {
        if (records_[5 + which].bytes != records_[which].bytes)
            throw std::runtime_error("ConvDdd: record " + std::to_string(6 + which) + " of " + path_ + ", the old " + name + ", holds " + std::to_string(records_[5 + which].bytes) +
                                     " bytes but the current " + name + " holds " + std::to_string(records_[which].bytes) + ".");
    }

    std::string path_;                          ///< The file's path, which the messages name.
    std::ifstream in_;                          ///< The open file.
    std::vector<Record> records_;               ///< Where each record's numbers lie.
    XYZ<int> grid_ = XYZ<int>::fill(0);          ///< The grid intervals that the record sizes imply.
};

/// @return The names of the three velocity records, in the order of the axes.
const XYZ<const char*>& velocityNames() {
    static const XYZ<const char*> names("x velocity", "y velocity", "z velocity");
    return names;
}

/// @return The bytes that an array with the extents `extents` takes when it has its wall layers, at 8 bytes a number.
uint64_t bytesWithWalls(const XYZ<int>& extents) { return cellCount(ghost_layers::paddedExtents(extents)) * sizeof(double); }

/// @brief Requires every array of `data` to fit in one Fortran record, in the order that the file holds them.
/// @throws std::runtime_error naming the first array that does not.
template<typename Real>
void requireEveryArrayToFitInOneRecord(const CheckpointData<Real>& data) {
    requireFitsInOneRecord(bytesWithWalls(data.current.temperature.extents), "temperature");
    for (size_t axis = 0; axis < 3; ++axis) requireFitsInOneRecord(bytesWithWalls(data.current.velocity[axis].extents), velocityNames()[axis]);
    requireFitsInOneRecord(cellCount(data.pressure.extents) * sizeof(double), "pressure");
}

/// @brief Writes the three velocity records of `flow`, each with its wall layers.
template<typename Real>
void writeVelocities(std::ofstream& out, const HostFlow<Real>& flow) {
    for (size_t axis = 0; axis < 3; ++axis) writeRecord(out, ghost_layers::velocityWithWalls(flow.velocity[axis]), velocityNames()[axis]);
}

/// @brief Writes the temperature record, with its wall layers filled as `boundaries` say.
template<typename Real>
void writeTemperature(std::ofstream& out, const HostField<Real>& temperature, const WallBoundaries& boundaries) {
    writeRecord(out, ghost_layers::temperatureWithWalls(temperature, boundaries), "temperature");
}

/// @brief Writes the ten records of `data`: the current flow, the pressure, the old flow and the clock.
template<typename Real>
void writeEveryRecord(std::ofstream& out, const WallBoundaries& temperatureBoundaries, const CheckpointData<Real>& data) {
    writeVelocities(out, data.current);
    writeTemperature(out, data.current.temperature, temperatureBoundaries);
    writeRecord(out, data.pressure.template convertedTo<double>(), "pressure");
    writeVelocities(out, data.old);
    writeTemperature(out, data.old.temperature, temperatureBoundaries);
    writeRecord(out, HostField<double>{{(double)data.elapsedTime}, XYZ<int>::fill(1)}, "clock");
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
    const std::optional<std::array<uint64_t, 5>> numbers = numbersInRecords(recordBytes);
    const std::optional<XYZ<uint64_t>> cells = numbers ? cellsAlongEachAxis(*numbers) : std::nullopt;
    if (!cells) return std::nullopt;
    const XYZ<int> intervals((int)(cells->x - 3), (int)(cells->y - 3), (int)(cells->z - 3));
    return recordsHoldTheArraysOf(intervals, *numbers) ? std::optional<XYZ<int>>(intervals) : std::nullopt;
}

ConvDdd::Contents ConvDdd::read(const std::string& path) {
    OpenConvDdd file(path);
    HostFlow<double> current = file.flowFrom(0);
    HostField<double> pressure = file.pressure();
    if (!file.isComplete()) return Contents{file.grid(), std::move(current), std::move(pressure), std::nullopt, false, 0.0};
    file.requireOldLevelAndClockToFit();
    HostFlow<double> old = file.flowFrom(5);
    return Contents{file.grid(), std::move(current), std::move(pressure), std::move(old), true, file.clock()};
}

template<typename Real>
void ConvDdd::write(const std::string& path, const WallBoundaries& temperatureBoundaries, const CheckpointData<Real>& data) {
    requireEveryArrayToFitInOneRecord(data);
    writeReplacing(path, [&](std::ofstream& out) { writeEveryRecord(out, temperatureBoundaries, data); });
}

template void ConvDdd::write<double>(const std::string&, const WallBoundaries&, const CheckpointData<double>&);
template void ConvDdd::write<float>(const std::string&, const WallBoundaries&, const CheckpointData<float>&);
