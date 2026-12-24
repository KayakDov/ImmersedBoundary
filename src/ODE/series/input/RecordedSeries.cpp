#include "RecordedSeries.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {

constexpr size_t kBlockBytes = size_t(1) << 22;  ///< How much of the file one read takes.
constexpr size_t kLongestNumberText = 64;        ///< Numbers with a D exponent must be shorter than this.

/// @return Whether `c` separates the numbers of a row.
bool isBlank(char c) { return c == ' ' || c == '\t' || c == '\r'; }

/// @return The first position in [begin, end) that does not hold a blank, or `end`.
const char* skipBlanks(const char* begin, const char* end) {
    while (begin < end && isBlank(*begin)) ++begin;
    return begin;
}

/// @return Whether `value` is neither infinite nor not-a-number; decided from the bits, which a fast-math build cannot optimise away.
bool isFinite(double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return ((bits >> 52) & 0x7FF) != 0x7FF;
}

/// @return The first characters of [begin, end), for a message.
std::string excerpt(const char* begin, const char* end) {
    return std::string(begin, static_cast<size_t>(std::min<std::ptrdiff_t>(end - begin, 24)));
}

/// @return The first position in [begin, end) that holds a blank, or `end`.
const char* endOfToken(const char* begin, const char* end) {
    while (begin < end && !isBlank(*begin)) ++begin;
    return begin;
}

/// @return The text in [begin, stop), with the D or d that marks an exponent changed to E.
std::string withEExponent(const char* begin, const char* stop) {
    std::string text(begin, stop);
    std::replace_if(text.begin(), text.end(), [](char c) { return c == 'D' || c == 'd'; }, 'E');
    return text;
}

/// @return Whether all of `text` is a number, which it then gives to `value`.
bool parseWhole(const std::string& text, double& value) {
    const std::from_chars_result done = std::from_chars(text.data(), text.data() + text.size(), value);
    return done.ec == std::errc() && done.ptr == text.data() + text.size();
}

/**
 * @brief Reads a number whose exponent is marked with a D, as Fortran writes it with a D edit descriptor, which `std::from_chars` stops at.
 * @param begin The first character of the number.
 * @param end The end of the row.
 * @param value Receives the number.
 * @return The position after the number, or `nullptr` if what is there is not such a number.
 */
const char* readFortranDouble(const char* begin, const char* end, double& value) {
    const char* stop = endOfToken(begin, end);
    const std::string text = withEExponent(begin, stop);
    if (text.size() >= kLongestNumberText) return nullptr;
    return parseWhole(text, value) ? stop : nullptr;
}

/// @return The position after the number that begins at `begin`, which may have a D exponent, or `nullptr` if there is no number there.
const char* parseNumber(const char* begin, const char* end, double& value) {
    const std::from_chars_result done = std::from_chars(begin, end, value);
    if (done.ec != std::errc()) return nullptr;
    const bool fortranExponent = done.ptr < end && (*done.ptr == 'D' || *done.ptr == 'd');
    return fortranExponent ? readFortranDouble(begin, end, value) : done.ptr;
}

/**
 * @brief Reads the number that begins at `begin`.
 * @param begin The first character of the number.
 * @param end The end of the row.
 * @param value Receives the number.
 * @return The position after the number.
 * @throws std::runtime_error if what is there is not a finite number followed by a blank or the end of the row.
 */
const char* readNumber(const char* begin, const char* end, double& value) {
    const char* after = parseNumber(*begin == '+' ? begin + 1 : begin, end, value);
    if (!after || !isFinite(value) || (after < end && !isBlank(*after)))
        throw std::runtime_error("this is not a finite number: \"" + excerpt(begin, end) + "\"");
    return after;
}

/// @return The position of the first line break in [from, end), or `end`.
const char* nextBreak(const char* from, const char* end) {
    const void* found = std::memchr(from, '\n', static_cast<size_t>(end - from));
    return found ? static_cast<const char*>(found) : end;
}

/**
 * @brief Collects the rows of a file as its lines come, from a start time on.
 *
 * It keeps the rows whose time is at least the start time. A row whose time is not later than the row before it, the first of a
 * restarted run, replaces the kept rows from that time on.
 */
class RowCollector {
public:
    /**
     * @param startTime The time of the first row to keep.
     * @param fileSize The size of the file in bytes, to make room for the rows once.
     */
    RowCollector(double startTime, std::uint64_t fileSize) : startTime_(startTime), fileSize_(fileSize) {}

    /**
     * @param begin The first character of a line.
     * @param stop One past its last character, not counting the line break.
     * @param offset The byte of the file at which the line begins.
     * @throws std::runtime_error with the place if the line cannot be a row of the series.
     */
    void addLine(const char* begin, const char* stop, std::uint64_t offset) {
        try {
            addRow(skipBlanks(begin, stop), stop, offset);
        } catch (const std::runtime_error& problem) {
            throw std::runtime_error(std::string(problem.what()) + " (at byte " + std::to_string(offset) + ")");
        }
    }

    std::vector<double> times;                        ///< The times of the kept rows.
    std::vector<std::vector<double>> signals;         ///< The kept signals, one vector each.
    std::vector<RecordedSeries::Restart> restarts;    ///< The restarts met.

private:
    double startTime_;               ///< The time of the first row to keep.
    std::uint64_t fileSize_;         ///< The size of the file in bytes.
    double last_ = 0;                ///< The time of the last row read.
    bool haveLast_ = false;          ///< Whether a row has been read.
    bool haveColumns_ = false;       ///< Whether the number of signals is known.
    std::vector<double> row_;        ///< The numbers of the row being read, the time first.

    /// @brief Keeps the row in [begin, stop) if it is a row of the series at or after the start time; skips empty and comment lines.
    void addRow(const char* begin, const char* stop, std::uint64_t offset) {
        if (begin == stop || *begin == '#' || *begin == '!') return;
        double time = 0;
        const char* after = readNumber(begin, stop, time);
        noteTime(time);
        if (time >= startTime_) keepRow(time, after, begin, stop, offset);
    }

    /// @brief Notes the time of a row, and drops the rows that a restart replaces.
    void noteTime(double time) {
        if (haveLast_ && !(time > last_)) dropFrom(time);
        last_ = time;
        haveLast_ = true;
    }

    /// @brief Drops the kept rows from `time` on, and notes the restart.
    void dropFrom(double time) {
        restarts.push_back({last_, time});
        const size_t kept = static_cast<size_t>(std::lower_bound(times.begin(), times.end(), time) - times.begin());
        times.resize(kept);
        for (std::vector<double>& column : signals) column.resize(kept);
    }

    /// @brief Reads the signals of a row after its time, and keeps the row.
    void keepRow(double time, const char* after, const char* begin, const char* stop, std::uint64_t offset) {
        parseSignals(time, after, stop);
        if (!haveColumns_) startColumns(begin, stop, offset);
        requireSameLength();
        appendRow(time);
    }

    /// @brief Throws if the row just read holds a different number of numbers from the rows before it.
    void requireSameLength() const {
        if (row_.size() != signals.size() + 1)
            throw std::runtime_error("this row holds " + std::to_string(row_.size()) + " numbers, the rows before it held " + std::to_string(signals.size() + 1));
    }

    /// @brief Adds the row just read to the kept rows.
    void appendRow(double time) {
        for (size_t s = 0; s < signals.size(); ++s) signals[s].push_back(row_[s + 1]);
        times.push_back(time);
    }

    /// @brief Reads the numbers after the time of a row into `row_`, the time first.
    void parseSignals(double time, const char* after, const char* stop) {
        row_.assign(1, time);
        double value = 0;
        for (after = skipBlanks(after, stop); after < stop; after = skipBlanks(after, stop)) {
            after = readNumber(after, stop, value);
            row_.push_back(value);
        }
    }

    /// @return How many rows are left in the file, judging by the length of this one.
    size_t rowsExpected(const char* begin, const char* stop, std::uint64_t offset) const {
        const std::uint64_t lineBytes = static_cast<std::uint64_t>(stop - begin) + 1;
        return static_cast<size_t>((fileSize_ - std::min(fileSize_, offset)) / std::max<std::uint64_t>(lineBytes, 1)) + 16;
    }

    /// @brief Makes room in every column for `rows` rows.
    void reserveRows(size_t rows) {
        times.reserve(rows);
        for (std::vector<double>& column : signals) column.reserve(rows);
    }

    /// @brief Sets up the columns from the first row kept.
    void startColumns(const char* begin, const char* stop, std::uint64_t offset) {
        if (row_.size() < 2) throw std::runtime_error("a row needs a time and at least one signal");
        haveColumns_ = true;
        signals.resize(row_.size() - 1);
        reserveRows(rowsExpected(begin, stop, offset));
    }
};

/// @return At most `count` bytes of the file read by `in`, from its position on.
std::string nextBytes(std::ifstream& in, size_t count) {
    std::string text(count, '\0');
    in.read(&text[0], static_cast<std::streamsize>(count));
    text.resize(static_cast<size_t>(in.gcount()));
    return text;
}

/**
 * @brief Hands every complete line between `base` and `end` to `rows`.
 * @param offset The byte of the file at which `base` lies.
 * @return The position after the last line break: where the beginning of an unfinished line starts.
 */
const char* feedLines(const char* base, const char* end, std::uint64_t offset, RowCollector& rows) {
    const char* line = base;
    for (const char* stop = nextBreak(line, end); stop != end; stop = nextBreak(line, end)) {
        rows.addLine(line, stop, offset + static_cast<std::uint64_t>(line - base));
        line = stop + 1;
    }
    return line;
}

/**
 * @brief Hands every complete line of `text` to `rows`.
 * @param text A piece of the file that begins at byte `offset`.
 * @return What is left after the last line break: the beginning of a line that goes on in the next piece.
 */
std::string addCompleteLines(const std::string& text, std::uint64_t offset, RowCollector& rows) {
    const char* const base = text.data();
    const char* const end = base + text.size();
    return std::string(feedLines(base, end, offset, rows), end);
}

/// @brief The beginning of a line that goes on in the next piece of the file, and the byte of the file at which it begins.
struct Carry {
    std::string text;
    std::uint64_t offset = 0;
};

/// @brief Hands the lines of the carried text and a fresh piece to `rows`, and carries what is left over.
void feedBlock(Carry& carry, const std::string& fresh, RowCollector& rows) {
    const std::uint64_t consumed = carry.offset + carry.text.size() + fresh.size();
    carry.text = addCompleteLines(carry.text + fresh, carry.offset, rows);
    carry.offset = consumed - carry.text.size();
}

/// @brief Hands every line of the file read by `in` to `rows`.
void addAllLines(std::ifstream& in, RowCollector& rows) {
    Carry carry;
    for (std::string fresh = nextBytes(in, kBlockBytes); !fresh.empty(); fresh = nextBytes(in, kBlockBytes)) feedBlock(carry, fresh, rows);
    rows.addLine(carry.text.data(), carry.text.data() + carry.text.size(), carry.offset);
}

/// @return The size in bytes of the file that `in` reads.
std::uint64_t sizeOf(std::ifstream& in) {
    in.seekg(0, std::ios::end);
    const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    return size;
}

/// @return The file at `path`, opened for reading.
/// @throws std::runtime_error if it cannot be opened.
std::ifstream openFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return in;
}

/// @brief Throws if the collector holds fewer than two rows.
void requireTwoRows(const RowCollector& rows, const std::string& path, double startTime) {
    if (rows.times.size() < 2) throw std::runtime_error("fewer than two rows of " + path + " are at or after t = " + std::to_string(startTime));
}

/// @brief Throws if the times and signals cannot make a series.
void requireValidColumns(const std::vector<double>& times, const std::vector<std::vector<double>>& signals) {
    if (times.size() < 2) throw std::invalid_argument("a series needs at least two rows");
    for (const std::vector<double>& s : signals) if (s.size() != times.size()) throw std::invalid_argument("every signal must be as long as the times");
    for (size_t i = 1; i < times.size(); ++i) if (!(times[i] > times[i - 1])) throw std::invalid_argument("the times must increase");
}

/// @return Whether the step before time i is as long as the usual one, to within the tolerance; false past the last time.
bool isEvenStep(const std::vector<double>& times, size_t i, double usual, double relativeTolerance) {
    return i < times.size() && std::fabs(times[i] - times[i - 1] - usual) <= relativeTolerance * usual;
}

/// @brief A stretch of rows: where it starts and how many rows it holds.
struct Stretch {
    size_t first;
    size_t length;
};

/// @brief The longest stretch found so far, and where the current one began.
struct StretchSearch {
    Stretch best{0, 1};
    size_t first = 0;
};

/// @brief Closes the current stretch at row `end`, keeping it if it is the longest, and begins the next one there.
void endStretch(StretchSearch& search, size_t end) {
    if (end - search.first > search.best.length) search.best = {search.first, end - search.first};
    search.first = end;
}

/// @return The longest stretch of rows whose steps are all even.
Stretch longestEvenRun(const std::vector<double>& times, double usual, double relativeTolerance) {
    StretchSearch search;
    for (size_t i = 1; i <= times.size(); ++i) if (!isEvenStep(times, i, usual, relativeTolerance)) endStretch(search, i);
    return search.best;
}

/// @return The elements [first, last) of a column.
std::vector<double> columnSlice(const std::vector<double>& column, size_t first, size_t last) {
    return std::vector<double>(column.begin() + static_cast<std::ptrdiff_t>(first), column.begin() + static_cast<std::ptrdiff_t>(last));
}

}  // namespace

RecordedSeries::RecordedSeries(std::vector<double> times, std::vector<std::vector<double>> signals, std::vector<Restart> restarts)
    : times_(std::move(times)), signals_(std::move(signals)), restarts_(std::move(restarts)) {}

RecordedSeries RecordedSeries::fromFile(const std::string& path, double startTime) {
    std::ifstream in = openFile(path);
    RowCollector rows(startTime, sizeOf(in));
    addAllLines(in, rows);
    requireTwoRows(rows, path, startTime);
    return RecordedSeries(std::move(rows.times), std::move(rows.signals), std::move(rows.restarts));
}

RecordedSeries RecordedSeries::fromColumns(std::vector<double> times, std::vector<std::vector<double>> signals) {
    requireValidColumns(times, signals);
    return RecordedSeries(std::move(times), std::move(signals), {});
}

double RecordedSeries::step() const {
    std::vector<double> steps(times_.size() - 1);
    for (size_t i = 1; i < times_.size(); ++i) steps[i - 1] = times_[i] - times_[i - 1];
    std::nth_element(steps.begin(), steps.begin() + static_cast<std::ptrdiff_t>(steps.size() / 2), steps.end());
    return steps[steps.size() / 2];
}

double RecordedSeries::largestStepDeviation() const {
    const double usual = step();
    double largest = 0;
    for (size_t i = 1; i < times_.size(); ++i) largest = std::max(largest, std::fabs(times_[i] - times_[i - 1] - usual) / usual);
    return largest;
}

RecordedSeries RecordedSeries::longestEvenStretch(double relativeTolerance) const {
    const Stretch run = longestEvenRun(times_, step(), relativeTolerance);
    return slice(run.first, run.first + run.length);
}

RecordedSeries RecordedSeries::slice(size_t first, size_t last) const {
    if (last > rows() || first + 2 > last) throw std::invalid_argument("a slice must lie inside the series and hold two rows or more");
    std::vector<std::vector<double>> kept;
    for (const std::vector<double>& s : signals_) kept.push_back(columnSlice(s, first, last));
    return RecordedSeries(columnSlice(times_, first, last), std::move(kept), {});
}
