#include "SeriesReport.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace series {

namespace {

/// @return `value` with `digits` significant digits.
std::string sig(double value, int digits) {
    std::ostringstream out;
    out << std::setprecision(digits) << value;
    return out.str();
}

/// @return `value` with `decimals` places after the point.
std::string fixed(double value, int decimals) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(decimals) << value;
    return out.str();
}

/// @brief Writes how long the record is.
void writeRecordSize(std::ostream& out, const SignalAnalysis& a, double startTime) {
    out << "  Record: " << a.rows << " rows from t = " << sig(startTime, 10) << ", " << sig(a.duration, 6) << " time units long, one row every "
        << sig(a.recordedStep, 6) << "\n";
}

/// @brief Writes the level of the signal and whether it drifts.
void writeLevel(std::ostream& out, const SignalAnalysis& a) {
    out << "  Level: mean " << sig(a.scales.mean, 6) << ", standard deviation " << sig(a.scales.deviation, 6) << "; the means of its two halves differ by "
        << fixed(a.halvesDrift, 3) << " standard deviations\n";
}

/// @brief Writes how fast the signal changes.
void writeTimeScale(std::ostream& out, const SignalAnalysis& a) {
    out << "  Time scale: the autocorrelation falls to 1/e after " << sig(a.scales.decorrelationTime, 4) << " time units, so the record spans "
        << sig(a.independentPoints, 4) << " such times\n";
}

/// @brief Writes how the delay vectors were made.
void writeDelayVectors(std::ostream& out, const SignalAnalysis& a) {
    out << "  Delay vectors: every " << a.stride << "th row, delay " << a.delaySamples << " samples = " << sig(a.delayTime, 4) << " time units, "
        << a.vectors << " vectors, vectors closer than " << a.theiler << " samples in time are not paired\n";
}

/// @brief Writes how the record looks.
void writeRecord(std::ostream& out, const SignalAnalysis& a, double startTime) {
    writeRecordSize(out, a, startTime);
    writeLevel(out, a);
    writeTimeScale(out, a);
    writeDelayVectors(out, a);
}

/// @brief Writes the correlation dimension of one embedding dimension, or that no scaling region was found.
void writeDimensionRow(std::ostream& out, const DimensionAtEmbedding& d) {
    out << "    " << std::setw(3) << d.embeddingDimension << "   ";
    if (!d.found) { out << "no scaling region found\n"; return; }
    out << std::setw(5) << fixed(d.dimension, 2) << "   " << std::setw(5) << fixed(d.spread, 2) << "   " << sig(d.radiusLow, 3) << " to " << sig(d.radiusHigh, 3)
        << "   " << sig(d.sumLow, 2) << " to " << sig(d.sumHigh, 2) << "\n";
}

/// @brief Writes the correlation dimension for each embedding dimension.
void writeDimensions(std::ostream& out, const SignalAnalysis& a) {
    out << "  Correlation dimension D2 by dimension m of the delay vectors:\n";
    out << "      m     D2    spread   scaling range (distance in standard deviations)   pair fraction\n";
    for (const DimensionAtEmbedding& d : a.dimensions) writeDimensionRow(out, d);
}

/// @brief Writes that the correlation dimension stops growing.
void writeSaturated(std::ostream& out, const SignalAnalysis& a) {
    out << "  => D2 = " << fixed(a.verdict.dimension, 2) << " (range of values +-" << fixed(a.verdict.spread, 2) << "): it stops growing with m from m = "
        << a.verdict.embeddingDimension << " on. A record this long can show at most " << fixed(a.ruelle, 1) << ".\n";
}

/// @brief Writes that the correlation dimension keeps growing.
void writeNotSaturated(std::ostream& out) {
    out << "  => D2 does not saturate as m grows: a sign of noise, of a system of high dimension, or of a record that is too short.\n";
}

/// @brief Writes what the dimensions add up to.
void writeVerdict(std::ostream& out, const SignalAnalysis& a) {
    if (a.verdict.saturated) writeSaturated(out, a);
    else writeNotSaturated(out);
}

/// @brief Writes what the false neighbour fractions say about the orbit.
void writeFalseConclusion(std::ostream& out, const SignalAnalysis& a) {
    if (!a.falseDimension) { out << "\n  => the orbit still crosses itself at the largest m tried.\n"; return; }
    out << "\n  => the orbit does not cross itself from m = " << a.falseDimension << " on, so " << a.falseDimension
        << (a.falseDimension == 1 ? " coordinate rebuilds" : " coordinates rebuild") << " the state.\n";
}

/// @brief Writes the false neighbour fractions.
void writeFalseNeighbors(std::ostream& out, const SignalAnalysis& a) {
    out << "  False nearest neighbours (percent) by m:";
    for (size_t m = 0; m < a.falseFractions.size(); ++m) out << " " << (m + 1) << ":" << fixed(100 * a.falseFractions[m], 1);
    writeFalseConclusion(out, a);
}

/// @brief Writes the divergence curve, a line at about every tenth sample.
void writeCurve(std::ostream& out, const DivergenceCurve& curve) {
    out << "      time   mean ln(distance)\n";
    const size_t every = std::max<size_t>(1, curve.time.size() / 40);
    for (size_t k = 0; k < curve.time.size(); k += every) out << "    " << std::setw(8) << sig(curve.time[k], 4) << "   " << fixed(curve.meanLn[k], 3) << "\n";
}

/// @return The lowest and the highest of the exponents found with other choices and the one found with the usual ones.
std::pair<double, double> spreadOfExponents(const SignalAnalysis& a) {
    const auto range = std::minmax_element(a.exponentsElsewhere.begin(), a.exponentsElsewhere.end());
    return {std::min(*range.first, a.fit.rate), std::max(*range.second, a.fit.rate)};
}

/// @brief Writes how much the exponent changes with the delay and the dimension of the vectors.
void writeSensitivity(std::ostream& out, const SignalAnalysis& a) {
    if (a.exponentsElsewhere.empty()) return;
    const std::pair<double, double> spread = spreadOfExponents(a);
    out << "     With the delay a third shorter and a third longer, and one more dimension, the exponent comes out between " << sig(spread.first, 3) << " and " << sig(spread.second, 3)
        << " (" << (a.exponentsElsewhere.size() + 1) << " estimates): that spread, rather than the error above, is the better measure of its uncertainty.\n";
}

/// @brief Writes that the divergence rate was not measured.
void writeNotMeasured(std::ostream& out) { out << "  Divergence of neighbouring orbits: not measured.\n"; }

/// @brief Writes what the divergence of neighbouring orbits was measured in.
void writeExponentHeading(std::ostream& out, const SignalAnalysis& a) {
    out << "  Divergence of neighbouring orbits (vectors of dimension " << a.curve.dimension << ", " << a.curve.references << " references):\n";
}

/// @brief Writes the exponent that was found.
void writeFoundExponent(std::ostream& out, const SignalAnalysis& a) {
    out << "  => largest Lyapunov exponent = " << sig(a.fit.rate, 4) << " +- " << sig(a.fit.error, 2) << " per time unit, a Lyapunov time of " << sig(1 / a.fit.rate, 3)
        << " (straight part of the curve from t = " << sig(a.fit.fromTime, 3) << " to " << sig(a.fit.toTime, 3) << ", where it rises by " << fixed(a.fit.rise, 2) << " in all).\n";
}

/// @brief Writes why no exponent was found.
void writeNoExponent(std::ostream& out, const SignalAnalysis& a) {
    if (a.fit.rise < 0.7)
        out << "  => the curve rises by only " << fixed(a.fit.rise, 2) << ": neighbouring orbits do not part exponentially, as in periodic or quasi-periodic motion. The largest exponent is 0 within what this record can resolve.\n";
    else
        out << "  => the curve rises by " << fixed(a.fit.rise, 2) << " but has no straight part: neighbours part at once, as they do in noise.\n";
}

/// @brief Writes the exponent, or why there is none, and how much the exponent depends on the choices made.
void writeOutcome(std::ostream& out, const SignalAnalysis& a) {
    if (!a.fit.found) return writeNoExponent(out, a);
    writeFoundExponent(out, a);
    writeSensitivity(out, a);
}

/// @brief Writes the largest Lyapunov exponent.
void writeExponent(std::ostream& out, const SignalAnalysis& a, bool showCurve) {
    if (!a.lyapunovComputed) return writeNotMeasured(out);
    writeExponentHeading(out, a);
    writeOutcome(out, a);
    if (showCurve) writeCurve(out, a.curve);
}

/// @brief Writes that the signal could not be analysed, and why.
void writeNotAnalysed(std::ostream& out, const SignalAnalysis& a) { out << "  Not analysed: " << a.problem << ".\n"; }

/// @brief Writes everything that was found about a signal that could be analysed, except the notes.
void writeAnalysed(std::ostream& out, const SignalAnalysis& a, double startTime, bool showCurve) {
    writeRecord(out, a, startTime);
    writeDimensions(out, a);
    writeVerdict(out, a);
    writeFalseNeighbors(out, a);
    writeExponent(out, a, showCurve);
}

/// @brief Writes the cautions that follow from what was found.
void writeNotes(std::ostream& out, const SignalAnalysis& a) {
    for (const std::string& note : a.notes) out << "  Note: " << note << ".\n";
}

/// @brief Writes the line of the summary table for one signal.
void writeSummaryRow(std::ostream& out, const NamedAnalysis& n) {
    const SignalAnalysis& a = n.analysis;
    out << "  " << std::setw(6) << n.number << "   " << std::setw(15) << std::left << dimensionText(a) << std::right << "  "
        << std::setw(8) << (a.analysed && a.falseDimension ? std::to_string(a.falseDimension) : "-") << "               " << exponentText(a) << "\n";
}

/// @brief Writes the line of a window table for one window.
void writeWindowRow(std::ostream& out, const WindowResult& w) {
    out << "  " << std::setw(10) << sig(w.fromTime, 8) << "  " << std::setw(10) << sig(w.toTime, 8) << "   " << std::setw(15) << std::left << dimensionText(w.analysis) << std::right << "  "
        << exponentText(w.analysis) << (w.analysis.analysed ? "" : "   (" + w.analysis.problem + ")") << "\n";
}

}  // namespace

std::string dimensionText(const SignalAnalysis& a) {
    if (!a.analysed) return "-";
    return a.verdict.saturated ? fixed(a.verdict.dimension, 2) : "not saturated";
}

std::string exponentText(const SignalAnalysis& a) {
    if (!a.analysed || !a.lyapunovComputed) return "-";
    if (a.fit.found) return sig(a.fit.rate, 3);
    return a.fit.rise < 0.7 ? "0 (regular)" : "none (noise-like)";
}

void writeSignalReport(std::ostream& out, const NamedAnalysis& named, double startTime, bool showCurve) {
    const SignalAnalysis& a = named.analysis;
    out << "\nSignal " << named.number << " (column " << (named.number + 1) << " of the file)\n";
    if (!a.analysed) return writeNotAnalysed(out, a);
    writeAnalysed(out, a, startTime, showCurve);
    writeNotes(out, a);
}

void writeSummary(std::ostream& out, const std::vector<NamedAnalysis>& all) {
    out << "\nSummary\n  signal   D2               m (false neighbours)   largest Lyapunov exponent (per time unit)\n";
    for (const NamedAnalysis& n : all) writeSummaryRow(out, n);
}

void writeWindowTable(std::ostream& out, const std::string& title, const std::vector<WindowResult>& windows) {
    out << "\n" << title << "\n      from          to       D2               largest Lyapunov exponent\n";
    for (const WindowResult& w : windows) writeWindowRow(out, w);
}

}  // namespace series
