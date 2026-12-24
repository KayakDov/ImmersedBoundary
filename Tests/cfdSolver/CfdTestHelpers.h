/**
 * @file CfdTestHelpers.h
 * @brief Shared GoogleTest helpers for the cfdSolver verification suite.
 */

#ifndef CFDSOLVER_TESTS_CFDTESTHELPERS_H
#define CFDSOLVER_TESTS_CFDTESTHELPERS_H

#include "math/XYZ.cuh"
#include <gtest/gtest.h>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace cfdtest {

/**
 * @brief The relative/absolute tolerance used throughout this project's
 * verification work: within 1e-12 of the larger operand's magnitude.
 * @param a First value.
 * @param b Second value.
 * @return True if a and b are close enough to count as matching.
 */
inline bool IsClose(double a, double b) {
    double diff = std::fabs(a - b);
    double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return diff <= 1e-12 * scale;
}

/**
 * @brief Aggregates many individual cell-level comparisons (often in the
 * hundreds of thousands, across a full grid-size/boundary-condition
 * sweep) into a single GoogleTest failure, rather than one EXPECT_* call
 * per cell. Keeps output readable on failure -- a handful of example
 * mismatches plus a total count -- while still failing the test if any
 * single comparison is wrong.
 */
class MismatchCollector {
public:
    /// @param label Identifies which quantity this collector is checking,
    /// used in the failure message if any mismatch is found.
    explicit MismatchCollector(std::string label) : label_(std::move(label)) {}

    /// @brief Records one comparison. Call once per cell in a sweep.
    void Check(double reference, double actual) {
        ++totalChecks_;
        if (IsClose(reference, actual)) return;
        ++totalMismatches_;
        if (examples_.size() < kMaxExamples) {
            std::ostringstream oss;
            oss << "  mismatch #" << totalMismatches_ << ": reference=" << reference << " actual=" << actual;
            examples_.push_back(oss.str());
        }
    }

    /**
     * @brief Reports the aggregated result as one GoogleTest expectation.
     * Call exactly once, after every Check() call for this collector.
     */
    void Finish() const {
        std::ostringstream detail;
        for (const auto& line : examples_) detail << line << "\n";
        if (totalMismatches_ > (int)kMaxExamples)
            detail << "  ... and " << (totalMismatches_ - (int)kMaxExamples) << " more\n";
        EXPECT_EQ(totalMismatches_, 0)
            << label_ << ": " << totalMismatches_ << " of " << totalChecks_ << " checks mismatched\n"
            << detail.str();
    }

private:
    static constexpr size_t kMaxExamples = 5;
    std::string label_;
    int totalChecks_ = 0;
    int totalMismatches_ = 0;
    std::vector<std::string> examples_;
};

/**
 * @brief A ghost-padded 3D array: 1-indexed over [0, N+1] with one ghost
 * layer on every face. Shared by every host-only test that checks a
 * production finite-difference operator against a hand-written,
 * ghost-padded reference (OperatorsTest.cpp,
 * ElectromagneticForceTest.cpp).
 */
struct PaddedField {
    XYZ<int> extents; ///< Last index along (x, y, z); the field holds indices 0 to extents inclusive.
    std::vector<double> data;
    /// @brief Makes a field of zeros for the cells 0 to `last` along each axis.
    explicit PaddedField(const XYZ<int>& last) : extents(last), data((size_t)(last.x + 1) * (last.y + 1) * (last.z + 1), 0.0) {}
    /// @return The value of the cell, which can be changed.
    double& at(const XYZ<int>& cell) { return data[offset(cell)]; }
    /// @return The value of the cell.
    double at(const XYZ<int>& cell) const { return data[offset(cell)]; }

private:
    /// @return The place of the cell in `data`, where x varies fastest.
    size_t offset(const XYZ<int>& cell) const {
        return (size_t)cell.x + (size_t)(extents.x + 1) * ((size_t)cell.y + (size_t)(extents.y + 1) * (size_t)cell.z);
    }
};

/// @brief Zeroes a PaddedField's velocity ghosts on every face (velocity is always Dirichlet-zero).
inline void FillVelGhostsZero(PaddedField& v) {
    const XYZ<int>& last = v.extents;
    for (int j = 0; j <= last.y; ++j) for (int k = 0; k <= last.z; ++k) { v.at(XYZ<int>(0, j, k)) = 0.0; v.at(XYZ<int>(last.x, j, k)) = 0.0; }
    for (int i = 0; i <= last.x; ++i) for (int k = 0; k <= last.z; ++k) { v.at(XYZ<int>(i, 0, k)) = 0.0; v.at(XYZ<int>(i, last.y, k)) = 0.0; }
    for (int i = 0; i <= last.x; ++i) for (int j = 0; j <= last.y; ++j) { v.at(XYZ<int>(i, j, 0)) = 0.0; v.at(XYZ<int>(i, j, last.z)) = 0.0; }
}

/// @brief Flattens a 1-indexed (x, y, z) cell into an unpadded array offset.
inline size_t Uidx(const XYZ<int>& cell, int nx, int ny) { return (size_t)(cell.x - 1) + (size_t)nx * ((size_t)(cell.y - 1) + (size_t)ny * (size_t)(cell.z - 1)); }

/// @brief The grid sizes exercised by every test that sweeps grid size in this suite.
inline const std::vector<int>& TestGridSizes() {
    static const std::vector<int> sizes = {5, 8, 13};
    return sizes;
}

} // namespace cfdtest

#endif //CFDSOLVER_TESTS_CFDTESTHELPERS_H
