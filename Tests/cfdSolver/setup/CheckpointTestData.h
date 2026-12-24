#ifndef CFDSOLVER_TESTS_CHECKPOINTTESTDATA_H
#define CFDSOLVER_TESTS_CHECKPOINTTESTDATA_H

/**
 * @file CheckpointTestData.h
 * @brief The grids and the checkpoint data that the tests of the solver's files of fields write and read back.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "fields/StaggeredGrid.h"
#include "setup/CheckpointIO.h"

namespace checkpoint_test {

/// @return The grid of nx by ny by nz intervals.
inline StaggeredGrid gridOf(int nx, int ny, int nz) { return StaggeredGrid(XYZ<int>(nx, ny, nz)); }

/**
 * @return Data whose every value tells which array and which position it belongs to, so a
 * swapped array, a wrong offset or a truncated read cannot pass by coincidence.
 */
template<typename Real>
CheckpointData<Real> patternedData(const StaggeredGrid& grid) {
    CheckpointData<Real> data = CheckpointData<Real>::zeros(grid);
    Real tag = Real(1);
    data.forEachArray([&](const char*, HostField<Real>& array) {
        for (size_t i = 0; i < array.cells.size(); ++i) array.cells[i] = tag + Real(1e-3) * Real(i);
        tag += Real(1);
    });
    data.elapsedTime = Real(123.456);
    return data;
}

/**
 * @return `patternedData` with a part added to every value, 1e-9 times its position, that only the last digits of a double hold, and an elapsed time that
 * fills a double, so a file that rounds a value or the time cannot pass by coincidence.
 */
template<typename Real>
CheckpointData<Real> patternedDataToTheLastDigit(const StaggeredGrid& grid) {
    CheckpointData<Real> data = patternedData<Real>(grid);
    data.forEachArray([&](const char*, HostField<Real>& array) {
        for (size_t i = 0; i < array.cells.size(); ++i) array.cells[i] += Real(1e-9) * Real(i);
    });
    data.elapsedTime = Real(123.456789012345);
    return data;
}

/// @return Each array of `data` with its label, in the order the file holds them.
template<typename Real>
std::vector<std::pair<std::string, const HostField<Real>*>> labelledArrays(const CheckpointData<Real>& data) {
    std::vector<std::pair<std::string, const HostField<Real>*>> arrays;
    data.forEachArray([&](const char* label, const HostField<Real>& array) { arrays.emplace_back(label, &array); });
    return arrays;
}

/// @brief Fails unless every array has the same extents and the same values, bit for bit, and the times are equal.
template<typename Real>
void expectEqual(const CheckpointData<Real>& expected, const CheckpointData<Real>& actual) {
    const auto expectedArrays = labelledArrays(expected);
    const auto actualArrays = labelledArrays(actual);
    ASSERT_EQ(expectedArrays.size(), actualArrays.size());
    for (size_t array = 0; array < expectedArrays.size(); ++array) {
        const HostField<Real>& want = *expectedArrays[array].second;
        const HostField<Real>& got = *actualArrays[array].second;
        EXPECT_TRUE(want.cells == got.cells) << expectedArrays[array].first;
        EXPECT_EQ(want.extents.x, got.extents.x) << expectedArrays[array].first;
        EXPECT_EQ(want.extents.y, got.extents.y) << expectedArrays[array].first;
        EXPECT_EQ(want.extents.z, got.extents.z) << expectedArrays[array].first;
    }
    EXPECT_EQ(expected.elapsedTime, actual.elapsedTime);
}

}  // namespace checkpoint_test

#endif  // CFDSOLVER_TESTS_CHECKPOINTTESTDATA_H
