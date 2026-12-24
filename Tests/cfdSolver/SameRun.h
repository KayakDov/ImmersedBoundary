#ifndef CFDSOLVER_TESTS_SAMERUN_H
#define CFDSOLVER_TESTS_SAMERUN_H

/**
 * @file SameRun.h
 * @brief What the tests of whole runs expect of two runs that are meant to go through the same states: the same rows of Serie.dat and the same checkpoint at the end.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "FinishedRun.h"
#include "common/ArrayComparison.h"
#include "fields/StaggeredGrid.h"
#include "setup/CheckpointIO.h"

namespace cfd_runs {

/// @brief An array of a checkpoint, with the label it is read under.
using LabelledArray = std::pair<std::string, std::vector<double>>;

/**
 * @tparam Real The precision the checkpoint is written in.
 * @param path The checkpoint.
 * @param grid The grid of the run that wrote it.
 * @return Every array of the checkpoint, with the label it is read under, and then the clock.
 */
template<typename Real>
std::vector<LabelledArray> arraysOfCheckpoint(const std::filesystem::path& path, const StaggeredGrid& grid) {
    CheckpointData<Real> data = CheckpointIO::readData<Real>(path.string(), grid);
    std::vector<LabelledArray> arrays;
    data.forEachArray([&](const char* label, const HostField<Real>& array) { arrays.emplace_back(label, std::vector<double>(array.cells.begin(), array.cells.end())); });
    arrays.emplace_back("clock", std::vector<double>{(double)data.elapsedTime});
    return arrays;
}

/// @brief Expects a row of Serie.dat of one run to be that of the other: the same time as written and, within `tolerance`, the same kinetic energy and Nusselt number.
inline void expectTheSameRow(const SerieRow& a, const SerieRow& b, double tolerance) {
    EXPECT_EQ(a.time, b.time);
    EXPECT_TRUE(std::isfinite(a.kineticEnergy) && std::isfinite(a.nusselt));
    EXPECT_TRUE(test_arrays::agree(a.kineticEnergy, b.kineticEnergy, tolerance)) << a.kineticEnergy << " and " << b.kineticEnergy;
    EXPECT_TRUE(test_arrays::agree(a.nusselt, b.nusselt, tolerance)) << a.nusselt << " and " << b.nusselt;
}

/// @brief Expects the two runs, of six steps each, to have the same rows of Serie.dat.
inline void expectTheSameSerie(const FinishedRun& a, const FinishedRun& b, double tolerance) {
    const std::vector<SerieRow> serieA = serieOf(a), serieB = serieOf(b);
    ASSERT_EQ(serieA.size(), 6u);
    ASSERT_EQ(serieA.size(), serieB.size());
    for (size_t step = 0; step < serieA.size(); ++step) { SCOPED_TRACE("step " + std::to_string(step + 1)); expectTheSameRow(serieA[step], serieB[step], tolerance); }
}

/// @brief Expects an array of the checkpoint of one run to have as many cells as that of the other, and the same numbers in them within `tolerance`.
inline void expectTheSameArray(const LabelledArray& a, const LabelledArray& b, double tolerance) {
    ASSERT_EQ(a.second.size(), b.second.size()) << a.first;
    const size_t differing = test_arrays::cellsThatDiffer(a.second, b.second, tolerance);
    EXPECT_EQ(differing, 0u) << differing << " cells of " << a.first << " differ at the end of the run";
}

/**
 * @brief Expects the two runs to have left the same checkpoint: the same arrays and the same clock, within `tolerance`.
 * @tparam Real The precision the runs' checkpoints are written in.
 * @param grid The grid of the two runs.
 */
template<typename Real>
void expectTheSameCheckpoint(const FinishedRun& a, const FinishedRun& b, const StaggeredGrid& grid, double tolerance) {
    const std::vector<LabelledArray> arraysA = arraysOfCheckpoint<Real>(a.checkpoint(), grid), arraysB = arraysOfCheckpoint<Real>(b.checkpoint(), grid);
    ASSERT_EQ(arraysA.size(), arraysB.size());
    for (size_t array = 0; array < arraysA.size(); ++array) expectTheSameArray(arraysA[array], arraysB[array], tolerance);
}

/**
 * @brief Expects two runs of six steps to have gone through the same states: the same rows of Serie.dat and the same checkpoint at the end.
 * @tparam Real The precision the runs' checkpoints are written in.
 * @param a One run.
 * @param b The other run.
 * @param grid The grid of the two runs.
 * @param tolerance How closely the numbers must agree.
 */
template<typename Real>
void expectTheSameRun(const FinishedRun& a, const FinishedRun& b, const StaggeredGrid& grid, double tolerance) {
    expectTheSameSerie(a, b, tolerance);
    expectTheSameCheckpoint<Real>(a, b, grid, tolerance);
}

}  // namespace cfd_runs

#endif  // CFDSOLVER_TESTS_SAMERUN_H
