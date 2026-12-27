/**
 * @file NoMagneticFieldTest.cu
 * @brief GoogleTest verification that a step with no magnetic field does not solve the electric potential, and that the flow it leaves is the flow that solving it would leave.
 *
 * With a Hartmann number of 0 the Lorentz force has the coefficient 0 and nothing reads the potential but the output, so the stepper leaves its solve out. The reference is a
 * stepper that still solves the potential, because the coefficient it is given is not 0 but so small that the force adds nothing to a right-hand side of any size a flow has.
 * The two go through the same arithmetic but for that solve. A third run, with a force that matters, shows that the comparison would find a difference if the potential did
 * reach the flow. All three start from waves that leave no field at rest, so that the potential's right-hand side is not 0. They need a CUDA device.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "BuiltRun.h"
#include "SmallCavity.h"
#include "TimeStepper.h"
#include "common/ArrayComparison.h"
#include "fields/StaggeredGrid.h"

namespace {

using test_arrays::cellsThatDiffer;

constexpr double kSameFlow = 1e-10;       ///< How closely two runs that go through the same arithmetic must agree, as a fraction of the largest number of an array.
constexpr double kNegligibleForce = 1e-300; ///< A Lorentz coefficient whose force adds nothing to the right-hand side of any flow.
constexpr double kStrongForce = 2.0;      ///< A Lorentz coefficient of the size that a Hartmann number of 10 gives this cavity.
constexpr double kForceShows = 1e-8;      ///< How far apart two flows must be for the force to show in them.
constexpr int kSteps = 4;                 ///< How many steps each test takes.

/// @brief Fills `field` with waves of `phase`, which are at rest nowhere.
void fillWithWaves(HostField<double>& field, double phase) {
    for (size_t cell = 0; cell < field.cells.size(); ++cell) field.cells[cell] = 0.3 * std::sin(0.37 * (double)cell + phase);
}

/// @return A flow with waves in the temperature and in each velocity component, a different wave in each.
HostFlow<double> wavyFlow(const StaggeredGrid& grid, double phase) {
    HostFlow<double> flow = HostFlow<double>::zeros(grid);
    fillWithWaves(flow.temperature, phase);
    for (size_t axis = 0; axis < 3; ++axis) fillWithWaves(flow.velocity[axis], phase + 1.0 + (double)axis);
    return flow;
}

/// @return `coefficients` with the Lorentz coefficient `lorentz`.
Coefficients<double> withLorentz(Coefficients<double> coefficients, double lorentz) {
    coefficients.electromagnetic = lorentz;
    return coefficients;
}

/// @brief A run of the small cavity with no magnetic field in its configuration, started from waves, and a stepper that has its own Lorentz coefficient.
struct WavyRun : cfdtest::BuiltRun<double> {
    TimeStepper<double> stepper;

    /// @param lorentz The Lorentz coefficient of the stepper; 0 is what no magnetic field gives.
    explicit WavyRun(double lorentz)
        : cfdtest::BuiltRun<double>(cfdtest::smallCavity(0.0)), stepper(config, withLorentz(coefficients, lorentz), meshes, fields) {
        const StaggeredGrid grid(config);
        fields.uploadLevels(wavyFlow(grid, 0.0), wavyFlow(grid, 0.05));
    }

    /// @brief Steps the flow `count` times.
    void step(int count) {
        for (int taken = 0; taken < count; ++taken) stepper.advance(false);
    }
};

/// @return The pressure of `fields`.
std::vector<double> pressureOf(const FlowFields<double>& fields) { return fields.pressure.download(fields.pressureCorrection.handle()).cells; }

/// @return How many cells of the temperature, the velocity and the pressure of two runs differ by more than `tolerance` of the largest number of their array.
size_t differingCells(const FlowFields<double>& first, const FlowFields<double>& second, double tolerance) {
    const HostFlow<double> a = first.downloadCurrent(), b = second.downloadCurrent();
    size_t differing = cellsThatDiffer(a.temperature.cells, b.temperature.cells, tolerance) + cellsThatDiffer(pressureOf(first), pressureOf(second), tolerance);
    for (size_t axis = 0; axis < 3; ++axis) differing += cellsThatDiffer(a.velocity[axis].cells, b.velocity[axis].cells, tolerance);
    return differing;
}

/// @return How many cells of the electric potential are not exactly 0.
size_t nonzeroPotentialCells(const FlowFields<double>& fields) {
    const std::vector<double> cells = fields.potential.download().cells;
    return (size_t)std::count_if(cells.begin(), cells.end(), [](double value) { return value != 0.0; });
}

} // namespace

/**
 * Four steps with no magnetic field, one stepper that leaves the potential out and one that solves it with a force that adds nothing, leave the same flow.
 */
TEST(NoMagneticFieldTest, StepsThatLeaveThePotentialOutLeaveTheFlowThatSolvingItLeaves) {
    WavyRun skipping(0.0), solving(kNegligibleForce);
    skipping.step(kSteps);
    solving.step(kSteps);
    EXPECT_EQ(differingCells(skipping.fields, solving.fields, kSameFlow), 0u);
}

/**
 * The potential is left alone where there is no magnetic field and solved where there is a force, so that the comparison above is between a solve and none.
 */
TEST(NoMagneticFieldTest, ThePotentialStaysAtZeroWithoutAMagneticFieldAndIsSolvedWithAForce) {
    WavyRun skipping(0.0), solving(kNegligibleForce);
    skipping.step(kSteps);
    solving.step(kSteps);
    EXPECT_EQ(nonzeroPotentialCells(skipping.fields), 0u);
    EXPECT_GT(nonzeroPotentialCells(solving.fields), 0u);
}

/**
 * Where the force matters the flow is not the flow without one, so that the equality of the first test is not a flow that the potential cannot reach.
 */
TEST(NoMagneticFieldTest, AForceThatMattersChangesTheFlow) {
    WavyRun skipping(0.0), forced(kStrongForce);
    skipping.step(kSteps);
    forced.step(kSteps);
    EXPECT_GT(differingCells(skipping.fields, forced.fields, kForceShows), 0u);
}
