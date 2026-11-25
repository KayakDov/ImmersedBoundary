/**
 * @file test_residuals.cpp
 * @brief GoogleTest verification of Residuals::worst(), the value the convergence test compares with its tolerance.
 */

#include <gtest/gtest.h>
#include <limits>
#include "physics/Residuals.h"

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

Residuals<double> residuals(double vx, double vy, double vz, double temperature, double pressureCorrection) {
    return Residuals<double>{XYZ<double>(vx, vy, vz), temperature, pressureCorrection};
}

} // namespace

TEST(ResidualsTest, WorstIsTheLargestVelocityOrTemperatureResidual) {
    EXPECT_EQ(residuals(5, 1, 2, 3, 0.0).worst(), 5.0);
    EXPECT_EQ(residuals(1, 5, 2, 3, 0.0).worst(), 5.0);
    EXPECT_EQ(residuals(1, 2, 5, 3, 0.0).worst(), 5.0);
    EXPECT_EQ(residuals(1, 2, 3, 5, 0.0).worst(), 5.0);
}

TEST(ResidualsTest, PressureCorrectionDoesNotCount) {
    EXPECT_EQ(residuals(1, 2, 3, 4, 100.0).worst(), 4.0);
}

TEST(ResidualsTest, WorstIsNaNWhenAnyResidualIsNaN) {
    EXPECT_TRUE(std::isnan(residuals(kNaN, 1, 2, 3, 0.0).worst()));
    EXPECT_TRUE(std::isnan(residuals(1, kNaN, 2, 3, 0.0).worst()));
    EXPECT_TRUE(std::isnan(residuals(1, 2, kNaN, 3, 0.0).worst()));
    EXPECT_TRUE(std::isnan(residuals(1, 2, 3, kNaN, 0.0).worst()));
}

TEST(ResidualsTest, ANaNResidualNeverPassesAConvergenceTest) {
    EXPECT_FALSE(residuals(1e-9, kNaN, 1e-9, 1e-9, 0.0).worst() < 1e-6);
}
