/**
 * @file KroneckerTripletTest.cpp
 * @brief Tests for KroneckerTriplet (src/kronecker/KroneckerTriplet.cpp). Suite: KroneckerTripletTest.
 */

#include <gtest/gtest.h>

#include "common/MatrixAsserts.h"
#include "deviceArrays/headers/Handles.h"
#include "kronecker/KroneckerTriplet.h"

// ---------- test ----------

TEST(KroneckerTripletTest, ProductMatchesMultOnIdentity) {
    using T = double;

    Handles hands(3);
    Handle& hand = hands[0];

    // Nontrivial sizes
    GridDim dim(3, 2, 2);

    auto X = SquareMat<T>::create(dim.cols, hand);
    std::vector<T> xCpu ={2, 1, 7, 2};
    X.set(xCpu.data(), hand);

    auto Y = SquareMat<T>::create(dim.rows, hand);
    std::vector<T> yCpu ={3, 1, 5, 1, 3, 1, 0, 1, 3};
    Y.set(yCpu.data(), hand);

    auto Z = SquareMat<T>::create(dim.layers, hand);
    std::vector<T> zCpu ={5, 2, 1, 5};
    Z.set(zCpu.data(), hand);


    KroneckerTriplet<T> kt(X, Y, Z, {false, false, false});

    auto I = SquareMat<T>::create(dim.size(), hand).setToIdentity(hand);

    Mat<T> implicitResult = kt.product(hand);

    Mat<T> explicitResult = Mat<T>::create(dim.size(), dim.size(), hand);

    kt.mult(I, explicitResult, hand);

    expectMatrixNear(explicitResult, implicitResult, hand);
}
