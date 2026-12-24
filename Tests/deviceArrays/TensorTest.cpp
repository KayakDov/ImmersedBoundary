/**
 * @file TensorTest.cpp
 * @brief Tests for Tensor (src/deviceArrays/headers/Tensor.h): the memory order of its layers, columns, depth vectors and padding.
 */

#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/Tensor.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"

namespace {

constexpr size_t rows = 2, cols = 3, layers = 4;

/// @return Where a cell is in the memory of a dense tensor: each column holds its layers one after the other, and each layer holds its rows.
double placeOf(size_t row, size_t col, size_t layer) {
    return double(col * rows * layers + layer * rows + row);
}

/// @return The places of every cell of a dense tensor, in memory order.
std::vector<double> placesInOrder() {
    std::vector<double> inOrder(rows * cols * layers);
    std::iota(inOrder.begin(), inOrder.end(), 0.0);
    return inOrder;
}

/// @return A dense tensor whose cell (row, col, layer) holds placeOf(row, col, layer).
Tensor<double> denseTensorOfPlaces(Handle& hand) {
    return SimpleArray<double>::create(placesInOrder(), hand).tensor(rows, layers);
}

/// @return A tensor made by Tensor::create, which may leave padding after each column, with the same values as denseTensorOfPlaces.
Tensor<double> createdTensorOfPlaces(Handle& hand) {
    const std::vector<double> inOrder = placesInOrder();
    Tensor<double> tensor = Tensor<double>::create(rows, cols, layers, hand);
    tensor.set(inOrder.data(), rows * layers, hand);
    hand.synch();
    return tensor;
}

/// @brief Expects layerRowCol(layer) of every layer to hold the rows and columns of that layer, column by column.
void expectEveryLayerToHoldItsRowsAndColumns(const Tensor<double>& tensor, Handle& hand) {
    for (size_t layer = 0; layer < layers; ++layer) {
        const std::vector<double> held = tensor.layerRowCol(layer).toHost(hand);
        ASSERT_EQ(held.size(), rows * cols);
        for (size_t col = 0; col < cols; ++col)
            for (size_t row = 0; row < rows; ++row) EXPECT_EQ(held[col * rows + row], placeOf(row, col, layer));
    }
}

/// @brief Expects layerColDepth(col) of every column to hold the layers of that column, one after the other.
void expectEveryColumnToHoldItsLayers(const Tensor<double>& tensor, Handle& hand) {
    for (size_t col = 0; col < cols; ++col) {
        const std::vector<double> held = tensor.layerColDepth(col).toHost(hand);
        ASSERT_EQ(held.size(), rows * layers);
        for (size_t layer = 0; layer < layers; ++layer)
            for (size_t row = 0; row < rows; ++row) EXPECT_EQ(held[layer * rows + row], placeOf(row, col, layer));
    }
}


/// @brief Expects depth(row, col) to hold the cells at that row and column, the first layer first.
void expectDepthToHoldItsCells(Tensor<double>& tensor, size_t row, size_t col, Handle& hand) {
    const std::vector<double> held = tensor.depth(row, col).toHost(hand);
    ASSERT_EQ(held.size(), layers);
    for (size_t layer = 0; layer < layers; ++layer) EXPECT_EQ(held[layer], placeOf(row, col, layer));
}

/// @brief Expects the depth vector at every row and column to hold the cells at that row and column.
void expectEveryDepthToHoldItsCells(Tensor<double>& tensor, Handle& hand) {
    for (size_t col = 0; col < cols; ++col)
        for (size_t row = 0; row < rows; ++row) expectDepthToHoldItsCells(tensor, row, col, hand);
}
}

/**
 * @brief A tensor made over an array is dense: its leading dimension is rows * layers and it holds every value.
 */
TEST(TensorOfAnArray, IsDenseAndHoldsEveryValue) {
    Handle hand;
    const Tensor<double> tensor = denseTensorOfPlaces(hand);
    EXPECT_EQ(tensor._rows, rows);
    EXPECT_EQ(tensor._cols, cols);
    EXPECT_EQ(tensor._layers, layers);
    EXPECT_EQ(tensor._ld, rows * layers);
    EXPECT_EQ(tensor.size(), rows * cols * layers);
}

/**
 * @brief Each layer of a dense tensor holds its own rows and columns.
 */
TEST(TensorOfAnArray, EveryLayerHoldsItsRowsAndColumns) {
    Handle hand;
    expectEveryLayerToHoldItsRowsAndColumns(denseTensorOfPlaces(hand), hand);
}

/**
 * @brief Each column of a dense tensor holds its layers one after the other, the first layer first.
 */
TEST(TensorOfAnArray, EveryColumnHoldsItsLayersOneAfterTheOther) {
    Handle hand;
    expectEveryColumnToHoldItsLayers(denseTensorOfPlaces(hand), hand);
}

/**
 * @brief The depth vector at a row and column of a dense tensor holds that cell of every layer, the first layer first.
 */
TEST(TensorOfAnArray, EveryDepthHoldsItsCellsLayerByLayer) {
    Handle hand;
    Tensor<double> tensor = denseTensorOfPlaces(hand);
    expectEveryDepthToHoldItsCells(tensor, hand);
}

/**
 * @brief A tensor made by create keeps every layer of a column together, padding or not after them, so each layer reads as it does in a dense tensor.
 */
TEST(TensorMadeByCreate, ReadsEveryLayerAcrossThePaddingBetweenColumns) {
    Handle hand;
    const Tensor<double> tensor = createdTensorOfPlaces(hand);
    EXPECT_GE(tensor._ld, rows * layers);
    expectEveryLayerToHoldItsRowsAndColumns(tensor, hand);
}

/**
 * @brief A tensor made by create holds the layers of each column one after the other, as a dense tensor does.
 */
TEST(TensorMadeByCreate, ReadsEveryColumnAcrossThePaddingBetweenColumns) {
    Handle hand;
    expectEveryColumnToHoldItsLayers(createdTensorOfPlaces(hand), hand);
}

/**
 * @brief The depth vectors of a tensor made by create hold the cells at their rows and columns, across the padding between columns.
 */
TEST(TensorMadeByCreate, ReadsEveryDepthAcrossThePaddingBetweenColumns) {
    Handle hand;
    Tensor<double> tensor = createdTensorOfPlaces(hand);
    expectEveryDepthToHoldItsCells(tensor, hand);
}
