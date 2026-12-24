/**
 * @file BoundaryConditionsTest.cpp
 * @brief GoogleTest of what every field of the CFD engine is counted and addressed by: the cell count of a set of extents, the comparison of two sets of extents, and the place of a cell in a FieldView.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "fields/BoundaryConditions.cuh"

namespace {

/// @return A view of `cells` as a field of `extents`, each cell holding its own offset.
FieldView<double> numbered(std::vector<double>& cells, const XYZ<int>& extents) {
    cells.resize(cellCount(extents));
    for (size_t offset = 0; offset < cells.size(); ++offset) cells[offset] = (double)offset;
    return FieldView<double>(cells.data(), extents);
}

}

TEST(CellCountTest, ItIsTheProductOfTheThreeCounts) {
    EXPECT_EQ(cellCount(XYZ<int>(3, 4, 5)), 60u);
    EXPECT_EQ(cellCount(XYZ<int>(1, 1, 1)), 1u);
    EXPECT_EQ(cellCount(XYZ<int>(0, 7, 9)), 0u);
}

TEST(CellCountTest, ItDoesNotOverflowWhereTheProductOfThreeIntsWould) {
    EXPECT_EQ(cellCount(XYZ<int>(2000, 2000, 2000)), 8000000000ull);
}

TEST(CellCountTest, ItCountsWhateverTypeTheCountsAre) {
    EXPECT_EQ(cellCount(XYZ<size_t>(6, 7, 8)), 336u);
    EXPECT_EQ(cellCount(XYZ<int32_t>(2, 3, 4)), 24u);
}

TEST(SameExtentsTest, ExtentsThatAgreeAlongEveryAxisAreTheSame) {
    EXPECT_TRUE(sameExtents(XYZ<int>(3, 4, 5), XYZ<int>(3, 4, 5)));
}

TEST(SameExtentsTest, ExtentsThatDifferAlongOneAxisAreNot) {
    const XYZ<int> base(3, 4, 5);
    EXPECT_FALSE(sameExtents(base, XYZ<int>(2, 4, 5)));
    EXPECT_FALSE(sameExtents(base, XYZ<int>(3, 9, 5)));
    EXPECT_FALSE(sameExtents(base, XYZ<int>(3, 4, 6)));
}

TEST(SameExtentsTest, ExtentsWithTheSameCellCountButAnotherShapeAreNot) {
    EXPECT_FALSE(sameExtents(XYZ<int>(2, 3, 4), XYZ<int>(4, 3, 2)));
}

TEST(FieldViewTest, TheSizeIsTheCellCountOfTheExtents) {
    std::vector<double> cells;
    EXPECT_EQ(numbered(cells, XYZ<int>(3, 4, 5)).size(), 60u);
}

TEST(FieldViewTest, TheFirstCellIsAtTheStartAndXVariesFastestThenYThenZ) {
    std::vector<double> cells;
    const FieldView<double> field = numbered(cells, XYZ<int>(2, 3, 4));
    EXPECT_EQ(field.offsetOf(XYZ<int>(1, 1, 1)), 0u);
    EXPECT_EQ(field.offsetOf(XYZ<int>(2, 1, 1)), 1u);
    EXPECT_EQ(field.offsetOf(XYZ<int>(1, 2, 1)), 2u);
    EXPECT_EQ(field.offsetOf(XYZ<int>(1, 1, 2)), 6u);
    EXPECT_EQ(field.offsetOf(XYZ<int>(2, 3, 4)), 23u);
}

TEST(FieldViewTest, EveryCellIsAtAnOffsetOfItsOwnAndTheOffsetsFillTheField) {
    std::vector<double> cells;
    const FieldView<double> field = numbered(cells, XYZ<int>(3, 4, 5));
    std::vector<bool> taken(field.size(), false);
    for (int z = 1; z <= 5; ++z)
        for (int y = 1; y <= 4; ++y)
            for (int x = 1; x <= 3; ++x) {
                const size_t offset = field.offsetOf(XYZ<int>(x, y, z));
                ASSERT_LT(offset, taken.size());
                EXPECT_FALSE(taken[offset]);
                taken[offset] = true;
            }
    EXPECT_EQ(std::count(taken.begin(), taken.end(), true), (long)field.size());
}

TEST(FieldViewTest, ACellIsReadAndWrittenAtItsOffset) {
    std::vector<double> cells;
    FieldView<double> field = numbered(cells, XYZ<int>(3, 4, 5));
    const XYZ<int> cell(2, 3, 4);
    EXPECT_EQ(field.at(cell), (double)field.offsetOf(cell));
    field.at(cell) = -1.0;
    EXPECT_EQ(cells[field.offsetOf(cell)], -1.0);
}

TEST(FieldViewTest, AnOffsetPastTheLimitOfAnIntIsNotCutShort) {
    const FieldView<double> field(nullptr, XYZ<int>(2000, 2000, 2000));
    EXPECT_EQ(field.offsetOf(XYZ<int>(2000, 2000, 2000)), 7999999999ull);
}

TEST(FieldViewTest, ACellOutsideTheFieldIsNotContained) {
    std::vector<double> cells;
    const FieldView<double> field = numbered(cells, XYZ<int>(2, 3, 4));
    EXPECT_TRUE(field.contains(XYZ<int>(1, 1, 1)));
    EXPECT_TRUE(field.contains(XYZ<int>(2, 3, 4)));
    EXPECT_FALSE(field.contains(XYZ<int>(0, 1, 1)));
    EXPECT_FALSE(field.contains(XYZ<int>(1, 4, 1)));
    EXPECT_FALSE(field.contains(XYZ<int>(1, 1, 5)));
}
