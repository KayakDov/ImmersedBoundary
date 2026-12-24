/**
 * @file PlainTextTest.cpp
 * @brief GoogleTest of the grid sizes that the messages, the reports and the documents of the CFD engine write as text.
 */
#include <gtest/gtest.h>

#include "config/PlainText.h"

TEST(PlainTextTest, CountsAreJoinedByWhatTheCallerPutsBetweenThem) {
    EXPECT_EQ(plain_text::countsText(XYZ<int>(30, 20, 40), "x"), "30x20x40");
    EXPECT_EQ(plain_text::countsText(XYZ<int>(30, 20, 40), " x "), "30 x 20 x 40");
    EXPECT_EQ(plain_text::countsText(XYZ<int>(30, 20, 40), ", "), "30, 20, 40");
}

TEST(PlainTextTest, CountsComeInTheOrderOfTheAxes) {
    EXPECT_EQ(plain_text::countsText(XYZ<int>(1, 2, 3), "-"), "1-2-3");
}

TEST(PlainTextTest, AGridIsNamedByItsCountsJoinedByAnX) {
    EXPECT_EQ(plain_text::gridName(XYZ<int>(4, 5, 6)), "4x5x6");
}

TEST(PlainTextTest, ACountIsWrittenWholeWhateverItsSize) {
    EXPECT_EQ(plain_text::gridName(XYZ<int>(1, 100, 1000000)), "1x100x1000000");
}
