/**
 * @file test_grid_line_file.cpp
 * @brief GoogleTest verification of grid_line_file::read(): what it accepts, and that every way a file can be wrong is refused with a
 * message that names the file and the axis.
 */
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "setup/GridLineFile.h"

namespace {

/// @brief A file in the temporary directory that is removed when the object goes.
class GridLineTestFile {
public:
    /// @param name The file's name inside the temporary directory.
    /// @param text What the file holds.
    GridLineTestFile(const std::string& name, const std::string& text) : path_(testing::TempDir() + name) {
        std::ofstream file(path_, std::ios::binary);
        file << text;
    }
    ~GridLineTestFile() { std::remove(path_.c_str()); }
    GridLineTestFile(const GridLineTestFile&) = delete;
    GridLineTestFile& operator=(const GridLineTestFile&) = delete;

    /// @return The file's path.
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

const XYZ<int> kIntervals(2, 1, 3);
const XYZ<double> kLengths(2.0, 0.5, 1.0);
const std::string kGoodX = "x 0 0.5 1.5 2\n";
const std::string kGoodY = "y 0 0.1 0.5\n";
const std::string kGoodZ = "z 0 0.2 0.4 0.8 1\n";

/// @return The message of the error that reading `text` throws, or "" if it throws none.
std::string errorOf(const std::string& text) {
    const GridLineTestFile file("cfd_grid_line_test.txt", text);
    try {
        grid_line_file::read(file.path(), kIntervals, kLengths);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

} // namespace

TEST(GridLineFileTest, ReadsEveryAxisInAnyOrderWithCommentsCommasAndAnyCaseOfTheLetter) {
    const GridLineTestFile file("cfd_grid_line_good.txt",
                                "# the grid lines\nZ 0, 0.2, 0.4 # three intervals\n 0.8 1\n\n"
                                "Y\t0 0.1\t0.5\nx\n0 0.5\n1.5 2\n");
    const XYZ<std::vector<double>> lines = grid_line_file::read(file.path(), kIntervals, kLengths);
    EXPECT_EQ(lines.x, (std::vector<double>{0, 0.5, 1.5, 2}));
    EXPECT_EQ(lines.y, (std::vector<double>{0, 0.1, 0.5}));
    EXPECT_EQ(lines.z, (std::vector<double>{0, 0.2, 0.4, 0.8, 1}));
}

TEST(GridLineFileTest, AFileThatCannotBeOpenedIsNamed) {
    try {
        grid_line_file::read(testing::TempDir() + "cfd_grid_line_no_such_file.txt", kIntervals, kLengths);
        FAIL() << "expected an error";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("cannot open the grid line file"), std::string::npos) << error.what();
        EXPECT_NE(std::string(error.what()).find("cfd_grid_line_no_such_file.txt"), std::string::npos) << error.what();
    }
}

TEST(GridLineFileTest, AGoodFileIsAccepted) {
    EXPECT_EQ(errorOf(kGoodX + kGoodY + kGoodZ), "");
}

TEST(GridLineFileTest, AMissingAxisIsNamed) {
    EXPECT_NE(errorOf(kGoodX + kGoodZ).find("no section for axis y"), std::string::npos);
}

TEST(GridLineFileTest, AnAxisGivenTwiceIsRefusedAtTheLineOfTheSecond) {
    const std::string message = errorOf(kGoodX + kGoodY + kGoodZ + "x\n");
    EXPECT_NE(message.find("line 4"), std::string::npos) << message;
    EXPECT_NE(message.find("axis x is given twice"), std::string::npos) << message;
}

TEST(GridLineFileTest, ANumberBeforeTheFirstAxisLetterIsRefused) {
    const std::string message = errorOf("0.5\n" + kGoodX + kGoodY + kGoodZ);
    EXPECT_NE(message.find("line 1"), std::string::npos) << message;
    EXPECT_NE(message.find("before the first axis letter"), std::string::npos) << message;
}

TEST(GridLineFileTest, AWordThatIsNeitherANumberNorAnAxisLetterIsRefusedAtItsLine) {
    const std::string message = errorOf(kGoodX + "y 0 abc 0.5\n" + kGoodZ);
    EXPECT_NE(message.find("line 2"), std::string::npos) << message;
    EXPECT_NE(message.find("\"abc\""), std::string::npos) << message;
    EXPECT_NE(errorOf(kGoodX + "y 0 0.1x 0.5\n" + kGoodZ).find("\"0.1x\""), std::string::npos) << "a number with trailing letters";
}

TEST(GridLineFileTest, ThePositionCountMustBeTheIntervalsPlusTwo) {
    const std::string tooFew = errorOf(kGoodX + kGoodY + "z 0 0.4 0.8 1\n");
    EXPECT_NE(tooFew.find("axis z has 4 positions, but 3 intervals need 5"), std::string::npos) << tooFew;
    const std::string tooMany = errorOf("x 0 0.5 1 1.5 2\n" + kGoodY + kGoodZ);
    EXPECT_NE(tooMany.find("axis x has 5 positions, but 2 intervals need 4"), std::string::npos) << tooMany;
}

TEST(GridLineFileTest, EachAxisMustBeginAtZeroAndEndAtItsLength) {
    EXPECT_NE(errorOf("x 0.1 0.5 1.5 2\n" + kGoodY + kGoodZ).find("axis x begins at"), std::string::npos);
    const std::string end = errorOf(kGoodX + "y 0 0.1 0.4\n" + kGoodZ);
    EXPECT_NE(end.find("axis y ends at 0.4"), std::string::npos) << end;
    EXPECT_NE(end.find("the cavity is 0.5 long along y"), std::string::npos) << end;
}

TEST(GridLineFileTest, ThePositionsMustIncreaseStrictly) {
    const std::string equal = errorOf(kGoodX + kGoodY + "z 0 0.4 0.4 0.8 1\n");
    EXPECT_NE(equal.find("axis z: position 3 is not greater than the one before it"), std::string::npos) << equal;
    EXPECT_NE(errorOf("x 0 1.5 0.5 2\n" + kGoodY + kGoodZ).find("axis x: position 3"), std::string::npos) << "out of order";
}
