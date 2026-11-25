/**
 * @file test_mesh_tables.cpp
 * @brief GoogleTest verification that MeshTables writes the mesh tables of Conv.out character for character as the original does,
 * against rows copied from a Conv.out that Alex's Fortran solver wrote.
 *
 * That run had 100 x 100 x 100 intervals, aspect and width ratio 1 and the tanh clustering with delta = 10 on every axis. The
 * rows chosen are the first three, the neighbours of the middle, the last three and the two short rows at the end of each table:
 * they cover every format the table uses (the small values in the exponent form, the values near 1 in the fixed form, the row
 * without a cell width and the row with only a cell centre). The z table is labelled Y, Hy12, Y12 and HPy in the original, which
 * reuses the y formats, and so it is here.
 *
 * One value differs by design. The original prints X(0) as 0.9109E-16, the residue of its libm's tanh at the wall; the port
 * prints exactly 0 there, whatever the maths library leaves, so row 0 of each table is compared with that one field written as zero.
 */
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "output/MeshTables.h"

namespace {

/// @brief One row of a table: its index i and the text Alex's program wrote for it.
struct Row {
    int i;
    const char* text;
};

/// @brief Rows of the X table of Alex's Conv.out, by index i.
const std::vector<Row> xRowsOfAlexsConvOut = {
    {1, " i=  1  X= 0.9942E-05  Hx12= 0.1212E-04  X12= 0.4971E-05  HPx= 0.1103E-04"},
    {2, " i=  2  X= 0.2206E-04  Hx12= 0.1477E-04  X12= 0.1600E-04  HPx= 0.1345E-04"},
    {3, " i=  3  X= 0.3683E-04  Hx12= 0.1801E-04  X12= 0.2945E-04  HPx= 0.1639E-04"},
    {49, " i= 49  X= 0.4263      Hx12= 0.4899E-01  X12= 0.4025      HPx= 0.4829E-01"},
    {50, " i= 50  X= 0.4753      Hx12= 0.4947E-01  X12= 0.4508      HPx= 0.4923E-01"},
    {51, " i= 51  X= 0.5247      Hx12= 0.4899E-01  X12= 0.5000      HPx= 0.4923E-01"},
    {52, " i= 52  X= 0.5737      Hx12= 0.4758E-01  X12= 0.5492      HPx= 0.4829E-01"},
    {97, " i= 97  X= 0.9999      Hx12= 0.1801E-04  X12= 0.9999      HPx= 0.1998E-04"},
    {98, " i= 98  X=  1.000      Hx12= 0.1477E-04  X12=  1.000      HPx= 0.1639E-04"},
    {99, " i= 99  X=  1.000      Hx12= 0.1212E-04  X12=  1.000      HPx= 0.1345E-04"},
    {100, " i=100  X=  1.000      Hx12= 0.9942E-05  X12=  1.000      HPx= 0.1103E-04"},
    {101, " i=101  X=  1.000                        X12=  1.000      HPx= 0.4971E-05"},
    {102, " i=102                                   X12=  1.000    "},
};

/// @brief Rows of the Y table of Alex's Conv.out, by index i.
const std::vector<Row> yRowsOfAlexsConvOut = {
    {1, " i=  1  Y= 0.9942E-05  Hy12= 0.1212E-04  Y12= 0.4971E-05  HPy= 0.1103E-04"},
    {2, " i=  2  Y= 0.2206E-04  Hy12= 0.1477E-04  Y12= 0.1600E-04  HPy= 0.1345E-04"},
    {3, " i=  3  Y= 0.3683E-04  Hy12= 0.1801E-04  Y12= 0.2945E-04  HPy= 0.1639E-04"},
    {49, " i= 49  Y= 0.4263      Hy12= 0.4899E-01  Y12= 0.4025      HPy= 0.4829E-01"},
    {50, " i= 50  Y= 0.4753      Hy12= 0.4947E-01  Y12= 0.4508      HPy= 0.4923E-01"},
    {51, " i= 51  Y= 0.5247      Hy12= 0.4899E-01  Y12= 0.5000      HPy= 0.4923E-01"},
    {52, " i= 52  Y= 0.5737      Hy12= 0.4758E-01  Y12= 0.5492      HPy= 0.4829E-01"},
    {97, " i= 97  Y= 0.9999      Hy12= 0.1801E-04  Y12= 0.9999      HPy= 0.1998E-04"},
    {98, " i= 98  Y=  1.000      Hy12= 0.1477E-04  Y12=  1.000      HPy= 0.1639E-04"},
    {99, " i= 99  Y=  1.000      Hy12= 0.1212E-04  Y12=  1.000      HPy= 0.1345E-04"},
    {100, " i=100  Y=  1.000      Hy12= 0.9942E-05  Y12=  1.000      HPy= 0.1103E-04"},
    {101, " i=101  Y=  1.000                        Y12=  1.000      HPy= 0.4971E-05"},
    {102, " i=102                                   Y12=  1.000    "},
};

/// @brief Rows of the Z table of Alex's Conv.out, by index i.
const std::vector<Row> zRowsOfAlexsConvOut = {
    {1, " i=  1  Y= 0.9942E-05  Hy12= 0.1212E-04  Y12= 0.4971E-05  HPy= 0.1103E-04"},
    {2, " i=  2  Y= 0.2206E-04  Hy12= 0.1477E-04  Y12= 0.1600E-04  HPy= 0.1345E-04"},
    {3, " i=  3  Y= 0.3683E-04  Hy12= 0.1801E-04  Y12= 0.2945E-04  HPy= 0.1639E-04"},
    {49, " i= 49  Y= 0.4263      Hy12= 0.4899E-01  Y12= 0.4025      HPy= 0.4829E-01"},
    {50, " i= 50  Y= 0.4753      Hy12= 0.4947E-01  Y12= 0.4508      HPy= 0.4923E-01"},
    {51, " i= 51  Y= 0.5247      Hy12= 0.4899E-01  Y12= 0.5000      HPy= 0.4923E-01"},
    {52, " i= 52  Y= 0.5737      Hy12= 0.4758E-01  Y12= 0.5492      HPy= 0.4829E-01"},
    {97, " i= 97  Y= 0.9999      Hy12= 0.1801E-04  Y12= 0.9999      HPy= 0.1998E-04"},
    {98, " i= 98  Y=  1.000      Hy12= 0.1477E-04  Y12=  1.000      HPy= 0.1639E-04"},
    {99, " i= 99  Y=  1.000      Hy12= 0.1212E-04  Y12=  1.000      HPy= 0.1345E-04"},
    {100, " i=100  Y=  1.000      Hy12= 0.9942E-05  Y12=  1.000      HPy= 0.1103E-04"},
    {101, " i=101  Y=  1.000                        Y12=  1.000      HPy= 0.4971E-05"},
    {102, " i=102                                   Y12=  1.000    "},
};

/// @return The configuration of the run that wrote the fixtures.
SimulationConfig alexsConfiguration() {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(100, 100, 100);
    config.aspectRatio = 1.0;
    config.widthRatio = 1.0;
    config.meshStretchingFactor = 10.0;
    return config;
}

/// @return The lines of `text`, without their line ends.
std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    size_t begin = 0;
    for (size_t end = text.find('\n'); end != std::string::npos; end = text.find('\n', begin)) {
        lines.push_back(text.substr(begin, end - begin));
        begin = end + 1;
    }
    lines.push_back(text.substr(begin));
    return lines;
}

/// @return The index of the line that holds exactly `heading`.
size_t headingLine(const std::vector<std::string>& lines, const std::string& heading) {
    for (size_t n = 0; n < lines.size(); ++n)
        if (lines[n] == heading) return n;
    ADD_FAILURE() << "no line reads \"" << heading << "\"";
    return 0;
}

/// @brief Expects each row of `rows` to be the line of the table that starts `firstRow` lines below the start of the lines.
void expectRows(const std::vector<std::string>& lines, size_t firstRow, const std::vector<Row>& rows, const std::string& table) {
    for (const Row& row : rows) {
        ASSERT_LT(firstRow + row.i, lines.size()) << table << " row " << row.i;
        EXPECT_EQ(std::string(row.text), lines[firstRow + row.i]) << table << " row i=" << row.i;
    }
}

}

/**
 * @brief The table of each axis starts under its heading: the x table after a blank line, the y and z tables directly, as in the
 * original; every table has the rows i = 0 to N + 2.
 */
TEST(MeshTablesTest, RowsMatchAlexsConvOutAndAreInTheOriginalsPlaces) {
    const std::vector<std::string> lines = linesOf(MeshTables::render(Mesh<double>::generate(alexsConfiguration())));
    const size_t x = headingLine(lines, "          X mesh");
    const size_t y = headingLine(lines, "          Y mesh");
    const size_t z = headingLine(lines, "          Z mesh");
    EXPECT_EQ("", lines[x + 1]) << "a blank line separates the heading of the x table from its rows";
    expectRows(lines, x + 2, xRowsOfAlexsConvOut, "x");
    expectRows(lines, y + 1, yRowsOfAlexsConvOut, "y");
    expectRows(lines, z + 1, zRowsOfAlexsConvOut, "z");
    EXPECT_EQ(y - x, 107u) << "103 rows, the heading, a blank line, and two blank lines before the next heading";
    EXPECT_EQ(z - y, 106u) << "103 rows, the heading and two blank lines before the next heading";
}

TEST(MeshTablesTest, TwoBlankLinesPrecedeTheYAndZHeadingsAndOneNewlineEndsTheText) {
    const std::string text = MeshTables::render(Mesh<double>::generate(alexsConfiguration()));
    EXPECT_EQ(0u, text.find("\n\n          X mesh\n\n i=  0"));
    EXPECT_NE(std::string::npos, text.find("X12=  1.000    \n\n\n          Y mesh\n i=  0")) << "the last row of the x table, two blank lines, the y heading";
    EXPECT_NE(std::string::npos, text.find("Y12=  1.000    \n\n\n          Z mesh\n i=  0")) << "the last row of the y table, two blank lines, the z heading";
    const std::string lastRowEnd = "Y12=  1.000    \n";
    ASSERT_GE(text.size(), lastRowEnd.size());
    EXPECT_EQ(lastRowEnd, text.substr(text.size() - lastRowEnd.size())) << "the table ends with its last row's line end";
}

/**
 * @brief The original's X(0) is 0.9109E-16 and the port's is 0; every other field of row 0 is Alex's. See the file comment.
 */
TEST(MeshTablesTest, RowZeroIsAlexsRowWithTheWallPositionWrittenAsZero) {
    const std::vector<std::string> lines = linesOf(MeshTables::render(Mesh<double>::generate(alexsConfiguration())));
    const size_t x = headingLine(lines, "          X mesh");
    const size_t y = headingLine(lines, "          Y mesh");
    const size_t z = headingLine(lines, "          Z mesh");
    EXPECT_EQ(" i=  0  X=  0.000      Hx12= 0.9942E-05  X12=  0.000      HPx= 0.4971E-05", lines[x + 2]);
    EXPECT_EQ(" i=  0  Y=  0.000      Hy12= 0.9942E-05  Y12=  0.000      HPy= 0.4971E-05", lines[y + 1]);
    EXPECT_EQ(" i=  0  Y=  0.000      Hy12= 0.9942E-05  Y12=  0.000      HPy= 0.4971E-05", lines[z + 1]);
}

/**
 * @brief Each axis of a cavity with other ratios gets its own table: x runs to the aspect ratio, y to the width ratio and z to 1.
 *
 * With Nx = 4, Ny = 5 and Nz = 6 the row i = N + 1 of each table holds the wall position, the length of the axis, in the G11.4
 * field that starts in column 11 of the row; the tables hold N + 3 rows each.
 */
TEST(MeshTablesTest, EachTableEndsAtItsAxisLengthAndHoldsTheRowsOfItsOwnAxis) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(4, 5, 6);
    config.aspectRatio = 2.5;
    config.widthRatio = 0.4;
    config.meshStretchingFactor = 3.0;
    const std::vector<std::string> lines = linesOf(MeshTables::render(Mesh<double>::generate(config)));
    const size_t x = headingLine(lines, "          X mesh");
    const size_t y = headingLine(lines, "          Y mesh");
    const size_t z = headingLine(lines, "          Z mesh");
    EXPECT_EQ(std::string("  2.500    "), lines[x + 2 + 5].substr(10, 11)) << "x ends at the aspect ratio 2.5";
    EXPECT_EQ(std::string(" 0.4000    "), lines[y + 1 + 6].substr(10, 11)) << "y ends at the width ratio 0.4";
    EXPECT_EQ(std::string("  1.000    "), lines[z + 1 + 7].substr(10, 11)) << "z ends at 1";
    EXPECT_EQ(2u + 7u + 2u, y - x) << "the x table has N + 3 = 7 rows";
    EXPECT_EQ(1u + 8u + 2u, z - y) << "the y table has N + 3 = 8 rows";
    EXPECT_EQ(" i=  7" + std::string(35, ' ') + "Y12= 0.4000    ", lines[y + 1 + 7])
        << "the last row of the y table has only the cell-centre position, after 35 blanks";
}
