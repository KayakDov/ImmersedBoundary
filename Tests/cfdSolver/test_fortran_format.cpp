/**
 * @file test_fortran_format.cpp
 * @brief GoogleTest verification that fortran_format reproduces Fortran's I, F and G edit descriptors.
 *
 * The first two tests use text that Alex's own program wrote: the header and the progress lines of a Conv.out from the original
 * Fortran solver (100 x 100 x 100 grid, Gr = 1.85185185D+07, Pr = 0.054, Ha = 1000, Htime = 1D-4), where values are printed with
 * G15.8 and G11.4. The remaining cases are the rules of the standard worked out by hand, each case with the field it must give:
 * where the field is too narrow, where a value is zero or negative, where the exponent has three digits, and the values that are
 * not numbers.
 */
#include <gtest/gtest.h>

#include <limits>
#include <string>
#include <vector>

#include "output/FortranFormat.h"

namespace {

using fortran_format::blanks;
using fortran_format::fixed;
using fortran_format::general;
using fortran_format::integer;
using fortran_format::rightJustified;

/// @brief A value and the text that Fortran's Gw.d gives it.
struct GeneralCase {
    double value;
    const char* field;
    const char* why;
};

/// @brief Expects every case to give its field under G`width`.`digits`, and the field to be exactly `width` characters wide.
void expectFields(int width, int digits, const std::vector<GeneralCase>& cases) {
    for (const GeneralCase& c : cases) {
        const std::string actual = general(c.value, width, digits);
        EXPECT_EQ(std::string(c.field), actual) << c.why << " (value " << c.value << ")";
        EXPECT_EQ((size_t)width, actual.size()) << c.why << " (value " << c.value << ")";
    }
}

}

TEST(FortranFormatTest, GeneralMatchesTheHeaderLinesOfAlexsConvOut) {
    expectFields(15, 8, {
        {1.0, "  1.0000000    ", "Aspect Ratio and Width Ratio"},
        {1.85185185e7, "  18518518.    ", "Grashof number; the tie between 18518518 and 18518519 goes to the even digit"},
        {0.0, "  0.0000000    ", "Biot number"},
        {0.054, " 0.54000000E-01", "Prandtl number"},
        {1000.0, "  1000.0000    ", "Hartmann number"},
        {1e-4, " 0.10000000E-03", "Initial time step"},
        {0.1, " 0.10000000    ", "Time interval"},
        {1e-7, " 0.10000000E-06", "Precision"},
    });
}

TEST(FortranFormatTest, GeneralMatchesTheProgressLinesOfAlexsConvOut) {
    expectFields(11, 4, {
        {1e-4, " 0.1000E-03", "Time Step="},
        {3.062e-5, " 0.3062E-04", "RNSx="},
        {5.468e-7, " 0.5468E-06", "RNSy="},
        {2.862e-6, " 0.2862E-05", "RTmpr="},
        {2.348e-6, " 0.2348E-05", "RDP="},
    });
}

TEST(FortranFormatTest, GeneralKeepsTheFixedFormFromOneTenthUpToTheValueFillingAllItsDigits) {
    expectFields(11, 4, {
        {0.4263, " 0.4263    ", "X= of row 49 of Alex's mesh table"},
        {0.9999, " 0.9999    ", "four digits, no rounding up"},
        {0.99994, " 0.9999    ", "0.99994 stays below 1 once rounded to four digits"},
        {0.99996, "  1.000    ", "0.99996 rounds to 1.000, as X= of row 98 of Alex's mesh table shows"},
        {1.0, "  1.000    ", "one has three decimals left"},
        {12.5, "  12.50    ", "two integer digits leave two decimals"},
        {123.45, "  123.5    ", "three integer digits leave one decimal"},
        {1000.0, "  1000.    ", "four integer digits leave no decimals, only the point"},
        {0.1, " 0.1000    ", "the smallest magnitude that keeps the fixed form"},
    });
}

TEST(FortranFormatTest, GeneralLeavesTheFixedFormBelowOneTenthAndFromTenToTheDigits) {
    expectFields(11, 4, {
        {0.09999, " 0.9999E-01", "below one tenth"},
        {0.01, " 0.1000E-01", "a hundredth"},
        {1e-5, " 0.1000E-04", "a hundred thousandth"},
        {10000.0, " 0.1000E+05", "five integer digits do not fit four significant digits"},
        {99996.0, " 0.1000E+06", "rounding carries into a sixth digit"},
        {-0.01, "-0.1000E-01", "a negative value uses the position of the leading blank for its sign"},
    });
}

TEST(FortranFormatTest, GeneralWritesZeroWithOneFewerDecimalThanItsDigits) {
    expectFields(11, 4, {{0.0, "  0.000    ", "X12= of row 0 of Alex's mesh table"}});
    expectFields(15, 8, {{0.0, "  0.0000000    ", "G15.8"}});
}

TEST(FortranFormatTest, GeneralWritesNegativeValuesWithTheSignInsideTheField) {
    expectFields(15, 8, {
        {-2.5e-7, "-0.25000000E-06", "the exponent form fills the field to the last column"},
        {-12345.678, " -12345.678    ", "the sign takes the place of the leading blank"},
        {-0.5, "-0.50000000    ", "a negative value that fills the fixed field to its first column"},
    });
}

TEST(FortranFormatTest, GeneralWritesLargeAndSmallValuesInTheExponentForm) {
    expectFields(15, 8, {
        {1e8, " 0.10000000E+09", "nine integer digits do not fit eight significant digits"},
        {1.2345678e9, " 0.12345678E+10", "ten integer digits"},
        {1e-100, " 0.10000000E-99", "the smallest two-digit negative exponent"},
        {1e99, " 0.10000000+100", "a three-digit exponent drops the E, as Fortran does"},
        {1e-102, " 0.10000000-101", "a three-digit negative exponent drops the E too"},
    });
}

TEST(FortranFormatTest, GeneralWritesValuesThatAreNotNumbersAsWordsAtTheRightOfTheField) {
    EXPECT_EQ(std::string(12, ' ') + "NaN", general(std::numeric_limits<double>::quiet_NaN(), 15, 8));
    EXPECT_EQ(std::string(7, ' ') + "Infinity", general(std::numeric_limits<double>::infinity(), 15, 8));
    EXPECT_EQ(std::string(6, ' ') + "-Infinity", general(-std::numeric_limits<double>::infinity(), 15, 8));
}

TEST(FortranFormatTest, GeneralAlwaysFillsTheWholeField) {
    for (double value : {0.0, 1.0, -1.0, 0.5, 123.456, 98765432.1, 1e-3, -4.5e-9, 7e20, 1e-30, 1e5, 9.9999999e7})
        EXPECT_EQ(15u, general(value, 15, 8).size()) << "value " << value;
}

TEST(FortranFormatTest, IntegerRightJustifiesAndFillsAnOverflowWithAsterisks) {
    EXPECT_EQ("   1", integer(1, 4));
    EXPECT_EQ("  12", integer(12, 4));
    EXPECT_EQ(" 104", integer(104, 4));
    EXPECT_EQ("1000", integer(1000, 4));
    EXPECT_EQ("****", integer(10000, 4));
    EXPECT_EQ("  -7", integer(-7, 4));
    EXPECT_EQ("****", integer(-1000, 4));
    EXPECT_EQ("  0", integer(0, 3));
    EXPECT_EQ("100", integer(100, 3)) << "the field of i= in Alex's mesh tables";
    EXPECT_EQ("102", integer(102, 3)) << "the last row of Alex's mesh tables";
}

TEST(FortranFormatTest, FixedDropsTheLeadingZeroOnlyWhenTheFieldIsTight) {
    EXPECT_EQ("   0.5000", fixed(0.5, 9, 4));
    EXPECT_EQ("0.5000", fixed(0.5, 6, 4));
    EXPECT_EQ(".5000", fixed(0.5, 5, 4)) << "the zero before the point goes when that makes the number fit";
    EXPECT_EQ("-.5000", fixed(-0.5, 6, 4));
    EXPECT_EQ("****", fixed(12345.0, 4, 1));
    EXPECT_EQ(" 3.14", fixed(3.14159, 5, 2));
    EXPECT_EQ("1000.", fixed(1000.0, 5, 0)) << "no decimals leave the point";
}

TEST(FortranFormatTest, RightJustifiedAndBlanksBehaveAsFortranFields) {
    EXPECT_EQ("   ab", rightJustified("ab", 5));
    EXPECT_EQ("abcde", rightJustified("abcde", 5));
    EXPECT_EQ("*****", rightJustified("abcdef", 5));
    EXPECT_EQ("   ", blanks(3));
    EXPECT_EQ("", blanks(0));
}
