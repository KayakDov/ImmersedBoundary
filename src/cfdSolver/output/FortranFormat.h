/**
 * @file FortranFormat.h
 * @ingroup cfd_solver
 * @brief Fortran's edit descriptors, so that text the original prints can be reproduced character for character.
 */

#ifndef CFDSOLVER_FORTRANFORMAT_H
#define CFDSOLVER_FORTRANFORMAT_H

#include <cmath>
#include <cstdio>
#include <string>

namespace fortran_format {

/// @return `text` padded with spaces on the left to `width` characters, or `width` asterisks if it does not fit, as Fortran prints an overflowing field.
inline std::string rightJustified(const std::string& text, int width) {
    if ((int)text.size() > width) return std::string((size_t)width, '*');
    return std::string((size_t)width - text.size(), ' ') + text;
}

/// @return A blank field of `width` characters; Fortran's `wX`.
inline std::string blanks(int width) { return std::string((size_t)width, ' '); }

/// @return `value` as Fortran's Iw edit descriptor writes it.
inline std::string integer(long value, int width) { return rightJustified(std::to_string(value), width); }

/**
 * @brief `value` as Fortran's Fw.d edit descriptor writes it.
 *
 * The decimal point is always written, so a value with no decimals ends in the point (`1000.`). The leading zero of a value below 1 is
 * dropped only when the field is too narrow to hold it.
 * @param value The number.
 * @param width Field width w.
 * @param digits Decimals d.
 * @return The field, `width` characters, or `width` asterisks if the number does not fit.
 */
inline std::string fixed(double value, int width, int digits) {
    char buffer[512];
    std::snprintf(buffer, sizeof buffer, "%.*f", digits, value);
    std::string text = buffer;
    if (digits == 0) text += '.';
    if (text.size() == (size_t)width + 1 && text[0] == '0') text.erase(0, 1);
    if (text.size() == (size_t)width + 1 && text.compare(0, 2, "-0") == 0) text.erase(1, 1);
    return rightJustified(text, width);
}

/// @return `value` as C writes it with "%e" and `digits` significant digits, such as "1.2346e+05".
inline std::string scientificText(double value, int digits) {
    char buffer[512];
    std::snprintf(buffer, sizeof buffer, "%.*e", digits - 1, value);
    return buffer;
}

/// @return The digits of the mantissa of a number that "%e" wrote, without its sign and its point.
inline std::string mantissaDigits(const std::string& scientific) {
    std::string digits;
    for (size_t i = 0; i < scientific.find('e'); ++i)
        if (scientific[i] >= '0' && scientific[i] <= '9') digits += scientific[i];
    return digits;
}

/// @return The exponent as Fortran's E format writes it: a sign, then at least two digits.
inline std::string signedExponent(int exponent) {
    return (exponent < 0 ? "-" : "+") + std::string(std::abs(exponent) < 10 ? "0" : "") + std::to_string(std::abs(exponent));
}

/**
 * @brief `value` as Fortran's Ew.d edit descriptor writes it: 0.dddd followed by E and a signed exponent, with the E left out where the exponent has three digits.
 * @param value The number.
 * @param scientific The number as scientificText gave it.
 * @param exponent The exponent of the number written as 0.dddd times a power of ten.
 * @param width Field width w.
 * @return The field, `width` characters.
 */
inline std::string withExponent(double value, const std::string& scientific, int exponent, int width) {
    const std::string sign = value < 0 ? "-" : "";
    return rightJustified(sign + "0." + mantissaDigits(scientific) + (std::abs(exponent) > 99 ? "" : "E") + signedExponent(exponent), width);
}

/**
 * @brief `value` as Fortran's Gw.d edit descriptor writes it, in gfortran's convention.
 *
 * A value whose magnitude, rounded to `digits` significant digits, lies in [0.1, 10^digits) is written as Fw'.d' with the
 * decimals left over after its integer digits, followed by four blanks that stand where an exponent would. Any other value,
 * and the value 0 in a field too narrow for it, is written as Ew.d: 0.dddd followed by E and a signed exponent.
 * Zero is written as F with digits - 1 decimals.
 * @param value The number.
 * @param width Field width w.
 * @param digits Significant digits d.
 * @return The field, exactly `width` characters.
 */
inline std::string general(double value, int width, int digits) {
    if (std::isnan(value)) return rightJustified("NaN", width);
    if (std::isinf(value)) return rightJustified(value < 0 ? "-Infinity" : "Infinity", width);
    if (value == 0.0) return fixed(0.0, width - 4, digits - 1) + blanks(4);
    const std::string scientific = scientificText(value, digits);
    const int exponent = std::stoi(scientific.substr(scientific.find('e') + 1)) + 1;
    if (exponent >= 0 && exponent <= digits) return fixed(value, width - 4, digits - exponent) + blanks(4);
    return withExponent(value, scientific, exponent, width);
}

} // namespace fortran_format

#endif //CFDSOLVER_FORTRANFORMAT_H
