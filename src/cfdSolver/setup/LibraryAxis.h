/**
 * @file LibraryAxis.h
 * @ingroup cfd_solver
 * @brief The grid spacing of a cell-centred axis, in the form the library accepts in single precision.
 */

#ifndef CFDSOLVER_LIBRARYAXIS_H
#define CFDSOLVER_LIBRARYAXIS_H

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace library_axis {

/// @brief Throws unless an axis of `cells` cells has `gaps` gaps, which must be one more.
inline void requireOneGapMoreThanCells(size_t cells, size_t gaps, char axisLetter) {
    if (gaps == cells + 1) return;
    throw std::invalid_argument(std::string("along ") + axisLetter + " an axis of " + std::to_string(cells) + " cells has " + std::to_string(gaps) +
                                " gaps between centres, not " + std::to_string(cells + 1));
}

/// @return The error for the cell `cell`, counted from 0, of an axis of `cells` cells, which has no usable width in single precision.
inline std::runtime_error unusableWidth(size_t cell, size_t cells, char axisLetter) {
    return std::runtime_error(std::string("along ") + axisLetter + " cell " + std::to_string(cell + 1) + " of " + std::to_string(cells) +
                              " has no usable width in single precision: it is not positive, or it is smaller than the rounding of its neighbour's");
}

/**
 * @brief Sets the gap before the cell so that the library's recursion gives the cell's width.
 * @tparam Real The number type of the run.
 * @param widths The widths of the cells of the axis.
 * @param gaps The gaps of the axis; the one before the cell is set, except for the first cell, whose gap is kept.
 * @param cell The cell, counted from 0.
 * @param rebuiltBefore The width that the library rebuilds for the cell before; not used for the first cell.
 * @return The width that the library rebuilds for the cell.
 */
template<typename Real>
Real rebuiltWidthOfCell(const std::vector<Real>& widths, std::vector<Real>& gaps, size_t cell, Real rebuiltBefore) {
    if (cell == 0) return Real(2) * gaps[0];
    gaps[cell] = (widths[cell] + rebuiltBefore) / Real(2);
    return Real(2) * gaps[cell] - rebuiltBefore;
}

/**
 * @brief Chooses the gaps so that the library's recursion, carried out in `Real`, lands on the widths.
 * @tparam Real The number type of the run.
 * @param widths The widths of the cells of the axis.
 * @param gaps The gaps of the axis, from the mesh.
 * @param axisLetter The letter of the axis, for the message.
 * @return The gaps for the library.
 * @throws std::runtime_error if a width is not positive, or too small next to its neighbour's to be told from the rounding.
 */
template<typename Real>
std::vector<Real> gapsThatRebuildTheWidths(const std::vector<Real>& widths, std::vector<Real> gaps, char axisLetter) {
    Real rebuilt = Real(2) * gaps[0];
    for (size_t cell = 0; cell < widths.size(); ++cell) {
        rebuilt = rebuiltWidthOfCell(widths, gaps, cell, rebuilt);
        if (!(widths[cell] > Real(0) && rebuilt > Real(0))) throw unusableWidth(cell, widths.size(), axisLetter);
    }
    gaps[widths.size()] = rebuilt / Real(2);
    return gaps;
}

} // namespace library_axis

/**
 * @ingroup cfd_solver
 * @brief Chooses the gaps between the centres of an axis so that the library accepts them in the number type of the run.
 *
 * For n cells the library takes n + 1 gaps and rebuilds the widths from them, `w[0] = 2 d[0]` and `w[i] = 2 d[i] - w[i-1]`, then refuses the
 * axis unless the last rebuilt width is twice the last gap to within 1e-10 of the largest gap. In single precision the rounding adds up along
 * the axis beyond that, so the library would throw. Here gap i is half of the width of cell i plus the width rebuilt for cell i - 1, and the last
 * gap is half of the last rebuilt width, so that the library's own recursion, in the number type of the run, lands on the widths of the mesh.
 * Each gap moves by a few roundings of itself. In double precision the gaps are returned as they are, so the library's own check stays in force.
 * @tparam Real The number type of the run.
 * @param widths The n widths of the cells of the axis.
 * @param gaps The n + 1 gaps of the axis, from the mesh.
 * @param axisLetter The letter of the axis, x, y or z, for the message.
 * @return The gaps for the library.
 * @throws std::invalid_argument if the gaps are not one more than the widths.
 * @throws std::runtime_error if a width is not positive, or too small next to its neighbour's to be told from the rounding; the library would refuse the axis as well.
 */
template<typename Real>
std::vector<Real> centreGapsForTheLibrary(const std::vector<Real>& widths, std::vector<Real> gaps, char axisLetter) {
    library_axis::requireOneGapMoreThanCells(widths.size(), gaps.size(), axisLetter);
    if constexpr (sizeof(Real) == 8) return gaps;
    else return library_axis::gapsThatRebuildTheWidths(widths, std::move(gaps), axisLetter);
}

#endif //CFDSOLVER_LIBRARYAXIS_H
