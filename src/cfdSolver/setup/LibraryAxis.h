/**
 * @file LibraryAxis.h
 * @ingroup cfd_solver
 * @brief The grid spacing of a cell-centred axis, in the form the library accepts in single precision.
 */

#ifndef CFDSOLVER_LIBRARYAXIS_H
#define CFDSOLVER_LIBRARYAXIS_H

#include <stdexcept>
#include <string>
#include <vector>

/**
 * @ingroup cfd_solver
 * @brief Makes the gaps between cell centres of a cell-centred axis something the library accepts in the number type of the run.
 *
 * For an axis of n cells the library takes n + 1 gaps: from the first wall to the first centre, between neighbouring centres, and from
 * the last centre to the last wall. It rebuilds the widths of the cells from them, `w[0] = 2 d[0]` and `w[i] = 2 d[i] - w[i-1]`, uses
 * those widths in its operator, and refuses the axis unless the last rebuilt width is twice the last gap to within 1e-10 of the
 * largest gap. In double precision the rounding of the gaps of even a strongly clustered mesh is far below that. In single precision
 * it is about 1e-7 of the largest gap at each step, and it adds up along the axis, so the library throws while the solvers are built
 * and a single precision run cannot start.
 *
 * Here the gaps are chosen so that the library's own recursion, carried out in the number type of the run, lands on the widths of the
 * mesh: gap i is half of the width of cell i plus the width that the library has rebuilt for cell i - 1, and the last gap is half of
 * the last rebuilt width. The library's check then holds to the last bit, and every rebuilt width is the width of the mesh to within
 * a few roundings of that width itself, however clustered the mesh, because the errors of the recursion are corrected at every cell
 * instead of adding up. Each gap moves from the mesh's by a few roundings of the gap, which is the accuracy of single precision anyway.
 *
 * In double precision the gaps are returned as they are, so a double precision run is exactly as it always was and the library's own
 * check stays in force.
 *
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
    if (gaps.size() != widths.size() + 1)
        throw std::invalid_argument(std::string("along ") + axisLetter + " an axis of " + std::to_string(widths.size()) + " cells has " +
                                    std::to_string(gaps.size()) + " gaps between centres, not " + std::to_string(widths.size() + 1));
    if constexpr (sizeof(Real) == 8) {
        return gaps;
    } else {
        const auto refuse = [&](size_t cell) {
            return std::runtime_error(std::string("along ") + axisLetter + " cell " + std::to_string(cell + 1) + " of " + std::to_string(widths.size()) +
                                      " has no usable width in single precision: it is not positive, or it is smaller than the rounding of its neighbour's");
        };
        const size_t cells = widths.size();
        Real rebuilt = Real(2) * gaps[0];
        for (size_t cell = 0; cell < cells; ++cell) {
            if (cell > 0) {
                gaps[cell] = (widths[cell] + rebuilt) / Real(2);
                rebuilt = Real(2) * gaps[cell] - rebuilt;
            }
            if (!(widths[cell] > Real(0) && rebuilt > Real(0))) throw refuse(cell);
        }
        gaps[cells] = rebuilt / Real(2);
        return gaps;
    }
}

#endif //CFDSOLVER_LIBRARYAXIS_H
