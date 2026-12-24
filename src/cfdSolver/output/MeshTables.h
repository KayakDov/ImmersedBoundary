/**
 * @file MeshTables.h
 * @ingroup cfd_solver
 * @brief The mesh tables the original prints to Conv.out. Port of PrMesh (prmesh.f90).
 */

#ifndef CFDSOLVER_MESHTABLES_H
#define CFDSOLVER_MESHTABLES_H

#include <string>
#include <vector>

#include "../setup/Mesh.h"
#include "FortranFormat.h"

/**
 * @ingroup cfd_solver
 * @brief Renders the x, y and z mesh tables character for character as the original writes them.
 *
 * Each table lists, for every index i, the cell-corner position, the cell width, the cell-centre position and the distance to the
 * next cell centre, in Fortran's G11.4 format. The last two rows are shorter, as in the original.
 * The original reuses the y formats for the z table, so the z rows are labelled Y, Hy12, Y12 and HPy; this port does the same.
 */
class MeshTables {
public:
    /**
     * @param mesh The mesh to print.
     * @return The three tables, ready to be written to Conv.out.
     */
    template<typename Real>
    static std::string render(const Mesh<Real>& mesh) {
        std::string text = "\n\n          X mesh\n\n";
        text += rows(mesh, 0, 'X', 'x');
        text += "\n\n          Y mesh\n";
        text += rows(mesh, 1, 'Y', 'y');
        text += "\n\n          Z mesh\n";
        text += rows(mesh, 2, 'Y', 'y');
        return text;
    }

private:
    /// @return Fortran's G11.4 of a value.
    template<typename Real>
    static std::string g(Real value) { return fortran_format::general((double)value, 11, 4); }

    /// @brief The columns of one axis's table, and the letters that the text of its rows uses.
    template<typename Real>
    struct AxisColumns {
        const std::vector<Real>& node;   ///< The cell-corner positions.
        const std::vector<Real>& width;  ///< The cell widths.
        const std::vector<Real>& centre; ///< The cell-centre positions.
        const std::vector<Real>& gap;    ///< The distances to the next cell centre.
        std::string name;                ///< The capital letter of the axis in the row text.
        std::string small;               ///< The lower-case letter of the axis in the row text.
    };

    /// @return The start of the row of index `i`.
    static std::string indexText(int i) { return " i=" + fortran_format::integer(i, 3); }

    /**
     * @return The row of index `i`, which has all four columns.
     *
     * The wall at i = 0 is printed as exactly 0: the clustering law leaves a rounding residue there (0.9109E-16 in the original,
     * 0.1110E-15 with another maths library), which depends on the library the program is built with.
     */
    template<typename Real>
    static std::string fullRow(const AxisColumns<Real>& c, int i) {
        return indexText(i) + "  " + c.name + "=" + g(i == 0 ? Real(0) : c.node[i]) + "  H" + c.small + "12=" + g(c.width[i]) + "  " + c.name + "12=" + g(c.centre[i]) +
               "  HP" + c.small + "=" + g(c.gap[i]) + "\n";
    }

    /// @return The row of index `i` that has no cell width: the one after the last cell.
    template<typename Real>
    static std::string rowAfterTheLastCell(const AxisColumns<Real>& c, int i) {
        return indexText(i) + "  " + c.name + "=" + g(c.node[i]) + fortran_format::blanks(18) + "  " + c.name + "12=" + g(c.centre[i]) + "  HP" + c.small + "=" + g(c.gap[i]) + "\n";
    }

    /// @return The last row, of index `i`, which has the cell-centre position only.
    template<typename Real>
    static std::string lastRow(const AxisColumns<Real>& c, int i) {
        return indexText(i) + fortran_format::blanks(33) + "  " + c.name + "12=" + g(c.centre[i]) + "\n";
    }

    /// @return The rows of one axis's table; `label` and `lower` are the letters the row text uses.
    template<typename Real>
    static std::string rows(const Mesh<Real>& mesh, size_t axis, char label, char lower) {
        const AxisColumns<Real> columns{mesh.nodes()[axis], mesh.cellWidths()[axis], mesh.centres()[axis], mesh.centreGaps()[axis], std::string(1, label), std::string(1, lower)};
        const int n = (int)columns.node.size() - 2;
        std::string text;
        for (int i = 0; i <= n; ++i) text += fullRow(columns, i);
        return text + rowAfterTheLastCell(columns, n + 1) + lastRow(columns, n + 2);
    }
};

#endif //CFDSOLVER_MESHTABLES_H
