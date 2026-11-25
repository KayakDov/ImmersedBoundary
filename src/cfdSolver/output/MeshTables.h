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

    /**
     * @return The rows of one axis's table; `label` and `lower` are the letters the row text uses.
     *
     * The wall at i = 0 is printed as exactly 0: the clustering law leaves a rounding residue there (0.9109E-16 in the original,
     * 0.1110E-15 with another maths library), which depends on the library the program is built with.
     */
    template<typename Real>
    static std::string rows(const Mesh<Real>& mesh, size_t axis, char label, char lower) {
        const std::vector<Real>& node = mesh.nodes()[axis];
        const std::vector<Real>& width = mesh.cellWidths()[axis];
        const std::vector<Real>& centre = mesh.centres()[axis];
        const std::vector<Real>& gap = mesh.centreGaps()[axis];
        const int n = (int)node.size() - 2;
        const std::string name(1, label), small(1, lower);
        const auto index = [](int i) { return " i=" + fortran_format::integer(i, 3); };
        std::string text;
        for (int i = 0; i <= n; ++i)
            text += index(i) + "  " + name + "=" + g(i == 0 ? Real(0) : node[i]) + "  H" + small + "12=" + g(width[i]) + "  " + name + "12=" + g(centre[i]) +
                    "  HP" + small + "=" + g(gap[i]) + "\n";
        text += index(n + 1) + "  " + name + "=" + g(node[n + 1]) + fortran_format::blanks(18) + "  " + name + "12=" + g(centre[n + 1]) +
                "  HP" + small + "=" + g(gap[n + 1]) + "\n";
        text += index(n + 2) + fortran_format::blanks(33) + "  " + name + "12=" + g(centre[n + 2]) + "\n";
        return text;
    }
};

#endif //CFDSOLVER_MESHTABLES_H
