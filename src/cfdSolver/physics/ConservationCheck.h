/**
 * @file ConservationCheck.h
 * @ingroup cfd_solver
 * @brief The checks of divergence and conservation that the original prints. Port of Check (check_3D.f90).
 */

#ifndef CFDSOLVER_CONSERVATIONCHECK_H
#define CFDSOLVER_CONSERVATIONCHECK_H

#include <string>
#include <vector>

#include "../config/SimulationConfig.h"
#include "../fields/FlowFields.h"
#include "../setup/DeviceMesh.h"
#include "Operators.cuh"
#include "deviceArrays/headers/Vec.h"

/**
 * @ingroup cfd_solver
 * @brief The numbers one conservation check yields, named for what the original prints beside them.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct ConservationReport {
    /// @brief The original's ` Div=`: the largest |divergence| of the new velocity.
    Real largestDivergence;

    /**
     * @brief The original's `Maximum of Div(V)`: the square root of the largest squared divergence of the new velocity, where a cell
     * whose squared speed exceeds 1 divides its squared divergence by that speed first. The speed is the face-averaged speed of the
     * velocity the step started from.
     */
    Real largestScaledDivergence;

    /// @brief The cell (i, j, k) where that maximum lies, the first in x, then y, then z order; (0, 0, 0) if the divergence is nowhere above 0.
    XYZ<int> largestScaledDivergenceCell;

    /// @brief `Check of <grad(p),V>`: the sum over x, y and z of the velocity times the pressure gradient, integrated over the volume.
    Real pressureWork;
    XYZ<Real> pressureWorkByAxis; ///< The three parts of pressureWork, along x, y and z.

    /// @brief `Check of < (Vgrad)Tmpr,Tmpr>`: the advection of the temperature times the temperature, integrated over the volume.
    Real temperatureAdvectionWork;

    /// @brief `Check of < (Vgrad)V, V>`: the advection of each velocity component times that component, integrated over the volume.
    Real momentumAdvectionWork;
    XYZ<Real> momentumAdvectionWorkByAxis; ///< The three parts of momentumAdvectionWork, along x, y and z.

    /// @brief `Maximal values of convective terms`: per axis, the largest of 0 and the cell values of advection times velocity.
    XYZ<Real> largestMomentumAdvection;

    /// @brief `Check of <grad(V*V),V>`: the velocity times the gradient of half the squared speed, integrated over the volume, over 2.
    Real kineticEnergyGradientWork;
};

/**
 * @ingroup cfd_solver
 * @brief Measures how well the step just taken conserves what it should, as the original's Check does, and prints the result.
 *
 * Every number is a reduction over the grid done in one pass that recomputes what it needs from the fields; nothing of the size of the
 * grid is stored. Call run() or measure() after the step's solves have finished and before the time levels advance: it reads the new
 * velocity and the pressure that the step produced, and the velocity and temperature the step started from.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class ConservationCheck {
public:
    /**
     * @param config Supplies the temperature's boundary kinds.
     * @param meshes Device copies of the mesh spacing and the conduction profile, one per GPU; must outlive this object.
     * @param fields The flow; must outlive this object.
     */
    ConservationCheck(const SimulationConfig& config, const DeviceMeshes<Real>& meshes, FlowFields<Real>& fields);

    /**
     * @brief Measures the step and waits for the answer.
     * @return The numbers of the check.
     */
    ConservationReport<Real> measure();

    /**
     * @param report The numbers of a check.
     * @return The text the original prints to the terminal for them, line by line, in Fortran's number formats.
     */
    static std::string format(const ConservationReport<Real>& report);

    /// @brief Measures the step and prints the result to the terminal, as the original does.
    void run();

private:
    /// @brief The views, on one GPU, of the fields that the kernels of a check read.
    struct Views {
        XYZ<FieldView<Real>> started; ///< The velocity the step started from.
        XYZ<FieldView<Real>> solved;  ///< The velocity the step produced.
        FieldView<Real> pressure;     ///< The pressure the step produced.
        FieldView<Real> temperature;  ///< The temperature the step started from.
    };

    /// @return The views, on the GPU of `hand`, of the fields that the check reads.
    Views viewsOn(Handle& hand);

    /// @brief Enqueues, on `hand`, the kernels that find the largest divergence and where it lies.
    void launchDivergenceKernels(Handle& hand, const Views& views);

    /// @brief Enqueues, on `hand`, the kernels that integrate the work of the pressure, the temperature and the velocity.
    void launchWorkKernels(Handle& hand, const Views& views);

    /// @return The report that the numbers in host_ make, once they have been read back from results_.
    ConservationReport<Real> reportFromHost() const;

    const DeviceMeshes<Real>& meshes_;
    FlowFields<Real>& fields_;
    WallBoundaries temperatureBoundaries_;
    Vec<Real> results_;
    std::vector<Real> host_;
};

#endif //CFDSOLVER_CONSERVATIONCHECK_H
