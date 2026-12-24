/**
 * @file AverageFlow.h
 * @ingroup cfd_solver
 * @brief The flow averaged along y. Port of Average_flow (modfv_3D_Q2D.f90).
 */

#ifndef CFDSOLVER_AVERAGEFLOW_H
#define CFDSOLVER_AVERAGEFLOW_H

#include "../config/SimulationConfig.h"
#include "../fields/HostField.h"
#include "../output/RunLog.h"
#include "Mesh.h"

/**
 * @ingroup cfd_solver
 * @brief Reduces the final flow to the (x, z) plane and reports on it.
 *
 * Host code, run once at the end of a run, as in the original.
 */
class AverageFlow {
public:
    /**
     * @brief Averages vx, vz and the temperature along y, integrates a stream function from the
     * averaged vz, reports the 2D Nusselt number and the 2D kinetic energy, prints the largest
     * stream function, and writes the stream function and the averaged temperature as Tecplot files.
     * @param config Supplies the cavity's aspect and width ratios, the temperature's boundary kinds, and whether the conduction
     * profile is added to the averaged temperature before the 2D Nusselt number and Tmpr_Yaverage.dat are formed.
     * @param mesh Supplies the cell widths, the centre gaps and the positions the files list.
     * @param gravitationalScale 1 / sqrt(Gr); scales the largest stream function printed.
     * @param flow The flow to average. Its temperature is the deviation from the conduction profile.
     * @param log Receives the two 2D diagnostics, and holds Psi_Yaverage.dat and Tmpr_Yaverage.dat.
     * @throws std::runtime_error if an output file cannot be opened.
     */
    template<typename Real>
    static void run(const SimulationConfig& config, const Mesh<Real>& mesh, Real gravitationalScale, const HostFlow<Real>& flow,
                    const RunLog& log);

    /**
     * @brief Finds the length of the two files that run() writes, Psi_Yaverage.dat and Tmpr_Yaverage.dat.
     * @param intervals The grid intervals (Nx, Ny, Nz); the files have a point for each of (Nx+3) by (Nz+3) positions.
     * @return The two lengths added, in bytes; exact unless a number is negative with a three-digit exponent, as Tecplot::scalarFileBytes() says.
     */
    static uint64_t fileBytes(const XYZ<int>& intervals);
};

#endif //CFDSOLVER_AVERAGEFLOW_H
