/**
 * @file ConvDdd.h
 * @ingroup cfd_solver
 * @brief The original's restart file, Conv.ddd. Port of Outp (outp_3D.f90) and of the restart branch of Init (init_3D.f90).
 *
 * The original writes it as Fortran unformatted sequential output, one record per array. Every
 * record is its numbers, 8 bytes each with x varying fastest, between two 4-byte markers that
 * hold its length in bytes. The arrays are dimensioned from 0 and carry a layer of wall cells
 * on every side (see GhostLayers.h); N is the number of grid intervals, so Nx1 = Nx + 1 and
 * Nx2 = Nx + 2:
 *
 * | Record | Array               | Indices                          |
 * |--------|---------------------|----------------------------------|
 * | 1      | x velocity VMx      | (0:Nx1, 0:Ny2, 0:Nz2)            |
 * | 2      | y velocity VMy      | (0:Nx2, 0:Ny1, 0:Nz2)            |
 * | 3      | z velocity VMz      | (0:Nx2, 0:Ny2, 0:Nz1)            |
 * | 4      | temperature Tmpr    | (0:Nx2, 0:Ny2, 0:Nz2)            |
 * | 5      | pressure Prs        | (1:Nx1, 1:Ny1, 1:Nz1)            |
 * | 6-9    | VMxOld, VMyOld, VMzOld, TmpOld | as records 1-4        |
 * | 10     | the clock TimCur    | one number                       |
 *
 * The file does not say what grid it is for. The sizes of its first five records do, because
 * no two grids give the same five sizes, and that is how the grid is found. A file with only the
 * first five records is one the original accepts too, taking the old time level to be the
 * current one and the clock to be 0.
 *
 * Numbers are read and written in the byte order of the computer running this program, which is
 * what a Fortran program compiled for that computer does.
 */

#ifndef CFDSOLVER_CONVDDD_H
#define CFDSOLVER_CONVDDD_H

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include "CheckpointIO.h"
#include "GhostLayers.h"

/**
 * @ingroup cfd_solver
 * @brief Reads and writes the original's Conv.ddd.
 */
class ConvDdd {
public:
    /// @brief The most bytes a record can hold. Fortran splits a longer one into pieces, which this program does not read or write.
    static constexpr uint64_t kLargestRecordBytes = 2147483639ull;

    /**
     * @ingroup cfd_solver
     * @brief What a Conv.ddd holds, as the file lays it out: every array still has its wall layers.
     */
    struct Contents {
        XYZ<int> intervals;         ///< Grid intervals (Nx, Ny, Nz) that the record sizes imply.
        HostFlow<double> current;   ///< Velocity and temperature, with wall layers; the original's VMx, VMy, VMz, Tmpr.
        HostField<double> pressure; ///< Pressure at the cell centres, which has no wall layers; the original's Prs.
        std::optional<HostFlow<double>> old; ///< The same one step earlier, with wall layers; the original's VMxOld, VMyOld, VMzOld, TmpOld. Absent when the file holds only the first five records, which the original reads as the current level.
        bool hasClock;              ///< Whether the file holds the clock. The original starts the clock at 0 when it does not.
        double clock;               ///< The clock, TimCur, in the simulation's time units; 0 when the file holds none.
    };

    /**
     * @brief Finds the size of the largest record that a Conv.ddd of a grid would hold.
     * @param intervals The grid intervals (Nx, Ny, Nz).
     * @return The bytes of the largest of the five arrays, with their wall layers, at 8 bytes a number. This is the temperature's, 8 (Nx+3)(Ny+3)(Nz+3).
     * A grid is too large to be written when this exceeds kLargestRecordBytes.
     */
    static uint64_t largestRecordBytes(const XYZ<int>& intervals);

    /**
     * @brief Finds the length that a Conv.ddd of a grid has: the ten records of the table above, each with its two markers.
     * @param intervals The grid intervals (Nx, Ny, Nz).
     * @return The length in bytes of the file write() makes for this grid, whatever precision the run computes in, since the numbers are always 8 bytes.
     */
    static uint64_t fileBytes(const XYZ<int>& intervals);

    /**
     * @brief Works out the grid from the lengths of a file's first five records.
     * @param recordBytes Lengths in bytes of the velocity x, y, z, temperature and pressure records.
     * @return The grid intervals those lengths belong to, or nothing if no grid has these five lengths.
     */
    static std::optional<XYZ<int>> gridOfRecordSizes(const std::array<uint64_t, 5>& recordBytes);

    /**
     * @brief Reads a Conv.ddd.
     * @param path The file.
     * @return Everything it holds.
     * @throws std::runtime_error if the file is missing; is not a Fortran unformatted file or was written in the other byte order;
     * is cut short or damaged; has a number of records other than 5 or 10; or has record sizes that fit no grid.
     */
    static Contents read(const std::string& path);

    /**
     * @brief Writes a Conv.ddd that the original can read, replacing any file of that name only once the new one is complete.
     *
     * The numbers are written in double precision, as the original declares them, whatever
     * precision this run computes in. The wall layers are filled as the original's EVDbounds
     * leaves them: zero in the velocity layers, and in the temperature layers zero past a Dirichlet
     * wall and a copy of the adjacent cell past a Neumann wall.
     * @tparam Real Floating-point type of the run.
     * @param path The file to write.
     * @param temperatureBoundaries The kind of wall of the temperature on each axis.
     * @param data The flow at both time levels, the pressure and the clock, for the run's grid.
     * @throws std::runtime_error if the file cannot be written or an array is too large for a single Fortran record.
     */
    template<typename Real>
    static void write(const std::string& path, const WallBoundaries& temperatureBoundaries, const CheckpointData<Real>& data);
};

#endif //CFDSOLVER_CONVDDD_H
