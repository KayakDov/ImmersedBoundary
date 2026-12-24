/**
 * @file BoundaryConditions.cuh
 * @ingroup cfd_solver
 * @brief FieldView, a kernel-side view of one field, and the wall rules that stand in for ghost cells.
 */

#ifndef CFDSOLVER_BOUNDARYCONDITIONS_CUH
#define CFDSOLVER_BOUNDARYCONDITIONS_CUH

#include <cstddef>
#include <cstdint>
#include "math/XYZ.cuh"

/// @brief How a field continues past a wall.
enum class BoundaryKind { Dirichlet, Neumann };

/**
 * @brief One boundary kind for each of the six walls.
 *
 * `low` holds the walls at the smallest x, y and z (the walls the JSON file calls x1, y1 and z1) and `high` those at the largest
 * (x2, y2 and z2).
 */
struct WallBoundaries {
    XYZ<BoundaryKind> low;  ///< Kind of the wall at the smallest coordinate of each axis.
    XYZ<BoundaryKind> high; ///< Kind of the wall at the largest coordinate of each axis.

    /**
     * @param lowWalls Kind of the wall at the smallest coordinate of each axis.
     * @param highWalls Kind of the wall at the largest coordinate of each axis.
     */
    __host__ __device__ WallBoundaries(const XYZ<BoundaryKind>& lowWalls, const XYZ<BoundaryKind>& highWalls)
        : low(lowWalls), high(highWalls) {}

    /**
     * @brief Both walls of each axis alike.
     * @param x Kind of both walls along x.
     * @param y Kind of both walls along y.
     * @param z Kind of both walls along z.
     */
    __host__ __device__ WallBoundaries(BoundaryKind x, BoundaryKind y, BoundaryKind z)
        : low(x, y, z), high(x, y, z) {}

    /**
     * @param kind A boundary kind.
     * @return All six walls of that kind.
     */
    __host__ __device__ static WallBoundaries fill(BoundaryKind kind) { return WallBoundaries(kind, kind, kind); }

    /**
     * @param axis 0, 1 or 2 for x, y or z.
     * @param atHighEnd Whether to ask for the wall at the largest coordinate rather than the smallest.
     * @return That wall's kind.
     */
    __host__ __device__ BoundaryKind of(size_t axis, bool atHighEnd) const { return atHighEnd ? high[axis] : low[axis]; }
};

/**
 * @ingroup cfd_solver
 * @tparam Count The type that counts along each axis.
 * @param extents Cell counts along (x, y, z) of a field, or point counts of a block of points.
 * @return The cells of a field with these extents.
 */
template<typename Count>
__host__ __device__ __forceinline__ uint64_t cellCount(const XYZ<Count>& extents) {
    return (uint64_t)extents.x * (uint64_t)extents.y * (uint64_t)extents.z;
}

/**
 * @ingroup cfd_solver
 * @param a Cell counts along (x, y, z).
 * @param b Cell counts along (x, y, z).
 * @return Whether `a` and `b` are the same along every axis.
 */
inline bool sameExtents(const XYZ<int>& a, const XYZ<int>& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

/**
 * @param cell A cell index (x, y, z).
 * @param dx Offset along x.
 * @param dy Offset along y.
 * @param dz Offset along z.
 * @return The cell offset from `cell` by (dx, dy, dz).
 */
__host__ __device__ __forceinline__
XYZ<int> shiftedCell(const XYZ<int>& cell, int dx, int dy, int dz) {
    return XYZ<int>(cell.x + dx, cell.y + dy, cell.z + dz);
}

/**
 * @ingroup cfd_solver
 * @brief Non-owning view of a field's cells, on host or device memory.
 *
 * Cells are 1-based with x fastest: cell (x, y, z) is element (x-1) + nx((y-1) + ny(z-1)).
 * The view stores no ghost cells; BoundaryConditions answers reads past a wall.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class FieldView {
public:
    /**
     * @param data First cell.
     * @param extents Cell counts along (x, y, z).
     */
    __host__ __device__ __forceinline__
    FieldView(Real* data, const XYZ<int>& extents) : data_(data), extents_(extents) {}

    /// @return Cell counts along (x, y, z).
    __host__ __device__ __forceinline__ XYZ<int> extents() const { return extents_; }

    /// @return Total cell count.
    __host__ __device__ __forceinline__ size_t size() const { return (size_t)cellCount(extents_); }

    /// @return Whether the 1-based cell index (x, y, z) lies inside the field.
    __host__ __device__ __forceinline__ bool contains(const XYZ<int>& cell) const {
        return cell.x >= 1 && cell.x <= extents_.x && cell.y >= 1 && cell.y <= extents_.y
            && cell.z >= 1 && cell.z <= extents_.z;
    }

    /// @return Where `cell`, numbered from 1 along each axis, is in the field's memory, counted in cells from the first; x varies fastest.
    __host__ __device__ __forceinline__ size_t offsetOf(const XYZ<int>& cell) const {
        return (size_t)(cell.x - 1) + (size_t)extents_.x * ((size_t)(cell.y - 1) + (size_t)extents_.y * (size_t)(cell.z - 1));
    }

    /// @return The cell at the 1-based index (x, y, z), which must lie inside the field.
    __host__ __device__ __forceinline__ Real& at(const XYZ<int>& cell) { return data_[offsetOf(cell)]; }

    /// @copydoc at(const XYZ<int>&)
    __host__ __device__ __forceinline__ Real at(const XYZ<int>& cell) const { return data_[offsetOf(cell)]; }

    /// @return First cell.
    __host__ __device__ __forceinline__ Real* data() const { return data_; }

private:
    Real* data_;
    XYZ<int> extents_;
};

/**
 * @ingroup cfd_solver
 * @brief Reads a field at any index, one cell past a wall included.
 */
class BoundaryConditions {
public:
    /**
     * @brief Reads a scalar field, such as the temperature or the potential, whose walls are each Dirichlet or Neumann.
     *
     * Past a Dirichlet wall the value is 0; past a Neumann wall it is that of the adjacent cell.
     * @param field The field.
     * @param cell Index (x, y, z), each from 0 to the field's extent + 1.
     * @param bc Boundary kind of each wall.
     * @return The cell's value, or its boundary substitute.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real readScalar(const FieldView<Real>& field, XYZ<int> cell, WallBoundaries bc) {
        const XYZ<int> extents = field.extents();
        for (size_t axis = 0; axis < 3; ++axis) {
            if (cell[axis] >= 1 && cell[axis] <= extents[axis]) continue;
            const bool pastHighWall = cell[axis] > extents[axis];
            if (bc.of(axis, pastHighWall) == BoundaryKind::Dirichlet) return Real(0);
            cell[axis] = pastHighWall ? extents[axis] : 1;
        }
        return field.at(cell);
    }

    /**
     * @brief Reads a no-slip velocity component: 0 anywhere outside the field.
     * @param field The velocity component.
     * @param cell Index (x, y, z).
     * @return The cell's value, or 0 outside the field.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real readVelocity(const FieldView<Real>& field, const XYZ<int>& cell) {
        return field.contains(cell) ? field.at(cell) : Real(0);
    }
};

#endif //CFDSOLVER_BOUNDARYCONDITIONS_CUH
