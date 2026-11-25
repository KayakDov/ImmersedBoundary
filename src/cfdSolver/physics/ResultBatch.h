/**
 * @file ResultBatch.h
 * @ingroup cfd_solver
 * @brief Several one-number device results, brought to the host with one copy per GPU.
 */

#ifndef CFDSOLVER_RESULTBATCH_H
#define CFDSOLVER_RESULTBATCH_H

#include <cstddef>
#include <map>
#include <vector>

#include "deviceArrays/headers/Singleton.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"

/**
 * @ingroup cfd_solver
 * @brief A row of device scalars that different streams fill and the host reads together.
 *
 * Reading one device scalar costs a copy and a wait. When several are due at the same moment,
 * as the five residuals of a step are, a batch reads them with one copy per GPU: the slots of
 * one GPU sit side by side in one array. Each slot is filled on the stream it was made for,
 * and read() waits for those streams first, as reading the scalars one by one would.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class ResultBatch {
public:
    /**
     * @brief Allocates one slot per entry of `writers`, each on its writer's GPU, and waits for the allocation.
     * @param writers The stream that fills each slot, in slot order. Each must outlive this object.
     */
    explicit ResultBatch(const std::vector<Handle*>& writers);

    /**
     * @brief The device scalar of one slot.
     * @param index The slot's place in the list given at construction.
     * @return A scalar that shares the batch's memory; only `writers[index]` may write it.
     */
    Singleton<Real> slot(size_t index) const;

    /**
     * @brief Waits for every writer, then copies all slots to the host.
     * @return The slots' values, in slot order.
     */
    std::vector<Real> read();

private:
    /// Where one slot lives: on which GPU, and its place in that GPU's array.
    struct Location {
        int gpu;
        size_t offset;
    };

    /// The slots of one GPU.
    struct Bank {
        Vec<Real> values;             ///< One element per slot on this GPU.
        std::vector<Real> host;       ///< Where read() copies the elements.
        std::vector<Handle*> writers; ///< The distinct streams that fill slots here; the first also carries the copy.
        size_t used;                  ///< Slots handed out so far.
    };

    std::map<int, Bank> banks_;
    std::vector<Location> locations_;
};

#endif //CFDSOLVER_RESULTBATCH_H
