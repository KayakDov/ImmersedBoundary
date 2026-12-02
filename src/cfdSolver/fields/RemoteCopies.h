/**
 * @file RemoteCopies.h
 * @ingroup cfd_solver
 * @brief Copies of fields for the GPUs that cannot read them where they are.
 */

#ifndef CFDSOLVER_REMOTECOPIES_H
#define CFDSOLVER_REMOTECOPIES_H

#include <map>
#include <memory>
#include <vector>

#include "GpuField.h"

/**
 * @ingroup cfd_solver
 * @brief Lets a kernel on one GPU read a field that another GPU holds, by reading a copy of it in its own memory.
 *
 * Every field lives wholly on one GPU, and a step has kernels that read fields of other GPUs. Where the GPUs can read each other's
 * memory (peer access) a kernel reads the other GPU's field in place and nothing here does anything. Where they cannot, which is
 * the case on many computers whose GPUs are joined only through the PCIe bus, a kernel reads a copy: readableOn() copies the field
 * into this object's memory on the reading GPU, through the computer's memory, and returns a view of the copy.
 *
 * A copy is taken once and is good until release(): a second request for the same field, from the same GPU, is answered with the
 * copy already there. The caller releases when a field a copy was taken of may have changed, and only when every kernel that reads
 * a copy has finished, because release() lets the next request overwrite it. The stepper does that at the points where it already
 * waits for streams, and the diagnostics do it before they read, when every stream is idle.
 *
 * A request waits for its copy, and it does not wait for the stream that produced the field: the field must be complete, which
 * the caller has already waited for, because without peer access no kernel could have read it earlier either.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class RemoteCopies {
public:
    /// @brief Copies nothing: every request is answered with the field itself.
    RemoteCopies() : copying_(false), slotCells_(0) {}

    /**
     * @param copying Whether the GPUs cannot read each other's memory, so that a field on another GPU has to be copied.
     * @param slotCells The cells of the largest field that will be copied. Every piece of memory that holds a copy has room for that many,
     * so that any of them can hold a copy of any field and the memory a run needs is the count of copies at once times one size.
     */
    RemoteCopies(bool copying, size_t slotCells) : copying_(copying), slotCells_(slotCells) {}

    /// @return Whether requests are answered with copies.
    bool copying() const { return copying_; }

    /**
     * @brief Makes a field readable by the kernels of one GPU.
     * @param reader A stream on the GPU whose kernels will read the field.
     * @param source The field, complete, on any GPU.
     * @return `source` itself when copies are not made or it lies on the reader's GPU; otherwise a view of its copy on the reader's GPU,
     * valid until release().
     */
    FieldView<Real> readableOn(Handle& reader, const FieldView<Real>& source);

    /**
     * @brief Lets the next requests reuse the memory of every copy taken so far.
     *
     * Call it only when no kernel is still running that reads a copy.
     */
    void release();

private:
    /// @brief The memory of one copy, and the field it holds a copy of while it is in use.
    struct Slot {
        GpuField<Real> cells;      ///< The memory.
        const Real* copyOf;        ///< First cell of the field it holds a copy of; null while free.
    };

    GpuIndex gpuHolding(const FieldView<Real>& source) const;
    FieldView<Real> copyOnto(GpuIndex reader, const FieldView<Real>& source);
    Slot* copyAlreadyOn(GpuIndex reader, const FieldView<Real>& source);
    Slot& freeSlotOn(GpuIndex reader, const XYZ<int>& extents);
    Handle& transferTo(GpuIndex reader);
    void fill(Slot& slot, GpuIndex reader, const FieldView<Real>& source);

    bool copying_;
    size_t slotCells_; ///< The room of each slot, in cells.
    std::map<size_t, std::unique_ptr<Handle>> transfers_; ///< For each GPU that receives copies, a stream that carries them.
    std::map<size_t, std::vector<Slot>> slots_;           ///< For each GPU that receives copies, its memory.
};

#endif //CFDSOLVER_REMOTECOPIES_H
