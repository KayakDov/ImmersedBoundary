/**
 * @file CheckpointIO.cu
 * @ingroup cfd_solver
 * @brief Device side of CheckpointIO.
 */

#include "CheckpointIO.h"

#include "../fields/FlowFields.h"

template<typename Real>
CheckpointData<Real> CheckpointIO::download(const FlowFields<Real>& fields, Real elapsedTime) {
    return {fields.downloadCurrent(), fields.pressure.download(fields.pressureCorrection.handle()), fields.downloadOld(), elapsedTime};
}

template CheckpointData<double> CheckpointIO::download<double>(const FlowFields<double>&, double);
template CheckpointData<float> CheckpointIO::download<float>(const FlowFields<float>&, float);
