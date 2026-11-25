/**
 * @file ResultBatch.cu
 * @ingroup cfd_solver
 * @brief Implementation of ResultBatch.
 */

#include "ResultBatch.h"

#include <algorithm>

template<typename Real>
ResultBatch<Real>::ResultBatch(const std::vector<Handle*>& writers) {
    for (Handle* writer : writers) {
        const int gpu = writer->device();
        auto bank = banks_.find(gpu);
        if (bank == banks_.end()) {
            const size_t slots = (size_t)std::count_if(writers.begin(), writers.end(),
                                                       [gpu](const Handle* other) { return other->device() == gpu; });
            bank = banks_.emplace(gpu, Bank{Vec<Real>::create(slots, *writer), std::vector<Real>(slots), {}, 0}).first;
            writer->synch();
        }
        locations_.push_back(Location{gpu, bank->second.used++});
        std::vector<Handle*>& streams = bank->second.writers;
        if (std::find(streams.begin(), streams.end(), writer) == streams.end()) streams.push_back(writer);
    }
}

template<typename Real>
Singleton<Real> ResultBatch<Real>::slot(size_t index) const {
    const Location& location = locations_.at(index);
    return banks_.at(location.gpu).values.get(location.offset);
}

template<typename Real>
std::vector<Real> ResultBatch<Real>::read() {
    for (auto& entry : banks_) {
        Bank& bank = entry.second;
        for (size_t writer = 1; writer < bank.writers.size(); ++writer) bank.writers[writer]->synch();
        bank.values.get(bank.host.data(), 1, *bank.writers.front());
        bank.writers.front()->synch();
    }
    std::vector<Real> values;
    values.reserve(locations_.size());
    for (const Location& location : locations_) values.push_back(banks_.at(location.gpu).host[location.offset]);
    return values;
}

template class ResultBatch<double>;
template class ResultBatch<float>;
