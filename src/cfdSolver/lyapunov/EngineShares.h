/**
 * @file EngineShares.h
 * @ingroup cfd_solver
 * @brief How the paths of a measurement of the Lyapunov exponents are shared between the engines that step them. Nothing here needs a GPU.
 */

#ifndef CFDSOLVER_ENGINESHARES_H
#define CFDSOLVER_ENGINESHARES_H

#include <cstddef>
#include <stdexcept>
#include <vector>

/**
 * @ingroup cfd_solver
 * @brief The sharing of paths between engines, where an engine is a complete solver on one GPU and a path is the flow, or a perturbed copy of it.
 *
 * Path p goes to engine p % engines, so that no engine has more than one path more than another, and the engine of the first path, which is the one that the others are
 * measured against, is the first. A measurement is quickest when the paths divide evenly: the engines step at the same time, and the busiest decides how long a step of every path takes.
 */
namespace engine_shares {

/// @throws std::invalid_argument if there is no engine, which can take no path.
inline void requireAnEngine(size_t engines) {
    if (engines < 1) throw std::invalid_argument("paths are shared between at least one engine");
}

/**
 * @param paths How many paths there are.
 * @param engines How many engines there are; at least one.
 * @return What each engine steps: entry e holds the numbers of the paths of engine e, in increasing order. An engine that has no path has an empty entry.
 * @throws std::invalid_argument if there is no engine.
 */
inline std::vector<std::vector<size_t>> pathsOfEachEngine(size_t paths, size_t engines) {
    requireAnEngine(engines);
    std::vector<std::vector<size_t>> shares(engines);
    for (size_t path = 0; path < paths; ++path) shares[path % engines].push_back(path);
    return shares;
}

/**
 * @param paths How many paths there are.
 * @param engines How many engines there are; at least one.
 * @return The most paths that any engine steps: the paths divided by the engines, rounded up. A step of every path takes as long as this many steps of one path.
 * @throws std::invalid_argument if there is no engine.
 */
inline size_t mostPathsOfAnEngine(size_t paths, size_t engines) {
    requireAnEngine(engines);
    return (paths + engines - 1) / engines;
}

/// @return Whether the paths divide evenly between the engines, so that none of them waits for another.
inline bool divideEvenly(size_t paths, size_t engines) {
    requireAnEngine(engines);
    return paths % engines == 0;
}

} // namespace engine_shares

#endif //CFDSOLVER_ENGINESHARES_H
