/**
 * @file CfdEngines.h
 * @ingroup cfd_solver
 * @brief Solvers on several GPUs that take the paths of a measurement of the Lyapunov exponents between them, so that the measurement uses every GPU it is given.
 */

#ifndef CFDSOLVER_CFDENGINES_H
#define CFDSOLVER_CFDENGINES_H

#include <functional>
#include <memory>
#include <vector>

#include "CfdTimeSequence.h"
#include "deviceArrays/headers/Handles.h"

/**
 * @ingroup cfd_solver
 * @brief A CfdTimeSequence whose paths are stepped by several solvers at once, an engine on each GPU that lyapunov_exponents.gpu_of_each_engine lists.
 *
 * An engine is a complete solver with every field on its GPU, set up as the configuration says in everything but where its fields are. A measurement follows the unperturbed path
 * and a perturbed path for each exponent, and engine_shares gives each engine some of them: path p goes to engine p % engines. The first engine is this object, which is where the
 * paths live, where they are made orthonormal again, and where the warm-up is taken; each other engine, for each path it is given, copies the path's flow to its own GPU,
 * steps it there and copies it back. The engines step at the same time, each on a thread of its own, so a measurement takes the time of the busiest engine's steps, plus the copies,
 * which are two for every path of another engine at every interval. They are small beside the steps of an interval.
 *
 * Everything else is inherited: startingPoint(), nextPoint() and stateSize() are the first engine's, so LyapunovExponent measures with this object as it does with a single
 * CfdTimeSequence. Nothing here is safe to call from two threads at once; the threads that it makes itself are joined before advanceTogether() returns.
 * @tparam Real Floating-point type; the same as the configuration's `precision`.
 */
template<typename Real>
class CfdEngines : public CfdTimeSequence<Real> {
public:
    using Iterator = typename TimeSequence<Real>::Iterator;

    /**
     * @brief Builds an engine on each GPU of lyapunov_exponents.gpu_of_each_engine, each a complete solver, and starts the flow in each as a run does.
     * @param config The run's configuration, which must list the GPUs of the engines. Where its fields are placed is not used.
     * @throws std::invalid_argument if the configuration lists no GPU for the engines.
     * @throws std::runtime_error, which says what to change, if this computer lacks a GPU that is listed; or if a restart file or an initial fields file cannot be read.
     */
    explicit CfdEngines(const SimulationConfig& config);

    /// @return How many engines step the paths, the first included.
    size_t engines() const { return 1 + helpers_.size(); }

    /**
     * @brief Advances the paths, each by `steps` steps, the engines at the same time. Waits for every GPU.
     * @param paths The paths to advance, in place: the unperturbed path first, with a point on the first engine's GPU and a handle of its own for each.
     * @param steps How many steps each path takes.
     * @throws what a step threw: the first of the engines that failed, in order, after every engine has finished.
     */
    void advanceTogether(std::vector<Iterator>& paths, size_t steps) const override;

private:
    /// @brief An engine other than the first: a solver on a GPU of its own, the handle that its work runs on, and one state, on its GPU, in which it steps a path.
    struct Helper {
        CfdTimeSequence<Real> solver;
        Handles hands;
        Vec<Real> stage;

        /// @param config The run's configuration with every field on this engine's GPU.
        explicit Helper(const SimulationConfig& config);

        /// @brief Steps each of the paths of `which`, which have their points on another GPU, by `steps` steps, and leaves each one's state in its point.
        void advance(std::vector<Iterator>& paths, const std::vector<size_t>& which, size_t steps);

    private:
        /// @brief Copies `home`, a state on another GPU, to the stage, steps it `steps` times, and copies it back. Waits for this engine's GPU.
        void advanceOne(Vec<Real> home, size_t steps);
    };

    /// @return The tasks that advance every path: the first engine's, and one for each helper.
    std::vector<std::function<void()>> tasksToAdvance(std::vector<Iterator>& paths, const std::vector<std::vector<size_t>>& shares, size_t steps) const;

    std::vector<std::unique_ptr<Helper>> helpers_;
};

#endif //CFDSOLVER_CFDENGINES_H
