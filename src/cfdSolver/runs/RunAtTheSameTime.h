/**
 * @file RunAtTheSameTime.h
 * @ingroup cfd_solver
 * @brief Runs several tasks at once, each on a thread of its own, or many jobs on a few workers, and passes on what went wrong in them. Nothing here needs a GPU.
 */

#ifndef CFDSOLVER_RUNATTHESAMETIME_H
#define CFDSOLVER_RUNATTHESAMETIME_H

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <vector>

#include "ODE/series/util/ParallelFor.h"

/**
 * @ingroup cfd_solver
 * @brief Tasks that run at the same time: the engines of a measurement of the Lyapunov exponents, one on each GPU, and the runs that a file makes at the same time, one on each GPU.
 */
namespace run_at_the_same_time {

/// @return The exception that `task` throws, itself and not its message, so that another thread can throw it; none if the task returns.
inline std::exception_ptr exceptionThrownBy(const std::function<void()>& task) {
    try {
        task();
    } catch (...) {
        return std::current_exception();
    }
    return nullptr;
}

/// @throws The first of `failures`, in the order of the tasks, that holds an exception; nothing if none does.
inline void rethrowTheFirstOf(const std::vector<std::exception_ptr>& failures) {
    for (const std::exception_ptr& failure : failures)
        if (failure) std::rethrow_exception(failure);
}

/**
 * @brief Runs the tasks at the same time, each on a thread of its own, one of which is the calling thread, and returns when every task has finished.
 *
 * A task that throws does not stop the others, which run to their end; the exception of the first task that threw, in the order of the tasks, is thrown when all have finished.
 * Threads are made for the call and joined before it returns, so no thread outlives the objects that the tasks refer to. Which thread runs which task is not said.
 * @param tasks What to run; entry t is run once, and no task waits for another.
 * @throws whatever the first of the tasks that threw threw.
 */
inline void runAll(const std::vector<std::function<void()>>& tasks) {
    std::vector<std::exception_ptr> failures(tasks.size());
    series::parallelChunks(tasks.size(), 1, std::max<size_t>(tasks.size(), 1), [&](size_t first, size_t last, size_t) {
        for (size_t task = first; task < last; ++task) failures[task] = exceptionThrownBy(tasks[task]);
    });
    rethrowTheFirstOf(failures);
}

/// @brief What the jobs that workers take one after another have thrown, and whether any has: once one has, no job begins.
class JobFailures {
public:
    /// @param jobs How many jobs there are.
    explicit JobFailures(size_t jobs) : byJob_(jobs) {}

    /// @brief Runs `task`, as job `job`, unless an earlier job has thrown; notes what it throws.
    void run(size_t job, const std::function<void()>& task) {
        if (any_) return;
        byJob_[job] = exceptionThrownBy(task);
        if (byJob_[job]) any_ = true;
    }

    /// @return What each job threw, in the order of the jobs; nothing for a job that did not throw or did not begin.
    const std::vector<std::exception_ptr>& byJob() const { return byJob_; }

private:
    std::vector<std::exception_ptr> byJob_; ///< What each job threw.
    std::atomic<bool> any_{false};           ///< Whether any job has thrown.
};

/**
 * @brief Runs `jobs` jobs on `workers` workers at the same time, each worker a thread, one of which is the calling thread, and returns when every job that began has finished.
 *
 * Whenever a worker is free it takes the next job that has not begun, so the jobs begin in the order of their numbers and no worker waits while a job is left. A worker is always the
 * same thread, so what a worker holds, such as its GPU, stays on one thread. A job that throws does not stop the jobs that are running, which run to their end, but no job begins after it;
 * the exception of the first job that threw, in the order of the jobs, is thrown when all have finished. Threads are made for the call and joined before it returns.
 * @param jobs How many jobs there are; job j is run at most once.
 * @param workers How many workers there are; more than there are jobs are not used, and fewer than one is taken as one.
 * @param job What to run: job(worker, job) runs job number `job`, counting from 0, on worker number `worker`, counting from 0.
 * @throws whatever the first of the jobs that threw threw.
 */
inline void runJobsOnWorkers(size_t jobs, size_t workers, const std::function<void(size_t worker, size_t job)>& job) {
    JobFailures failures(jobs);
    series::parallelChunks(jobs, 1, std::max<size_t>(1, std::min(workers, jobs)), [&](size_t first, size_t last, size_t worker) {
        for (size_t number = first; number < last; ++number) failures.run(number, [&] { job(worker, number); });
    });
    rethrowTheFirstOf(failures.byJob());
}

} // namespace run_at_the_same_time

#endif //CFDSOLVER_RUNATTHESAMETIME_H
