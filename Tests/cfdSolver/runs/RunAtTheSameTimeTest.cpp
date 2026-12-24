/**
 * @file RunAtTheSameTimeTest.cpp
 * @brief GoogleTest verification of the helpers that run the engines of a measurement of the Lyapunov exponents at the same time, and the runs that a file makes at the same time: that every
 * task or job runs, that they run together, that a free worker takes the next job, and that what went wrong in one of them is passed on once all have finished. Nothing here needs a GPU.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "runs/RunAtTheSameTime.h"

namespace {

using run_at_the_same_time::runAll;
using run_at_the_same_time::runJobsOnWorkers;
using Tasks = std::vector<std::function<void()>>;

/// The longest that a task waits for the others to start; a task that has to wait this long was not run at the same time as them.
constexpr std::chrono::seconds kLongestWait(10);

/// @return Whether `count` has reached `wanted` before the wait ran out.
bool reachesWithinTheWait(const std::atomic<int>& count, int wanted) {
    const auto giveUp = std::chrono::steady_clock::now() + kLongestWait;
    while (count < wanted && std::chrono::steady_clock::now() < giveUp) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return count >= wanted;
}

} // namespace

/// Every task runs, once.
TEST(RunAtTheSameTimeTest, EveryTaskRunsOnce) {
    std::array<std::atomic<int>, 5> timesRun{};
    Tasks tasks;
    for (size_t task = 0; task < timesRun.size(); ++task) tasks.push_back([&timesRun, task] { ++timesRun[task]; });
    runAll(tasks);
    for (const std::atomic<int>& times : timesRun) EXPECT_EQ(times, 1);
}

/// The tasks run at the same time: each waits until all of them have started, which no task could do if they ran one after another.
TEST(RunAtTheSameTimeTest, TheTasksRunAtTheSameTime) {
    constexpr int kTasks = 4;
    std::atomic<int> started{0};
    std::atomic<int> sawAllStart{0};
    const std::function<void()> task = [&] {
        ++started;
        if (reachesWithinTheWait(started, kTasks)) ++sawAllStart;
    };
    runAll(Tasks(kTasks, task));
    EXPECT_EQ(sawAllStart, kTasks);
}

/// Nothing to run is nothing to do.
TEST(RunAtTheSameTimeTest, NoTaskIsNothingToDo) {
    EXPECT_NO_THROW(runAll(Tasks{}));
}

/// One task is run, and what it throws is thrown.
TEST(RunAtTheSameTimeTest, AloneATaskIsRunAndWhatItThrowsIsThrown) {
    int timesRun = 0;
    runAll(Tasks{[&] { ++timesRun; }});
    EXPECT_EQ(timesRun, 1);
    EXPECT_THROW(runAll(Tasks{[] { throw std::runtime_error("alone"); }}), std::runtime_error);
}

/// A task that throws does not stop the others, which run to their end, and the exception of the first task that threw, in the order of the tasks and not of the time, is thrown once all have finished.
TEST(RunAtTheSameTimeTest, TheFirstFailureInTheOrderOfTheTasksIsThrownOnceEveryTaskHasFinished) {
    std::atomic<int> finished{0};
    Tasks tasks = {[&] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); ++finished; },
                   [&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); throw std::runtime_error("the second task"); },
                   [&] { throw std::invalid_argument("the third task"); },
                   [&] { ++finished; }};
    try {
        runAll(tasks);
        ADD_FAILURE() << "a task threw, and nothing was thrown";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "the second task");
    }
    EXPECT_EQ(finished, 2) << "the tasks that did not throw ran to their end before the exception was passed on";
}

/// What is thrown is passed on as it is, whether or not it is a std::exception.
TEST(RunAtTheSameTimeTest, WhatIsThrownIsPassedOnAsItIs) {
    EXPECT_THROW(runAll(Tasks{[] {}, [] { throw 42; }}), int);
}

// ------------------------------------------------------------------------------------------------------------------
// Many jobs on a few workers
// ------------------------------------------------------------------------------------------------------------------

/// Every job runs once, on one of the workers.
TEST(RunAtTheSameTimeTest, EveryJobRunsOnceOnOneOfTheWorkers) {
    constexpr size_t kJobs = 25;
    constexpr size_t kWorkers = 3;
    std::array<std::atomic<int>, kJobs> timesRun{};
    std::array<std::atomic<size_t>, kJobs> workerOf{};
    runJobsOnWorkers(kJobs, kWorkers, [&](size_t worker, size_t job) {
        ++timesRun[job];
        workerOf[job] = worker;
    });
    for (size_t job = 0; job < kJobs; ++job) {
        EXPECT_EQ(timesRun[job], 1) << "job " << job;
        EXPECT_LT(workerOf[job], kWorkers) << "job " << job;
    }
}

/// As many jobs as there are workers run at the same time: each waits until all have started, which none could do if they ran one after another.
TEST(RunAtTheSameTimeTest, TheJobsRunAtTheSameTimeOnAsManyWorkersAsAreGiven) {
    constexpr int kWorkers = 3;
    std::atomic<int> started{0};
    std::atomic<int> sawAllStart{0};
    runJobsOnWorkers(kWorkers, kWorkers, [&](size_t, size_t) {
        ++started;
        if (reachesWithinTheWait(started, kWorkers)) ++sawAllStart;
    });
    EXPECT_EQ(sawAllStart, kWorkers);
}

/// A worker is one thread for all the jobs that it takes, so what it holds, such as its GPU, stays on one thread.
TEST(RunAtTheSameTimeTest, AWorkerIsTheSameThreadForAllItsJobs) {
    std::mutex mutex;
    std::map<size_t, std::set<std::thread::id>> threadsOfWorker;
    runJobsOnWorkers(30, 4, [&](size_t worker, size_t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const std::lock_guard<std::mutex> lock(mutex);
        threadsOfWorker[worker].insert(std::this_thread::get_id());
    });
    for (const auto& [worker, threads] : threadsOfWorker) EXPECT_EQ(threads.size(), 1u) << "worker " << worker;
    EXPECT_LE(threadsOfWorker.size(), 4u);
}

/// One worker takes the jobs one after another in the order of their numbers.
TEST(RunAtTheSameTimeTest, OneWorkerTakesTheJobsInTheOrderOfTheirNumbers) {
    std::vector<size_t> order;
    runJobsOnWorkers(6, 1, [&](size_t worker, size_t job) {
        EXPECT_EQ(worker, 0u);
        order.push_back(job);
    });
    EXPECT_EQ(order, (std::vector<size_t>{0, 1, 2, 3, 4, 5}));
}

/// A worker that is free takes the next job that has not begun: a slow job on one worker does not hold up the jobs that the other takes.
TEST(RunAtTheSameTimeTest, AFreeWorkerTakesTheNextJobThatHasNotBegun) {
    std::atomic<int> doneWhileTheSlowJobGoes{0};
    std::atomic<bool> slowJobIsDone{false};
    runJobsOnWorkers(6, 2, [&](size_t, size_t job) {
        if (job == 0) {
            const auto giveUp = std::chrono::steady_clock::now() + kLongestWait;
            while (doneWhileTheSlowJobGoes < 5 && std::chrono::steady_clock::now() < giveUp) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            slowJobIsDone = true;
        } else if (!slowJobIsDone) {
            ++doneWhileTheSlowJobGoes;
        }
    });
    EXPECT_EQ(doneWhileTheSlowJobGoes, 5) << "the other worker took all the other jobs while the first job was going";
}

/// More workers than jobs are not used, and fewer than one is taken as one.
TEST(RunAtTheSameTimeTest, WorkersThatThereIsNoJobForAreNotUsedAndNoWorkersIsOne) {
    std::atomic<size_t> largestWorker{0};
    runJobsOnWorkers(2, 8, [&](size_t worker, size_t) { largestWorker = std::max(largestWorker.load(), worker); });
    EXPECT_LT(largestWorker, 2u);
    int timesRun = 0;
    runJobsOnWorkers(4, 0, [&](size_t, size_t) { ++timesRun; });
    EXPECT_EQ(timesRun, 4);
}

/// No job is nothing to do, however many workers there are.
TEST(RunAtTheSameTimeTest, NoJobIsNothingToDo) {
    EXPECT_NO_THROW(runJobsOnWorkers(0, 3, [](size_t, size_t) { FAIL() << "a job ran"; }));
}

/// A job that throws stops the jobs that have not begun, and what it threw is thrown.
TEST(RunAtTheSameTimeTest, AJobThatThrowsStopsTheJobsThatHaveNotBegun) {
    std::vector<size_t> order;
    try {
        runJobsOnWorkers(6, 1, [&](size_t, size_t job) {
            order.push_back(job);
            if (job == 2) throw std::runtime_error("job 2 failed");
        });
        ADD_FAILURE() << "a job threw, and nothing was thrown";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "job 2 failed");
    }
    EXPECT_EQ(order, (std::vector<size_t>{0, 1, 2}));
}

/// The jobs that are going when another throws run to their end, and none begins after it.
TEST(RunAtTheSameTimeTest, TheJobsThatAreGoingRunToTheirEndAndNoneBeginsAfterAFailure) {
    std::atomic<int> started{0};
    std::atomic<bool> theSecondFinished{false};
    std::atomic<bool> aThirdBegan{false};
    EXPECT_THROW(runJobsOnWorkers(3, 2, [&](size_t, size_t job) {
        ++started;
        if (job == 0) {
            EXPECT_TRUE(reachesWithinTheWait(started, 2));
            throw std::runtime_error("job 0 failed");
        }
        if (job == 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            theSecondFinished = true;
        }
        if (job == 2) aThirdBegan = true;
    }), std::runtime_error);
    EXPECT_TRUE(theSecondFinished);
    EXPECT_FALSE(aThirdBegan);
}

/// The failure that is thrown is that of the first job, in the order of the jobs and not of the time, that threw.
TEST(RunAtTheSameTimeTest, TheFirstFailureInTheOrderOfTheJobsIsTheOneThatIsThrown) {
    try {
        runJobsOnWorkers(8, 3, [](size_t, size_t job) { throw std::runtime_error("job " + std::to_string(job) + " failed"); });
        ADD_FAILURE() << "every job threw, and nothing was thrown";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "job 0 failed");
    }
}

/// What is thrown is passed on as it is, whether or not it is a std::exception.
TEST(RunAtTheSameTimeTest, WhatAJobThrowsIsPassedOnAsItIs) {
    EXPECT_THROW(runJobsOnWorkers(2, 2, [](size_t, size_t) { throw 42; }), int);
}
