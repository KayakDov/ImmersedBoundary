#ifndef CUDABANDED_CAPTUREDSTREAMS_H
#define CUDABANDED_CAPTUREDSTREAMS_H

/**
 * @file CapturedStreams.h
 * @brief What the tests ask of the text that a piece of code prints to the terminal.
 */

#include <gtest/gtest.h>

#include <functional>
#include <string>

namespace test_streams {

/**
 * @brief Captures what the code under test prints to standard output or to standard error, from its construction until finish() is called or the object ends.
 *
 * googletest stops the whole run with a fatal error when a capture is begun while another of the same stream is still open, so a test that fails, or whose code
 * throws, between the start and the end of a capture would take down every later test that captures. The destructor ends the capture whatever happened.
 * @tparam kStandardError Whether the stream is standard error; if not, it is standard output.
 */
template<bool kStandardError>
class CapturedStream {
public:
    CapturedStream() {
        if constexpr (kStandardError) testing::internal::CaptureStderr();
        else testing::internal::CaptureStdout();
    }
    CapturedStream(const CapturedStream&) = delete;
    CapturedStream& operator=(const CapturedStream&) = delete;
    ~CapturedStream() {
        if (open_) take();
    }

    /// @return What was printed since the capture began; the capture ends.
    std::string finish() {
        open_ = false;
        return take();
    }

private:
    static std::string take() {
        if constexpr (kStandardError) return testing::internal::GetCapturedStderr();
        else return testing::internal::GetCapturedStdout();
    }

    bool open_ = true;
};

using CapturedStdout = CapturedStream<false>;
using CapturedStderr = CapturedStream<true>;

/**
 * @param action What is to run while standard output is captured.
 * @return What `action` printed to standard output. An `action` that throws has its capture ended first, so that it is not left open.
 */
inline std::string printedBy(const std::function<void()>& action) {
    CapturedStdout captured;
    action();
    return captured.finish();
}

}  // namespace test_streams

#endif  // CUDABANDED_CAPTUREDSTREAMS_H
