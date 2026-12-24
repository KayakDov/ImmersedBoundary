#ifndef CUDABANDED_THROWNERRORS_H
#define CUDABANDED_THROWNERRORS_H

/**
 * @file ThrownErrors.h
 * @brief What the tests ask of the errors that a piece of code throws.
 */

#include <stdexcept>
#include <string>

namespace test_errors {

/// @return What a std::runtime_error thrown by `action` says, or an empty string if it throws none.
template<typename Action>
std::string runtimeErrorOf(Action action) {
    try { action(); } catch (const std::runtime_error& error) { return error.what(); }
    return "";
}

/// @return What a std::invalid_argument thrown by `action` says, or an empty string if it throws none.
template<typename Action>
std::string invalidArgumentOf(Action action) {
    try { action(); } catch (const std::invalid_argument& error) { return error.what(); }
    return "";
}

}  // namespace test_errors

#endif  // CUDABANDED_THROWNERRORS_H
