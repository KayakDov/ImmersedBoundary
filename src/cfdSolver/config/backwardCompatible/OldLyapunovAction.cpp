/**
 * @file OldLyapunovAction.cpp
 * @ingroup cfd_solver
 * @brief Implementation of OldLyapunovAction.h.
 */

#include "OldLyapunovAction.h"

#include <string>

namespace backward_compatible {

using nlohmann::json;

namespace {

/// @return The value of program.what_to_do_with_this_file that earlier versions measured the Lyapunov exponents for.
const std::string& earlierValue() {
    static const std::string value = "measure_lyapunov_exponents";
    return value;
}

/// @return Whether `value` is the earlier value.
bool isTheEarlierValue(const json& value) { return value.is_string() && value.get<std::string>() == earlierValue(); }

} // namespace

json* OldLyapunovAction::whatToDo() {
    const auto program = root_.find("program");
    if (program == root_.end() || !program->is_object()) return nullptr;
    const auto setting = program->find("what_to_do_with_this_file");
    return setting == program->end() ? nullptr : &*setting;
}

bool OldLyapunovAction::translate() {
    json* action = whatToDo();
    if (!action || !isTheEarlierValue(*action)) return false;
    *action = "run";
    return true;
}

} // namespace backward_compatible
