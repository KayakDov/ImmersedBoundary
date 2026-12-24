/**
 * @file OldLyapunovAction.h
 * @ingroup cfd_solver
 * @brief Lets a configuration file that says "measure_lyapunov_exponents" load as it always did.
 *
 * Earlier versions measured the Lyapunov exponents when program.what_to_do_with_this_file was "measure_lyapunov_exponents". Now a file measures them when it gives the settings of
 * lyapunov_exponents, and "run" is what makes the measurement, so that "check" and "measure_speed" can say what it takes. This class rewrites the earlier value as "run" in place,
 * before the loader looks at it, so that only the values of today are known to the rest of the program. The earlier value asked for a measurement, so the loader refuses a file that
 * says it and does not give the settings, as the earlier versions did, in place of letting it run the flow.
 */

#ifndef CFDSOLVER_OLDLYAPUNOVACTION_H
#define CFDSOLVER_OLDLYAPUNOVACTION_H

#include "src/third_party/json.hpp"

namespace backward_compatible {

/// @brief Rewrites the earlier value "measure_lyapunov_exponents" of program.what_to_do_with_this_file as "run".
class OldLyapunovAction {
public:
    /// @param root The parsed configuration file, which translate() rewrites in place. Anything that is not a JSON object is left as it is.
    explicit OldLyapunovAction(nlohmann::json& root) : root_(root) {}

    /// @return Whether the file gave the earlier value, which is now "run".
    bool translate();

private:
    /// @return The value of program.what_to_do_with_this_file, or null if the file does not give it.
    nlohmann::json* whatToDo();

    nlohmann::json& root_; ///< The file.
};

} // namespace backward_compatible

#endif //CFDSOLVER_OLDLYAPUNOVACTION_H
