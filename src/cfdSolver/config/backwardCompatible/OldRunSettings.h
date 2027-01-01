/**
 * @file OldRunSettings.h
 * @ingroup cfd_solver
 * @brief Lets a configuration file written for the run settings of earlier versions load as it always did.
 *
 * Earlier versions gave the number of runs in program.number_of_runs, beside program.what_to_do_with_this_file; the GPU of each run that goes at the same time in
 * program.gpu_of_each_run_at_the_same_time, and the GPU of each engine of a measurement in lyapunov_exponents.gpu_of_each_engine; a switch and a number for each thing that is on
 * or off and has a number when it is on (the Serie.dat and History.dat files, and the conservation checks), and the actions "check" and "measure_speed", which are now one action,
 * "check_settings". Now the number of runs is in brackets after the action, as in run(8); program.use_gpus lists the GPUs for either purpose; and what is on or off and has a number
 * is one setting that is false or the number. This class
 * rewrites the JSON of an old file in place, before the loader looks at it, so that only the settings of today are known to the rest of the program: the loader, the checks, the
 * documentation and the engine.
 *
 * What an old file meant is what its rewrite means. "check" and "measure_speed", with or without the number of runs in brackets after them, become "check_settings", which says what
 * "check" said and then times what "measure_speed" timed. A number of runs of 1 is dropped, and a larger one goes in brackets after run or check_settings, which are the actions
 * that make or rehearse runs; after find_largest_grid, which made no use of it, it is dropped. A switch that was off is false in the setting that took its place, whatever
 * number it was given; a switch that was on gives the number, or 1, which the number was when the file did not give it. A number that went with no switch was of no use and is dropped.
 * A switch that is on beside a number that is false, or 0, which is false too, contradicts itself and is refused. A file that gives an earlier setting and the setting that took its place is refused,
 * naming both, as is one that gives both lists of GPUs, which were two ways to use several GPUs that do not combine. A file that gave one of the lists put a complete solver on each
 * GPU in it, and the settings that place fields were of no use to it, which earlier versions ignored; program.use_gpus beside them is refused, so they go with the list.
 * The conservation checks were once the one setting of a section of their own, diagnostics. Their setting is output.print_conservation_checks_to_terminal_every_this_many_time_steps now, and a file
 * that gives it in diagnostics, by the name that it has now or as a switch with a number, loads as one that gives it in output; a file that gives it in both is refused, naming both. Nothing else was
 * in diagnostics, so it is dropped from the file when it is left empty; if anything else is in it, it stays, and the loader says that it is no section that the program knows.
 *
 * foundEarlierSettings() says whether the file was one of earlier versions, which the loader needs for one more thing: a file that measures the Lyapunov exponents ignored the
 * settings that write or print then, whatever they held, and the example files of earlier versions had some of them on. Such a file is read with them off; a file of today that
 * switches one on is refused.
 */

#ifndef CFDSOLVER_OLDRUNSETTINGS_H
#define CFDSOLVER_OLDRUNSETTINGS_H

#include <string>
#include <vector>

#include "src/third_party/json.hpp"

namespace backward_compatible {

/// @brief Rewrites the run settings of earlier versions as the settings that took their place.
class OldRunSettings {
public:
    /// @param root The parsed configuration file, which translate() rewrites in place. Anything that is not a JSON object is left as it is.
    explicit OldRunSettings(nlohmann::json& root) : root_(root) {}

    /**
     * @brief Rewrites every earlier run setting that the file gives, and removes it.
     * @return One sentence for each earlier setting that cannot be carried over: a number of runs that is no whole number of at least 1, a number of runs given beside a number in
     *         brackets, two lists of GPUs, a list of GPUs beside program.use_gpus, a switch that is neither true nor false, and an earlier setting beside the setting that took its place.
     */
    std::vector<std::string> translate();

    /// @return Whether translate() found a setting of an earlier version in the file, which only a file written for an earlier version has; the 0 that a file of today may also give for never is not one.
    bool foundEarlierSettings() const { return foundEarlierSettings_; }

private:
    /// @brief The earlier switch and number that one setting, which is false or a number, took the place of.
    struct EarlierSwitch {
        std::string section;    ///< The section of the switch and the number.
        std::string switchName; ///< The switch.
        std::string numberName; ///< The number that went with it, which was of no use while the switch was off.
        std::string newSection; ///< The section of the setting that took the place of the two.
        std::string newName;    ///< The setting that took the place of the two, which may have the name of the number.
    };

    /// @brief A setting that an earlier version gave in another section, and that kept its name.
    struct MovedSetting {
        std::string section;    ///< The section that it was in.
        std::string newSection; ///< The section that it is in.
        std::string name;       ///< Its name.
    };

    /// @return The earlier switches that went with a number.
    static const std::vector<EarlierSwitch>& earlierSwitches();

    /// @return The settings that are in another section now.
    static const std::vector<MovedSetting>& movedSettings();

    /// @return The sections that earlier versions had, and no version has now.
    static const std::vector<std::string>& retiredSections();

    /// @brief Rewrites every earlier setting.
    void carryOverTheEarlierSettings();

    /// @brief Renames the earlier actions "check" and "measure_speed", which check_settings took the place of, keeping the number of runs in brackets that follows the name.
    void carryOverTheEarlierActions();

    /// @brief Puts the number of runs of program.number_of_runs in brackets after the action, and removes the setting.
    void carryOverTheNumberOfRuns();

    /// @brief Puts `count` runs after the action if they are more than one: in brackets after the name it holds, or after "run" if the file gives none.
    void putTheRunCountAfterTheAction(int count);

    /// @brief Puts `count` in brackets after the name that `action`, the text of program.what_to_do_with_this_file, holds, if that action makes or rehearses runs.
    void putTheCountAfterTheName(nlohmann::json& action, int count);

    /// @brief Gives program.use_gpus the list of GPUs of the earlier setting that the file gave, and removes the earlier settings.
    void carryOverTheGpus();

    /// @brief Gives program.use_gpus `list`, which the earlier setting `earlier` gave, and removes the settings that place fields; notes a problem if the file already gives program.use_gpus.
    void putTheGpuList(const nlohmann::json& list, const std::string& earlier);

    /// @brief Removes the settings that put a field on a GPU, which a file that lists the GPUs to use leaves out, and earlier versions ignored in one that did not.
    void dropTheFieldPlacements();

    /// @brief Moves the settings that are in another section now, rewrites the earlier switches and numbers, and drops the retired sections that they leave empty.
    void carryOverTheSwitchesAndTheMovedSettings();

    /// @brief Moves the setting `moved`, which the file may give in the section that it left, to the section that it is in; notes a problem if the file gives it in both.
    void carryOverTheMovedSetting(const MovedSetting& moved);

    /// @brief Removes the retired sections that are empty, which is what is left of them when their settings have been carried over.
    void dropTheRetiredSectionsThatAreEmpty();

    /// @brief Rewrites the earlier switch and number `earlier`, which the file may give, as the one setting that took their place.
    void carryOverTheSwitch(const EarlierSwitch& earlier);

    /// @return What the setting that took the place of `earlier` is to hold for the switch `on` and the number `number` of the file, which are null where it gave none; null if it is to hold nothing.
    nlohmann::json replacementFor(const EarlierSwitch& earlier, const nlohmann::json& on, const nlohmann::json& number);

    /// @return What the setting is to hold for a switch that is on, with the number `number`: the number, or 1, which it was where the file did not give it; null, with a problem noted, if the number is false.
    nlohmann::json switchedOn(const EarlierSwitch& earlier, const nlohmann::json& number);

    /// @brief Notes that `on`, which `earlier` gave as its switch, is neither true nor false.
    void noteNotASwitch(const EarlierSwitch& earlier, const nlohmann::json& on);

    /// @return The value of the setting `name` of `section`, null if the file does not give it; the file does not give it any more.
    nlohmann::json takeSetting(const std::string& section, const std::string& name);

    /// @brief Gives the setting `name` of `section` the value `value`, making the section if the file does not have it.
    void putSetting(const std::string& section, const std::string& name, const nlohmann::json& value);

    nlohmann::json& root_;              ///< The file.
    std::vector<std::string> problems_; ///< What translate() could not carry over.
    bool foundEarlierSettings_ = false; ///< Whether translate() rewrote an earlier setting.
};

} // namespace backward_compatible

#endif //CFDSOLVER_OLDRUNSETTINGS_H
