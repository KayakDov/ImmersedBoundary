/**
 * @file OldInitialSettings.h
 * @ingroup cfd_solver
 * @brief Lets a configuration file written for the starting-value settings of earlier versions load as it always did.
 *
 * Earlier versions gave each starting value its own setting in one of two sections, `initial_conditions` and `initial_velocity_everywhere`: a number for the temperature deviation,
 * one for the pressure and one for each velocity component, and a file with a section for each field that it set, which took the place of the numbers of those fields. The
 * `initial` section now holds, for each field, a number or the name of a file. This class rewrites the JSON of an old file in place, before the loader looks at it, so that
 * only the new settings are known to the rest of the program: the loader, the checks, the documentation and the engine.
 *
 * What an old file meant is what its rewrite means. A field that the old file set is now given the name of that file, and the number that the old file also gave for it, which
 * was ignored, is dropped. Every other number moves to the setting that took its place. A file that mixes the old settings with the new ones for the same field is refused, naming both.
 */

#ifndef CFDSOLVER_OLDINITIALSETTINGS_H
#define CFDSOLVER_OLDINITIALSETTINGS_H

#include <string>
#include <vector>

#include "../../setup/StartingFields.h"
#include "src/third_party/json.hpp"

namespace backward_compatible {

/// @brief Rewrites the starting-value settings of earlier versions as the settings of the `initial` section.
class OldInitialSettings {
public:
    /// @param root The parsed configuration file, which translate() rewrites in place. Anything that is not a JSON object is left as it is.
    explicit OldInitialSettings(nlohmann::json& root) : root_(root) {}

    /**
     * @brief Moves every earlier starting-value setting into the `initial` section, and removes the earlier sections.
     * @return One sentence for each earlier setting that cannot be carried over: a file that cannot be read or sets no field, a field that the file gives both ways, an earlier section
     *         that holds a setting no earlier version had, and a value of the wrong kind where the setting is a file.
     */
    std::vector<std::string> translate();

private:
    /// @return The value of the earlier setting `name` of the earlier section `section`, or null if the file does not give it.
    nlohmann::json* settingNamed(const std::string& section, const std::string& name);

    /// @return The section of the new settings with the dotted path `path`, made if the file does not have it; null, with a problem noted, if the file has something else there.
    nlohmann::json* sectionNamed(const std::string& path);

    /// @return The section `name` of `parent`, made if absent; null, with a problem noted, if `parent` has something else by that name.
    nlohmann::json* childSection(nlohmann::json& parent, const std::string& name);

    /// @brief Carries the earlier file setting over: each field that the file has a section for is given the file's name.
    void carryOverTheFile();

    /// @brief Gives every field that the file named `file` has a section for the name of the file, and drops the earlier number of that field.
    void carryOverTheFieldsOf(const std::string& file);

    /// @brief Moves the numbers that earlier versions gave the fields to the settings that took their place.
    void carryOverTheNumbers();

    /// @brief Gives the setting of `field` the value `value`, which the earlier setting `earlier` gave; notes a problem if the file already gives the new setting.
    void carryOver(initial_fields_file::Field field, const nlohmann::json& value, const std::string& earlier);

    /// @brief Removes the earlier number of the field from the file, if the file gives it.
    void dropTheEarlierNumberOf(initial_fields_file::Field field);

    /// @brief Notes every entry that is left in the earlier sections and is not a note to the reader.
    void refuseWhatIsLeft();

    /// @brief Notes every entry of the earlier section `section` that is not a note to the reader, which an entry whose name starts with an underscore is.
    void refuseWhatIsLeftOf(const std::string& section);

    /// @brief Removes the earlier sections, which are empty by now but for notes to the reader.
    void dropTheEarlierSections();

    nlohmann::json& root_;             ///< The file.
    std::vector<std::string> problems_; ///< What translate() could not carry over.
};

} // namespace backward_compatible

#endif //CFDSOLVER_OLDINITIALSETTINGS_H
