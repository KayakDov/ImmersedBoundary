/**
 * @file EarlierFile.h
 * @ingroup cfd_solver
 * @brief What the classes that translate the settings of earlier versions share: finding, making and removing the parts of the parsed configuration file.
 */

#ifndef CFDSOLVER_EARLIERFILE_H
#define CFDSOLVER_EARLIERFILE_H

#include <sstream>
#include <string>

#include "src/third_party/json.hpp"

namespace backward_compatible {

/// @return The dotted path of the setting `name` of the section `section`, as the documentation writes it.
inline std::string pathOf(const std::string& section, const std::string& name) { return section + "." + name; }

/// @return The section `name` of `parent`; null if `parent` is no section, or does not hold one by that name.
inline nlohmann::json* sectionIn(nlohmann::json& parent, const std::string& name) {
    if (!parent.is_object()) return nullptr;
    const auto found = parent.find(name);
    return found != parent.end() && found->is_object() ? &*found : nullptr;
}

/// @return The section `name` of `parent`, made empty if `parent` holds nothing by that name; null if `parent` is no section, or holds something else by that name.
inline nlohmann::json* sectionMadeIn(nlohmann::json& parent, const std::string& name) {
    if (!parent.is_object()) return nullptr;
    nlohmann::json& child = parent[name];
    if (child.is_null()) child = nlohmann::json::object();
    return child.is_object() ? &child : nullptr;
}

/// @return The section at `path`, the names of its sections from the top of the file, joined by dots, as in "gpu.velocity.x"; null if the file has none there.
inline nlohmann::json* sectionAt(nlohmann::json& root, const std::string& path) {
    nlohmann::json* node = &root;
    std::stringstream names(path);
    std::string name;
    while (node && std::getline(names, name, '.')) node = sectionIn(*node, name);
    return node;
}

/// @return The value of the setting `name` of the section `section` of `root`, the section named by its dotted path; null if the file does not give it.
inline nlohmann::json* settingIn(nlohmann::json& root, const std::string& section, const std::string& name) {
    nlohmann::json* found = sectionAt(root, section);
    if (!found) return nullptr;
    const auto setting = found->find(name);
    return setting == found->end() ? nullptr : &*setting;
}

/// @brief Removes the setting `name` of the section `section` of `root`, the section named by its dotted path, if the file gives it.
inline void removeSettingFrom(nlohmann::json& root, const std::string& section, const std::string& name) {
    if (nlohmann::json* found = sectionAt(root, section)) found->erase(name);
}

} // namespace backward_compatible

#endif //CFDSOLVER_EARLIERFILE_H
