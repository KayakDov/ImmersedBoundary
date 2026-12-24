/**
 * @file OldInitialSettings.cpp
 * @ingroup cfd_solver
 * @brief Implementation of OldInitialSettings.h.
 */

#include "OldInitialSettings.h"

#include <sstream>
#include <stdexcept>

#include "../PlainText.h"

namespace backward_compatible {

using initial_fields_file::Field;
using nlohmann::json;

namespace {

/// @brief The earlier setting that gave one field a number.
struct EarlierNumber {
    Field field;         ///< The field it starts.
    std::string section; ///< The earlier section that holds it.
    std::string name;    ///< Its name there.
};

/// @return The earlier settings that gave a field a number, one for each field.
const std::vector<EarlierNumber>& earlierNumbers() {
    static const std::vector<EarlierNumber> table = {
        {Field::TemperatureDeviation, "initial_conditions", "initial_temperature_deviation_everywhere"},
        {Field::VelocityX, "initial_velocity_everywhere", "x"},
        {Field::VelocityY, "initial_velocity_everywhere", "y"},
        {Field::VelocityZ, "initial_velocity_everywhere", "z"},
        {Field::Pressure, "initial_conditions", "initial_pressure_everywhere"},
    };
    return table;
}

/// @return The two earlier sections.
const std::vector<std::string>& earlierSections() {
    static const std::vector<std::string> sections = {"initial_conditions", "initial_velocity_everywhere"};
    return sections;
}

/// @return The section that held the earlier file setting.
const std::string& fileSection() { return earlierSections().front(); }

/// @return The name of the earlier file setting.
const std::string& fileName() {
    static const std::string name = "read_initial_fields_from_this_file";
    return name;
}

/// @return The dotted path of the earlier setting `name` of the section `section`.
std::string pathOf(const std::string& section, const std::string& name) { return section + "." + name; }

/// @return The earlier number of the field.
const EarlierNumber& earlierNumberOf(Field field) {
    for (const EarlierNumber& number : earlierNumbers())
        if (number.field == field) return number;
    throw std::logic_error("backward_compatible: a field without an earlier number");
}

} // namespace

std::vector<std::string> OldInitialSettings::translate() {
    if (!root_.is_object()) return {};
    carryOverTheFile();
    carryOverTheNumbers();
    refuseWhatIsLeft();
    dropTheEarlierSections();
    return problems_;
}

json* OldInitialSettings::settingNamed(const std::string& section, const std::string& name) {
    const auto found = root_.find(section);
    if (found == root_.end() || !found->is_object()) return nullptr;
    const auto setting = found->find(name);
    return setting == found->end() ? nullptr : &*setting;
}

json* OldInitialSettings::childSection(json& parent, const std::string& name) {
    json& child = parent[name];
    if (child.is_null()) child = json::object();
    if (child.is_object()) return &child;
    problems_.push_back("\"" + name + "\" must be a section, written between braces, but the file gives " + child.dump() + ", so the earlier starting-value settings cannot be moved into it.");
    return nullptr;
}

json* OldInitialSettings::sectionNamed(const std::string& path) {
    json* section = &root_;
    std::istringstream parts(path);
    for (std::string part; section && std::getline(parts, part, '.');) section = childSection(*section, part);
    return section;
}

void OldInitialSettings::carryOverTheFile() {
    const json* file = settingNamed(fileSection(), fileName());
    if (!file) return;
    if (file->is_string()) carryOverTheFieldsOf(file->get<std::string>());
    else if (!file->is_null()) problems_.push_back(pathOf(fileSection(), fileName()) + " must be text in quotes, or null, but the file gives " + file->dump() + ".");
    root_[fileSection()].erase(fileName());
}

void OldInitialSettings::carryOverTheFieldsOf(const std::string& file) {
    try {
        for (const Field field : initial_fields_file::fieldsWithASectionIn(file)) {
            carryOver(field, json(file), pathOf(fileSection(), fileName()));
            dropTheEarlierNumberOf(field);
        }
    } catch (const std::exception& error) {
        problems_.push_back(pathOf(fileSection(), fileName()) + ": " + error.what());
    }
}

void OldInitialSettings::carryOverTheNumbers() {
    for (const EarlierNumber& number : earlierNumbers()) {
        const json* value = settingNamed(number.section, number.name);
        if (!value) continue;
        carryOver(number.field, *value, pathOf(number.section, number.name));
        dropTheEarlierNumberOf(number.field);
    }
}

void OldInitialSettings::carryOver(Field field, const json& value, const std::string& earlier) {
    const std::string path = starting_fields::settingOf(field);
    json* section = sectionNamed(plain_text::allButLastPartOf(path));
    if (!section) return;
    if (section->contains(plain_text::lastPartOf(path)))
        problems_.push_back(earlier + " and " + path + " both give the starting value of " + initial_fields_file::nameOf(field) + ". Keep " + path + ", which is where it belongs now, and remove " + earlier + ".");
    else (*section)[plain_text::lastPartOf(path)] = value;
}

void OldInitialSettings::dropTheEarlierNumberOf(Field field) {
    const EarlierNumber& number = earlierNumberOf(field);
    const auto section = root_.find(number.section);
    if (section != root_.end() && section->is_object()) section->erase(number.name);
}

void OldInitialSettings::refuseWhatIsLeft() {
    for (const std::string& section : earlierSections())
        if (root_.contains(section) && root_[section].is_object()) refuseWhatIsLeftOf(section);
}

void OldInitialSettings::refuseWhatIsLeftOf(const std::string& section) {
    for (const auto& item : root_[section].items())
        if (item.key().empty() || item.key()[0] != '_')
            problems_.push_back("\"" + pathOf(section, item.key()) + "\" is not a setting the program knows. The starting values of earlier versions are now the settings of the \"initial\" section.");
}

void OldInitialSettings::dropTheEarlierSections() {
    for (const std::string& section : earlierSections())
        if (root_.contains(section) && root_[section].is_object()) root_.erase(section);
}

} // namespace backward_compatible
