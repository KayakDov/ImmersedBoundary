/**
 * @file SimulationConfigDocs.cpp
 * @ingroup cfd_solver
 * @brief Turns the table of settings into help text, an annotated example file and a reference manual.
 */

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

#include "SimulationConfigSchema.h"

namespace config_schema {

using nlohmann::json;

namespace {

/// @return `text` in lower case.
std::string lowered(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return text;
}

/// @return `text` without trailing spaces.
std::string withoutTrailingSpaces(std::string text) {
    while (!text.empty() && text.back() == ' ') text.pop_back();
    return text;
}

/// @return Whether every line of the paragraph that is not empty begins with four spaces, which marks an example to be shown as it is written.
bool isPreformatted(const std::string& paragraph) {
    std::istringstream lines(paragraph);
    std::string line;
    bool any = false;
    while (std::getline(lines, line)) {
        if (withoutTrailingSpaces(line).empty()) continue;
        if (line.compare(0, 4, "    ") != 0) return false;
        any = true;
    }
    return any;
}

/// @return The kind of value the setting takes, in words, with its range or choices.
std::string typeDescription(const Setting& setting) {
    std::string text;
    switch (setting.kind) {
        case ValueKind::WholeNumber: text = "whole number"; break;
        case ValueKind::RealNumber: text = "number"; break;
        case ValueKind::Switch: text = "true or false"; break;
        case ValueKind::Text: text = "text in quotes"; break;
        case ValueKind::RealNumberList: text = "list of numbers"; break;
        case ValueKind::Choice: {
            text = "one of ";
            for (size_t i = 0; i < setting.choices.size(); ++i) text += (i ? ", \"" : "\"") + setting.choices[i].name + "\"";
            break;
        }
    }
    const std::string range = setting.range.describe();
    if (!range.empty()) text += ", " + range;
    if (setting.mayBeNull) text += ", or null for \"not set\"";
    return text;
}

/// @return A value as the documentation writes it: the JSON, or a note for null.
std::string describeValue(const json& value) {
    return value.is_null() ? "null (not set)" : value.dump();
}

/// @return The default of the setting, or a note that there is none.
std::string defaultDescription(const Setting& setting) {
    if (setting.isRequired) return "none: the file must give it";
    return describeValue(setting.valueOf(SimulationConfig{}));
}

/// @return The names earlier files gave the setting in its own section, separated by commas.
std::string earlierNamesText(const Setting& setting) {
    std::string names;
    for (const std::string& earlier : setting.earlierNames) names += (names.empty() ? "" : ", ") + earlier;
    return names;
}

/// @return The earlier names and the earlier full paths of the setting, separated by commas.
std::string everyEarlierNameText(const Setting& setting) {
    std::string names = earlierNamesText(setting);
    for (const std::string& earlier : setting.earlierPaths) names += (names.empty() ? "" : ", ") + earlier;
    return names;
}

/// @return The meaning of each choice, one per line, each line starting with `indent`.
std::string choiceLines(const Setting& setting, const std::string& indent) {
    std::string text;
    for (const ChoiceOption& option : setting.choices) {
        text += indent + "\"" + option.name + "\"";
        if (!option.otherSpellings.empty()) {
            text += " (also";
            for (const std::string& other : option.otherSpellings) text += " \"" + other + "\"";
            text += ")";
        }
        text += ": " + option.meaning + "\n";
    }
    return text;
}

/// @brief The sections as a tree, for the example file.
struct Node {
    std::string name;                     ///< The last part of the path.
    const SectionInfo* info = nullptr;    ///< The section, once known.
    std::vector<const Setting*> settings; ///< Settings held directly.
    std::vector<Node> children;           ///< Subsections.
};

/// @return The child of `parent` called `name`, created if absent.
Node& childNamed(Node& parent, const std::string& name) {
    for (Node& child : parent.children)
        if (child.name == name) return child;
    parent.children.push_back(Node{name, nullptr, {}, {}});
    return parent.children.back();
}

/// @return The tree of sections with their settings.
Node buildTree() {
    Node root;
    for (const SectionInfo& section : allSections()) {
        Node* node = &root;
        std::istringstream parts(section.path);
        std::string part;
        while (std::getline(parts, part, '.')) node = &childNamed(*node, part);
        node->info = &section;
        for (const Setting& setting : allSettings())
            if (setting.section == section.path) node->settings.push_back(&setting);
    }
    return root;
}

/// @brief Writes a node of the example file for `machine`, and the nodes below it.
void printNode(const Node& node, size_t depth, ExampleFor machine, std::ostringstream& out) {
    const std::string pad(depth * 2 + 2, ' ');
    const std::string comment = pad + "// ";
    std::vector<std::string> items;
    for (const Setting* setting : node.settings) {
        std::ostringstream item;
        item << "\n";
        item << wrapText(setting->summary, 100, comment);
        if (!setting->fortranOrigin.empty()) item << wrapText("Fortran: " + setting->fortranOrigin, 100, comment);
        if (!setting->range.describe().empty() || setting->kind == ValueKind::Choice) {
            item << comment << "Allowed: " << typeDescription(*setting) << ".\n";
            if (setting->kind == ValueKind::Choice) item << choiceLines(*setting, comment + "  ");
        }
        const json shown = setting->exampleValueFor(machine);
        if (!setting->isRequired && shown != setting->valueOf(SimulationConfig{})) item << wrapText(setting->exampleReasonFor(machine), 100, comment);
        item << pad << "\"" << setting->name << "\": " << shown.dump();
        items.push_back(item.str());
    }
    for (const Node& child : node.children) {
        std::ostringstream item;
        item << "\n";
        if (child.info) {
            item << comment << "---- " << child.info->title << " ----\n";
            item << wrapText(child.info->description, 100, comment);
        }
        item << pad << "\"" << child.name << "\": {";
        std::ostringstream inner;
        printNode(child, depth + 1, machine, inner);
        item << inner.str() << pad << "}";
        items.push_back(item.str());
    }
    for (size_t i = 0; i < items.size(); ++i) out << items[i] << (i + 1 < items.size() ? "," : "") << "\n";
}

/// @brief A field of a run and the GPU that the configuration puts it on.
struct FieldOnGpu {
    std::string name;
    int device;
};

/// @return Every field with its GPU in `config`, in the order of the gpu section of the file.
std::vector<FieldOnGpu> fieldsOf(const SimulationConfig& config) {
    return {{"temperature", config.gpuTemperature.device}, {"velocity_x", config.gpuVelocity.x.device}, {"velocity_y", config.gpuVelocity.y.device},
            {"velocity_z", config.gpuVelocity.z.device},   {"pressure", config.gpuPressure.device},    {"electric_potential", config.gpuPotential.device}};
}

/// @return The fields that `config` puts on GPU `device`, written as a sentence would, such as "velocity_x, velocity_z and electric_potential".
std::string fieldsOnGpu(const SimulationConfig& config, int device) {
    std::vector<std::string> names;
    for (const FieldOnGpu& field : fieldsOf(config))
        if (field.device == device) names.push_back(field.name);
    std::string text;
    for (size_t i = 0; i < names.size(); ++i) text += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + names[i];
    return text;
}

/// @return The title of the example file for `machine`, which says in capitals which computer the file is for.
std::string exampleTitle(ExampleFor machine) {
    return machine == ExampleFor::OneGpu ? "CONFIGURATION FOR A COMPUTER WITH ONE GPU" : "CONFIGURATION FOR A COMPUTER WITH TWO GPUS";
}

/// @return What the example file for `machine` says about where its fields are, and which file a computer of the other kind starts from.
std::string exampleGpuParagraph(ExampleFor machine) {
    if (machine == ExampleFor::OneGpu)
        return "Every field is solved on GPU 0, which every computer with a GPU has. A computer with two GPUs starts from " +
               exampleFileName(ExampleFor::TwoGpus) + " instead, which splits the fields over both.";
    const SimulationConfig placement;
    return "GPU 0 solves " + fieldsOnGpu(placement, 0) + ", and GPU 1 solves " + fieldsOnGpu(placement, 1) +
           ". This placement measured fastest on two GPUs, and gives them the same memory. A computer with one GPU starts from " +
           exampleFileName(ExampleFor::OneGpu) + " instead, which has every field on GPU 0.";
}

/// @return The comment at the top of the example file for `machine`: its title, which computer it is for, and how to read it.
std::string exampleHeader(ExampleFor machine) {
    const std::string rule = "// " + std::string(96, '=') + "\n";
    const std::string comment = "// ";
    return rule + comment + exampleTitle(machine) + "\n" + rule + "//\n" + wrapText(exampleGpuParagraph(machine), 100, comment) + "//\n" +
           wrapText("This file gives every setting of cfdSolver. Lines that begin with // are comments, and the program ignores them. So does any "
                    "entry whose name begins with an underscore, which is a place for notes to yourself. Change the value of any setting that you want "
                    "to change, and leave the others as they are.\n\n"
                    "To check this file without running it, to time a few steps of it, or to find the largest grid that fits, set the first setting, what_to_do_with_this_file, to "
                    "\"check\", \"measure_speed\" or \"find_largest_grid\", run `cfdSolver <this file>`, and set it back to \"run\". `cfdSolver --explain <word>` prints the full "
                    "documentation of any setting.", 100, comment);
}

/// @return The lines that open the reference manual, which say how to read an entry.
std::string referenceIntroduction() {
    return "The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting\n"
           "marked required has none: the file must give it. Under each setting, \"Fortran\" says which variable or line of the original program it replaces, and\n"
           "\"Earlier names\" lists the names that earlier files gave it, which are still accepted.\n\n";
}

/// @return The list of the sections, each linked to its place in the reference manual.
std::string referenceContents() {
    std::string contents = "### Contents\n\n";
    for (const SectionInfo& section : allSections())
        contents += "- [" + section.title + "](#section-" + section.path + ") (`" + section.path + "`)\n";
    return contents;
}

/// @return The bulleted facts of a setting: its type, its default, its earlier names, its Fortran origin, its cost and its choices.
std::string referenceFacts(const Setting& setting) {
    std::ostringstream out;
    out << "- Type: " << typeDescription(setting) << "\n";
    out << "- Default: " << (setting.isRequired ? "none, required" : "`" + defaultDescription(setting) + "`") << "\n";
    if (!setting.earlierNames.empty()) out << "- Earlier names, still accepted: `" << earlierNamesText(setting) << "`\n";
    if (!setting.fortranOrigin.empty()) out << "- Fortran: " << setting.fortranOrigin << "\n";
    if (!setting.cost.empty()) out << "- Cost: " << setting.cost << "\n";
    if (setting.kind == ValueKind::Choice) out << "- Choices:\n" << choiceLines(setting, "  - ");
    return out.str();
}

/// @return The entry of a setting in the reference manual: its heading, its summary, its facts and its details.
std::string referenceEntry(const Setting& setting) {
    std::string entry = "\n#### `" + setting.path() + "`\n\n**" + setting.summary + "**\n\n" + referenceFacts(setting);
    if (!setting.details.empty()) entry += "\n" + setting.details + "\n";
    return entry;
}

/// @return The section of the reference manual for `section`: its heading, what it is for, and an entry for each of its settings.
std::string referenceSection(const SectionInfo& section) {
    std::string text = "\n<a id=\"section-" + section.path + "\"></a>\n### " + section.title + " (`" + section.path + "`)\n\n" + section.description + "\n";
    for (const Setting& setting : allSettings())
        if (setting.section == section.path) text += referenceEntry(setting);
    return text;
}

} // namespace

std::string wrapText(const std::string& text, size_t width, const std::string& indent) {
    std::ostringstream out;
    const std::string& all = text;
    std::string paragraph;
    size_t start = 0;
    bool firstParagraph = true;
    while (start <= all.size()) {
        size_t end = all.find("\n\n", start);
        paragraph = all.substr(start, end == std::string::npos ? std::string::npos : end - start);
        start = end == std::string::npos ? all.size() + 1 : end + 2;
        std::ostringstream block;
        if (isPreformatted(paragraph)) {
            std::istringstream lines(paragraph);
            std::string row;
            while (std::getline(lines, row)) block << withoutTrailingSpaces(indent + row) << "\n";
        } else {
            std::istringstream words(paragraph);
            std::string word, line;
            while (words >> word) {
                if (!line.empty() && indent.size() + line.size() + 1 + word.size() > width) {
                    block << withoutTrailingSpaces(indent + line) << "\n";
                    line.clear();
                }
                line += (line.empty() ? "" : " ") + word;
            }
            if (!line.empty()) block << withoutTrailingSpaces(indent + line) << "\n";
        }
        if (block.str().empty()) continue;
        if (!firstParagraph) out << withoutTrailingSpaces(indent) << "\n";
        out << block.str();
        firstParagraph = false;
    }
    return out.str();
}

std::string renderSettingHelp(const Setting& setting) {
    std::ostringstream out;
    out << setting.path() << "\n";
    out << "    Type:        " << typeDescription(setting) << "\n";
    out << "    Default:     " << defaultDescription(setting) << "\n";
    const std::string earlierNames = everyEarlierNameText(setting);
    if (!earlierNames.empty()) out << "    Earlier names: " << earlierNames << "\n";
    if (!setting.fortranOrigin.empty()) out << wrapText("Fortran: " + setting.fortranOrigin, 100, "    ");
    out << "\n" << wrapText(setting.summary, 100, "    ");
    if (setting.kind == ValueKind::Choice) out << "\n" << choiceLines(setting, "      ");
    if (!setting.details.empty()) out << "\n" << wrapText(setting.details, 100, "    ");
    if (!setting.cost.empty()) out << "\n" << wrapText("Cost: " + setting.cost, 100, "    ");
    return out.str();
}

std::string renderSettingList() {
    std::ostringstream out;
    for (const SectionInfo& section : allSections()) {
        std::vector<const Setting*> inSection;
        for (const Setting& setting : allSettings())
            if (setting.section == section.path) inSection.push_back(&setting);
        out << "\n[" << section.path << "]  " << section.title << "\n";
        if (inSection.empty()) out << wrapText(section.description, 100, "  ");
        for (const Setting* setting : inSection) {
            out << "  " << setting->name << "\n";
            out << wrapText(setting->summary, 100, "      ");
        }
    }
    out << "\nRun `cfdSolver --explain <word>` for the full documentation of every setting whose name, earlier name, Fortran variable or summary contains the word.\n";
    return out.str();
}

std::string renderSearch(const std::string& word) {
    const std::string wanted = lowered(word);
    std::ostringstream out;
    size_t matches = 0;
    for (const Setting& setting : allSettings()) {
        std::string haystack = lowered(setting.path() + " " + everyEarlierNameText(setting) + " " + setting.fortranOrigin + " " + setting.summary);
        if (haystack.find(wanted) == std::string::npos) continue;
        if (matches++) out << "\n";
        out << renderSettingHelp(setting);
    }
    if (matches) return out.str();
    std::vector<std::string> names;
    for (const Setting& setting : allSettings()) {
        names.push_back(setting.name.size() > 2 ? setting.name : setting.path());
        for (const std::string& earlier : setting.earlierNames) names.push_back(earlier);
    }
    std::string text = "No setting mentions \"" + word + "\".";
    const std::vector<std::string> close = closestNames(word, names);
    if (!close.empty()) {
        text += " Closest names:";
        for (const std::string& name : close) text += " " + name;
        text += ".";
    }
    return text + "\nRun `cfdSolver --list-settings` to see them all.\n";
}

std::string renderExampleConfig(ExampleFor machine) {
    std::ostringstream out;
    out << exampleHeader(machine) << "{";
    Node root = buildTree();
    std::ostringstream body;
    printNode(root, 0, machine, body);
    out << body.str() << "}\n";
    return out.str();
}

std::string exampleFileName(ExampleFor machine) {
    return machine == ExampleFor::OneGpu ? "default_config_one_gpu_machine.json" : "default_config_two_gpu_machine.json";
}

std::string renderReferenceMarkdown() {
    std::string manual = referenceIntroduction() + referenceContents();
    for (const SectionInfo& section : allSections()) manual += referenceSection(section);
    return manual;
}

const std::string& referenceManualMarker() {
    static const std::string marker =
        "<!-- Everything below this line is generated by `cfdSolver --reference-manual docs/cfdSolver/README_Alex_CFD_ENGINE.md` from the table of settings in "
        "the program. Change the table, not this text. -->";
    return marker;
}

std::string withTheReferenceManual(const std::string& document) {
    const std::string line = "\n" + referenceManualMarker() + "\n";
    const size_t at = document.find(line);
    if (at == std::string::npos) throw std::runtime_error("The document has no line of its own that reads: " + referenceManualMarker());
    if (document.find(line, at + 1) != std::string::npos) throw std::runtime_error("The document has more than one line that reads: " + referenceManualMarker());
    return document.substr(0, at + line.size()) + "\n" + renderReferenceMarkdown();
}

std::string renderResolvedSettings(const LoadedConfig& loaded) {
    std::ostringstream out;
    for (const SectionInfo& section : allSections()) {
        bool header = false;
        for (const Setting& setting : allSettings()) {
            if (setting.section != section.path) continue;
            if (!header) out << "\n[" << section.path << "]\n";
            header = true;
            const json value = setting.valueOf(loaded.config);
            out << "  " << setting.name << " = " << (value.is_null() ? "null" : value.dump()) << "\n";
        }
    }
    return out.str();
}

} // namespace config_schema
