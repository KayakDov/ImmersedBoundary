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
#include "PlainText.h"

namespace config_schema {

using nlohmann::json;

namespace {

using plain_text::lowerCase;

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

/// @return What joins the type of a setting to the range of its numbers: "each" for the entries of a list, "every number" where a range of numbers may stand in place of a number, and nothing more otherwise.
std::string joinerOfRange(ValueKind kind) {
    if (kind == ValueKind::WholeNumberList) return ", each ";
    return kind == ValueKind::NumberOrRange ? ", every number " : ", ";
}

/// @return The names of the choices of `setting`, each in quotes, after "one of ".
std::string choicesInWords(const Setting& setting) {
    std::vector<std::string> quoted;
    for (const ChoiceOption& option : setting.choices) quoted.push_back("\"" + option.name + "\"");
    return "one of " + plain_text::commaSeparated(quoted);
}

/// @return The kind of value, in words; nothing for a choice, which `choicesInWords` says.
std::string kindInWords(ValueKind kind) {
    switch (kind) {
        case ValueKind::WholeNumber: return "whole number";
        case ValueKind::RealNumber: return "number";
        case ValueKind::Switch: return "true or false";
        case ValueKind::Text: return "text in quotes";
        case ValueKind::RealNumberList: return "list of numbers";
        case ValueKind::WholeNumberList: return "list of whole numbers";
        case ValueKind::StartingValue: return "number, the name of a text file in quotes, or \"uniform(low, high)\" or \"gaussian(mean, standard_deviation)\" in quotes";
        case ValueKind::NumberOrRange: return "number, or a range written \"range(start, stop, step)\" in quotes";
        case ValueKind::Choice: return "";
    }
    return "";
}

/// @return The kind of value the setting takes, in words, with its range or choices.
std::string typeDescription(const Setting& setting) {
    std::string text = setting.kind == ValueKind::Choice ? choicesInWords(setting) : kindInWords(setting.kind);
    const std::string range = setting.range.describe();
    if (!range.empty()) text += joinerOfRange(setting.kind) + range;
    return setting.mayBeNull ? text + ", or null for \"not set\"" : text;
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

/// @return The meaning of each choice that has one, one per line, each line starting with `indent`; a choice whose name says what it does has no line.
std::string choiceLines(const Setting& setting, const std::string& indent) {
    std::string text;
    for (const ChoiceOption& option : setting.choices)
        if (!option.meaning.empty()) text += indent + "\"" + option.name + "\": " + option.meaning + "\n";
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

/// @brief Puts `section` in the tree below `root`, in the node that its path leads to, with the settings that it holds.
void addSectionToTree(Node& root, const SectionInfo& section) {
    Node* node = &root;
    std::istringstream parts(section.path);
    std::string part;
    while (std::getline(parts, part, '.')) node = &childNamed(*node, part);
    node->info = &section;
    node->settings = settingsInSection(section.path);
}

/// @return The tree of sections with their settings.
Node buildTree() {
    Node root;
    for (const SectionInfo& section : allSections()) addSectionToTree(root, section);
    return root;
}

/// @return What the lines of the example file at `depth` start with: two spaces for each level, and two more.
std::string padOfDepth(size_t depth) { return std::string(depth * 2 + 2, ' '); }

/// @return The comment that says what a setting allows, if its range or its choices say anything: the allowed values, and the meaning of each choice.
std::string allowedComment(const Setting& setting, const std::string& comment) {
    if (setting.range.describe().empty() && setting.kind != ValueKind::Choice) return "";
    return comment + "Allowed: " + typeDescription(setting) + ".\n" + (setting.kind == ValueKind::Choice ? choiceLines(setting, comment + "  ") : "");
}

/// @return The comment that says why the example's value of a setting is not its default, if it is not.
std::string exampleReasonComment(const Setting& setting, ExampleFor machine, const std::string& comment) {
    if (setting.isRequired || setting.exampleValueFor(machine) == setting.valueOf(SimulationConfig{})) return "";
    return wrapText(setting.exampleReasonFor(machine), 100, comment);
}

/// @return A setting as the example file shows it: a blank line, its comments, and its name with the value that the example gives it.
std::string settingItem(const Setting& setting, const std::string& pad, ExampleFor machine) {
    const std::string comment = pad + "// ";
    const std::string fortran = setting.fortranOrigin.empty() ? "" : wrapText("Fortran: " + setting.fortranOrigin, 100, comment);
    return "\n" + wrapText(setting.summary, 100, comment) + fortran + allowedComment(setting, comment) + exampleReasonComment(setting, machine, comment) + pad + "\"" +
           setting.name + "\": " + setting.exampleValueFor(machine).dump();
}

/// @return The lines of the node at `depth` of the example file, between the braces of its section.
std::string nodeText(const Node& node, size_t depth, ExampleFor machine);

/// @return A section as the example file shows it: a blank line, its title and description as comments, and its name with what it holds in braces.
std::string sectionItem(const Node& child, size_t depth, ExampleFor machine) {
    const std::string pad = padOfDepth(depth), comment = pad + "// ";
    const std::string heading = child.info ? comment + "---- " + child.info->title + " ----\n" + wrapText(child.info->description, 100, comment) : "";
    return "\n" + heading + pad + "\"" + child.name + "\": {" + nodeText(child, depth + 1, machine) + pad + "}";
}

/// @return The items, each ended by a line break, and all but the last by a comma before it.
std::string itemsSeparatedByCommas(const std::vector<std::string>& items) {
    std::string text;
    for (size_t i = 0; i < items.size(); ++i) text += items[i] + (i + 1 < items.size() ? "," : "") + "\n";
    return text;
}

std::string nodeText(const Node& node, size_t depth, ExampleFor machine) {
    std::vector<std::string> items;
    for (const Setting* setting : node.settings) items.push_back(settingItem(*setting, padOfDepth(depth), machine));
    for (const Node& child : node.children) items.push_back(sectionItem(child, depth, machine));
    return itemsSeparatedByCommas(items);
}

/// @brief A field of a run and the GPU that the configuration puts it on.
struct FieldOnGpu {
    std::string name;
    int device;
};

/// @return Every field with its GPU in `config`, in the order of the gpu section of the file.
std::vector<FieldOnGpu> fieldsOf(const SimulationConfig& config) {
    return {{"temperature", config.gpuTemperature.device}, {"velocity.x", config.gpuVelocity.x.device}, {"velocity.y", config.gpuVelocity.y.device},
            {"velocity.z", config.gpuVelocity.z.device},   {"pressure", config.gpuPressure.device},    {"electric_potential", config.gpuPotential.device}};
}

/// @return The fields that `config` puts on GPU `device`, written as a sentence would, such as "velocity.x, velocity.z and electric_potential".
std::string fieldsOnGpu(const SimulationConfig& config, int device) {
    std::vector<std::string> names;
    for (const FieldOnGpu& field : fieldsOf(config))
        if (field.device == device) names.push_back(field.name);
    return plain_text::listedWithAnd(names);
}

/// @return The title of the example file for `machine`, which says in capitals which computer the file is for.
std::string exampleTitle(ExampleFor machine) {
    return machine == ExampleFor::OneGpu ? "CONFIGURATION FOR A COMPUTER WITH ONE GPU" : "CONFIGURATION FOR A COMPUTER WITH TWO GPUS";
}

/// @return What the example file for `machine` says about where its fields are, and which file a computer of the other kind starts from.
std::string exampleGpuParagraph(ExampleFor machine) {
    if (machine == ExampleFor::OneGpu)
        return "Every field is solved on GPU 0, which every computer with a GPU has. A computer with two GPUs starts from " +
               exampleFileName(ExampleFor::TwoGpus) + ", which splits the fields over both.";
    const SimulationConfig placement;
    return "GPU 0 solves " + fieldsOnGpu(placement, 0) + ", and GPU 1 solves " + fieldsOnGpu(placement, 1) +
           ": the placement that measured fastest on two GPUs, with the same memory on each. A computer with one GPU starts from " +
           exampleFileName(ExampleFor::OneGpu) + ", which has every field on GPU 0.";
}

/// @return The comment at the top of the example file for `machine`: its title, which computer it is for, and how to read it.
std::string exampleHeader(ExampleFor machine) {
    const std::string rule = "// " + std::string(96, '=') + "\n";
    const std::string comment = "// ";
    return rule + comment + exampleTitle(machine) + "\n" + rule + "//\n" + wrapText(exampleGpuParagraph(machine), 100, comment) + "//\n" +
           wrapText("This file gives every setting. Lines that begin with // are comments, and so is any entry whose name begins with an underscore, "
                    "which is a place for notes to yourself. Change what you want and leave the rest.\n\n"
                    "To check this file without running it, time a few steps of it, or find the largest grid that fits, set the first setting, "
                    "what_to_do_with_this_file, to \"check\", \"measure_speed\" or \"find_largest_grid\", run `cfdSolver <this file>`, and set it back to \"run\". "
                    "`cfdSolver --explain <word>` prints the full documentation of any setting.", 100, comment);
}

/// @return The lines that open the reference manual, which say how to read an entry.
std::string referenceIntroduction() {
    return "The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting\n"
           "marked required has none: the file must give it. \"Fortran\" says which variable or line of the original program a setting replaces. A setting\n"
           "with no text of its own is explained by its name and its Fortran line.\n\n";
}

/// @return The list of the sections, each linked to its place in the reference manual.
std::string referenceContents() {
    std::string contents = "### Contents\n\n";
    for (const SectionInfo& section : allSections())
        contents += "- [" + section.title + "](#section-" + section.path + ") (`" + section.path + "`)\n";
    return contents;
}

/// @return The bulleted facts of a setting: its type, its default, its Fortran origin, its cost and its choices.
std::string referenceFacts(const Setting& setting) {
    const std::string choices = choiceLines(setting, "  - ");
    return "- Type: " + typeDescription(setting) + "\n- Default: " + (setting.isRequired ? "none, required" : "`" + defaultDescription(setting) + "`") + "\n" +
           (setting.fortranOrigin.empty() ? "" : "- Fortran: " + setting.fortranOrigin + "\n") + (setting.cost.empty() ? "" : "- Cost: " + setting.cost + "\n") +
           (choices.empty() ? "" : "- Choices:\n" + choices);
}

/// @return The entry of a setting in the reference manual: its heading, its summary if it has one, its facts and its details if it has any.
std::string referenceEntry(const Setting& setting) {
    std::string entry = "\n#### `" + setting.path() + "`\n\n";
    if (!setting.summary.empty()) entry += "**" + setting.summary + "**\n\n";
    entry += referenceFacts(setting);
    if (!setting.details.empty()) entry += "\n" + setting.details + "\n";
    return entry;
}

/// @return The section of the reference manual for `section`: its heading, what it is for if its title does not say, and an entry for each of its settings.
std::string referenceSection(const SectionInfo& section) {
    std::string text = "\n<a id=\"section-" + section.path + "\"></a>\n### " + section.title + " (`" + section.path + "`)\n";
    if (!section.description.empty()) text += "\n" + section.description + "\n";
    for (const Setting* setting : settingsInSection(section.path)) text += referenceEntry(*setting);
    return text;
}

} // namespace

namespace {

/// @return The paragraphs of `text`, which an empty line separates, in order; the empty ones too.
std::vector<std::string> paragraphsOf(const std::string& text) {
    std::vector<std::string> paragraphs;
    size_t start = 0;
    for (size_t end = text.find("\n\n"); end != std::string::npos; end = text.find("\n\n", start)) {
        paragraphs.push_back(text.substr(start, end - start));
        start = end + 2;
    }
    paragraphs.push_back(text.substr(start));
    return paragraphs;
}

/// @return The lines of a paragraph that is shown as it is written, each after `indent`.
std::string preformattedBlock(const std::string& paragraph, const std::string& indent) {
    std::istringstream lines(paragraph);
    std::string row, block;
    while (std::getline(lines, row)) block += withoutTrailingSpaces(indent + row) + "\n";
    return block;
}

/// @brief Fills words into lines of at most `width` columns, each after `indent`.
class LineFiller {
public:
    /**
     * @param width The most columns that a line may have, its indent included.
     * @param indent What each line begins with.
     */
    LineFiller(size_t width, const std::string& indent) : width_(width), indent_(indent) {}

    /// @brief Adds `word` to the line that is being filled, or to a new line if it does not fit in the one.
    void take(const std::string& word) {
        if (!line_.empty() && indent_.size() + line_.size() + 1 + word.size() > width_) endLine();
        line_ += (line_.empty() ? "" : " ") + word;
    }

    /// @return The lines that the words made, each ended by a line break.
    std::string finished() {
        endLine();
        return block_;
    }

private:
    /// @brief Ends the line that is being filled, if it holds a word.
    void endLine() {
        if (!line_.empty()) block_ += withoutTrailingSpaces(indent_ + line_) + "\n";
        line_.clear();
    }

    size_t width_;       ///< The most columns of a line.
    std::string indent_; ///< What every line starts with.
    std::string line_;   ///< The line that is being filled.
    std::string block_;  ///< The lines that are done.
};

/// @return The words of a paragraph, filled into lines of at most `width` columns, each after `indent`.
std::string filledBlock(const std::string& paragraph, size_t width, const std::string& indent) {
    LineFiller filler(width, indent);
    std::istringstream words(paragraph);
    std::string word;
    while (words >> word) filler.take(word);
    return filler.finished();
}

/// @return The lines of a paragraph, each after `indent`: as they are written if it is an example, filled to `width` columns otherwise; nothing if it holds no word.
std::string blockOfParagraph(const std::string& paragraph, size_t width, const std::string& indent) {
    return isPreformatted(paragraph) ? preformattedBlock(paragraph, indent) : filledBlock(paragraph, width, indent);
}

} // namespace

std::string wrapText(const std::string& text, size_t width, const std::string& indent) {
    std::string wrapped;
    for (const std::string& paragraph : paragraphsOf(text)) {
        const std::string block = blockOfParagraph(paragraph, width, indent);
        if (!block.empty()) wrapped += (wrapped.empty() ? "" : withoutTrailingSpaces(indent) + "\n") + block;
    }
    return wrapped;
}

namespace {

/// @return A blank line and then `text` filled after four spaces; nothing if `text` is empty.
std::string paragraphAfterBlankLine(const std::string& text) { return text.empty() ? "" : "\n" + wrapText(text, 100, "    "); }

/// @return The lines that head the help of a setting: its path, its type, its default and the Fortran line that it replaces.
std::string settingFacts(const Setting& setting) {
    return setting.path() + "\n    Type:        " + typeDescription(setting) + "\n    Default:     " + defaultDescription(setting) + "\n" +
           (setting.fortranOrigin.empty() ? "" : wrapText("Fortran: " + setting.fortranOrigin, 100, "    "));
}

/// @return The paragraphs that explain a setting: its summary, the meaning of its choices, its details and its cost, each after a blank line; those that it has.
std::string settingExplanation(const Setting& setting) {
    const std::string choices = choiceLines(setting, "      ");
    return paragraphAfterBlankLine(setting.summary) + (choices.empty() ? "" : "\n" + choices) + paragraphAfterBlankLine(setting.details) +
           (setting.cost.empty() ? "" : paragraphAfterBlankLine("Cost: " + setting.cost));
}

/// @return A section of the list of settings: its path and title, then each setting with its summary, or the description of the section if it holds no setting.
std::string listedSection(const SectionInfo& section) {
    const std::vector<const Setting*> settings = settingsInSection(section.path);
    std::string text = "\n[" + section.path + "]  " + section.title + "\n";
    if (settings.empty()) text += wrapText(section.description, 100, "  ");
    for (const Setting* setting : settings) text += "  " + setting->name + "\n" + wrapText(setting->summary, 100, "      ");
    return text;
}

/// @return Whether the path, the Fortran variable or the summary of `setting` holds `wantedInLowerCase`, whatever the case there.
bool mentions(const Setting& setting, const std::string& wantedInLowerCase) {
    return lowerCase(setting.path() + " " + setting.fortranOrigin + " " + setting.summary).find(wantedInLowerCase) != std::string::npos;
}

/// @return The help of every setting that mentions `word`, with a blank line between; nothing if none does.
std::string helpOfSettingsMentioning(const std::string& word) {
    const std::string wanted = lowerCase(word);
    std::string help;
    for (const Setting& setting : allSettings())
        if (mentions(setting, wanted)) help += (help.empty() ? "" : "\n") + renderSettingHelp(setting);
    return help;
}

/// @return The name of each setting, or its whole path where the name is too short to be told from another.
std::vector<std::string> namesToSuggestFrom() {
    std::vector<std::string> names;
    for (const Setting& setting : allSettings()) names.push_back(setting.name.size() > 2 ? setting.name : setting.path());
    return names;
}

/// @return The sentence that says that no setting mentions `word`, with the names that come closest to it, and where to find them all.
std::string noSettingMentionsText(const std::string& word) {
    const std::vector<std::string> close = closestNames(word, namesToSuggestFrom());
    return "No setting mentions \"" + word + "\"." + (close.empty() ? "" : " Closest names: " + plain_text::joinedBy(close, " ") + ".") +
           "\nRun `cfdSolver --list-settings` to see them all.\n";
}

/// @return A section of the resolved settings: its path, then each of its settings with the value that `config` gives it; nothing if it holds none.
std::string resolvedSection(const SectionInfo& section, const SimulationConfig& config) {
    std::string lines;
    for (const Setting* setting : settingsInSection(section.path)) {
        const json value = setting->valueOf(config);
        lines += "  " + setting->name + " = " + (value.is_null() ? "null" : value.dump()) + "\n";
    }
    return lines.empty() ? "" : "\n[" + section.path + "]\n" + lines;
}

} // namespace

std::string renderSettingHelp(const Setting& setting) { return settingFacts(setting) + settingExplanation(setting); }

std::string renderSettingList() {
    std::string list;
    for (const SectionInfo& section : allSections()) list += listedSection(section);
    return list + "\nRun `cfdSolver --explain <word>` for the full documentation of every setting whose name, Fortran variable or summary contains the word.\n";
}

std::string renderSearch(const std::string& word) {
    const std::string help = helpOfSettingsMentioning(word);
    return help.empty() ? noSettingMentionsText(word) : help;
}

std::string renderExampleConfig(ExampleFor machine) { return exampleHeader(machine) + "{" + nodeText(buildTree(), 0, machine) + "}\n"; }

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
    std::string text;
    for (const SectionInfo& section : allSections()) text += resolvedSection(section, loaded.config);
    return text;
}

} // namespace config_schema
