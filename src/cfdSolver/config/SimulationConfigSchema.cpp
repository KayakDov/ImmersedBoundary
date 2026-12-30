/**
 * @file SimulationConfigSchema.cpp
 * @ingroup cfd_solver
 * @brief The table of settings: every name, range and piece of documentation the JSON file has.
 *
 * Adding a setting is one entry here and one member in SimulationConfig. The loader, the checks, the
 * help commands and the generated documents pick it up with no further code.
 */

#include "SimulationConfigSchema.h"

#include "AxisNames.h"
#include "PlainText.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace config_schema {

using nlohmann::json;

bool Range::contains(double value) const {
    if (lowest && (value < *lowest || (value == *lowest && !lowestIsAllowed))) return false;
    if (highest && (value > *highest || (value == *highest && !highestIsAllowed))) return false;
    return true;
}

namespace {

/// @return `value` as an end of a range, followed by "(not included)" where the range stops short of it.
std::string endOfRangeText(double value, bool isAllowed) { return plain_text::numberText(value) + (isAllowed ? "" : " (not included)"); }

} // namespace

std::string Range::describe() const {
    if (lowest && highest) return "from " + endOfRangeText(*lowest, lowestIsAllowed) + " to " + endOfRangeText(*highest, highestIsAllowed);
    if (lowest) return (lowestIsAllowed ? "at least " : "greater than ") + plain_text::numberText(*lowest);
    if (highest) return (highestIsAllowed ? "at most " : "less than ") + plain_text::numberText(*highest);
    return "";
}

std::string nameBeforeTheBrackets(const std::string& value) { return plain_text::trimmed(value.substr(0, value.find('('))); }

int runCountOf(const std::string& value) {
    if (value.find('(') == std::string::npos) return 1;
    const std::string count = plain_text::insideTheBrackets(plain_text::trimmed(value), nameBeforeTheBrackets(value) + "(8)");
    const std::optional<double> number = plain_text::numberOf(count.data(), count.data() + count.size());
    if (!number || *number < 1 || *number != std::floor(*number) || *number > (double)std::numeric_limits<int>::max())
        throw std::invalid_argument("the number of runs in the brackets, \"" + count + "\", must be a whole number of at least 1");
    return (int)*number;
}

namespace {

template<typename T>
struct IsOptional : std::false_type {};
template<typename T>
struct IsOptional<std::optional<T>> : std::true_type {};

/// @return The start that a JSON number or text gives: a number every cell takes, the random start that the text writes, or the name of the file that gives each cell its value.
StartingValue startingValueFrom(const json& value) {
    return value.is_string() ? StartingValue::fromText(value.get<std::string>()) : StartingValue(value.get<double>());
}

/// @return The JSON number or text that gives `start`.
json jsonOf(const StartingValue& start) { return start.isNumber() ? json(start.number()) : json(start.text()); }

/// @return The text of the range that the configuration holds for the setting at `path`, if it holds one, and otherwise `number`.
json rangeOrNumber(const SimulationConfig& config, const std::string& path, double number) {
    const ValueRange* range = config.sweep.find(path);
    return range ? json(range->text()) : json(number);
}

/// @return The type of the member that `Access`, a generic lambda that returns a member of a configuration, gives.
template<typename Access>
using MemberOf = std::decay_t<decltype(std::declval<Access>()(std::declval<SimulationConfig&>()))>;

/// @return The kind of a setting that is false or a number of type `Member`.
template<typename Member>
constexpr ValueKind kindOfNumberOrOff() {
    return std::is_integral_v<Member> ? ValueKind::WholeNumberOrOff : ValueKind::RealNumberOrOff;
}

/// @return The JSON kind a member of type `T` holds.
template<typename T>
constexpr ValueKind kindOfValue() {
    if constexpr (std::is_same_v<T, bool>) return ValueKind::Switch;
    else if constexpr (std::is_integral_v<T>) return ValueKind::WholeNumber;
    else if constexpr (std::is_floating_point_v<T>) return ValueKind::RealNumber;
    else if constexpr (std::is_same_v<T, std::string>) return ValueKind::Text;
    else if constexpr (std::is_same_v<T, std::vector<int>>) return ValueKind::WholeNumberList;
    else {
        static_assert(std::is_same_v<T, std::vector<double>>, "a setting must be a number, switch, text, list of numbers or whole numbers, or choice");
        return ValueKind::RealNumberList;
    }
}

/// @return The JSON kind of a member of type `Member`, which may be an optional of a type that has one.
template<typename Member>
constexpr ValueKind kindOfMember() {
    if constexpr (IsOptional<Member>::value) return kindOfValue<typename Member::value_type>();
    else return kindOfValue<Member>();
}

/// @brief Gives `member` the value that `value` holds; for an optional member, null empties it.
template<typename Member>
void assignFromJson(Member& member, const json& value) {
    if constexpr (IsOptional<Member>::value) {
        if (value.is_null()) member.reset();
        else member = value.get<typename Member::value_type>();
    } else {
        member = value.get<Member>();
    }
}

/// @return The JSON that `member` holds; an empty optional gives null.
template<typename Member>
json jsonFromMember(const Member& member) {
    if constexpr (IsOptional<Member>::value) return member ? json(*member) : json(nullptr);
    else return json(member);
}

/**
 * @param items The values to look through.
 * @param wanted The value to find.
 * @param whatIsWrong The message of the error that is thrown when `wanted` is not among `items`.
 * @return The position of `wanted` among `items`.
 * @throws std::logic_error if it is not there.
 */
template<typename Item>
size_t positionIn(const std::vector<Item>& items, const Item& wanted, const std::string& whatIsWrong) {
    const auto found = std::find(items.begin(), items.end(), wanted);
    if (found == items.end()) throw std::logic_error(whatIsWrong);
    return (size_t)(found - items.begin());
}

/**
 * @brief Builds one Setting by chained calls, ending in bind() or bindChoice().
 */
class Entry {
public:
    /// @param section Dotted section path.
    /// @param name Long name.
    Entry(const std::string& section, const std::string& name) {
        setting_.section = section;
        setting_.name = name;
    }

    /// @brief Makes the setting required; `example` is what the example file shows for it.
    Entry& required(json example) {
        setting_.isRequired = true;
        setting_.exampleValue = std::move(example);
        exampleIsChosen_ = true;
        return *this;
    }

    /**
     * @brief Makes the example file show `value` instead of the default, because the default would not suit a first run.
     * @param value What the example shows.
     * @param reason One sentence on why; the example file prints it beside the setting when `value` is not the default.
     */
    Entry& exampleShows(json value, std::string reason) {
        setting_.exampleValue = std::move(value);
        setting_.exampleReason = std::move(reason);
        exampleIsChosen_ = true;
        return *this;
    }

    /**
     * @brief Makes the example file for a computer with one GPU show `value`, where the file for two GPUs shows the setting as it otherwise would.
     * @param value What the file for one GPU shows.
     * @param reason One sentence on why; that file prints it beside the setting when `value` is not the default.
     */
    Entry& exampleShowsOnOneGpu(json value, std::string reason) {
        setting_.exampleValueOnOneGpu = std::move(value);
        setting_.exampleReasonOnOneGpu = std::move(reason);
        return *this;
    }

    /// @brief Allows `value` and everything above it.
    Entry& atLeast(double value) {
        setting_.range.lowest = value;
        setting_.range.lowestIsAllowed = true;
        return *this;
    }

    /// @brief Allows everything above `value`, but not `value`.
    Entry& above(double value) {
        setting_.range.lowest = value;
        setting_.range.lowestIsAllowed = false;
        return *this;
    }

    /// @brief Allows `value` and everything below it.
    Entry& atMost(double value) {
        setting_.range.highest = value;
        setting_.range.highestIsAllowed = true;
        return *this;
    }

    /// @brief The original's variable and where Conv.dat or the source holds it.
    Entry& fortran(std::string text) {
        setting_.fortranOrigin = std::move(text);
        return *this;
    }

    /// @brief One sentence on what the setting does that its name and its Fortran origin do not say; left out when they say it all.
    Entry& summary(std::string text) {
        setting_.summary = std::move(text);
        return *this;
    }

    /// @brief What else a reader needs; paragraphs are separated by a blank line. Left out when there is nothing.
    Entry& details(std::string text) {
        setting_.details = std::move(text);
        return *this;
    }

    /// @brief What the setting costs in time or memory.
    Entry& cost(std::string text) {
        setting_.cost = std::move(text);
        return *this;
    }

    /// @brief Adds one legal value to a choice, with what choosing it does.
    Entry& option(std::string name, std::string meaning) {
        setting_.choices.push_back({std::move(name), std::move(meaning)});
        return *this;
    }

    /// @brief Adds one legal value to a choice whose name says what choosing it does, such as "dirichlet".
    Entry& plainOption(std::string name) {
        setting_.choices.push_back({std::move(name), ""});
        return *this;
    }

    /// @brief Adds one legal value to a choice that a number of runs may follow in brackets, as in run(8), with what choosing it does.
    Entry& optionWithRunCount(std::string name, std::string meaning) {
        setting_.choices.push_back({std::move(name), std::move(meaning), true});
        return *this;
    }

    /**
     * @brief Finishes a setting whose member is a number, switch, text, list of numbers, or an optional of one.
     * @param access Generic lambda `[](auto& config) -> auto& { return config.member; }`.
     * @return The setting.
     */
    template<typename Access>
    Setting bind(Access access) {
        using Member = std::decay_t<decltype(access(std::declval<SimulationConfig&>()))>;
        setting_.kind = kindOfMember<Member>();
        setting_.mayBeNull = IsOptional<Member>::value;
        setting_.assign = [access](SimulationConfig& config, const json& value) { assignFromJson(access(config), value); };
        setting_.valueOf = [access](const SimulationConfig& config) -> json { return jsonFromMember(access(config)); };
        return finish();
    }

    /**
     * @brief Finishes a setting whose member is a StartingValue: a number, the name of a file, or a random start.
     * @param access Generic lambda returning the member.
     * @return The setting.
     */
    template<typename Access>
    Setting bindStartingValue(Access access) {
        setting_.kind = ValueKind::StartingValue;
        setting_.assign = [access](SimulationConfig& config, const json& value) { access(config) = startingValueFrom(value); };
        setting_.valueOf = [access](const SimulationConfig& config) -> json { return jsonOf(access(config)); };
        return finish();
    }

    /**
     * @brief Finishes a setting whose member is a number that the file may give as a range, `range(start, stop, step)` in quotes, in place of the number. The member holds the number,
     * or the first number of the range, and the loader keeps the range in the configuration's sweep, which the setting reads back.
     * @param access Generic lambda returning the member.
     * @return The setting.
     */
    template<typename Access>
    Setting bindNumberOrRange(Access access) {
        setting_.kind = ValueKind::NumberOrRange;
        setting_.assign = [access](SimulationConfig& config, const json& value) { access(config) = value.get<double>(); };
        setting_.valueOf = [access, path = setting_.path()](const SimulationConfig& config) -> json { return rangeOrNumber(config, path, access(config)); };
        return finish();
    }

    /**
     * @brief Finishes a setting whose member is an enum.
     * @param access Generic lambda returning the member.
     * @param values The enum value of each option added, in the order added.
     * @return The setting.
     */
    template<typename Enum, typename Access>
    Setting bindChoice(Access access, std::vector<Enum> values) {
        setting_.kind = ValueKind::Choice;
        const std::vector<std::string> names = namesOfOptionsMatching(values.size());
        setting_.assign = [access, names, values](SimulationConfig& config, const json& value) {
            const std::string name = value.get<std::string>();
            access(config) = values[positionIn(names, name, "choice \"" + name + "\" is not in the table")];
        };
        setting_.valueOf = [access, names, values](const SimulationConfig& config) -> json {
            return json(names[positionIn(values, access(config), "the configuration holds a choice that is not in the table")]);
        };
        return finish();
    }

    /**
     * @brief Finishes a setting whose members are an enum and a number of runs: the setting is the name of an option, and an option that takes a count may be followed by it in brackets.
     * @param what Generic lambda returning the enum member.
     * @param runs Generic lambda returning the member that holds the number of runs, which a name with no count sets to 1.
     * @param values The enum value of each option added, in the order added.
     * @return The setting.
     */
    template<typename Enum, typename What, typename Runs>
    Setting bindChoiceWithRunCount(What what, Runs runs, std::vector<Enum> values) {
        setting_.kind = ValueKind::Choice;
        const std::vector<std::string> names = namesOfOptionsMatching(values.size());
        setting_.assign = [what, runs, names, values](SimulationConfig& config, const json& value) {
            const std::string text = value.get<std::string>();
            what(config) = values[positionIn(names, nameBeforeTheBrackets(text), "choice \"" + text + "\" is not in the table")];
            runs(config) = runCountOf(text);
        };
        setting_.valueOf = [what, runs, names, values, counted = optionsThatTakeARunCount()](const SimulationConfig& config) -> json {
            const size_t at = positionIn(values, what(config), "the configuration holds a choice that is not in the table");
            return json(names[at] + (counted[at] && runs(config) != 1 ? "(" + std::to_string(runs(config)) + ")" : ""));
        };
        return finish();
    }

    /**
     * @brief Finishes a setting that is false or a number, held in a configuration by a switch and the number that goes with it: false switches the thing off and leaves the number
     * as it was, and a number switches it on and is the number.
     * @param isOn Generic lambda returning the switch.
     * @param number Generic lambda returning the number.
     * @return The setting.
     */
    template<typename IsOn, typename Number>
    Setting bindNumberOrOff(IsOn isOn, Number number) {
        using Member = MemberOf<Number>;
        setting_.kind = kindOfNumberOrOff<Member>();
        setting_.assign = [isOn, number](SimulationConfig& config, const json& value) {
            isOn(config) = !value.is_boolean();
            if (!value.is_boolean()) number(config) = value.get<Member>();
        };
        setting_.valueOf = [isOn, number](const SimulationConfig& config) -> json { return isOn(config) ? json(number(config)) : json(false); };
        return finish();
    }

    /**
     * @brief Finishes a setting that is false or a number, held in a configuration by one number that stands for false when it has the value `whenOff`.
     * @param number Generic lambda returning the number.
     * @param whenOff What the number holds when the setting is false.
     * @return The setting.
     */
    template<typename Number>
    Setting bindNumberOrOffAs(Number number, MemberOf<Number> whenOff) {
        using Member = MemberOf<Number>;
        setting_.kind = kindOfNumberOrOff<Member>();
        setting_.assign = [number, whenOff](SimulationConfig& config, const json& value) { number(config) = value.is_boolean() ? whenOff : value.get<Member>(); };
        setting_.valueOf = [number, whenOff](const SimulationConfig& config) -> json { return number(config) == whenOff ? json(false) : json(number(config)); };
        return finish();
    }

    /**
     * @brief Finishes a setting that is a list of GPUs, or null, which a configuration holds as the GPUs of the runs that go at the same time and as the GPUs of the engines of one
     * measurement. The list is put with the runs; the loader moves it to the engines when the file asks for one measurement.
     * @param runs Generic lambda returning the optional list of the GPUs of the runs.
     * @param engines Generic lambda returning the optional list of the GPUs of the engines.
     * @return The setting.
     */
    template<typename Runs, typename Engines>
    Setting bindGpuList(Runs runs, Engines engines) {
        setting_.kind = ValueKind::WholeNumberList;
        setting_.mayBeNull = true;
        setting_.assign = [runs, engines](SimulationConfig& config, const json& value) {
            engines(config).reset();
            if (value.is_null()) runs(config).reset();
            else runs(config) = value.get<std::vector<int>>();
        };
        setting_.valueOf = [runs, engines](const SimulationConfig& config) -> json {
            if (runs(config)) return json(*runs(config));
            return engines(config) ? json(*engines(config)) : json(nullptr);
        };
        return finish();
    }

private:
    /// @return The name of each option added so far, in the order added.
    std::vector<std::string> optionNames() const {
        std::vector<std::string> names;
        for (const ChoiceOption& option : setting_.choices) names.push_back(option.name);
        return names;
    }

    /// @return The name of each option added so far, in the order added.
    /// @throws std::logic_error if `valueCount`, the number of values that the options are bound to, is not their number.
    std::vector<std::string> namesOfOptionsMatching(size_t valueCount) const {
        const std::vector<std::string> names = optionNames();
        if (names.size() != valueCount) throw std::logic_error("choice " + setting_.path() + " has options and values that differ in number");
        return names;
    }

    /// @return Whether each option added so far, in the order added, may be followed by a number of runs in brackets.
    std::vector<bool> optionsThatTakeARunCount() const {
        std::vector<bool> counted;
        for (const ChoiceOption& option : setting_.choices) counted.push_back(option.takesARunCount);
        return counted;
    }

    /// @return The setting, its example value filled in from the default if the setting did not choose one.
    Setting finish() {
        if (!exampleIsChosen_) setting_.exampleValue = setting_.valueOf(SimulationConfig{});
        return setting_;
    }

    Setting setting_;
    bool exampleIsChosen_ = false; ///< Whether `required` or `exampleShows` set the example value.
};

/// @return What the summary of every starting value says, after the field it starts, of the forms that the value takes.
std::string startingValueForms() {
    return ": a number that every cell takes, the name of a text file that gives every cell its own value, or \"uniform(low, high)\" or "
           "\"gaussian(mean, standard_deviation)\", which give every cell a value of its own, drawn at random with initial.random_seed.";
}

/// @return What every starting value costs.
std::string startingValueCost() {
    return "A number costs nothing. A file is read twice, to check it when the configuration is loaded and at the start of the run; a file that several settings name "
           "is read once for each. Random values are drawn once, at the start of the run, on one core of the host. Host memory for a file or random values: the field's "
           "values, in the run's precision, until they are copied to the GPU.";
}

/**
 * @param section Dotted path of the section that holds the setting.
 * @param name The setting's long name.
 * @param what The field the setting starts, in a few words, such as "The pressure".
 * @param fortran The original's variable and where it sits.
 * @return The entry of a starting value, which is a number that every cell takes, the name of a file that gives each cell its value, or a random start.
 */
Entry startingValue(const std::string& section, const std::string& name, const std::string& what, const std::string& fortran) {
    Entry entry(section, name);
    entry.summary(what + startingValueForms()).cost(startingValueCost()).fortran(fortran);
    return entry;
}

/// @return The documentation of the temperature deviation, which is also where the form of a file of starting values is described once for every field.
std::string temperatureDetails() {
    return "The temperature is the deviation from the conduction profile 1 - x/aspect_ratio, with x the position of the cell centre, as the original's Tmpr is: to "
           "start from a temperature T, give T - (1 - x/aspect_ratio) at each cell.\n\n"
           "A file for the temperature deviation holds that field's values and nothing else: one value for each cell inside the walls, separated by spaces, tabs, commas "
           "or line ends. The first value is the cell next to the origin, and x runs fastest, then y, then z, as the original's arrays do. A # begins a comment that runs "
           "to the end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06. The files of the other fields have the same form.\n\n"
           "With Nx, Ny and Nz the grid_length.x, grid_length.y and grid_length.z of this run, the temperature deviation and the pressure have a value at the centre of each "
           "of (Nx+1) x (Ny+1) x (Nz+1) cells. A velocity component has one value fewer along its own axis, because it lives on the faces between the cells: the x velocity "
           "has Nx x (Ny+1) x (Nz+1) values, the y velocity (Nx+1) x Ny x (Nz+1), and the z velocity (Nx+1) x (Ny+1) x Nz. Number the grid lines along an axis from 0 at the "
           "wall where the axis begins, as the file of mesh.read_grid_line_positions_from_this_file does: then the k-th value along an axis, counting from 1, lies at the "
           "centre of the cell between grid lines k-1 and k, except for a velocity component along its own axis, whose k-th value lies on grid line k. The mesh tables that "
           "Conv.out holds (output.print_mesh_tables_to_conv_out) give the positions. The wall layers of the original's arrays are not in the file; the velocity on the "
           "faces at the walls is zero.\n\n"
           "A file may also hold several fields, each in a section that begins with the field's name: temperature_deviation, x_velocity, y_velocity, z_velocity or "
           "pressure, in any case of letters. The original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity.x, velocity.y and "
           "velocity.z. A setting that names such a file takes its own field's section, so one file can serve several settings; a setting whose field has no section in it "
           "is an error. The sections come in any order, each at most once.\n\n"
           "The program reads each file when it loads the configuration, so \"check_settings\" (program.what_to_do_with_this_file) reports a word that is neither a number nor a "
           "field's name, a value that is not a finite number, a field that is given twice, and a field with too many or too few values, naming the number that the grid "
           "needs and the line the trouble is on. In single precision (numerics.floating_point_precision) the values are rounded to 32 bits as they are read, and a number "
           "too large for 32 bits is refused.\n\n"
           "Example of a file, on a grid of 2 x 1 x 1 intervals, which is smaller than the program accepts and used only to keep the example short. The file for the "
           "temperature deviation has 3 x 2 x 2 = 12 values:\n\n"
           "    # the temperature deviation, with x running fastest\n"
           "    0.001 0.002 0.003   # y = 1, z = 1\n"
           "    0.004 0.005 0.006   # y = 2, z = 1\n"
           "    0.007 0.008 0.009   # y = 1, z = 2\n"
           "    0.010 0.011 0.012   # y = 2, z = 2\n\n"
           "The file is named in the configuration, in place of a number:\n\n"
           "    \"initial\": {\n"
           "        \"temperature_deviation\": \"start_temperature.txt\",\n"
           "        \"pressure\": 1e-06,\n"
           "        \"velocity\": { \"x\": 1e-05, \"y\": 1e-06, \"z\": 1e-06 }\n"
           "    }\n\n"
           "More examples, each explained line by line, are in `docs/cfdSolver/exampleStartingValues`.";
}

/// @return The documentation of the random seed, which is also where the random starts are described once for every field.
std::string randomSeedDetails() {
    return "A starting value written \"uniform(low, high)\" or \"gaussian(mean, standard_deviation)\" gives every cell a value of its own, drawn at random and independently "
           "of the other cells. A uniform value is as likely to be anywhere from low to high as anywhere else, and low may equal high. A gaussian value follows the bell "
           "curve around the mean, about two thirds of the values lying within one standard_deviation of it, and standard_deviation may be 0. The numbers may be written as "
           "they are in a file of values, such as 1.0D-06, and neither spaces nor the case of the letters matter. A file whose name begins with uniform( or gaussian( cannot "
           "be named by a starting value.\n\n"
           "The values are drawn so that a run can be repeated, which is why this setting has no default: it must be a whole number whenever a starting value is random, and "
           "is ignored when none is. The same seed, grid and settings give the same values in every run of the same build of the program, however the fields are placed on "
           "the GPUs, and another seed gives other values, which is how to start one flow from several different starts: run(n) in program.what_to_do_with_this_file does it in one go, "
           "run number i drawing with this seed plus i - 1. Each field draws from a stream of its own, so two fields given the same distribution do not get the same values. The values are drawn on the host before any of them goes to a GPU, in the precision of the run, "
           "and a different compiler or math library can change their last digits.\n\n"
           "Example, which starts the temperature deviation from a bell curve around 0 and the pressure from values anywhere between -1e-06 and 1e-06, each cell with its "
           "own value, and every cell of each velocity component from the number given for it:\n\n"
           "    \"initial\": {\n"
           "        \"temperature_deviation\": \"gaussian(0, 1e-05)\",\n"
           "        \"pressure\": \"uniform(-1e-06, 1e-06)\",\n"
           "        \"velocity\": { \"x\": 1e-05, \"y\": 1e-06, \"z\": 1e-06 },\n"
           "        \"random_seed\": 12345\n"
           "    }\n\n"
           "A run that resumes from a restart file takes every field from it, so it cannot have a random start either.";
}

/// @return The documentation of what to do with the file, which is also where the number of runs and the seeds of the runs are described.
std::string whatToDoDetails() {
    return "A number in brackets after \"run\" or \"check_settings\" is the number of runs: run(8) makes eight runs at each point of the sweep over the constants of the "
           "physics (a file whose physics settings are all numbers has one point, and so eight runs in all), each in a folder of its own, output_<i>, with a copy of this file. They "
           "go one after the other, or at the same time on several GPUs (program.use_gpus). If the file gives the settings of lyapunov_exponents, run(8) measures the Lyapunov "
           "exponents eight times at each point instead, prints the exponents and the dimension of each run, and then their mean and deviation over the runs of each point, the "
           "deviation dividing by the number of runs. \"run\" alone is run(1). \"check_settings(8)\" does not make the runs, but reports what eight runs need and how "
           "long they take; \"check_settings\" alone reports one run. \"find_largest_grid\" takes no number.\n\n"
           "The runs differ in the values that the starting values of the initial section draw at random: run number i at a point draws with the seed initial.random_seed + i - 1, so "
           "the first run draws with the seed itself, every point draws the same starts, and a file that makes one run does what it always did. The seed of the last run, "
           "initial.random_seed + the number of runs - 1, must not exceed 2147483647. Conv.out of each run says which run it is and which seed it drew with, and giving that seed as "
           "initial.random_seed, with \"run\" alone, repeats that run alone.\n\n"
           "If no starting value is random, every run starts from the same state, and the program says so. initial.random_seed may then be left out, as it may when only one run "
           "is made; it is needed only when a starting value is random.\n\n"
           "Example, which makes ten runs from ten different random starts of the temperature deviation, with the seeds 100 to 109:\n\n"
           "    \"program\": { \"what_to_do_with_this_file\": \"run(10)\" },\n"
           "    \"initial\": { \"temperature_deviation\": \"gaussian(0, 1e-05)\", \"random_seed\": 100 }";
}

/// @return The setting of the seed that the random starting values are drawn from.
Setting randomSeed() {
    return Entry("initial", "random_seed").atLeast(0)
        .summary("The seed of the starting values that are drawn at random; needed only when one of them is.")
        .details(randomSeedDetails())
        .fortran("None.")
        .bind([](auto& config) -> auto& { return config.initialRandomSeed; });
}


/// @return The documentation of the list of GPUs that the program uses.
std::string useGpusDetails() {
    return "Null makes one run at a time, with the fields where the gpu settings put them. A list such as [0, 1] makes the program use each GPU that it names, and what each does "
           "depends on what the file asks for. While the list is given, the gpu settings that place fields are not used and the file may not give them: every GPU that is used holds "
           "a complete solver, with every field on it.\n\n"
           "With several runs (run(8), or a range in the physics section), each GPU makes one run at a time, and takes the next run that has not begun when it has finished one, "
           "so the GPUs are all busy until the runs run out; the runs begin in the order of their numbers. Each run is the run that it would be one after the other, with the same "
           "constants and the same seed, so the results do not depend on how many GPUs there are. The terminal prints the report of a measurement of the Lyapunov exponents when its "
           "run ends, so the reports are not in the order of the runs, and each says which run it is; the table after the last run is in the order of the runs. With \"run\", the "
           "lines that the runs print while they go are mixed, and the Conv.out of each run holds its own; the folders output_<i> follow the numbers of the runs, so run 7 is in the "
           "folder numbered 7 more than the largest that was there before, whichever run began first, and the list that ends the output says which run is in which.\n\n"
           "With one measurement of the Lyapunov exponents (the lyapunov_exponents settings given, and one run), each GPU holds an engine, and the engines take the paths of the "
           "measurement between them. A measurement follows number_of_exponents_to_find + 1 paths: the flow, and a perturbed copy of it for each exponent. The engines take them in "
           "turn, so that none has more than one path more than another, and step them at the same time, each on a thread of its own. At the end of every interval the paths are "
           "gathered on the first GPU of the list, made orthonormal again, and sent back; that takes little beside the steps of an interval. The warm-up is one path, and the first "
           "engine takes it alone. The measurement is quickest when number_of_exponents_to_find + 1 is a multiple of the number of GPUs: with two GPUs, an odd number of exponents. "
           "A list with more GPUs than paths is refused, because an engine without a path does nothing and holds a solver's memory.\n\n"
           "A GPU may be listed twice, which puts two solvers on it. That is for trying this setting on a computer with one GPU, and it is no quicker than one at a time unless the "
           "grid is too small to keep the GPU busy. With several runs, more GPUs than runs are listed for nothing: a GPU without a run does nothing. A list is refused for one run "
           "that is not a measurement of the Lyapunov exponents, where it would do nothing.";
}

/// @return The setting of which GPUs the program uses.
Setting useGpus() {
    return Entry("program", "use_gpus").atLeast(0)
        .summary("The GPUs to use: for several runs, one run on each at the same time; for one measurement of the Lyapunov exponents, one engine on each. Null uses the GPUs that the gpu settings name.")
        .details(useGpusDetails())
        .cost("Every GPU that is used holds a whole solver, as a run on one GPU does, and for a measurement the states of the measurement (see "
              "lyapunov_exponents.number_of_exponents_to_find), so a GPU that is listed twice holds two. With several runs the time is that of the busiest GPU, which has as many runs "
              "as the runs divided between the GPUs, and which takes longer for each run if it is listed more than once. With one measurement the first GPU of the list also holds the "
              "states of the measurement, and each other GPU one state to step a path in.")
        .fortran("None.")
        .bindGpuList([](auto& config) -> auto& { return config.gpuOfEachRunAtTheSameTime; }, [](auto& config) -> auto& { return config.lyapunov.gpuOfEachEngine; });
}

/**
 * @param count How many values the file of the velocity component holds, as a formula in Nx, Ny and Nz.
 * @param where Where along the axes the values sit, in words.
 * @return The documentation of a velocity component.
 */
std::string velocityDetails(const std::string& count, const std::string& where) {
    return "A file gives " + count + " values, which sit " + where + ". The velocity need not be free of divergence: the pressure correction of every step makes it so, as "
           "with the original's constants. The form of a file is described under initial.temperature_deviation.";
}

/// @return The documentation of the physics section, which is where the notation of a range and the loops over several ranges are explained once for the three constants that take one.
std::string physicsDescription() {
    return "Grashof, Prandtl and Hartmann each take one number, or a range of numbers to run at. A range is written \"range(start, stop, step)\", in quotes. It begins at the "
           "start, adds the step to get the next number, and goes on adding the step until the next number would reach the stop; the stop itself is never used. So "
           "\"range(1, 10, 2)\" is 1, 3, 5, 7 and 9 (the next, 11, is past 10), \"range(0.5, 2, 0.5)\" is 0.5, 1 and 1.5, and \"range(5, 0, -2)\" is 5, 3 and 1, because a negative "
           "step counts down. All three numbers are needed, so write \"range(1, 10, 1)\" to count by one. Because the stop is never used, to end at 400 give a stop a little above it: "
           "\"range(100, 401, 100)\" is 100, 200, 300 and 400.\n\n"
           "A constant that is a range is looped over: the program makes its runs at each of its values. When more than one is a range, it makes them at every combination of the "
           "values, as nested loops. The first constant listed here, grashof, is the outermost loop and changes the slowest; the last, hartmann, is the innermost and changes at every "
           "point. With all three given as ranges it is a triple loop, and the number of points is the product of the three counts. For example, grashof \"range(1, 10, 2)\" (5 values), "
           "prandtl \"range(0.01, 0.04, 0.01)\" (3 values: 0.01, 0.02 and 0.03) and hartmann \"range(100, 400, 100)\" (3 values: 100, 200 and 300) make 5 x 3 x 3 = 45 points. "
           "They come in this order: grashof 1 with prandtl 0.01 and hartmann 100, then 200, then 300; then grashof 1 with prandtl 0.02 and hartmann 100, 200, 300; then prandtl "
           "0.03; then grashof 3 with the same nine; and so on to grashof 9. A constant that is one number has that number at every point. At each point the program makes "
           "the number of runs of program.what_to_do_with_this_file runs from different random starts, so a file makes that many times 45 runs in all, and the report of a measurement of the Lyapunov exponents "
           "gives the mean and the deviation over the runs at each point.\n\n"
           "The cavity's shape, aspect_ratio and width_ratio, is always one number, because the mesh, the history probes and the files of grid lines depend on it. Every number of "
           "a range must be one that the setting allows, and a range that has no number, such as \"range(5, 1, 2)\", is refused.";
}

/**
 * @param name The long name of a constant of the physics that may be a range, such as "hartmann".
 * @param example A range that the documentation shows for it.
 * @return The sentence that gives the example, with the numbers that the range counts out and the stop that it does not.
 */
std::string rangeExampleSentence(const std::string& name, const ValueRange& example) {
    return "For example, \"" + name + "\": \"" + example.text() + "\" runs at the values " + example.valuesText(8) + ", and not at the stop, " + plain_text::numberText(example.stop()) + ".";
}

/**
 * @param name The long name of a constant of the physics that may be a range.
 * @param example A range that the documentation shows for it.
 * @param own What the documentation of the constant says beside that it may be a range; empty if nothing.
 * @return The documentation of the constant.
 */
std::string flowNumberDetails(const std::string& name, const ValueRange& example, const std::string& own) {
    return (own.empty() ? "" : own + "\n\n") + "This constant may be a range, written \"range(start, stop, step)\" in quotes, in place of a number: the program then makes the runs at every "
           "value of the range, and at every combination of its values with those of the other constants that are ranges. The section on the physical problem explains the "
           "notation, with the loops that several ranges make. " + rangeExampleSentence(name, example);
}

/**
 * @param name The long name of one of the three constants of the flow: grashof, prandtl or hartmann.
 * @param example The number that the example files show.
 * @param rangeExample A range that the documentation shows for it.
 * @param own What the documentation of the constant says beside that it may be a range; empty if nothing.
 * @return The entry of the constant, with its summary and documentation, which a number or a range may be.
 */
Entry flowNumber(const std::string& name, double example, const ValueRange& rangeExample, const std::string& own) {
    Entry entry("physics", name);
    entry.required(example).summary("A number, or a range written \"range(start, stop, step)\" in quotes to run at many values.").details(flowNumberDetails(name, rangeExample, own));
    return entry;
}

/// @brief The sections, in presentation order. A section whose title says what it is for has no description.
std::vector<SectionInfo> buildSections() {
    return {
        {"program", "What the program does with this file", ""},
        {"grid_length", "Grid",
         "Each is the number of grid intervals along its axis. Nz = 1, the original's quasi-two-dimensional run, is not supported. Only the memory "
         "of the GPUs limits the grid, not limits fixed when compiling like the original's Nxx = 200, Nyy = 1000 and Nzz = 200."},
        {"physics", "Physical problem", physicsDescription()},
        {"numerics", "Time stepping and stopping", ""},
        {"initial", "Values of a fresh start",
         "Each of the five fields that a run starts from, the temperature deviation, the pressure and the three velocity components, is given as a number, which every "
         "cell takes; as the name of a text file in quotes, which gives every cell its own value; or as \"uniform(low, high)\" or \"gaussian(mean, standard_deviation)\" in "
         "quotes, which draws every cell's value at random. They are used only by a run that starts fresh. A run that resumes takes every field from its restart file, so "
         "it ignores them and cannot also name a file or draw values here. Both time levels that the second-order scheme keeps start from the same values, and the clock "
         "starts at 0. The form of a file is described under initial.temperature_deviation, and the files in `docs/cfdSolver/exampleStartingValues` are examples, explained "
         "line by line. Random starts and their seed are described under initial.random_seed."},
        {"initial.velocity", "Velocity of a fresh start", ""},
        {"temperature", "Temperature equation", ""},
        {"temperature_boundary", "Temperature at the walls",
         "The original gives one value per axis, EVD_BCx, EVD_BCy or EVD_BCz, to both walls of the axis."},
        {"electric_potential_boundary", "Electric potential at the walls",
         "The original gives one value per axis, EVD_Pot_X, EVD_Pot_Y or EVD_Pot_Z, to both walls of the axis."},
        {"mesh", "Mesh spacing", ""},
        {"mesh_tanh_clustering_strength_per_axis", "Mesh: tanh clustering strength of one axis", ""},
        {"mesh_sine_distortion_amplitude", "Mesh: sine law amplitude", ""},
        {"mesh_sine_distortion_number_of_waves", "Mesh: sine law waves", ""},
        {"time_averaging", "Time averages and Fourier modes", ""},
        {"diagnostics", "Checks and diagnostics", "None of them changes the solution."},
        {"history_probe_position", "History probe",
         "The probe is the grid cell whose centre is nearest the position, not counting the cells at the walls. Positions are in the units of the "
         "cavity: 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. A null position is the middle cell, number (N+2)/2 "
         "of the grid along that axis, where the original puts the probe along y and z.\n\n"
         "The temperature is read at the centre of the cell and the z velocity at the face above it, as the original reads both with the one "
         "index. The top cell has no face above it, so a probe whose nearest cell is the top one reads the z velocity of the face below it."},
        {"history_probe_extra_positions", "Extra history probes",
         "Entry k of the lists x, y and z is the position of extra probe k, which writes History_extra_k.dat in the form of History.dat. The lists "
         "that are not empty must be equally long. An empty list puts every extra probe at the middle cell along its axis; unlike "
         "history_probe_position, an extra probe has no x = 0.05."},
        {"restart", "Restart and checkpoints", ""},
        {"output", "Output files", ""},
        {"gpu", "GPU placement",
         "Fields on different GPUs are solved at the same time. A GPU that the computer lacks stops the run before it starts.\n\n"
         "The placement that measured fastest on two GPUs gives each GPU two fields solved by the Thomas algorithm and one by "
         "eigendecomposition, which also gives them the same memory. At 448 x 448 x 448 in double precision, one run of each, it took 2.90 s "
         "per step, against 3.20 s for temperature, velocity.x and pressure on GPU 0 with the rest on GPU 1, 3.47 s on one GPU, and about "
         "4.1 s for {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure} in either order: avoid that "
         "split. "
         "`bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on your machine, and program.what_to_do_with_this_file set to "
         "\"check_settings\" times any one. At small grids a run that fits on one GPU is faster there (the split took 1.07 to 1.10 times as long "
         "at 100 x 100 x 100): split only a large grid or one that does not fit."},
        {"gpu.temperature", "GPU: temperature", ""},
        {"gpu.velocity", "GPU: velocity", ""},
        {"gpu.velocity.x", "GPU: x velocity", ""},
        {"gpu.velocity.y", "GPU: y velocity", ""},
        {"gpu.velocity.z", "GPU: z velocity", ""},
        {"gpu.pressure", "GPU: pressure", ""},
        {"gpu.electric_potential", "GPU: electric potential", ""},
        {"lyapunov_exponents", "Lyapunov exponents and the attractor dimension",
         "A file that gives number_of_exponents_to_find, time_steps_per_interval, perturbation_length and warm_up_time_steps_before_measuring, and not null, "
         "measures the Lyapunov exponents of the flow that the rest of the file describes: \"run\" makes the measurement in place of a run, and \"check_settings\" says what the measurement "
         "needs and how long it takes. A file that leaves those four null, as they are, does not measure anything, and one that gives some "
         "and not all of them is refused. program.use_gpus says where to measure and may stay null. A solver of the measurement needs every field on one GPU: the gpu settings "
         "put them there, or program.use_gpus puts a complete solver on each of several GPUs. A measurement writes no file of a run and prints nothing while it goes, so a file that measures "
         "may not switch on any setting that writes or prints: leave those out, or give them as false. The one setting of output that a measurement uses is "
         "write_lyapunov_progress_every_this_many_intervals, which has it write a file of its progress that can be read while it goes. "
         "The program steps the flow, from its restart file if restart.resume_from_this_restart_file names one, "
         "together with one perturbed copy of it for each exponent. After every interval the perturbations are made orthonormal again, and an exponent is the average growth "
         "rate of its perturbation, per unit of simulated time. The Kaplan-Yorke dimension is found from the exponents in decreasing order; if their sum is not negative it is "
         "only a lower bound, printed with >=, and more exponents are needed. How long a measurement is, is numerics.total_time: the simulated time of all its intervals together, after the start-up and "
         "the warm-up, which must be a whole number of intervals of time_steps_per_interval steps each. A measurement takes (number_of_exponents_to_find + 1) * those intervals * "
         "time_steps_per_interval steps of the solver at most, fewer if its estimates settle first, and the warm-up steps, and prints nothing until it is done, unless a progress file is asked for. Each of those four settings is null until the file gives it, because how "
         "long a measurement must be, and how small its perturbations, depend on the flow, and only the person who asks knows. The fifth, warm_up_time_steps_taken_in_single_precision, asks for nothing: "
         "it is false unless the file gives a number, and then the warm-up takes that many of its first steps in single precision. The last two, compare_estimates_every_this_many_intervals and "
         "number_of_estimates_compared, ask for nothing either: they are false unless the file gives both, and a number in numerics.stop_early_when_largest_residual_is_below, which a measurement "
         "reads as how little its latest estimates may differ by; then the measurement compares them, ends once they have settled, and flags in its report the exponents that have not."},
    };
}

/// @return The setting of how many of the largest Lyapunov exponents a measurement finds.
Setting numberOfExponentsToFind() {
    return Entry("lyapunov_exponents", "number_of_exponents_to_find").atLeast(1)
        .summary("How many of the largest exponents to find.")
        .details("Each exponent needs a perturbed copy of the flow beside the flow itself. The Kaplan-Yorke dimension is found only if the exponents add up to a "
                 "negative number; with too few of them the report gives a lower bound, and says to ask for more.")
        .cost("A state is the nine arrays of a checkpoint (the current level of the temperature and the three velocities, the pressure, and the old level of the "
              "four): about 31 million numbers on a 150 x 150 x 150 grid, 247 MB in double precision. A measurement keeps two states, and two more for each exponent, on "
              "the GPU beside the solver's own memory: 1.5 GB for two exponents on that grid.")
        .fortran("None.")
        .bind([](auto& config) -> auto& { return config.lyapunov.numExponents; });
}

/// @return The setting of how many time steps one interval takes.
Setting timeStepsPerInterval() {
    return Entry("lyapunov_exponents", "time_steps_per_interval").atLeast(1)
        .summary("Time steps of numerics.time_step_size in one interval.")
        .details("An exponent is the average, over the intervals, of the growth rate of its perturbation, per unit of simulated time. The time that the exponents are averaged over is at most "
                 "numerics.total_time, which is a whole number of intervals of this many steps of numerics.time_step_size each. The perturbations are made orthonormal again at the end of each interval, "
                 "so an interval should be short enough that they are still small when it ends. Use many intervals: the exponents of a run of a few, such as a first check that the program runs, "
                 "are not to be read. The first interval carries a one-time transient, because the part of the random perturbation that is not divergence free is projected away by the first "
                 "step. Exponents that come out of decreasing order have not settled, and the report says so.")
        .fortran("None.")
        .bind([](auto& config) -> auto& { return config.lyapunov.stepsPerInterval; });
}

/// @return The setting of how long each perturbation is.
Setting perturbationLength() {
    return Entry("lyapunov_exponents", "perturbation_length").above(0)
        .summary("The length of each perturbation in the Euclidean norm over every number of the state.")
        .details("About 1e-6 in double precision. A perturbation much smaller is lost in the rounding of the state, and one much larger is no longer small beside the "
                 "variation of the flow, so that what grows is not what the linearised flow grows. The length is over every number of the state, about 31 million on a 150 x 150 x 150 grid, "
                 "so 1e-6 is about 2e-10 for each number, which a number in single precision (numerics.floating_point_precision) cannot hold. In single precision the length must be far "
                 "larger, and a length is found by measuring a few intervals at several and taking one where the exponents stop changing.")
        .fortran("None.")
        .bind([](auto& config) -> auto& { return config.lyapunov.epsilon; });
}

/// @return The setting of how many steps the flow takes before the measurement starts.
Setting warmUpTimeSteps() {
    return Entry("lyapunov_exponents", "warm_up_time_steps_before_measuring").atLeast(0)
        .summary("Steps that the unperturbed flow takes first, which are not measured.")
        .details("The exponents are those of the part of the flow that the measurement reaches, so a flow that does not start on its attractor needs a long warm-up, or "
                 "a restart file from the end of an earlier run (restart.resume_from_this_restart_file). 0 is allowed, for a flow that starts where the exponents are wanted.")
        .fortran("None.")
        .bind([](auto& config) -> auto& { return config.lyapunov.warmupSteps; });
}


/// @return The setting of how many of the warm-up steps are taken in single precision.
Setting warmUpTimeStepsTakenInSinglePrecision() {
    return Entry("lyapunov_exponents", "warm_up_time_steps_taken_in_single_precision").atLeast(1)
        .summary("Of the warm-up steps, how many are taken first in single precision, which is faster; false takes every step in the precision of the run.")
        .details("The warm-up is most of a long measurement. Its first this many steps are taken in single precision, which a GPU takes a good deal faster where its double precision is slow; "
                 "the flow is then converted to double precision, the rest of the warm-up is taken in double precision, and so is the measurement, whose perturbations are too small for "
                 "single precision (see perturbation_length).\n\n"
                 "A flow in single precision rounds differently and follows a path of its own, and it may settle on an attractor that is a little different. The steps that are left of the "
                 "warm-up, warm_up_time_steps_before_measuring less this number, are what bring the flow onto the attractor of the double precision flow, so leave enough of them, and "
                 "before relying on this setting compare a short measurement on a coarse grid with and without it.\n\n"
                 "It may not be more than warm_up_time_steps_before_measuring, numerics.floating_point_precision must be double, and the file must give the other settings of "
                 "lyapunov_exponents, since only a measurement has a warm-up. The progress file counts the steps of both precisions.")
        .cost("A step in single precision takes less than a step in double precision, and \"check_settings\" times both and adds them up. The solver in single precision is built, and gone, before the "
              "solver of the measurement is built, so the GPUs hold no more than they do without this setting. The flow goes through the computer's memory between the two, which takes seconds.")
        .fortran("None.")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.lyapunov.singlePrecisionWarmupSteps; }, 0);
}

/// @return The text that the settings that compare estimates end their details with: that they are given together with the residual setting, and what a file that gives none does.
std::string settlingDetailsEnding() {
    return "Give numerics.stop_early_when_largest_residual_is_below, which a measurement reads as how little the estimates may differ by, and the two settings that say how to compare them, "
           "compare_estimates_every_this_many_intervals and number_of_estimates_compared, or none of them. A file that gives none takes every interval of numerics.total_time, and cannot say which "
           "of its exponents have settled, beyond a note when they are out of decreasing order.";
}

/// @return The setting of how many intervals lie between the estimates that are compared.
Setting compareEstimatesEveryThisManyIntervals() {
    return Entry("lyapunov_exponents", "compare_estimates_every_this_many_intervals").atLeast(1)
        .summary("The intervals between the estimates that are kept and compared for settling; false looks at none.")
        .details("The first estimate is kept after this many intervals, the next after as many again, and so on, and the latest number_of_estimates_compared of them are compared. The "
                 "measurement cannot end before this times number_of_estimates_compared intervals, so numerics.total_time must hold at least that many, and the stretch of the run that the "
                 "compared estimates span is this times one less than number_of_estimates_compared.\n\n" + settlingDetailsEnding())
        .cost("An estimate is read from the GPUs after this many intervals, which makes the program wait for them; it should not be 1 for intervals of few steps.")
        .fortran("None.")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.lyapunov.settleEveryIntervals; }, 0);
}

/// @return The setting of how many of the latest estimates are compared.
Setting numberOfEstimatesCompared() {
    return Entry("lyapunov_exponents", "number_of_estimates_compared").atLeast(2)
        .summary("How many of the latest estimates are compared for settling; false looks at none.")
        .details("The latest this many of the estimates that compare_estimates_every_this_many_intervals keeps are compared, and the oldest is dropped when another is kept. More of them "
                 "make a stricter test, since every one of them must lie within numerics.stop_early_when_largest_residual_is_below of the others, and a longer stretch of the run.\n\n" +
                 settlingDetailsEnding())
        .cost("Nothing: the estimates are a few numbers each.")
        .fortran("None.")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.lyapunov.settleEstimatesCompared; }, 0);
}

/**
 * @brief Adds the settings of lyapunov_exponents: what a file that gives them measures in place of running. Each of the first four is null until the file gives it; the others are false.
 */
void addLyapunovSettings(std::vector<Setting>& settings) {
    settings.insert(settings.end(), {numberOfExponentsToFind(), timeStepsPerInterval(), perturbationLength(), warmUpTimeSteps(), warmUpTimeStepsTakenInSinglePrecision(),
                                     compareEstimatesEveryThisManyIntervals(), numberOfEstimatesCompared()});
}

/**
 * @brief Adds gpu.how_gpus_share_fields, which says whether a field is read across GPUs directly or through a copy.
 */
void addFieldSharingSetting(std::vector<Setting>& settings) {
    settings.push_back(
        Entry("gpu", "how_gpus_share_fields")
            .option("automatic", "Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.")
            .option("direct", "Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.")
            .option("copy", "Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.")
            .exampleShows("automatic", "The solver finds out what the machine allows.")
            .details("Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory (GeForce cards "
                     "often cannot, and some motherboards' chipsets do not allow it): `nvidia-smi topo -p2p r` shows OK between two GPUs that can "
                     "and something else, such as CNS (chipset not supported), between two that cannot.\n\n"
                     "With \"copy\", and with \"automatic\" on such a machine, each field a GPU needs is copied into that GPU's own memory just "
                     "before it is read and dropped when the step no longer needs it; the results are the same either way. The copies cost GPU "
                     "memory, about three fields' worth on GPU 0 and two on GPU 1 in the default placement (\"check_settings\" counts it), and time, about "
                     "eight copies through the computer's memory in each step.")
            .fortran("None.")
            .bindChoice<FieldSharing>([](auto& config) -> auto& { return config.fieldSharing; },
                                      {FieldSharing::Automatic, FieldSharing::Direct, FieldSharing::Copy}));
}

/**
 * @param originalUsesThomas Whether the original solves the field with its Thomas routine. The fields it solves by full eigendecomposition, the
 * pressure and the electric potential, are determined only up to a constant.
 * @param fieldName The field as the documentation calls it.
 * @return What a reader needs to know about solving a field with the Thomas algorithm along y.
 */
std::string thomasDetails(bool originalUsesThomas, const std::string& fieldName) {
    const std::string axes = "Faster than the eigendecomposition, and the same to rounding error. The original's Thomas routine solves along x; here it solves along y.";
    if (originalUsesThomas) return axes;
    return axes + " The two ways choose different constants, so the " + fieldName + " written with the other setting differs by a uniform offset.";
}

/**
 * @brief Adds the two settings that place one field on a GPU.
 * @param settings The table being built.
 * @param section The field's section, such as "gpu.pressure".
 * @param fieldName The field as the documentation calls it.
 * @param fortranSolver What kind of equation the field's solve is.
 * @param originalUsesThomas Whether the original solves this field with its Thomas routine, which is then this setting's default.
 * @param originalCall The call in the original's source that solves this field.
 * @param device Access to the member that holds the GPU's index.
 * @param thomas Access to the member that holds the choice of algorithm.
 */
template<typename DeviceAccess, typename ThomasAccess>
void addGpuSettings(std::vector<Setting>& settings, const std::string& section, const std::string& fieldName, const std::string& fortranSolver,
                    bool originalUsesThomas, const std::string& originalCall, DeviceAccess device, ThomasAccess thomas) {
    settings.push_back(
        Entry(section, kFieldGpuSettingName)
            .atLeast(0)
            .exampleShowsOnOneGpu(0, "A computer with one GPU needs every field on GPU 0.")
            .summary("Numbered as nvidia-smi numbers them.")
            .fortran("None.")
            .bind(device));
    settings.push_back(
        Entry(section, "use_thomas_algorithm_instead_of_eigendecomposition_along_y")
            .summary("Solve the " + fieldName + "'s " + fortranSolver + " with the Thomas algorithm along y.")
            .details(thomasDetails(originalUsesThomas, fieldName))
            .fortran(originalCall)
            .bind(thomas));
}

/// @return The setting `program.what_to_do_with_this_file`.
Setting whatToDoWithThisFile() {
    return Entry("program", "what_to_do_with_this_file")
        .summary("What to do with this file. A number in brackets after \"run\" or \"check_settings\" is the number of runs: run(8) makes eight.")
        .details(whatToDoDetails())
        .optionWithRunCount("run", "Runs the simulation that the file describes. A file that gives the settings of lyapunov_exponents measures the Lyapunov exponents of "
                                   "that flow instead, and writes a file only if output.write_lyapunov_progress_every_this_many_intervals asks for one.")
        .optionWithRunCount("check_settings", "Lists every setting's value and every mistake in the file at once. If the file has no mistake, it also says what the run, or the "
                                              "measurement of the Lyapunov exponents, will need (memory on each GPU and of the computer, disk space, time steps) beside what this "
                                              "computer has, and times a few steps here to say how long the whole of it will take; where it cannot time them, because this "
                                              "computer lacks a GPU that the file names or a GPU lacks the room, it says why. Runs nothing and writes nothing.")
        .option("find_largest_grid", "Says the largest grid that this computer's GPUs hold with this file's settings, in the proportions of "
                                     "grid_length.x, .y and .z and leaving a tenth of each GPU's memory free. Writes nothing.")
        .cost("\"check_settings\" takes no time to speak of for a file with a mistake or a computer that cannot time the run; otherwise it takes as long as a few steps and the "
              "setting up that every run does. A file that gives the settings of lyapunov_exponents takes, for \"run\", lyapunov_exponents.warm_up_time_steps_before_measuring steps "
              "of the solver, and then lyapunov_exponents.number_of_exponents_to_find + 1 times the intervals of numerics.total_time times "
              "lyapunov_exponents.time_steps_per_interval more, and prints nothing until they are done unless output.write_lyapunov_progress_every_this_many_intervals asks for a "
              "progress file; \"check_settings\" says how long that takes.")
        .fortran("None.")
        .bindChoiceWithRunCount<WhatToDo>([](auto& config) -> auto& { return config.whatToDo; }, [](auto& config) -> auto& { return config.numberOfRuns; },
                                          {WhatToDo::Run, WhatToDo::CheckSettings, WhatToDo::FindLargestGrid});
}

/// @return The setting `physics.divide_gravitational_scale_by_hartmann_number`.
Setting divideGravitationalScaleByHartmannNumber() {
    return Entry("physics", "divide_gravitational_scale_by_hartmann_number")
        .summary("Use g = 1/(Hartmann sqrt(Gr)) in place of 1/sqrt(Gr), as the original's commented-out line would.")
        .details("It applies wherever the original uses DGr: the Helmholtz shifts, the buoyancy coefficient Bu_Gr, the electromagnetic coefficient and "
                 "the stream function's scale. The time is then measured in a different unit, so a given time step and run duration cover a "
                 "different physical interval and the results change. Needs hartmann above 0.")
        .fortran("`DGr = DGr / Hartmann`, commented out at ConvMain_3D_Q2D.f90:76")
        .bind([](auto& config) -> auto& { return config.divideGravitationalScaleByHartmann; });
}

/// @return The setting `numerics.stop_early_when_largest_residual_is_below`.
Setting stopEarlyWhenLargestResidualIsBelow() {
    return Entry("numerics", "stop_early_when_largest_residual_is_below").above(0)
        .summary("A run ends once its largest residual is below this, and a measurement of the Lyapunov exponents once its latest estimates differ by less than this. false never stops early.")
        .details("The residuals of a run are the relative change of a field over a step: RNSx, RNSy and RNSz for the three velocity components and RTmpr for "
                 "the temperature. The run ends once the largest is below this value. false never stops early.\n\n"
                 "A measurement of the Lyapunov exponents has no residuals, and reads this as how little its estimates must differ by, in the units of the exponents, per unit of simulated time. "
                 "Every lyapunov_exponents.compare_estimates_every_this_many_intervals intervals it keeps the exponents that the intervals done give, and compares the latest "
                 "lyapunov_exponents.number_of_estimates_compared of them. It ends once, for every exponent, the largest of those estimates less the smallest is below this value; numerics.total_time is then "
                 "the most that it takes. The report says how many intervals it took and by how much the latest estimates of each exponent differ, and flags every exponent whose estimates differ by this "
                 "much or more as not settled, and the Kaplan-Yorke dimension, which is found from them.\n\n"
                 "An estimate is an average over the intervals done, which changes by less and less as intervals are added whether or not it has reached its value, and a flow that stays in "
                 "one part of its attractor for a long time looks settled for as long as that lasts. The estimates that are compared should therefore span a good part of the run: for a flow "
                 "whose growth rates vary without a memory, the error of the last estimate is larger than the spread of the latest ones by about the square root of the intervals done over "
                 "the intervals that they span. The tolerance should also be well below the differences that the runs are meant to tell apart. In single precision each estimate carries a "
                 "rounding noise of about 5e-8 times the intervals of numerics.total_time over the square root of the intervals done, so keep the tolerance well above that.\n\n"
                 "A measurement is given this and the two settings of lyapunov_exponents that say how to compare estimates, or none of them: with none it takes every interval of numerics.total_time. "
                 "A file that measures and does not give this takes it as false. A file that does not measure takes it as the residual of a run, and may not give the two settings that compare estimates.")
        .cost("A run: five reductions over the fields, and the copy of their results to the host, at every step while this is a number. With false they "
              "are made only at the steps that print a progress report. A measurement: each estimate is read from the GPUs, which makes the program wait for them, every "
              "compare_estimates_every_this_many_intervals intervals: a read of a few numbers, which costs nothing beside intervals of hundreds of steps.")
        .fortran("EpsCnv, Conv.dat")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.epsConvergence; }, 0.0);
}

/// @return The text that both start-up settings end their details with: what a start-up is not counted in, and when there is none.
std::string startUpDetailsEnding() {
    return "Neither numerics.total_time nor the warm-up of a measurement of the Lyapunov exponents counts the start-up, and the clock of the run goes on from its end. A run that resumes from "
           "a restart file takes no start-up, since the flow it resumes has settled. Give both start-up settings, or neither.";
}

/// @return The setting `numerics.start_up_time_step_size`.
Setting startUpTimeStepSize() {
    return Entry("numerics", "start_up_time_step_size").above(0)
        .summary("The time step of the start-up, the first stretch of a fresh run, which is smaller than time_step_size; false takes no start-up.")
        .details("A flow that starts from rest, and above all one that starts from random values, bursts within its first few time units to a speed far above that of the settled flow. The scheme "
                 "takes the convection explicitly, so it is stable only for a time step below a limit that falls as the speed rises and as the thinnest cell narrows. A time step that suits the settled "
                 "flow can therefore blow up in the first burst, and every number becomes NaN. The start-up takes the first start_up_total_time of simulated time at this smaller step; the run "
                 "then goes on at time_step_size.\n\n" + startUpDetailsEnding() + " It must be smaller than time_step_size.")
        .cost("The start-up's steps are extra: start_up_total_time divided by this value. A run writes them into a folder of its own, start_up, inside the run's folder, and resumes from the checkpoint "
              "that it leaves, which takes seconds. \"check_settings\" counts the steps of the start-up and times them.")
        .fortran("None.")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.startUpTimeStep; }, 0.0);
}

/// @return The setting `numerics.start_up_total_time`.
Setting startUpTotalTime() {
    return Entry("numerics", "start_up_total_time").above(0)
        .summary("The simulated time of the start-up, which takes steps of start_up_time_step_size; false takes no start-up.")
        .details("Long enough for the first bursts of the flow to pass, after which the larger time step is safe. Serie.dat shows the bursts as peaks of the kinetic energy, so a short run "
                 "at the small time step tells how long they last.\n\n" + startUpDetailsEnding())
        .cost("The start-up takes this divided by start_up_time_step_size steps, and none of them counts in numerics.total_time.")
        .fortran("None.")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.startUpDuration; }, 0.0);
}

/// @return The setting `numerics.floating_point_precision`.
Setting floatingPointPrecision() {
    return Entry("numerics", "floating_point_precision")
        .option("double", "64-bit numbers, as the original uses everywhere.")
        .option("single", "32-bit numbers, about 7 significant digits instead of about 16. About half the memory, and much faster on GPUs that do "
                          "64-bit arithmetic slowly, as most graphics cards do, but less accurate.")
        .details("Rounding errors of about one part in ten million enter every step, so the residuals cannot be expected to fall much below "
                 "1e-6 (a stop_early_when_largest_residual_is_below near or below that may never be reached), the conservation checks show "
                 "errors of that size, and a flow that is sensitive to small disturbances, such as one at a high Grashof number or over a long "
                 "run, can drift away from the double precision result. A mesh with very narrow cells, such as the strong clustering of the "
                 "original's mesh settings, can cost more digits, because the narrowest cells make the equations for the pressure and the "
                 "temperature stiffer. Compare both precisions on a coarse grid or a short time before relying on single precision.\n\n"
                 "The mesh, the clock and the Fourier angles are computed in double precision whatever this setting says (a 32-bit clock stops "
                 "advancing correctly once the step is small next to the time), so both precisions run on the same mesh to 7 digits. Conv.ddd "
                 "always holds 8-byte numbers, as the original reads it.\n\n"
                 "checkpoint.cfdc is written in the run's precision, and a run of either precision can resume from a checkpoint of the other: "
                 "the numbers are converted when the file is read. A single precision checkpoint holds its clock in 32 bits too, so a run "
                 "resumed from it starts its clock right to about 7 digits.")
        .fortran("None. The original is double precision only.")
        .bindChoice<Precision>([](auto& config) -> auto& { return config.precision; }, {Precision::Double, Precision::Single});
}

/// @return The setting `mesh.read_grid_line_positions_from_this_file`.
Setting readGridLinePositionsFromThisFile() {
    return Entry("mesh", "read_grid_line_positions_from_this_file")
        .summary("Overrides every other setting of this section. null uses them.")
        .details("The file has a section for each axis, which begins with a line that holds the axis's letter, x, y or z. The positions of that axis "
                 "follow, in increasing order, separated by spaces, commas or line ends: the original's X, Y or Z, which are the cell corners "
                 "including both walls. The first is 0, the last is the length of the axis (physics.aspect_ratio along x, physics.width_ratio "
                 "along y, 1 along z), and there are intervals + 2 of them, where the intervals are grid_length.x, grid_length.y or "
                 "grid_length.z. A # begins a comment. The program checks all of this when it reads the file, and \"check_settings\" "
                 "(program.what_to_do_with_this_file) does so too.\n\n"
                 "Restarting with another grid (restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs) is not available with "
                 "this setting, because the lines of the file's own grid are not known.")
        .fortran("None.")
        .bind([](auto& config) -> auto& { return config.meshGridLinesFile; });
}

/// @return The setting `time_averaging.accumulate_time_averages_and_fourier_modes`.
Setting accumulateTimeAveragesAndFourierModes() {
    return Entry("time_averaging", "accumulate_time_averages_and_fourier_modes")
        .details("When the run ends the program writes Amplitudes.dat (the mean temperature and the cosine and sine amplitudes, as Tecplot points), "
                 "Average_velocity.ddd (the five averaged fields as unformatted records), Tmpr_av.dat, Vx_av.dat, Vy_av.dat and Vz_av.dat. As in "
                 "the original, the three velocity files hold the final instantaneous velocity and not its average, whatever their names say. "
                 "The Nusselt number, kinetic energy and y-average reported at the end of the run then describe the averaged flow.")
        .cost("Several extra passes over the fields every step, and extra N^3 buffers for the sums.")
        .fortran("I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)")
        .bind([](auto& config) -> auto& { return config.timeAveragingEnabled; });
}

/// @return The setting `time_averaging.fourier_angular_frequencies`.
Setting fourierAngularFrequencies() {
    return Entry("time_averaging", "fourier_angular_frequencies")
        .exampleShows(json::array({1.17114, 3.32}), "Both frequencies of the Conv.dat that the original ships with, to show the form of a list of "
                      "several; its N_Fourier is 1, so the original reads only the first. They matter only while time averaging is on.")
        .summary("May be empty.")
        .details("One cosine and one sine amplitude per entry; N_Fourier is the length of the list. The default is the one frequency that the "
                 "original reads from its shipped Conv.dat: its N_Fourier is 1, so it reads Omega1 = 1.17114, and the Omega2 = 3.32 below it is "
                 "never read. The original can name at most three (its Title array stops at Omega3); this program takes any number, each of "
                 "which costs two more buffers of the size of the temperature. The list is used only while "
                 "accumulate_time_averages_and_fourier_modes is on.")
        .fortran("N_Fourier and Omega(i), Conv.dat")
        .bind([](auto& config) -> auto& { return config.fourierFrequencies; });
}

/// @return The setting `diagnostics.print_conservation_checks_to_terminal_every_this_many_time_steps`.
Setting printConservationChecksToTerminalEveryThisManyTimeSteps() {
    return Entry("diagnostics", "print_conservation_checks_to_terminal_every_this_many_time_steps").atLeast(1)
        .summary("Print the original's conservation checks every this many time steps; false prints none.")
        .details("The program runs the original's Check routine, after the velocity has been corrected and the pressure updated, and "
                 "before the step's results become the current flow, and prints its six groups of lines to the terminal. Like the original, it "
                 "does not write them to Conv.out. Everything except the divergence is measured on the level the step started from (its velocity "
                 "and temperature) together with the pressure after this step's update; the divergence is that of the new velocity, as in the "
                 "original.\n\n"
                 "Differences from the original: the first line, ` Div=`, is written with 15 significant digits, because the original's layout "
                 "there depends on the Fortran compiler; the other lines use the original's own formats (G15.8). Where several cells tie for the "
                 "largest divergence, the first in the order of i, then j, then k is reported, and if the divergence is zero everywhere the cell "
                 "is printed as 0 0 0 (the original prints whatever its unset variables hold). If a value in the flow is NaN, the divergence "
                 "lines and the sums show NaN.\n\n"
                 "With n, the checks run at the steps whose number is a multiple of n, counting from 1 at the first step of this run and not from "
                 "the clock of a restart file: 10 checks steps 10, 20, 30 and so on. A larger n prints fewer lines and saves the wait for the "
                 "GPU that each check makes. The original checks at every step, which is 1.")
        .cost("A handful of passes over the grid on the GPU that holds the temperature, and a wait for the GPU, at each check.")
        .fortran("Icheck, Conv.dat (inverted: Icheck = 0 is true here); the Check subroutine of check_3D.f90 and the routines it calls "
                 "(FDdiv, GradPx/y/z, VgrTmp, VgrdVx/y/z); the original checks at every step")
        .bindNumberOrOff([](auto& config) -> auto& { return config.runConservationChecks; }, [](auto& config) -> auto& { return config.conservationCheckEvery; });
}

/// @return The setting `restart.resume_from_this_restart_file`.
Setting resumeFromThisRestartFile() {
    return Entry("restart", "resume_from_this_restart_file")
        .summary("null starts a fresh run.")
        .details("The program never looks for a checkpoint by itself. To continue an earlier run, name its checkpoint, which is in that run's "
                 "output folder, for example output_3/checkpoint.cfdc. The resumed run writes into a new folder of its own, so the earlier "
                 "run's files stay as they were.\n\n"
                 "Two kinds of file can be named: this program's checkpoint.cfdc, and the original's Conv.ddd, which is read directly, so a run "
                 "that the Fortran solver began can be carried on here. The kind, and whether the numbers are double or single precision, is "
                 "worked out from the file; restart_file_format can name the kind to make the program check. The file's grid must be this "
                 "run's grid unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. A Conv.ddd with only the first five "
                 "of its ten records is read as the original's Init reads it: the previous level is the current one and the clock is 0.")
        .cost("The whole file is read into host memory once and copied to the GPUs: about nine arrays of the file's grid. With "
              "interpolation the new grid's five arrays are held as well.")
        .fortran("A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)")
        .bind([](auto& config) -> auto& { return config.restartFile; });
}

/// @return The setting `restart.restart_file_format`.
Setting restartFileFormat() {
    return Entry("restart", "restart_file_format")
        .option("detect_from_the_file_itself", "Decides from the file: this program's checkpoint starts with a mark that Conv.ddd cannot have.")
        .option("this_programs_checkpoint", "The file must be a checkpoint.cfdc of this program; the program stops if it is not.")
        .option("original_fortran_conv_ddd", "The file must be the original's Conv.ddd; the program stops if it is not.")
        .fortran("None. The original read only Conv.ddd.")
        .bindChoice<RestartFormat>([](auto& config) -> auto& { return config.restartFormat; },
                                   {RestartFormat::DetectFromFile, RestartFormat::Cfdc, RestartFormat::AlexConvDdd});
}

/// @return The setting `restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs`.
Setting interpolateRestartFileOntoThisRunsGridIfItsGridDiffers() {
    return Entry("restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")
        .details("The interpolation is done at start-up, as the original's Mesh_Intrp does it, and is trilinear. The file's grid is found from "
                 "the file itself. With this off, a file of another grid stops the run at the start with a message that names both grids; with "
                 "it on and the same grid, nothing is interpolated. As in Mesh_Intrp, the previous time level is set equal to the interpolated "
                 "current level, the clock starts at 0, and the pressure is set to 0 wherever it is below 1e-10 in size.\n\n"
                 "The program assumes the file's run had the same cavity shape and mesh settings as this one, with only the number of grid "
                 "intervals changed, and nothing detects otherwise. (Mesh_Intrp has its own copy of the grid-line law, with the clustering "
                 "strength typed in as 13; here the file's grid lines are those that this run's physics.aspect_ratio, physics.width_ratio "
                 "and mesh.* settings give for the file's number of intervals.)\n\n"
                 "One difference from Mesh_Intrp: a pressure point nearer a wall than the file's first or last pressure cell centre, which "
                 "happens when the new grid is finer, is extrapolated from the file's two nearest cells. The original's search for the cell "
                 "runs past the end of its arrays for such a point near the first wall, so what it gives there depends on what memory holds.")
        .cost("Each cell of the new grid is visited once for each of the five fields, at the start: a few seconds for a grid of 10^8 "
              "cells. Host memory: the file's arrays and the new grid's five.")
        .fortran("Mesh_Intrp.f90, which is run before the solver on a new grid")
        .bind([](auto& config) -> auto& { return config.interpolateRestartOntoThisGrid; });
}

/// @return The setting `restart.write_checkpoint_every_this_many_time_steps`.
Setting writeCheckpointEveryThisManyTimeSteps() {
    return Entry("restart", "write_checkpoint_every_this_many_time_steps").atLeast(1)
        .summary("A checkpoint every this many time steps, and one when the run ends; false writes only the one at the end.")
        .details("A checkpoint is the file checkpoint.cfdc of the output folder. Each replaces the last, "
                 "and is moved into place only when it is complete, so a power cut or a full disk during the write leaves the previous one as "
                 "it was. Conv.ddd, if it is on, is written at the same moments.")
        .cost("One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.")
        .fortran("Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.checkpointEvery; }, kNoCheckpointsWhileRunning);
}

/// @return The setting `restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint`.
Setting alsoWriteTheOriginalFortranConvDddBesideEachCheckpoint() {
    return Entry("restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint")
        .details("Turn it off to write only checkpoint.cfdc, which saves the second file.\n\n"
                 "Conv.ddd goes into the output folder, laid out as the original's Outp lays it out, so that the Fortran solver can carry the "
                 "run on: put it in the Fortran solver's folder, give Iprint a negative value in Conv.dat, and name the same grid there. It "
                 "holds ten unformatted records: the x, y and z velocity, the temperature and the pressure, then the previous level's four, "
                 "then the clock. The arrays carry the wall layers that the original's do, holding what its EVDbounds leaves there. The "
                 "numbers are always double precision, even when this program computes in single, and in the byte order of this computer. "
                 "Each write replaces the previous Conv.ddd once the new one is complete.\n\n"
                 "An array larger than 2 GiB cannot be written, because Fortran splits such a record in a way this program does not reproduce. "
                 "A grid with such an array (about 640 intervals along each axis) is refused when the configuration is read, with a message "
                 "that names this setting, so that the run does not fail at its first checkpoint. Turn this off for such a grid.")
        .cost("One more array of the grid at a time is built in host memory. The file is about as large as the checkpoint, and twice as large "
              "in single precision, because it is always double: about 78 MB per checkpoint for a 100 x 100 x 100 grid.")
        .fortran("Outp (outp_3D.f90), which writes Conv.ddd, unit 3, every Iprint steps and at the end")
        .bind([](auto& config) -> auto& { return config.alsoWriteConvDdd; });
}

/// @return The setting `output.write_wall_clock_seconds_to_cpu_dat`.
Setting writeWallClockSecondsToCpuDat() {
    return Entry("output", "write_wall_clock_seconds_to_cpu_dat")
        .details("The original opens Cpu.dat and never writes to it. Turning this on writes one line, the seconds that the time loop took by "
                 "the wall clock, which includes everything the GPUs did (the original would have measured CPU time). The line ` Time "
                 "integration lasted ... seconds` goes to the terminal at every run, whatever this setting says, as in the original, and not "
                 "to Conv.out.")
        .fortran("Open (77, file='Cpu.dat') in ConvMain_3D_Q2D.f90, which nothing writes to; the `Time integration lasted` screen line is in Solution_time_Q2D.f90")
        .bind([](auto& config) -> auto& { return config.writeCpuTime; });
}

/// @return The setting `output.write_tecplot_field_snapshots_at_end_of_run`.
Setting writeTecplotFieldSnapshotsAtEndOfRun() {
    return Entry("output", "write_tecplot_field_snapshots_at_end_of_run")
        .summary("Write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat when the run ends.")
        .details("The files are Tecplot point files of the whole fields, with the conduction profile added to the temperature and the wall "
                 "values included.")
        .cost("One host copy of every field, and file writing, at the end of the run.")
        .fortran("The commented `Call Point_Write` lines after label 880 of Solution_time_Q2D.f90")
        .bind([](auto& config) -> auto& { return config.writeFieldSnapshots; });
}

/// @return The setting `output.write_tecplot_field_snapshots_every_this_many_time_steps`.
Setting writeTecplotFieldSnapshotsEveryThisManyTimeSteps() {
    return Entry("output", "write_tecplot_field_snapshots_every_this_many_time_steps").atLeast(1)
        .summary("The six files of write_tecplot_field_snapshots_at_end_of_run into a new folder every this many steps; false writes none.")
        .details("A snapshot follows each step whose number is a multiple of this setting. The folders are named snapshot_step_ and the "
                 "number in eight digits, such as snapshot_step_00000500, and are in the run's output folder. Steps are numbered as the Istp of "
                 "the progress lines is: a run from rest counts from 1, and a run that resumes continues the count from its file's clock "
                 "(the clock divided by numerics.time_step_size, rounded). With 500 here, a run that resumes at step 730 writes its first "
                 "snapshot after step 1000. The terminal and Conv.out say, for each snapshot, the step, the clock and the folder. The files "
                 "of write_tecplot_field_snapshots_at_end_of_run stay in the output folder, beside the snapshot folders.")
        .cost("Each snapshot copies every field to the host, waits for the files to be written, and writes about 54 bytes for each grid point of "
              "each of the six fields: about 350 MB for a 100 x 100 x 100 grid. A snapshot every 100 steps of a run of 100000 steps on that grid "
              "is about 350 GB. If the disk fills, the run stops with a message that names the file that could not be written completely.")
        .fortran("None. The original writes these files only after the time loop.")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.snapshotEvery; }, 0);
}

/// @return The setting `output.write_lyapunov_progress_every_this_many_intervals`.
Setting writeLyapunovProgressEveryThisManyIntervals() {
    return Entry("output", "write_lyapunov_progress_every_this_many_intervals").atLeast(1)
        .summary("A measurement of the Lyapunov exponents writes Lyapunov.dat, a line every this many intervals, in a folder of its own; false writes no file and makes no folder.")
        .details("A measurement prints nothing until it is done, which for a long one is days. With this setting each measurement goes into a folder of its own, output_<i>, with a "
                 "copy of this file, as a run does, and the folder holds Lyapunov.dat, which can be read while the measurement goes, for example with "
                 "`tail -n 3 output_*/Lyapunov.dat`.\n\n"
                 "The warm-up comes first, and takes most of a long measurement: it writes a line after as many steps as this many intervals take, with the flow time that it has "
                 "reached. The measurement then writes a line after every this many intervals, with the exponents and the Kaplan-Yorke dimension that the intervals so far give, and the "
                 "seconds since it began. Found from some of the intervals, an exponent is their average, so it moves a good deal at first and settles as the intervals add up. The last "
                 "line holds the exponents that the program prints when the measurement is done. A measurement that is stopped leaves the file as far as it got; it does not resume "
                 "from it.\n\n"
                 "A file that gives a number here must give the settings of lyapunov_exponents, since only a measurement has progress to write.")
        .cost("Each line makes the program wait for the GPU to finish the steps before it, reads a few numbers from it, and writes about 100 bytes for each exponent: nothing next to the "
              "steps between the lines, unless this is 1 and the intervals are short.")
        .fortran("None.")
        .bindNumberOrOffAs([](auto& config) -> auto& { return config.lyapunovProgressEvery; }, 0);
}

/// @return The setting `output.write_steady_state_ddd_at_end_of_run`.
Setting writeSteadyStateDddAtEndOfRun() {
    return Entry("output", "write_steady_state_ddd_at_end_of_run")
        .details("The file holds five Fortran unformatted records, each a whole array with x varying fastest: the x velocity, the y velocity, "
                 "the z velocity, the temperature and the pressure. The velocities and the temperature carry one layer of wall values on every "
                 "side; the pressure holds its cells only. The numbers are 8 bytes each in a double-precision run and 4 in a single-precision "
                 "one, and every record is framed by 4-byte length markers, as gfortran writes them.\n\n"
                 "The file holds the flow as it is when the solver returns: with time averaging on, the averaged velocity, temperature and "
                 "pressure, not the last instantaneous ones (those are in the checkpoint). The original's averaging routine adds the conduction "
                 "profile to the temperature when it finishes, so with time averaging on the temperature record is the full temperature, and "
                 "with it off the deviation from the conduction profile. The original never reads this file; to restart a run use "
                 "restart.resume_from_this_restart_file.")
        .cost("One copy of every field to the host and about five N^3 numbers written, once, at the end of the run.")
        .fortran("`Open (4, file='SteadyState.ddd')` in ConvMain_3D_Q2D.f90 and the five commented `Write (4)` lines after `Call Solution_time`")
        .bind([](auto& config) -> auto& { return config.writeSteadyStateDdd; });
}

/// @return The setting `output.write_pres_av_dat_pressure_average`.
Setting writePresAvDatPressureAverage() {
    return Entry("output", "write_pres_av_dat_pressure_average")
        .summary("Needs time averaging.")
        .details("Pres_av.dat is a Tecplot point file with one line per grid cell, at the cell centre and with no wall layer. The program stops "
                 "at start-up with an explanation if time_averaging.accumulate_time_averages_and_fourier_modes is off, because there is no "
                 "average then.")
        .cost("One copy of the pressure to the host, and N^3 lines of text, once, at the end of the run.")
        .fortran("`Open (61, file='Pres_av.dat')` in ConvMain_3D_Q2D.f90 and the commented `Call Point_Write (... 61, 'Prs       ')` in Plot_Amplitude")
        .bind([](auto& config) -> auto& { return config.writePressureAverage; });
}

/// @return The setting `output.add_conduction_profile_to_y_averaged_temperature`.
Setting addConductionProfileToYAveragedTemperature() {
    return Entry("output", "add_conduction_profile_to_y_averaged_temperature")
        .summary("Tmpr_Yaverage.dat then shows the full temperature.")
        .details("Tmpr_Yaverage.dat then holds the full temperature, hot wall 1 to cold wall 0, instead of the deviation from the conduction "
                 "profile 1 - x / aspect ratio. The 2D Nusselt number printed at the end goes up by exactly 1 / aspect ratio (by 1 for a cube), "
                 "as in the original with the lines restored. The stream function, Psi_Yaverage.dat and the 2D kinetic energy do not change. "
                 "Leave it off for a 2D Nusselt number that agrees with the 3D one.")
        .fortran("The three commented lines `Tr(0:Nx2,k) = Tr(0:Nx2,k) + Teta(0:Nx2, Ny2/2, k)` in Average_flow, Yaverage.f90")
        .bind([](auto& config) -> auto& { return config.addConductionProfileToYAverage; });
}

/// @return The setting `output.print_mesh_tables_to_conv_out`.
Setting printMeshTablesToConvOut() {
    return Entry("output", "print_mesh_tables_to_conv_out")
        .details("The tables are N + 3 lines long per axis and go to Conv.out only, not to the terminal. As in the original, the z table carries "
                 "y's labels (`Y=`, `Hy12=`, `Y12=`, `HPy=`), because the original prints it with the y formats. Where a position is zero to "
                 "rounding, the original shows the leftover rounding (for example `0.9109E-16`) and this program shows exactly 0.000, "
                 "because the leftover depends on the maths library the program is built with.")
        .fortran("Subroutine PrMesh of prmesh.f90, called from Solution_time_Q2D.f90")
        .bind([](auto& config) -> auto& { return config.printMeshTables; });
}

/// @brief Adds the settings of the section program: what to do with the file, with how many runs, and on which GPUs.
void addProgramSettings(std::vector<Setting>& settings) {
    settings.push_back(whatToDoWithThisFile());
    settings.push_back(useGpus());
}

/// @brief Adds grid_length.x, grid_length.y and grid_length.z.
void addGridSettings(std::vector<Setting>& settings) {
    for (size_t axis = 0; axis < 3; ++axis)
        settings.push_back(Entry("grid_length", std::string(axisLetters[axis])).required(100).atLeast(2)
                               .fortran("N" + std::string(axisLetters[axis]) + ", Conv.dat")
                               .bind([axis](auto& config) -> auto& { return config.gridIntervals[axis]; }));
}

/// @brief Adds the settings of the section physics.
void addPhysicsSettings(std::vector<Setting>& settings) {
    settings.push_back(Entry("physics", "aspect_ratio").required(1.0).above(0)
            .fortran("AspRa, Conv.dat")
            .bind([](auto& config) -> auto& { return config.aspectRatio; }));
    settings.push_back(Entry("physics", "width_ratio").required(1.0).above(0)
            .fortran("WidRa, Conv.dat")
            .bind([](auto& config) -> auto& { return config.widthRatio; }));
    settings.push_back(flowNumber("grashof", 1.85185185e7, ValueRange::of(1e7, 3e7, 1e7), "").above(0)
            .fortran("Gr, Conv.dat")
            .bindNumberOrRange([](auto& config) -> auto& { return config.grashof; }));
    settings.push_back(flowNumber("prandtl", 0.054, ValueRange::of(0.01, 0.04, 0.01), "When it is exactly 0 the temperature solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.").atLeast(0)
            .fortran("Prandtl, Conv.dat")
            .bindNumberOrRange([](auto& config) -> auto& { return config.prandtl; }));
    settings.push_back(flowNumber("hartmann", 1000.0, ValueRange::of(100, 400, 100), "").atLeast(0)
            .fortran("Hartmann, Conv.dat")
            .bindNumberOrRange([](auto& config) -> auto& { return config.hartmann; }));
    settings.push_back(divideGravitationalScaleByHartmannNumber());
}

/// @brief Adds the settings of the section numerics.
void addNumericsSettings(std::vector<Setting>& settings) {
    settings.push_back(Entry("numerics", "time_step_size").above(0)
            .details("The time scheme is second-order backward (BDF2), whose coefficient 1.5 is the original's Ckor; it is not a setting.")
            .fortran("Htime, Conv.dat")
            .bind([](auto& config) -> auto& { return config.timeStep; }));
    settings.push_back(Entry("numerics", "total_time").required(0.1).atLeast(0)
            .details("An interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, so a restart adds this much to "
                     "the file's clock. The number of steps is this divided by time_step_size, give or take a step.\n\n"
                     "For a measurement of the Lyapunov exponents it is the time of all the intervals together, after the start-up and the warm-up. Divided by the time of an interval, "
                     "which is lyapunov_exponents.time_steps_per_interval times time_step_size, it is the number of intervals, which must be a whole number and at least one. "
                     "The measurement takes that many unless its estimates settle first (stop_early_when_largest_residual_is_below).")
            .fortran("Time, Conv.dat")
            .bind([](auto& config) -> auto& { return config.runDuration; }));
    settings.push_back(startUpTimeStepSize());
    settings.push_back(startUpTotalTime());
    settings.push_back(stopEarlyWhenLargestResidualIsBelow());
    settings.push_back(Entry("numerics", "include_pressure_correction_residual_in_stop_test")
            .details("RDP, the relative change of the pressure correction over a step, then joins RNSx, RNSy, RNSz and RTmpr in the test.")
            .fortran("The comment at the end of line 107 of Solution_time_Q2D.f90")
            .bind([](auto& config) -> auto& { return config.includePressureCorrectionInConvergence; }));
    settings.push_back(Entry("numerics", "print_every_n_steps").atLeast(1)
            .summary("The report goes to Conv.out as well as the terminal.")
            .fortran("Iprint, Conv.dat (its magnitude)")
            .bind([](auto& config) -> auto& { return config.printEvery; }));
    settings.push_back(floatingPointPrecision());
}

/// @brief Adds the starting value of each field, and the seed of the random starts.
void addInitialSettings(std::vector<Setting>& settings) {
    settings.push_back(startingValue("initial", "temperature_deviation", "The temperature's deviation from the conduction profile", "`Tmpr = 1.D-06` in init_3D.f90")
            .details(temperatureDetails())
            .bindStartingValue([](auto& config) -> auto& { return config.initialTemperature; }));
    settings.push_back(startingValue("initial.velocity", "x", "The x velocity", "`VMx = 10.D-06` in init_3D.f90")
            .details(velocityDetails("Nx x (Ny+1) x (Nz+1)", "along x on the faces between the cells, and along y and z at the centres of the cells"))
            .bindStartingValue([](auto& config) -> auto& { return config.initialVelocity.x; }));
    settings.push_back(startingValue("initial.velocity", "y", "The y velocity", "`VMy = 1.D-06` in init_3D.f90")
            .details(velocityDetails("(Nx+1) x Ny x (Nz+1)", "along y on the faces between the cells, and along x and z at the centres of the cells"))
            .bindStartingValue([](auto& config) -> auto& { return config.initialVelocity.y; }));
    settings.push_back(startingValue("initial.velocity", "z", "The z velocity", "`VMz = 1.D-06` in init_3D.f90")
            .details(velocityDetails("(Nx+1) x (Ny+1) x Nz", "along z on the faces between the cells, and along x and y at the centres of the cells"))
            .bindStartingValue([](auto& config) -> auto& { return config.initialVelocity.z; }));
    settings.push_back(startingValue("initial", "pressure", "The pressure", "`Prs = 1.D-06` in init_3D.f90")
            .details("The pressure enters the first step through its gradient, so give a pressure that goes with the velocity you give, or a number. A file gives "
                     "(Nx+1) x (Ny+1) x (Nz+1) values, one for the centre of each cell. The form of a file is described under initial.temperature_deviation.")
            .bindStartingValue([](auto& config) -> auto& { return config.initialPressure; }));
    settings.push_back(randomSeed());
}

/**
 * @brief Adds the six settings that give the kind of each wall of a field. Each axis has two walls, named x1 and x2 (y1 and y2, z1 and z2): 1 is the wall at the smallest coordinate and 2 the one at the largest.
 * @param section The section of the settings, such as "temperature_boundary".
 * @param fortranName The original's name for the kind of the walls of the axis, such as "EVD_BCx".
 * @param axis 0 for x, 1 for y, 2 for z.
 * @param end 0 for the wall at the smallest coordinate, 1 for the other.
 * @param defaultKind The kind that the example file shows.
 * @param walls Generic lambda `[](auto& config) -> auto& { return config.member; }` that gives the member that holds the kinds of the walls.
 * @return The setting.
 */
template<typename Walls>
Setting wallSetting(const std::string& section, const char* fortranName, size_t axis, size_t end, const char* defaultKind, Walls walls) {
    const std::string letter = std::string(axisLetters[axis]);
    return Entry(section, letter + std::to_string(end + 1))
        .required(defaultKind)
        .plainOption("dirichlet")
        .plainOption("neumann")
        .summary("The wall at the " + std::string(end == 0 ? "smallest" : "largest") + " " + letter + ".")
        .fortran(std::string(fortranName) + ", Conv.dat (0 is dirichlet, 1 is neumann)")
        .bindChoice<BoundaryKind>([axis, end, walls](auto& config) -> auto& { return (end == 0 ? walls(config).low : walls(config).high)[axis]; },
                                  {BoundaryKind::Dirichlet, BoundaryKind::Neumann});
}

/// @brief Adds the settings of the temperature equation: whether it is stationary, and the kind of each wall.
void addTemperatureSettings(std::vector<Setting>& settings) {
    settings.push_back(Entry("temperature", "solve_as_stationary_without_time_derivative")
                           .fortran("Istat, Conv.dat (inverted: Istat = 0 is true here)")
                           .bind([](auto& config) -> auto& { return config.temperatureStationary; }));
    const XYZ<const char*> fortranNames("EVD_BCx", "EVD_BCy", "EVD_BCz");
    for (size_t axis = 0; axis < 3; ++axis)
        for (size_t end = 0; end < 2; ++end)
            settings.push_back(wallSetting("temperature_boundary", fortranNames[axis], axis, end, axis == 0 ? "dirichlet" : "neumann",
                                           [](auto& config) -> auto& { return config.temperatureBoundaries; }));
}

/// @brief Adds the kind of each wall for the electric potential.
void addPotentialSettings(std::vector<Setting>& settings) {
    const XYZ<const char*> fortranNames("EVD_Pot_X", "EVD_Pot_Y", "EVD_Pot_Z");
    for (size_t axis = 0; axis < 3; ++axis)
        for (size_t end = 0; end < 2; ++end)
            settings.push_back(wallSetting("electric_potential_boundary", fortranNames[axis], axis, end, "neumann",
                                           [](auto& config) -> auto& { return config.potentialBoundaries; }));
}

/// @brief Adds the settings of the tanh clustering of the mesh: its strength for all axes and for each axis, and whether it is on.
void addMeshStretchingSettings(std::vector<Setting>& settings) {
    settings.push_back(Entry("mesh", "tanh_clustering_strength_for_all_axes").above(0)
            .details("One axis can have a strength of its own in mesh_tanh_clustering_strength_per_axis.")
            .fortran("delta_x, delta_y, delta_z in MeshStretch.f90 (all 10)")
            .bind([](auto& config) -> auto& { return config.meshStretchingFactor; }));
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::string letter = std::string(axisLetters[axis]);
        settings.push_back(Entry("mesh_tanh_clustering_strength_per_axis", letter)
                .above(0)
                .summary("null uses mesh.tanh_clustering_strength_for_all_axes.")
                .fortran("delta_" + letter + " in MeshStretch.f90 (10)")
                .bind([axis](auto& config) -> auto& { return config.meshStretchingFactorByAxis[axis]; }));
    }
    settings.push_back(Entry("mesh", "apply_tanh_clustering_towards_walls")
            .details("Off leaves the lines uniformly spaced, or spaced by the sine law (apply_sine_distortion_before_tanh_clustering) if that is on, "
                     "and ignores every tanh clustering strength.")
            .fortran("The `X = 0.5d0 + 0.5d0 * tanh(...)` lines of MeshStretch.f90, active in the original")
            .bind([](auto& config) -> auto& { return config.meshTanhClusteringEnabled; }));
}

/// @brief Adds the settings of the sine law of the mesh: whether it is on, and its amplitude and number of waves along each axis.
void addMeshSineSettings(std::vector<Setting>& settings) {
    settings.push_back(Entry("mesh", "apply_sine_distortion_before_tanh_clustering")
            .details("The sine law is applied to the uniformly spaced lines before the tanh law, as the position of the commented lines implies. A "
                     "positive amplitude crowds the lines towards the ends of the axis.")
            .fortran("The commented `X = X - a * Sin( 2.D0 * Pi * X )` lines of MeshStretch.f90")
            .bind([](auto& config) -> auto& { return config.meshSineDistortionEnabled; }));
    for (size_t axis = 0; axis < 3; ++axis) {
        const XYZ<const char*> constants("a", "b", "c");
        settings.push_back(Entry("mesh_sine_distortion_amplitude", std::string(axisLetters[axis]))
                .summary("Used only when the sine law is on.")
                .details("The magnitude must stay below 1/(2 pi times the number of waves), about 0.159 for one wave, or the grid lines cross and the "
                         "file is rejected.")
                .fortran(std::string(constants[axis]) + " = 0.12D0 in MeshStretch.f90")
                .bind([axis](auto& config) -> auto& { return config.meshSineAmplitude[axis]; }));
    }
    for (size_t axis = 0; axis < 3; ++axis) {
        settings.push_back(Entry("mesh_sine_distortion_number_of_waves", std::string(axisLetters[axis]))
                .atLeast(1)
                .summary("Used only when the sine law is on.")
                .fortran("None. The commented line of MeshStretch.f90 has one wave.")
                .bind([axis](auto& config) -> auto& { return config.meshSineWaves[axis]; }));
    }
}

/// @brief Adds the settings of the section mesh, which place the grid lines.
void addMeshSettings(std::vector<Setting>& settings) {
    addMeshStretchingSettings(settings);
    addMeshSineSettings(settings);
    settings.push_back(readGridLinePositionsFromThisFile());
}

/// @brief Adds the settings of the section time_averaging.
void addTimeAveragingSettings(std::vector<Setting>& settings) {
    settings.push_back(accumulateTimeAveragesAndFourierModes());
    settings.push_back(fourierAngularFrequencies());
}

/// @brief Adds the settings of the section diagnostics.
void addDiagnosticsSettings(std::vector<Setting>& settings) {
    settings.push_back(printConservationChecksToTerminalEveryThisManyTimeSteps());
}

/// @return The explanation, given with the x list of history_probe_extra_positions, of what the extra probes do and how many there can be.
std::string extraProbesDetails() {
    const std::string maxExtraProbes = std::to_string(kMaxExtraHistoryProbes);
    return
        "For example, history_probe_extra_positions.x = [0.2, 0.5] with history_probe_extra_positions.z = [0.1, 0.9] puts probe 1 at x = 0.2, "
        "z = 0.1 and probe 2 at x = 0.5, z = 0.9, both at the middle of y, because the list for y is empty. Each probe is found and read as "
        "history_probe_position.x, .y and .z describe, and must lie inside the cavity. The files are written exactly when History.dat is: "
        "while output.write_serie_dat_and_history_dat_every_this_many_time_steps is a number, and at the steps that it names. At the start of a run the terminal and Conv.out say which "
        "cell every probe, History.dat's too, reads, and where its centre is.\n\n"
        "At most " + maxExtraProbes + " extra probes are allowed, because each keeps its file open for the whole run and an operating "
        "system allows a program only so many open files. Every file is opened at the start of the run, so a mistake shows then and not after "
        "hours of computing.";
}

/// @return The setting `history_probe_extra_positions.` and the letter of `axis`; the first carries the explanation of all three.
Setting extraHistoryProbePositions(size_t axis) {
    Entry probes("history_probe_extra_positions", std::string(axisLetters[axis]));
    if (axis == 0)
        probes.details(extraProbesDetails())
            .cost("Two single-number copies from the GPUs per extra probe in every recorded step, made together with the reads of History.dat "
                  "and Serie.dat, and one line of text in its file: independent of the grid, and no array.");
    return probes.fortran("None.").bind([axis](auto& config) -> auto& { return config.extraHistoryProbePositions[axis]; });
}

/// @brief Adds the settings of the history probe, and of the extra probes that write History_extra_k.dat.
void addHistoryProbeSettings(std::vector<Setting>& settings) {
    const XYZ<const char*> fortranNames("i_x_write, the cell centre nearest x = 0.05 (`MinLoc(abs(X12(1:Nx1) - 0.05D0))`)",
                                        "j_y_write = Ny2 / 2", "k_z_write = Nz2 / 2");
    for (size_t axis = 0; axis < 3; ++axis)
        settings.push_back(Entry("history_probe_position", std::string(axisLetters[axis])).atLeast(0)
                               .fortran(std::string(fortranNames[axis]) + " in Solution_time_Q2D.f90")
                               .bind([axis](auto& config) -> auto& { return config.historyProbePosition[axis]; }));
    for (size_t axis = 0; axis < 3; ++axis) settings.push_back(extraHistoryProbePositions(axis));
}

/// @brief Adds the settings of the section restart.
void addRestartSettings(std::vector<Setting>& settings) {
    settings.push_back(resumeFromThisRestartFile());
    settings.push_back(restartFileFormat());
    settings.push_back(interpolateRestartFileOntoThisRunsGridIfItsGridDiffers());
    settings.push_back(Entry("restart", "reset_clock_to_zero_after_reading")
            .details("The run then ends numerics.total_time after 0. It is not needed with "
                     "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs, which restarts the clock by itself.")
            .fortran("The commented `Tstart = 0.d0` after the restart reads in init_3D.f90")
            .bind([](auto& config) -> auto& { return config.restartResetClock; }));
    settings.push_back(writeCheckpointEveryThisManyTimeSteps());
    settings.push_back(alsoWriteTheOriginalFortranConvDddBesideEachCheckpoint());
}

/// @brief Adds the settings of the section output.
void addOutputSettings(std::vector<Setting>& settings) {
    settings.push_back(Entry("output", "write_serie_dat_and_history_dat_every_this_many_time_steps").atLeast(1)
            .summary("A line of Serie.dat and History.dat every this many time steps; false writes neither file.")
            .details("The original's guard would also have skipped the time-average sums on the steps it skips, which makes the averages wrong; "
                     "this program keeps summing at every step.")
            .cost("Two reductions and two probe reads, then a wait for the GPU, at every step that is written.")
            .fortran("Write (25) and Write (26), Nwrite = 1 and the commented guard in Solution_time_Q2D.f90")
            .bindNumberOrOff([](auto& config) -> auto& { return config.writeSerieAndHistory; }, [](auto& config) -> auto& { return config.serieEvery; }));
    settings.push_back(writeWallClockSecondsToCpuDat());
    settings.push_back(writeLyapunovProgressEveryThisManyIntervals());
    settings.push_back(Entry("output", "print_initial_nusselt_and_kinetic_energy")
            .cost("Two reductions and a wait for the GPU, once.")
            .fortran("`Write (*,*) ' Initial: Nu=', Nusselt(), '   Ekin=', Ekinem()` in Solution_time_Q2D.f90")
            .bind([](auto& config) -> auto& { return config.printInitialDiagnostics; }));
    settings.push_back(writeTecplotFieldSnapshotsAtEndOfRun());
    settings.push_back(writeTecplotFieldSnapshotsEveryThisManyTimeSteps());
    settings.push_back(writeSteadyStateDddAtEndOfRun());
    settings.push_back(writePresAvDatPressureAverage());
    settings.push_back(addConductionProfileToYAveragedTemperature());
    settings.push_back(printMeshTablesToConvOut());
}

/// @brief Adds how the GPUs share fields, and for each field the GPU that holds it and whether the Thomas algorithm solves it.
void addGpuSettingsOfEveryField(std::vector<Setting>& settings) {
    addFieldSharingSetting(settings);
    addGpuSettings(settings, "gpu.temperature", "temperature", "Helmholtz equation", true,
                   "The `EVD_Thomas (TmpNew ...` call in time_step_Q2D.f90",
                   [](auto& config) -> auto& { return config.gpuTemperature.device; }, [](auto& config) -> auto& { return config.gpuTemperature.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.velocity.x", "x velocity", "Helmholtz equation", true,
                   "The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90",
                   [](auto& config) -> auto& { return config.gpuVelocity.x.device; }, [](auto& config) -> auto& { return config.gpuVelocity.x.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.velocity.y", "y velocity", "Helmholtz equation", true,
                   "The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90",
                   [](auto& config) -> auto& { return config.gpuVelocity.y.device; }, [](auto& config) -> auto& { return config.gpuVelocity.y.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.velocity.z", "z velocity", "Helmholtz equation", true,
                   "The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90",
                   [](auto& config) -> auto& { return config.gpuVelocity.z.device; }, [](auto& config) -> auto& { return config.gpuVelocity.z.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.pressure", "pressure", "Poisson equation", false,
                   "The `EVDmethod (Dprs ...` call in time_step_Q2D.f90, with the `EVD_Thomas (Dprs ...` call beside it commented out",
                   [](auto& config) -> auto& { return config.gpuPressure.device; }, [](auto& config) -> auto& { return config.gpuPressure.useThomasAlgorithm; });
    addGpuSettings(settings, "gpu.electric_potential", "electric potential", "Poisson equation", false,
                   "The `EVDmethod (Potential ...` call in Get_Potential of EM_forcing.f90, with the `EVD_Thomas (Potential ...` call beside it commented out",
                   [](auto& config) -> auto& { return config.gpuPotential.device; }, [](auto& config) -> auto& { return config.gpuPotential.useThomasAlgorithm; });
}

/// @brief Builds the table, one section after another.
std::vector<Setting> buildSettings() {
    std::vector<Setting> settings;
    addProgramSettings(settings);
    addGridSettings(settings);
    addPhysicsSettings(settings);
    addNumericsSettings(settings);
    addInitialSettings(settings);
    addTemperatureSettings(settings);
    addPotentialSettings(settings);
    addMeshSettings(settings);
    addTimeAveragingSettings(settings);
    addDiagnosticsSettings(settings);
    addHistoryProbeSettings(settings);
    addRestartSettings(settings);
    addOutputSettings(settings);
    addGpuSettingsOfEveryField(settings);
    addLyapunovSettings(settings);
    return settings;
}

using plain_text::lowerCase;

/// How many names a mistyped name is answered with.
constexpr size_t kMostNamesSuggested = 3;

/**
 * @param previous The edit distances of the letters of `other` from the letters of the first string before `letter`.
 * @param rowNumber The number of letters of the first string up to and including `letter`.
 * @param letter The next letter of the first string.
 * @param other The second string.
 * @return The edit distances once `letter` is counted.
 */
std::vector<size_t> nextEditDistances(const std::vector<size_t>& previous, size_t rowNumber, char letter, const std::string& other) {
    std::vector<size_t> current(other.size() + 1);
    current[0] = rowNumber;
    for (size_t j = 1; j <= other.size(); ++j)
        current[j] = std::min({previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (letter == other[j - 1] ? 0 : 1)});
    return current;
}

/// @return The edit distance between two strings.
size_t editDistance(const std::string& a, const std::string& b) {
    std::vector<size_t> distances(b.size() + 1);
    std::iota(distances.begin(), distances.end(), 0);
    for (size_t i = 1; i <= a.size(); ++i) distances = nextEditDistances(distances, i, a[i - 1], b);
    return distances[b.size()];
}

/// @return The words of a name whose words are separated by underscores or dots, in lower case.
std::set<std::string> wordsOf(std::string name) {
    std::replace(name.begin(), name.end(), '.', '_');
    std::istringstream stream(name);
    std::set<std::string> words;
    for (std::string word; std::getline(stream, word, '_');)
        if (!word.empty()) words.insert(lowerCase(word));
    return words;
}

/// @return 1 less the share of the longer name that an edit must change, so 1 for equal names.
double editSimilarity(const std::string& a, const std::string& b) {
    const double longest = (double)std::max(a.size(), b.size());
    return longest == 0 ? 0.0 : 1.0 - (double)editDistance(a, b) / longest;
}

/// @return 0.9 times the share of the words of the name with more words that both names have; 0 if either has none.
double sharedWordsSimilarity(const std::string& a, const std::string& b) {
    const std::set<std::string> wordsOfA = wordsOf(a), wordsOfB = wordsOf(b);
    if (wordsOfA.empty() || wordsOfB.empty()) return 0.0;
    size_t shared = 0;
    for (const std::string& word : wordsOfA) shared += wordsOfB.count(word);
    return (double)shared / (double)std::max(wordsOfA.size(), wordsOfB.size()) * 0.9;
}

/// @return 0.8 if one of the names has at least three letters and is part of the other, and otherwise 0.
double containmentSimilarity(const std::string& a, const std::string& b) {
    const bool oneContainsTheOther = (a.size() >= 3 && b.find(a) != std::string::npos) || (b.size() >= 3 && a.find(b) != std::string::npos);
    return oneContainsTheOther ? 0.8 : 0.0;
}

/// @return How alike two lower-case names are, from 0 for unlike to 1 for equal.
double similarity(const std::string& a, const std::string& b) {
    return std::max({editSimilarity(a, b), sharedWordsSimilarity(a, b), containmentSimilarity(a, b)});
}

/// @return The candidates that are alike `target`, each with how alike it is, in the order of `candidates`.
std::vector<std::pair<double, std::string>> alikeCandidates(const std::string& target, const std::vector<std::string>& candidates) {
    std::vector<std::pair<double, std::string>> alike;
    for (const std::string& candidate : candidates) {
        const double score = similarity(target, lowerCase(candidate));
        if (score >= 0.5) alike.emplace_back(score, candidate);
    }
    return alike;
}

} // namespace

const std::vector<Setting>& allSettings() {
    static const std::vector<Setting> settings = buildSettings();
    return settings;
}

const std::vector<SectionInfo>& allSections() {
    static const std::vector<SectionInfo> sections = buildSections();
    return sections;
}

const SectionInfo* findSection(const std::string& path) {
    for (const SectionInfo& section : allSections())
        if (section.path == path) return &section;
    return nullptr;
}

const Setting* findSetting(const std::string& section, const std::string& key) {
    for (const Setting& setting : allSettings())
        if (setting.section == section && setting.name == key) return &setting;
    return nullptr;
}

std::vector<const Setting*> settingsInSection(const std::string& section) {
    std::vector<const Setting*> settings;
    for (const Setting& setting : allSettings())
        if (setting.section == section) settings.push_back(&setting);
    return settings;
}

const std::vector<std::string>& settingsAMeasurementDoesNotUse() {
    static const std::vector<std::string> paths = {"output.write_serie_dat_and_history_dat_every_this_many_time_steps", "output.write_wall_clock_seconds_to_cpu_dat",
        "output.print_initial_nusselt_and_kinetic_energy", "output.write_tecplot_field_snapshots_at_end_of_run", "output.write_tecplot_field_snapshots_every_this_many_time_steps",
        "output.write_steady_state_ddd_at_end_of_run", "output.write_pres_av_dat_pressure_average", "output.print_mesh_tables_to_conv_out",
        "diagnostics.print_conservation_checks_to_terminal_every_this_many_time_steps", "time_averaging.accumulate_time_averages_and_fourier_modes",
        "restart.write_checkpoint_every_this_many_time_steps", "restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint"};
    return paths;
}

const ChoiceOption* Setting::optionNamed(const std::string& typed) const {
    const std::string wanted = plain_text::lowerCase(typed);
    for (const ChoiceOption& option : choices)
        if (plain_text::lowerCase(option.name) == wanted) return &option;
    return nullptr;
}

bool readsAsFalse(const json& value) {
    return value == json(false) || (value.is_number() && value.get<double>() == 0.0);
}

const Setting* findSettingByPath(const std::string& path) {
    for (const Setting& setting : allSettings())
        if (setting.path() == path) return &setting;
    return nullptr;
}

SimulationConfig atSweepPoint(const SimulationConfig& config, size_t point) {
    SimulationConfig run = config;
    const std::vector<double> values = config.sweep.valuesAt(point);
    for (size_t axis = 0; axis < values.size(); ++axis) findSettingByPath(config.sweep.axes()[axis].setting)->assign(run, json(values[axis]));
    run.sweepPoint = (int)point + 1;
    return run;
}

std::vector<std::string> closestNames(const std::string& wanted, const std::vector<std::string>& candidates) {
    auto alike = alikeCandidates(lowerCase(wanted), candidates);
    std::stable_sort(alike.begin(), alike.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> best;
    for (size_t i = 0; i < alike.size() && i < kMostNamesSuggested; ++i) best.push_back(alike[i].second);
    return best;
}

} // namespace config_schema
