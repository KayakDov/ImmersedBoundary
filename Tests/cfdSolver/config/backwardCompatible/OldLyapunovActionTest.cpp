/**
 * @file OldLyapunovActionTest.cpp
 * @brief GoogleTest verification, without a GPU, that a configuration file written for earlier versions, which measured the Lyapunov exponents when program.what_to_do_with_this_file
 * was "measure_lyapunov_exponents", loads as it always did: the earlier value is read as "run", and the loader refuses a file that says it and gives no setting of lyapunov_exponents.
 *
 * What a file that gives the settings does with each value of program.what_to_do_with_this_file is tested in SimulationConfigSchemaTest.cpp, and the measurement itself in
 * CfdTimeSequenceTest.cu.
 */
#include <gtest/gtest.h>

#include <string>

#include "config/backwardCompatible/OldLyapunovAction.h"

namespace {

using nlohmann::json;
using backward_compatible::OldLyapunovAction;

/// @return The parsed file that gives program.what_to_do_with_this_file as `value`.
json fileSaying(const json& value) { return json{{"program", {{"what_to_do_with_this_file", value}}}}; }

/// Expects the file to be left as it is, and the translation to say that the earlier value was not given.
void expectLeftAsItIs(json file) {
    const json before = file;
    EXPECT_FALSE(OldLyapunovAction(file).translate()) << before.dump();
    EXPECT_EQ(file, before);
}

}  // namespace

/// The earlier value becomes "run", and the translation says that it was given, so that the loader can refuse a file that says it and gives no setting.
TEST(OldLyapunovActionTest, TheEarlierValueBecomesRunAndIsReported) {
    json file = fileSaying("measure_lyapunov_exponents");
    EXPECT_TRUE(OldLyapunovAction(file).translate());
    EXPECT_EQ(file, fileSaying("run"));
}

/// Every value of today is left as it is, and is not reported.
TEST(OldLyapunovActionTest, TheValuesOfTodayAreLeftAsTheyAre) {
    for (const char* what : {"run", "check", "measure_speed", "find_largest_grid"}) expectLeftAsItIs(fileSaying(what));
}

/// A value that is no value at all is the loader's business, and the translation leaves it for the loader to refuse.
TEST(OldLyapunovActionTest, AValueThatIsNotTheEarlierOneIsLeftForTheLoaderToRefuse) {
    expectLeftAsItIs(fileSaying("measure_lyapunov"));
    expectLeftAsItIs(fileSaying("Measure_Lyapunov_Exponents"));
    expectLeftAsItIs(fileSaying(3));
    expectLeftAsItIs(fileSaying(nullptr));
}

/// A file that does not give the setting, or whose program section is not a section, is left as it is.
TEST(OldLyapunovActionTest, AFileThatDoesNotGiveTheSettingIsLeftAsItIs) {
    expectLeftAsItIs(json::object());
    expectLeftAsItIs(json{{"program", json::object()}});
    expectLeftAsItIs(json{{"program", "measure_lyapunov_exponents"}});
    expectLeftAsItIs(json{{"numerics", {{"what_to_do_with_this_file", "measure_lyapunov_exponents"}}}});
}

/// Something that is not a JSON object is left as it is: the loader says what is wrong with it.
TEST(OldLyapunovActionTest, ADocumentThatIsNotAnObjectIsLeftAsItIs) {
    expectLeftAsItIs(json::array({"measure_lyapunov_exponents"}));
    expectLeftAsItIs(json("measure_lyapunov_exponents"));
    expectLeftAsItIs(json(nullptr));
}

/// The other entries of the file are not touched, whatever the file gives.
TEST(OldLyapunovActionTest, OnlyTheEarlierValueIsChanged) {
    json file = {{"grid_length", {{"x", 4}}}, {"program", {{"number_of_runs", 3}, {"what_to_do_with_this_file", "measure_lyapunov_exponents"}}}};
    EXPECT_TRUE(OldLyapunovAction(file).translate());
    EXPECT_EQ(file, (json{{"grid_length", {{"x", 4}}}, {"program", {{"number_of_runs", 3}, {"what_to_do_with_this_file", "run"}}}}));
}
