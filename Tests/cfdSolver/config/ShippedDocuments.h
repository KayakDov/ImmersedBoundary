#ifndef CFDSOLVER_TESTS_SHIPPEDDOCUMENTS_H
#define CFDSOLVER_TESTS_SHIPPEDDOCUMENTS_H

/**
 * @file ShippedDocuments.h
 * @brief The documents of cfdSolver that ship in the folder docs/cfdSolver of the project, as the tests of the configuration schema read them.
 */

#include <fstream>
#include <string>
#include <vector>

#include "common/FileText.h"
#include "common/ProjectFiles.h"
#include "config/SimulationConfigSchema.h"

namespace shipped_documents {

/// @return The path of a document of cfdSolver, which ships in the folder docs/cfdSolver of the project.
inline std::string solverDocumentPath(const std::string& name) { return test_project::projectFilePath("docs/cfdSolver/" + name); }

/// @return Everything in the file, or a message saying that it cannot be opened.
inline std::string wholeFile(const std::string& path) {
    if (!std::ifstream(path, std::ios::binary)) return "COULD NOT OPEN " + path;
    return test_files::textOf(path);
}

/// @return The path of the default configuration for `machine`, which ships in the folder exampleConfigs of docs/cfdSolver.
inline std::string shippedExampleFilePath(config_schema::ExampleFor machine) { return solverDocumentPath("exampleConfigs/" + config_schema::exampleFileName(machine)); }

/// @return The two kinds of computer that a default configuration is written for.
inline std::vector<config_schema::ExampleFor> bothMachines() { return {config_schema::ExampleFor::OneGpu, config_schema::ExampleFor::TwoGpus}; }

}  // namespace shipped_documents

#endif  // CFDSOLVER_TESTS_SHIPPEDDOCUMENTS_H
