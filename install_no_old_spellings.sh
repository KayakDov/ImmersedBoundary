#!/bin/bash
# Removes every old spelling of a setting, so that each setting has one name, the one the README gives.
#
# Gone: the names gpu.velocity_x, gpu.velocity_y, gpu.velocity_z (and gpu.vx, gpu.vy, gpu.vz), and the whole feature that
# listed "Earlier names, still accepted" for some twenty-five other settings, with the other spellings of choices ("auto",
# "staged", ...) and the earlier section paths ("grid", "potential", ...). A file that uses one is now refused like any file
# that names a setting the program does not know: the message names it and suggests the closest current name. The initial
# fields file no longer takes velocity_x, velocity_y and velocity_z as names of its fields either.
#
# Changed to match:
#   - the README and the two example files, regenerated from the table of settings, which no longer mentions earlier names;
#   - every configuration that a test reads or builds: the 26 files in Tests/cfdSolver/golden_configs and the JSON of the tests;
#   - the golden-value test, which now reads whether time averaging and snapshots are on from the loaded configuration
#     instead of looking the old keys up in the JSON (a key it no longer finds would have turned the feature off silently);
#   - the tests of the removed feature, which are deleted.
# Deleted: src/cfdSolver/snapshot_test_config.json, a sample from an early version that nothing used and the program refused.
# Not changed: the Fortran variables that the README names beside each setting; the initial fields file's own field names
# (x_velocity, ...) with the Fortran names (tmpr, vmx, ...) and velocity.x, velocity.y, velocity.z that it also takes; and the
# settings whose names end in "_along_y".
#
# Run it from the project folder, the one that holds CMakeLists.txt:
#
#     bash install_no_old_spellings.sh
#
# It works whether or not you applied install_dotted_axes.sh first, and it changes nothing unless every file that it would
# change is as it was when this was made.
set -euo pipefail

if [ ! -f CMakeLists.txt ] || [ ! -d src/cfdSolver ] || [ ! -d Tests/cfdSolver ] || [ ! -d docs/cfdSolver ]; then
    echo "Run this from the project folder: the one that holds CMakeLists.txt, src/cfdSolver, Tests/cfdSolver and docs/cfdSolver." >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/after_dotted_axes.patch" <<'__END_OF_PATCH_A__'
diff -ruN work13/Tests/cfdSolver/GoldenSupport.h work14/Tests/cfdSolver/GoldenSupport.h
--- work13/Tests/cfdSolver/GoldenSupport.h	2026-12-08 18:55:32.000000000 -0500
+++ work14/Tests/cfdSolver/GoldenSupport.h	2026-12-10 11:31:28.918813533 -0500
@@ -7,6 +7,7 @@
  * (plain 3-column tables, 3D Tecplot blocks, and the Conv.out/History.dat
  * iteration report) within numeric tolerance.
  */
+#include "SimulationConfig.h"
 #include "third_party/json.hpp"
 #include <algorithm>
 #include <atomic>
@@ -115,66 +116,63 @@
     return s;
 }
 
-/// @brief Maps a JSON boundary-kind string to Conv.dat's 0/1 (dirichlet/neumann) code.
-inline int boundary(const Json& j, const char* key) {
-    const auto s = j.at(key).get<std::string>();
-    if (s == "dirichlet") return 0;
-    if (s == "neumann") return 1;
-    throw std::runtime_error(std::string("Invalid boundary: ") + key + "=" + s);
+/**
+ * @param walls The kind of every wall.
+ * @param axis The axis, 0 for x, 1 for y and 2 for z.
+ * @return Conv.dat's code for the kind of both walls of the axis: 0 for dirichlet and 1 for neumann. The original has one kind per axis, so the two walls must agree.
+ */
+inline int boundary(const WallBoundaries& walls, size_t axis) {
+    if (walls.low[axis] != walls.high[axis])
+        throw std::runtime_error("Golden comparison requires the same kind on both walls of an axis, as the reference Fortran has one kind per axis");
+    return walls.low[axis] == BoundaryKind::Dirichlet ? 0 : 1;
 }
 
 /**
- * @brief Renders a scenario's JSON config as a full Conv.dat input file.
+ * @brief Renders a scenario's configuration as a full Conv.dat input file.
  *
  * Covers every Conv.dat physics/numerics/BC/averaging input. Only Ncpus
  * comes from the baseline; the supplied Fortran overrides it anyway.
+ * @param config The scenario's configuration, as the program loads it.
+ * @param baseline The Conv.dat of the Fortran project.
+ * @return The text of the Conv.dat.
  */
-inline std::string renderConvDat(const Json& j, const fs::path& baseline) {
+inline std::string renderConvDat(const SimulationConfig& config, const fs::path& baseline) {
     std::ifstream in(baseline);
     if (!in) throw std::runtime_error("Cannot open baseline " + baseline.string());
     std::vector<std::string> base;
     for (std::string s; std::getline(in, s);) base.push_back(s);
     if (base.size() < 27) throw std::runtime_error("Baseline Conv.dat needs at least 27 lines");
-    const auto n = j.value("numerics", Json::object());
-    const auto d = j.value("diagnostics", Json::object());
-    const auto ta = j.value("time_averaging", Json::object());
-    const auto restart = j.value("restart", Json::object());
-    const auto mesh = j.value("mesh", Json::object());
-    const auto output = j.value("output", Json::object());
-    if (restart.contains("read_from_file") && !restart.at("read_from_file").is_null())
-        throw std::runtime_error("Golden comparison requires fresh starts on both engines");
-    if (mesh.value("stretching_factor", 10.0) != 10.0)
-        throw std::runtime_error("Reference Fortran hardcodes mesh stretching_factor=10");
-    if (!output.value("write_serie_and_history", true))
-        throw std::runtime_error("Golden comparison requires Serie.dat and History.dat");
-    if (n.value("print_every", 1000) < 1)
-        throw std::runtime_error("print_every must be positive (negative means restart in Fortran)");
+    if (config.restartFile) throw std::runtime_error("Golden comparison requires fresh starts on both engines");
+    if (config.meshStretchingFactor != 10.0) throw std::runtime_error("Reference Fortran hardcodes a mesh tanh clustering strength of 10");
+    if (!config.writeSerieAndHistory) throw std::runtime_error("Golden comparison requires Serie.dat and History.dat");
+    if (config.printEvery < 1) throw std::runtime_error("print_every_n_steps must be positive (negative means restart in Fortran)");
 
     std::vector<std::string> lines;
     const auto real = [&](double x) { lines.push_back(fortranReal(x)); };
     const auto integer = [&](int x) { lines.push_back(fortranInt(x)); };
     /* cfdSolver has no setting for the Biot number, which nothing in the original uses, so Conv.dat gets the 0 that its shipped file has. */
-    for (const char* k : {"aspect_ratio", "width_ratio", "grashof"}) real(j.at("physics").at(k).get<double>());
+    real(config.aspectRatio);
+    real(config.widthRatio);
+    real(config.grashof);
     real(0.0);
-    for (const char* k : {"prandtl", "hartmann"}) real(j.at("physics").at(k).get<double>());
-    for (const char* k : {"Nx", "Ny", "Nz"}) integer(j.at("grid").at(k).get<int>());
-    real(n.value("eps", 1e-7));
-    real(n.value("eps_convergence", 1e-6));
-    integer(n.value("max_iterations", 9000));
-    real(n.value("time_step", 1e-4));
-    real(n.at("run_duration").get<double>());
-    integer(n.value("print_every", 1000));
-    integer(d.value("run_conservation_checks", false) ? 0 : 1);
+    real(config.prandtl);
+    real(config.hartmann);
+    for (size_t axis = 0; axis < 3; ++axis) integer(config.gridIntervals[axis]);
+    real(1e-7); /* Eps, which cfdSolver has no setting for. */
+    real(config.epsConvergence);
+    integer(config.maxIterations);
+    real(config.timeStep);
+    real(config.runDuration);
+    integer(config.printEvery);
+    integer(config.runConservationChecks ? 0 : 1);
     integer(0);
-    integer(j.at("temperature").value("stationary", false) ? 0 : 1);
-    for (const char* section : {"temperature", "potential"})
-        for (const char* k : {"boundary_x", "boundary_y", "boundary_z"})
-            integer(boundary(j.at(section), k));
+    integer(config.temperatureStationary ? 0 : 1);
+    for (const WallBoundaries* walls : {&config.temperatureBoundaries, &config.potentialBoundaries})
+        for (size_t axis = 0; axis < 3; ++axis) integer(boundary(*walls, axis));
     lines.push_back(base.at(24)); /* Ncpus, not a physical parameter. */
-    integer(ta.value("enabled", false) ? 0 : 1);
-    const auto frequencies = ta.value("fourier_frequencies", std::vector<double>{});
-    integer(static_cast<int>(frequencies.size()));
-    for (double f : frequencies) real(f);
+    integer(config.timeAveragingEnabled ? 0 : 1);
+    integer(static_cast<int>(config.fourierFrequencies.size()));
+    for (double f : config.fourierFrequencies) real(f);
     std::ostringstream out;
     for (const auto& line : lines) out << line << '\n';
     return out.str();
@@ -501,7 +499,7 @@
  *
  * Catches e.g. G15.8/I5 truncation or using a different executable.
  */
-inline Comparison verifyFortranEcho(const fs::path& report, const Json& j) {
+inline Comparison verifyFortranEcho(const fs::path& report, const SimulationConfig& config) {
     Comparison result;
     const auto r = readReport(report);
     const auto check = [&](const char* label, double expected) {
@@ -515,14 +513,13 @@
             compareNumber(result, std::string("Fortran input echo: ") + label, it->second, exact.str(), false, 1e-7);
         }
     };
-    const std::vector<std::pair<const char*, const char*>> physics = {
-        {"Aspect Ratio", "aspect_ratio"}, {"Width Ratio", "width_ratio"}, {"Grashof number", "grashof"},
-        {"Prandtl number", "prandtl"}, {"Hartmann number", "hartmann"}};
-    for (const auto& p : physics) check(p.first, j.at("physics").at(p.second).get<double>());
-    const auto n = j.at("numerics");
-    check("Initial time step", n.value("time_step", 1e-4));
-    check("Time interval", n.at("run_duration").get<double>());
-    check("Print step", n.value("print_every", 1000));
+    const std::vector<std::pair<const char*, double>> physics = {
+        {"Aspect Ratio", config.aspectRatio}, {"Width Ratio", config.widthRatio}, {"Grashof number", config.grashof},
+        {"Prandtl number", config.prandtl}, {"Hartmann number", config.hartmann}};
+    for (const auto& p : physics) check(p.first, p.second);
+    check("Initial time step", config.timeStep);
+    check("Time interval", config.runDuration);
+    check("Print step", config.printEvery);
     return result;
 }
 } // namespace cfd_golden
diff -ruN work13/Tests/cfdSolver/golden_configs/all_3d.cpp.json work14/Tests/cfdSolver/golden_configs/all_3d.cpp.json
--- work13/Tests/cfdSolver/golden_configs/all_3d.cpp.json	2026-12-09 21:05:02.158464038 -0500
+++ work14/Tests/cfdSolver/golden_configs/all_3d.cpp.json	2026-12-10 11:19:43.095014656 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": false
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": false
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/base_example_config.json work14/Tests/cfdSolver/golden_configs/base_example_config.json
--- work13/Tests/cfdSolver/golden_configs/base_example_config.json	2026-12-09 21:05:08.847487603 -0500
+++ work14/Tests/cfdSolver/golden_configs/base_example_config.json	2026-12-10 11:19:43.108864365 -0500
@@ -1,31 +1,88 @@
 {
-  "grid": { "Nx": 100, "Ny": 100, "Nz": 100 },
+  "grid_length": {
+    "x": 100,
+    "y": 100,
+    "z": 100
+  },
   "physics": {
-    "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1.85185185e7,
-    "prandtl": 0.054, "hartmann": 1000.0
+    "aspect_ratio": 1.0,
+    "width_ratio": 1.0,
+    "grashof": 18518518.5,
+    "prandtl": 0.054,
+    "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
-  "diagnostics": { "run_conservation_checks": false },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
+  },
+  "time_averaging": {
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
+      1.17114,
+      3.32
+    ]
+  },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
   },
-  "potential": {
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
+  "output": {
+    "write_serie_dat_and_history_dat": true
   },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
   "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 0, "use_thomas_algorithm": true },
-    "vz":          { "device": 0, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 0, "use_thomas_algorithm": false }
-  },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "write_serie_and_history": true }
+    "temperature": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+    },
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
+    },
+    "pressure": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+    },
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+    }
+  }
 }
diff -ruN work13/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json work14/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json
--- work13/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json	2026-12-09 21:05:02.158699406 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json	2026-12-10 11:19:43.121008599 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "neumann",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "neumann",
+    "x2": "neumann",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json work14/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json
--- work13/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json	2026-12-09 21:05:02.158857571 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json	2026-12-10 11:19:43.132174591 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "dirichlet",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "dirichlet",
+    "y2": "dirichlet",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json work14/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json
--- work13/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json	2026-12-09 21:05:02.159028125 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json	2026-12-10 11:19:43.143632795 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "dirichlet"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "dirichlet",
+    "z2": "dirichlet"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json work14/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json
--- work13/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json	2026-12-09 21:05:02.159174995 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json	2026-12-10 11:19:43.155635689 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "neumann",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "neumann",
+    "x2": "neumann",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json work14/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json
--- work13/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json	2026-12-09 21:05:02.159322783 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json	2026-12-10 11:19:43.167827101 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "dirichlet",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "dirichlet",
+    "y2": "dirichlet",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json work14/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json
--- work13/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json	2026-12-09 21:05:02.159469001 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json	2026-12-10 11:19:43.179420145 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "dirichlet"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "dirichlet",
+    "z2": "dirichlet"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/box_ratios.cpp.json work14/Tests/cfdSolver/golden_configs/box_ratios.cpp.json
--- work13/Tests/cfdSolver/golden_configs/box_ratios.cpp.json	2026-12-09 21:05:02.159611187 -0500
+++ work14/Tests/cfdSolver/golden_configs/box_ratios.cpp.json	2026-12-10 11:19:43.190350700 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 2.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json work14/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json
--- work13/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json	2026-12-09 21:05:02.159756878 -0500
+++ work14/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json	2026-12-10 11:19:43.202607198 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,68 +12,78 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true,
+    "write_tecplot_field_snapshots_at_end_of_run": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true,
-    "write_field_snapshots": true
   }
 }
diff -ruN work13/Tests/cfdSolver/golden_configs/gr_high.cpp.json work14/Tests/cfdSolver/golden_configs/gr_high.cpp.json
--- work13/Tests/cfdSolver/golden_configs/gr_high.cpp.json	2026-12-09 21:05:02.159901149 -0500
+++ work14/Tests/cfdSolver/golden_configs/gr_high.cpp.json	2026-12-10 11:19:43.214553100 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/gr_low.cpp.json work14/Tests/cfdSolver/golden_configs/gr_low.cpp.json
--- work13/Tests/cfdSolver/golden_configs/gr_low.cpp.json	2026-12-09 21:05:02.160111923 -0500
+++ work14/Tests/cfdSolver/golden_configs/gr_low.cpp.json	2026-12-10 11:19:43.226330011 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/grid_030.cpp.json work14/Tests/cfdSolver/golden_configs/grid_030.cpp.json
--- work13/Tests/cfdSolver/golden_configs/grid_030.cpp.json	2026-12-09 21:05:02.160298150 -0500
+++ work14/Tests/cfdSolver/golden_configs/grid_030.cpp.json	2026-12-10 11:19:43.237671189 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 30,
-    "Ny": 30,
-    "Nz": 30
+  "grid_length": {
+    "x": 30,
+    "y": 30,
+    "z": 30
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/grid_050.cpp.json work14/Tests/cfdSolver/golden_configs/grid_050.cpp.json
--- work13/Tests/cfdSolver/golden_configs/grid_050.cpp.json	2026-12-09 21:05:02.160464355 -0500
+++ work14/Tests/cfdSolver/golden_configs/grid_050.cpp.json	2026-12-10 11:19:43.249711017 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 50,
-    "Ny": 50,
-    "Nz": 50
+  "grid_length": {
+    "x": 50,
+    "y": 50,
+    "z": 50
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/grid_100.cpp.json work14/Tests/cfdSolver/golden_configs/grid_100.cpp.json
--- work13/Tests/cfdSolver/golden_configs/grid_100.cpp.json	2026-12-09 21:05:02.160609453 -0500
+++ work14/Tests/cfdSolver/golden_configs/grid_100.cpp.json	2026-12-10 11:19:43.262048385 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 100,
-    "Ny": 100,
-    "Nz": 100
+  "grid_length": {
+    "x": 100,
+    "y": 100,
+    "z": 100
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/ha_high.cpp.json work14/Tests/cfdSolver/golden_configs/ha_high.cpp.json
--- work13/Tests/cfdSolver/golden_configs/ha_high.cpp.json	2026-12-09 21:05:02.160757209 -0500
+++ work14/Tests/cfdSolver/golden_configs/ha_high.cpp.json	2026-12-10 11:19:43.282428798 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 2000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/ha_low.cpp.json work14/Tests/cfdSolver/golden_configs/ha_low.cpp.json
--- work13/Tests/cfdSolver/golden_configs/ha_low.cpp.json	2026-12-09 21:05:02.160896296 -0500
+++ work14/Tests/cfdSolver/golden_configs/ha_low.cpp.json	2026-12-10 11:19:43.295179469 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 500.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/non_cubic.cpp.json work14/Tests/cfdSolver/golden_configs/non_cubic.cpp.json
--- work13/Tests/cfdSolver/golden_configs/non_cubic.cpp.json	2026-12-09 21:05:02.161067081 -0500
+++ work14/Tests/cfdSolver/golden_configs/non_cubic.cpp.json	2026-12-10 11:19:43.306241643 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 30,
-    "Ny": 40,
-    "Nz": 50
+  "grid_length": {
+    "x": 30,
+    "y": 40,
+    "z": 50
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json work14/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json
--- work13/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json	2026-12-09 21:05:02.161210964 -0500
+++ work14/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json	2026-12-10 11:19:43.318027600 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json work14/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json
--- work13/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json	2026-12-09 21:05:02.161355804 -0500
+++ work14/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json	2026-12-10 11:19:43.331323370 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,68 +12,78 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true,
+    "write_tecplot_field_snapshots_at_end_of_run": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true,
-    "write_field_snapshots": true
   }
 }
diff -ruN work13/Tests/cfdSolver/golden_configs/pr_high.cpp.json work14/Tests/cfdSolver/golden_configs/pr_high.cpp.json
--- work13/Tests/cfdSolver/golden_configs/pr_high.cpp.json	2026-12-09 21:05:02.161502685 -0500
+++ work14/Tests/cfdSolver/golden_configs/pr_high.cpp.json	2026-12-10 11:19:43.344624875 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/pr_low.cpp.json work14/Tests/cfdSolver/golden_configs/pr_low.cpp.json
--- work13/Tests/cfdSolver/golden_configs/pr_low.cpp.json	2026-12-09 21:05:02.161658474 -0500
+++ work14/Tests/cfdSolver/golden_configs/pr_low.cpp.json	2026-12-10 11:19:43.358143258 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/print_every_100.cpp.json work14/Tests/cfdSolver/golden_configs/print_every_100.cpp.json
--- work13/Tests/cfdSolver/golden_configs/print_every_100.cpp.json	2026-12-09 21:05:02.161837928 -0500
+++ work14/Tests/cfdSolver/golden_configs/print_every_100.cpp.json	2026-12-10 11:19:43.372188443 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 100
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 100
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json work14/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json
--- work13/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json	2026-12-09 21:05:02.162004749 -0500
+++ work14/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json	2026-12-10 11:19:43.386148658 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": true,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": true
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/golden_configs/time_averaging.cpp.json work14/Tests/cfdSolver/golden_configs/time_averaging.cpp.json
--- work13/Tests/cfdSolver/golden_configs/time_averaging.cpp.json	2026-12-09 21:05:02.162161356 -0500
+++ work14/Tests/cfdSolver/golden_configs/time_averaging.cpp.json	2026-12-10 11:19:43.398715845 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": true,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": true,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
 }
diff -ruN work13/Tests/cfdSolver/golden_configs/time_step_half.cpp.json work14/Tests/cfdSolver/golden_configs/time_step_half.cpp.json
--- work13/Tests/cfdSolver/golden_configs/time_step_half.cpp.json	2026-12-09 21:05:02.162299571 -0500
+++ work14/Tests/cfdSolver/golden_configs/time_step_half.cpp.json	2026-12-10 11:19:43.412631143 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 5e-05,
-    "run_duration": 0.05,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 5e-05,
+    "delta_t": 0.05,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work13/Tests/cfdSolver/test_config.cpp work14/Tests/cfdSolver/test_config.cpp
--- work13/Tests/cfdSolver/test_config.cpp	2026-12-09 21:08:19.155155491 -0500
+++ work14/Tests/cfdSolver/test_config.cpp	2026-12-10 11:28:29.978730047 -0500
@@ -13,6 +13,8 @@
 #include <fstream>
 #include <set>
 #include <string>
+#include <utility>
+#include <vector>
 
 namespace {
 
@@ -31,36 +33,43 @@
     std::string path_;
 };
 
+/// @return The JSON of a section that gives both walls of each axis one kind: `x` for the two walls along x, `y` for those along y and `z` for those along z.
+std::string wallsJson(const std::string& x, const std::string& y, const std::string& z) {
+    const std::vector<std::pair<std::string, std::string>> kinds = {{"x", x}, {"y", y}, {"z", z}};
+    std::string json;
+    for (const auto& [axis, kind] : kinds)
+        for (const char* wall : {"1", "2"}) json += (json.empty() ? "{" : ",") + std::string("\"") + axis + wall + "\":\"" + kind + "\"";
+    return json + "}";
+}
+
 constexpr const char* kRealSettingsJson = R"({
-  "grid": { "Nx": 100, "Ny": 100, "Nz": 100 },
+  "grid_length": { "x": 100, "y": 100, "z": 100 },
   "physics": {
     "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1.85185185e7,
     "prandtl": 0.054, "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
-  },
-  "diagnostics": { "run_conservation_checks": false },
-  "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "neumann", "boundary_y": "neumann", "boundary_z": "neumann"
+    "stop_early_when_largest_residual_is_below": 0.000001, "maximum_number_of_time_steps": 9000,
+    "time_step_size": 0.0001, "delta_t": 0.1, "print_every_n_steps": 1000
   },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
+  "diagnostics": { "print_conservation_checks_to_terminal": false },
+  "temperature": { "solve_as_stationary_without_time_derivative": false },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "time_averaging": { "accumulate_time_averages_and_fourier_modes": false, "fourier_angular_frequencies": [1.17114, 3.32] },
   "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 1, "use_thomas_algorithm": true },
-    "vz":          { "device": 1, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 1, "use_thomas_algorithm": false }
+    "temperature": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
+    "velocity": {
+      "x": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
+      "y": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
+      "z": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true }
+    },
+    "pressure": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false },
+    "electric_potential": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false }
   },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "write_serie_and_history": true }
+  "mesh": { "tanh_clustering_strength_for_all_axes": 10.0 },
+  "restart": { "resume_from_this_restart_file": null, "write_checkpoint_every_this_many_time_steps": 1000 },
+  "output": { "write_serie_dat_and_history_dat": true }
 })";
 
 } // namespace
@@ -120,9 +129,9 @@
 TEST(SimulationConfigTest, MissingRequiredSectionThrowsClearError) {
     TempJsonFile file("test_missing_grid.json",
         R"({"physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
-        R"("temperature":{"boundary_x":"dirichlet","boundary_y":"dirichlet","boundary_z":"dirichlet"},)"
-        R"("potential":{"boundary_x":"neumann","boundary_y":"neumann","boundary_z":"neumann"},)"
-        R"("numerics":{"run_duration":0.1}})");
+        R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
+        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "," +
+        R"("numerics":{"delta_t":0.1}})");
 
     try {
         SimulationConfig::loadFromFile(file.path());
@@ -134,11 +143,11 @@
 
 TEST(SimulationConfigTest, BadBoundaryKindThrowsClearError) {
     TempJsonFile file("test_bad_bc.json",
-        R"({"grid":{"Nx":10,"Ny":10,"Nz":10},)"
+        R"({"grid_length":{"x":10,"y":10,"z":10},)"
         R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
-        R"("numerics":{"run_duration":0.1},)"
-        R"("temperature":{"boundary_x":"neuman","boundary_y":"dirichlet","boundary_z":"dirichlet"},)"
-        R"("potential":{"boundary_x":"neumann","boundary_y":"neumann","boundary_z":"neumann"}})");
+        R"("numerics":{"delta_t":0.1},)"
+        R"("temperature_boundary":)" + wallsJson("neuman", "dirichlet", "dirichlet") + "," +
+        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");
 
     try {
         SimulationConfig::loadFromFile(file.path());
@@ -151,11 +160,11 @@
 
 TEST(SimulationConfigTest, DefaultsApplyForMinimalConfig) {
     TempJsonFile file("test_minimal.json",
-        R"({"grid":{"Nx":20,"Ny":20,"Nz":20},)"
+        R"({"grid_length":{"x":20,"y":20,"z":20},)"
         R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1e7,"prandtl":0.054,"hartmann":1000},)"
-        R"("numerics":{"run_duration":0.05},)"
-        R"("temperature":{"boundary_x":"dirichlet","boundary_y":"dirichlet","boundary_z":"dirichlet"},)"
-        R"("potential":{"boundary_x":"neumann","boundary_y":"neumann","boundary_z":"neumann"}})");
+        R"("numerics":{"delta_t":0.05},)"
+        R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
+        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");
 
     SimulationConfig minimal = SimulationConfig::loadFromFile(file.path());
 
diff -ruN work13/Tests/cfdSolver/test_config_restart.cpp work14/Tests/cfdSolver/test_config_restart.cpp
--- work13/Tests/cfdSolver/test_config_restart.cpp	2026-12-08 18:55:32.000000000 -0500
+++ work14/Tests/cfdSolver/test_config_restart.cpp	2026-12-10 11:28:55.597221193 -0500
@@ -1,7 +1,7 @@
 /**
  * @file test_config_restart.cpp
- * @brief GoogleTest suite for the restart section of the configuration: the defaults, every setting by its long name and by the
- * names older files used, the spellings of the file formats, and the combinations that the configuration refuses.
+ * @brief GoogleTest suite for the restart section of the configuration: the defaults, every setting by its long name, the names of the
+ * file formats, and the combinations that the configuration refuses.
  *
  * The configurations are written as JSON text and loaded as a person's file would be, so these tests
  * go through the table that documents the settings as well as through the loader.
@@ -15,12 +15,12 @@
 /// @return A configuration with only what is required, with `restartSection` as the text of the restart section (or empty for none).
 std::string configWith(const std::string& restartSection) {
     return std::string(R"({
-  "grid": { "grid_length_x": 8, "grid_length_y": 8, "grid_length_z": 8 },
+  "grid_length": { "x": 8, "y": 8, "z": 8 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 0.01 },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })") +
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })") +
            (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
 }
 
@@ -69,28 +69,13 @@
     EXPECT_FALSE(config.alsoWriteConvDdd) << "the default is on, so a file that says false must be what turns it off";
 }
 
-TEST(RestartConfigTest, TheNamesOlderFilesUsedStillWork) {
-    const SimulationConfig config = load(R"({
-      "read_from_file": "old.cfdc",
-      "interpolate_restart_onto_this_grid": true,
-      "write_checkpoint_every": 40,
-      "also_write_conv_ddd": false })");
-    ASSERT_TRUE(config.restartFile.has_value());
-    EXPECT_EQ(*config.restartFile, "old.cfdc");
-    EXPECT_TRUE(config.interpolateRestartOntoThisGrid);
-    EXPECT_EQ(config.checkpointEvery, 40);
-    EXPECT_FALSE(config.alsoWriteConvDdd) << "the default is on, so the old name must be what turns it off";
-}
-
-TEST(RestartConfigTest, EachSpellingOfEachFileFormatIsAccepted) {
-    const std::pair<const char*, RestartFormat> spellings[] = {
-        {"detect_from_the_file_itself", RestartFormat::DetectFromFile}, {"detect", RestartFormat::DetectFromFile},
-        {"this_programs_checkpoint", RestartFormat::Cfdc},              {"cfdc", RestartFormat::Cfdc},
-        {"original_fortran_conv_ddd", RestartFormat::AlexConvDdd},      {"alex_conv_ddd", RestartFormat::AlexConvDdd},
-        {"conv_ddd", RestartFormat::AlexConvDdd}};
-    for (const auto& [spelling, expected] : spellings) {
-        const SimulationConfig config = load(std::string(R"({ "resume_from_this_restart_file": "f", "restart_file_format": ")") + spelling + "\" }");
-        EXPECT_EQ(config.restartFormat, expected) << spelling;
+TEST(RestartConfigTest, EachFileFormatIsAcceptedByItsName) {
+    const std::pair<const char*, RestartFormat> names[] = {{"detect_from_the_file_itself", RestartFormat::DetectFromFile},
+                                                           {"this_programs_checkpoint", RestartFormat::Cfdc},
+                                                           {"original_fortran_conv_ddd", RestartFormat::AlexConvDdd}};
+    for (const auto& [name, expected] : names) {
+        const SimulationConfig config = load(std::string(R"({ "resume_from_this_restart_file": "f", "restart_file_format": ")") + name + "\" }");
+        EXPECT_EQ(config.restartFormat, expected) << name;
     }
 }
 
@@ -110,10 +95,10 @@
     const std::string interpolate = problemsOf(R"({ "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
     EXPECT_TRUE(contains(interpolate, "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")) << interpolate;
 
-    const std::string format = problemsOf(R"({ "restart_file_format": "cfdc" })");
+    const std::string format = problemsOf(R"({ "restart_file_format": "this_programs_checkpoint" })");
     EXPECT_TRUE(contains(format, "restart.restart_file_format")) << format;
 
-    const std::string all = problemsOf(R"({ "reset_clock_to_zero_after_reading": true, "restart_file_format": "cfdc",
+    const std::string all = problemsOf(R"({ "reset_clock_to_zero_after_reading": true, "restart_file_format": "this_programs_checkpoint",
                                            "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
     EXPECT_TRUE(contains(all, "3 problems")) << all;
 }
@@ -125,7 +110,7 @@
 }
 
 TEST(RestartConfigTest, ARestartFileMayBeNamedWithAnyOfTheOptionsTogether) {
-    const SimulationConfig config = load(R"({ "resume_from_this_restart_file": "x.ddd", "restart_file_format": "conv_ddd",
+    const SimulationConfig config = load(R"({ "resume_from_this_restart_file": "x.ddd", "restart_file_format": "original_fortran_conv_ddd",
         "reset_clock_to_zero_after_reading": true, "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
     EXPECT_TRUE(config.restartFile.has_value());
     EXPECT_TRUE(config.restartResetClock);
diff -ruN work13/Tests/cfdSolver/test_config_schema.cpp work14/Tests/cfdSolver/test_config_schema.cpp
--- work13/Tests/cfdSolver/test_config_schema.cpp	2026-12-10 11:01:54.795931872 -0500
+++ work14/Tests/cfdSolver/test_config_schema.cpp	2026-12-10 11:38:29.327938182 -0500
@@ -142,30 +142,6 @@
     return document;
 }
 
-/// @return `document` with the section at the dotted path `from` moved to the dotted path `to`.
-json withSectionMoved(json document, const std::string& from, const std::string& to) {
-    const auto parentOf = [&document](const std::string& path, bool create) -> json* {
-        json* node = &document;
-        std::stringstream parts(path);
-        std::string part, next;
-        std::getline(parts, part, '.');
-        while (std::getline(parts, next, '.')) {
-            if (!create && !node->contains(part)) return nullptr;
-            node = &(*node)[part];
-            part = next;
-        }
-        return node;
-    };
-    const auto lastPart = [](const std::string& path) { return path.substr(path.find_last_of('.') == std::string::npos ? 0 : path.find_last_of('.') + 1); };
-    json* source = parentOf(from, false);
-    EXPECT_NE(source, nullptr) << from;
-    if (!source) return document;
-    const json moved = (*source)[lastPart(from)];
-    source->erase(lastPart(from));
-    (*parentOf(to, true))[lastPart(to)] = moved;
-    return document;
-}
-
 /// @return A value for the setting that is legal and differs from `current`. A list's numbers lie between 0 and 1, which is inside the cavity of every document here, because the lists of extra history probe positions must.
 json alternativeValue(const Setting& setting, const json& current) {
     switch (setting.kind) {
@@ -307,28 +283,16 @@
             << "names are lower case words joined by underscores";
         EXPECT_TRUE(setting.name[0] >= 'a' && setting.name[0] <= 'z');
         EXPECT_TRUE(seen.insert(setting.path()).second) << "two settings share this path";
-        for (const std::string& earlier : setting.earlierNames) {
-            EXPECT_TRUE(seen.insert(setting.section + "." + earlier).second) << "earlier name " << earlier << " is also in use";
-        }
     }
 }
 
-TEST(ConfigSchemaTest, EverySettingCanBeFoundByItsNameAndByEachEarlierName) {
+TEST(ConfigSchemaTest, EverySettingAndEverySectionCanBeFoundByItsName) {
     for (const Setting& setting : config_schema::allSettings()) {
         EXPECT_EQ(config_schema::findSetting(setting.section, setting.name), &setting) << setting.path();
-        for (const std::string& earlier : setting.earlierNames) {
-            EXPECT_EQ(config_schema::findSetting(setting.section, earlier), &setting) << setting.path() << " as " << earlier;
-        }
-        const config_schema::SectionInfo* section = config_schema::findSection(setting.section);
-        ASSERT_NE(section, nullptr);
-        for (const std::string& earlierSection : section->earlierPaths)
-            EXPECT_EQ(config_schema::findSetting(earlierSection, setting.name), &setting) << setting.path() << " under " << earlierSection;
+        EXPECT_NE(config_schema::findSection(setting.section), nullptr) << setting.path();
     }
-    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
-        EXPECT_EQ(config_schema::findSection(section.path), &section) << section.path;
-        for (const std::string& earlier : section.earlierPaths) EXPECT_EQ(config_schema::findSection(earlier), &section) << earlier;
-    }
-    EXPECT_EQ(config_schema::findSetting("grid", "no_such_setting"), nullptr);
+    for (const config_schema::SectionInfo& section : config_schema::allSections()) EXPECT_EQ(config_schema::findSection(section.path), &section) << section.path;
+    EXPECT_EQ(config_schema::findSetting("grid_length", "no_such_setting"), nullptr);
     EXPECT_EQ(config_schema::findSetting("no_such_section", "grid_size"), nullptr);
     EXPECT_EQ(config_schema::findSection("no_such_section"), nullptr);
 }
@@ -449,47 +413,23 @@
         const config_schema::LoadedConfig loaded = config_schema::loadConfig(with(document, setting.section, setting.name, wanted).dump(), "the test");
         EXPECT_EQ(setting.valueOf(loaded.config), wanted);
         EXPECT_TRUE(loaded.settingsGivenByFile.count(setting.path()));
-        for (const std::string& earlier : setting.earlierNames) {
-            const config_schema::LoadedConfig byEarlierName =
-                config_schema::loadConfig(with(without(document, setting.section, setting.name), setting.section, earlier, wanted).dump(), "the test");
-            EXPECT_EQ(setting.valueOf(byEarlierName.config), wanted) << "earlier name " << earlier;
-            EXPECT_TRUE(byEarlierName.settingsGivenByFile.count(setting.path())) << "the earlier name " << earlier << " is reported under the current one";
-        }
     }
 }
 
-TEST(ConfigSchemaTest, EverySectionIsAlsoReadUnderEachEarlierPath) {
-    const json canonical = documentWithWhatTheSwitchesNeed();
-    const SimulationConfig expected = load(canonical);
-    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
-        for (const std::string& earlier : section.earlierPaths) {
-            SCOPED_TRACE(section.path + " as " + earlier);
-            const SimulationConfig moved = load(withSectionMoved(canonical, section.path, earlier));
-            for (const Setting& setting : config_schema::allSettings())
-                EXPECT_EQ(setting.valueOf(moved), setting.valueOf(expected)) << setting.path();
-        }
-    }
-}
-
-TEST(ConfigSchemaTest, ChoicesAreCaseInsensitiveAndAcceptTheSpellingsEarlierFilesUsed) {
-    bool anySpelling = false;
+TEST(ConfigSchemaTest, ChoicesAreCaseInsensitive) {
     for (const Setting& setting : config_schema::allSettings()) {
         if (setting.kind != ValueKind::Choice) continue;
         for (const config_schema::ChoiceOption& option : setting.choices) {
             SCOPED_TRACE(setting.path() + " = " + option.name);
             std::string upper = option.name;
             std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) { return (char)std::toupper(c); });
-            std::vector<std::string> spellings = {option.name, upper};
-            for (const std::string& other : option.otherSpellings) spellings.push_back(other);
-            anySpelling = anySpelling || !option.otherSpellings.empty();
-            for (const std::string& spelling : spellings) {
+            for (const std::string& spelling : {option.name, upper}) {
                 const config_schema::LoadedConfig loaded =
                     config_schema::loadConfig(with(documentWithWhatTheSwitchesNeed(), setting.section, setting.name, spelling).dump(), "the test");
                 EXPECT_EQ(setting.valueOf(loaded.config), json(option.name)) << "spelled \"" << spelling << "\"";
             }
         }
     }
-    EXPECT_TRUE(anySpelling);
 }
 
 // ------------------------------------------------------------------------------------------------------------------
@@ -646,11 +586,7 @@
             EXPECT_TRUE(printsSentence(printed, setting.details)) << "the whole story is printed, not a part";
             if (!setting.fortranOrigin.empty()) EXPECT_TRUE(printsSentence(printed, "Fortran: " + setting.fortranOrigin));
             if (!setting.cost.empty()) EXPECT_TRUE(printsSentence(printed, "Cost: " + setting.cost));
-            for (const std::string& earlier : setting.earlierNames) EXPECT_TRUE(contains(printed, earlier)) << "the earlier name " << earlier;
-            for (const config_schema::ChoiceOption& option : setting.choices) {
-                EXPECT_TRUE(printsSentence(printed, option.meaning)) << option.name;
-                for (const std::string& other : option.otherSpellings) EXPECT_TRUE(contains(printed, "\"" + other + "\"")) << option.name << " also spelt " << other;
-            }
+            for (const config_schema::ChoiceOption& option : setting.choices) EXPECT_TRUE(printsSentence(printed, option.meaning)) << option.name;
         }
         EXPECT_FALSE(contains(list, "(required)")) << "the list names the settings and says nothing of defaults";
     }
@@ -688,8 +624,6 @@
     EXPECT_TRUE(contains(found, "numerics.print_every_n_steps")) << found;
     EXPECT_EQ(config_schema::renderSearch("IPRINT"), found) << "the search ignores case";
     EXPECT_TRUE(contains(config_schema::renderSearch("Mesh_Intrp"), "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs"));
-    EXPECT_TRUE(contains(config_schema::renderSearch("run_conservation_checks"), "diagnostics.print_conservation_checks_to_terminal"))
-        << "a name an earlier file used finds the setting that now has it";
 }
 
 TEST(ConfigSchemaTest, SearchAlsoReadsTheOneLineSummaries) {
@@ -726,16 +660,13 @@
 
 /**
  * The original reads ItMax and never compares anything with it, so a run of the original has no step limit. The limit is therefore off
- * unless the file turns it on, and giving the number alone, under its old name or its new one, must not end a run: a file that does
- * that asks for what the original does. Files written for earlier versions of this program, which applied the number whenever it
- * was given, have to say so with the switch.
+ * unless the file turns it on, and giving the number alone must not end a run: a file that does that asks for what the original does.
  */
 TEST(ConfigSchemaTest, TheStepLimitEndsARunOnlyWhenTheFileTurnsItOn) {
     json document = fullDocument();
     document["numerics"].erase("stop_run_when_maximum_number_of_time_steps_is_reached");
-    document["numerics"].erase("maximum_number_of_time_steps");
 
-    document["numerics"]["max_iterations"] = 7;
+    document["numerics"]["maximum_number_of_time_steps"] = 7;
     const SimulationConfig numberAlone = load(document);
     EXPECT_EQ(numberAlone.maxIterations, 7);
     EXPECT_FALSE(numberAlone.enforceMaxIterations) << "the number alone must not end a run, as ItMax does not end the original's";
@@ -942,17 +873,17 @@
     EXPECT_FALSE(contains(problems, "restart")) << "nothing optional is demanded";
 }
 
-TEST(ConfigSchemaTest, TheSameSettingGivenByItsNameAndByAnEarlierNameIsRefused) {
-    json document = fullDocument();
-    document["grid"]["Nx"] = 12;
+/// A section may also be written as one key that holds its dots, which gives the same settings; a setting given both ways is refused.
+TEST(ConfigSchemaTest, ASectionWrittenAsOneKeyWithDotsGivesTheSameSettingsAndASettingGivenBothWaysIsRefused) {
+    json document = without(fullDocument(), "gpu", "velocity");
+    document["gpu.velocity.y"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
+    document["gpu"]["velocity"]["x"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
+    document["gpu"]["velocity"]["z"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
+    EXPECT_EQ(problemsOf(document), "");
+    document["gpu"]["velocity"]["y"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 1}});
     const std::string problems = problemsOf(document);
     EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
-    EXPECT_TRUE(contains(problems, "are the same setting, grid_length.x, given twice.")) << problems;
-}
-
-TEST(ConfigSchemaTest, AnEarlierNameIsAcceptedAndTheProblemNamesTheCurrentOne) {
-    const std::string problems = problemsOf(with(without(fullDocument(), "grid_length", "x"), "grid", "Nx", 1));
-    EXPECT_TRUE(contains(problems, "grid.Nx (now named grid_length.x) must be at least 2, but the file gives 1.")) << problems;
+    EXPECT_TRUE(contains(problems, "gpu.velocity.y.gpu_index_that_holds_and_solves_this_field is given twice.")) << problems;
 }
 
 TEST(ConfigSchemaTest, CommentsAreAllowedAndSoAreNotesWhoseNamesBeginWithAnUnderscore) {
@@ -960,14 +891,14 @@
     noted.insert(noted.find('{') + 1, "\n \"_note_to_myself\": \"this entry is ignored\", /* and so is this comment */");
     EXPECT_NO_THROW(config_schema::loadConfig(noted, "the test"));
     json document = fullDocument();
-    document["grid"]["_why_this_grid"] = "chosen to match the Fortran run";
+    document["grid_length"]["_why_this_grid"] = "chosen to match the Fortran run";
     document["_notes"] = json::object({{"anything", json::array({1, 2, 3})}});
     EXPECT_EQ(problemsOf(document), "");
 }
 
 TEST(ConfigSchemaTest, MalformedJsonAndRepeatedKeysAreReportedAsProblemsOfTheFile) {
     try {
-        config_schema::loadConfig("{ \"grid\": { ", "broken.json");
+        config_schema::loadConfig("{ \"grid_length\": { ", "broken.json");
         FAIL() << "malformed JSON must be refused";
     } catch (const std::runtime_error& error) {
         EXPECT_TRUE(contains(error.what(), "Malformed JSON in broken.json")) << error.what();
@@ -1084,9 +1015,9 @@
 
 TEST(ConfigSchemaTest, TheFloatingPointPrecisionIsDoubleUnlessSingleIsChosen) {
     EXPECT_EQ(load(fullDocument()).precision, Precision::Double);
-    for (const char* spelling : {"single", "single_precision", "32_bit", "float", "SINGLE", "Float"})
+    for (const char* spelling : {"single", "SINGLE", "Single"})
         EXPECT_EQ(load(with(fullDocument(), "numerics", "floating_point_precision", spelling)).precision, Precision::Single) << spelling;
-    for (const char* spelling : {"double", "double_precision", "64_bit", "Double"})
+    for (const char* spelling : {"double", "DOUBLE", "Double"})
         EXPECT_EQ(load(with(fullDocument(), "numerics", "floating_point_precision", spelling)).precision, Precision::Double) << spelling;
 }
 
@@ -1297,39 +1228,6 @@
 
 } // namespace
 
-/// The example file that shipped before the default configurations for one and for two GPUs replaced it, in the names it used.
-const char* const kOldExampleConfig = R"JSON({
-  "grid": { "Nx": 100, "Ny": 100, "Nz": 100 },
-  "physics": {
-    "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1.85185185e7,
-    "prandtl": 0.054, "hartmann": 1000.0
-  },
-  "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
-  },
-  "diagnostics": { "run_conservation_checks": false },
-  "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
-  "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 0, "use_thomas_algorithm": true },
-    "vz":          { "device": 0, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 0, "use_thomas_algorithm": false }
-  },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "write_serie_and_history": true, "write_field_snapshots": false }
-})JSON";
-
 /// Every wall has a setting of its own, so a file can give the two walls of an axis different kinds.
 TEST(ConfigSchemaTest, TheTwoWallsOfAnAxisTakeTheirOwnKinds) {
     json document = fullDocument();
@@ -1348,24 +1246,6 @@
     }
 }
 
-/// A file from before the walls were separate gave one kind per axis, under either of its earlier names; both walls of the axis take it.
-TEST(ConfigSchemaTest, AnEarlierFilesSingleKindPerAxisSetsBothWalls) {
-    for (const char* name : {"boundary_x", "boundary_condition_on_x_walls"}) {
-        json document = fullDocument();
-        document.erase("temperature_boundary");
-        document["temperature_boundary"]["y1"] = "neumann";
-        document["temperature_boundary"]["y2"] = "neumann";
-        document["temperature_boundary"]["z1"] = "neumann";
-        document["temperature_boundary"]["z2"] = "neumann";
-        document["temperature"][name] = "neumann";
-        const config_schema::LoadedConfig loaded = config_schema::loadConfig(document.dump(), "the test");
-        EXPECT_EQ(loaded.config.temperatureBoundaries.low.x, BoundaryKind::Neumann) << name;
-        EXPECT_EQ(loaded.config.temperatureBoundaries.high.x, BoundaryKind::Neumann) << name;
-        EXPECT_TRUE(loaded.settingsGivenByFile.count("temperature_boundary.x1")) << name;
-        EXPECT_TRUE(loaded.settingsGivenByFile.count("temperature_boundary.x2")) << name;
-    }
-}
-
 /// Each velocity component has a GPU section of its own, found under gpu.velocity by the letter of its axis.
 TEST(ConfigSchemaTest, EachVelocityComponentIsPlacedUnderGpuVelocityAndItsAxis) {
     json document = fullDocument();
@@ -1383,42 +1263,6 @@
     }
 }
 
-/// Files written before the axis letter became a section of gpu.velocity name the components gpu.velocity_x, y and z, and files before those gpu.vx, vy and vz; both still load.
-TEST(ConfigSchemaTest, TheEarlierSpellingsOfTheVelocitySectionsSetTheSameSettings) {
-    const std::vector<std::pair<std::string, std::string>> spellings = {{"velocity_", "gpu_index_that_holds_and_solves_this_field"}, {"v", "device"}};
-    for (const auto& [sectionStart, deviceName] : spellings) {
-        SCOPED_TRACE(sectionStart);
-        json document = fullDocument();
-        document["gpu"].erase("velocity");
-        for (size_t axis = 0; axis < 3; ++axis) document["gpu"][sectionStart + "xyz"[axis]][deviceName] = (int)axis + 1;
-        const config_schema::LoadedConfig loaded = config_schema::loadConfig(document.dump(), "the test");
-        for (size_t axis = 0; axis < 3; ++axis) {
-            EXPECT_EQ(loaded.config.gpuVelocity[axis].device, (int)axis + 1) << "xyz"[axis];
-            EXPECT_TRUE(loaded.settingsGivenByFile.count(std::string("gpu.velocity.") + "xyz"[axis] + ".gpu_index_that_holds_and_solves_this_field"));
-        }
-    }
-}
-
-/// Every file written for an earlier version must still load: each earlier path gives the same setting a value, and a section the program no longer has is an earlier group.
-TEST(ConfigSchemaTest, EveryEarlierPathLoadsAsTheSettingItNames) {
-    for (const Setting& setting : config_schema::allSettings()) {
-        for (const std::string& earlier : setting.earlierPaths) {
-            SCOPED_TRACE(setting.path() + " written as " + earlier);
-            const std::vector<const Setting*> sharing = config_schema::findSettingsEarlierWrittenAt(earlier);
-            ASSERT_FALSE(sharing.empty());
-            if (sharing.size() > 1) continue; // a single value for several walls: the test above
-            json document = fullDocument();
-            document[setting.section].erase(setting.name);
-            if (document[setting.section].empty()) document.erase(setting.section);
-            const size_t dot = earlier.find('.');
-            document[earlier.substr(0, dot)][earlier.substr(dot + 1)] = setting.valueOf(config_schema::loadConfig(fullDocument().dump(), "the test").config);
-            const config_schema::LoadedConfig loaded = config_schema::loadConfig(document.dump(), "the test");
-            EXPECT_TRUE(loaded.settingsGivenByFile.count(setting.path()));
-            EXPECT_EQ(setting.valueOf(loaded.config), setting.valueOf(config_schema::loadConfig(fullDocument().dump(), "the test").config));
-        }
-    }
-}
-
 /// The two files are run by their names, and they are copies of what the table of settings renders; a copy that has fallen behind it would tell Alex something untrue.
 TEST(ShippedConfigFilesTest, TheTwoDefaultConfigFilesAreWhatTheTableOfSettingsRenders) {
     for (config_schema::ExampleFor machine : bothMachines()) {
@@ -1625,10 +1469,7 @@
             span.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos;
         if (looksLikeALongName) {
             bool exists = false;
-            for (const auto& setting : config_schema::allSettings()) {
-                exists |= setting.name == span;
-                for (const auto& earlier : setting.earlierNames) exists |= earlier == span;
-            }
+            for (const auto& setting : config_schema::allSettings()) exists |= setting.name == span;
             EXPECT_TRUE(exists) << fileName << " names " << span << ", which no setting is called";
             ++found.bareNames;
         }
@@ -1737,38 +1578,6 @@
     EXPECT_GT(marker, after) << "the settings come under the heading of section 5, which is the last";
 }
 
-/**
- * Alex starts from the default configuration for his computer, so rewriting it must not change the case it describes, except where it has been
- * made to follow the Conv.dat that the original ships with. The old example ran on a machine with one GPU, where every field has to be on GPU 0,
- * so it is the file for one GPU that has to mean what it meant; the file for two GPUs differs from it in the GPU of each field and in nothing else.
- *
- * One such change has been made: the electric potential's boundary on both x walls was dirichlet in the old file and is neumann in the
- * Conv.dat, whose EVD_Pot is 1 on every axis. The old file's max_iterations, which earlier versions applied as a step limit, is now
- * only a number that nothing applies unless the switch for the limit is on, as the original's ItMax is; the old file never turned the
- * switch on, because it had none.
- */
-TEST(ShippedConfigFilesTest, TheDefaultConfigFileForOneGpuMeansWhatTheOldExampleMeantExceptWhereItNowFollowsTheOriginalsConvDat) {
-    const config_schema::LoadedConfig before = config_schema::loadConfig(kOldExampleConfig, "the old example_config.json");
-    const std::string fileName = config_schema::exampleFileName(config_schema::ExampleFor::OneGpu);
-    const config_schema::LoadedConfig after = config_schema::loadConfig(wholeFile(shippedExampleFilePath(config_schema::ExampleFor::OneGpu)), fileName);
-    const std::map<std::string, std::pair<json, json>> changedToFollowConvDat = {
-        {"electric_potential_boundary.x1", {json("dirichlet"), json("neumann")}},
-        {"electric_potential_boundary.x2", {json("dirichlet"), json("neumann")}}};
-    for (const Setting& setting : config_schema::allSettings()) {
-        const auto changed = changedToFollowConvDat.find(setting.path());
-        if (changed == changedToFollowConvDat.end()) {
-            EXPECT_EQ(setting.valueOf(after.config), setting.valueOf(before.config)) << setting.path();
-        } else {
-            EXPECT_EQ(setting.valueOf(before.config), changed->second.first) << setting.path() << " in the old example";
-            EXPECT_EQ(setting.valueOf(after.config), changed->second.second) << setting.path() << " in the new example";
-        }
-    }
-    EXPECT_FALSE(before.config.enforceMaxIterations) << "the old example gave the number alone, which no longer ends a run";
-    EXPECT_FALSE(after.config.enforceMaxIterations);
-    EXPECT_EQ(after.config.maxIterations, before.config.maxIterations);
-    EXPECT_EQ(after.config.fieldDevices(), std::set<int>{0}) << "the example would not run on a machine with one GPU";
-}
-
 namespace {
 
 /**
diff -ruN work13/Tests/cfdSolver/test_default_run.cu work14/Tests/cfdSolver/test_default_run.cu
--- work13/Tests/cfdSolver/test_default_run.cu	2026-12-09 21:12:42.295210193 -0500
+++ work14/Tests/cfdSolver/test_default_run.cu	2026-12-10 11:35:12.860103524 -0500
@@ -81,14 +81,14 @@
 std::string fileGivingOnlyWhatConvDatMustGive(const MoreSettings& more) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     return R"({
-  "grid": { "grid_length_x": 6, "grid_length_y": 6, "grid_length_z": 6 },
+  "grid_length": { "x": 6, "y": 6, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0)" + more.numerics + R"( },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })" + outputSectionHolding(more.output) + more.restartSection + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 +
-           R"(, "velocity_z": )" + onDevice0 + R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" + outputSectionHolding(more.output) + more.restartSection + R"(,
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 +
+           R"(, "z": )" + onDevice0 + R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work13/Tests/cfdSolver/test_field_sharing.cu work14/Tests/cfdSolver/test_field_sharing.cu
--- work13/Tests/cfdSolver/test_field_sharing.cu	2026-12-10 09:37:52.151284814 -0500
+++ work14/Tests/cfdSolver/test_field_sharing.cu	2026-12-10 11:35:31.298595669 -0500
@@ -72,11 +72,11 @@
 
 /// @return The text of a file that gives what every file must give, with `more` after it: further entries, each beginning with a comma.
 std::string requiredText(const std::string& more) {
-    const std::string neumann = R"({ "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })";
-    return R"({ "grid": { "grid_length_x": 8, "grid_length_y": 9, "grid_length_z": 10 },
+    const std::string neumann = R"({ "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })";
+    return R"({ "grid_length": { "x": 8, "y": 9, "z": 10 },
         "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
         "numerics": { "delta_t": 0.002, "stop_early_when_largest_residual_is_below": 0 },
-        "temperature": )" + neumann + R"(, "electric_potential": )" + neumann + more + " }";
+        "temperature_boundary": )" + neumann + R"(, "electric_potential_boundary": )" + neumann + more + " }";
 }
 
 /// @return The text with every run of white space replaced by one space, so that a phrase that the report wrapped can be found.
@@ -170,17 +170,15 @@
     EXPECT_TRUE(copiesFields(FieldSharing::Automatic, false));
 }
 
-/// The file names the three ways, and its other spellings, and a file that does not name it shares automatically.
+/// The file names the three ways, and a file that does not name it shares automatically.
 TEST(FieldSharingTest, TheSettingTakesEachWayByNameAndDefaultsToAutomatic) {
     EXPECT_EQ(SimulationConfig{}.fieldSharing, FieldSharing::Automatic);
     const auto sharingOf = [](const std::string& word) {
         return SimulationConfig::loadFromText(requiredText(R"(, "gpu": { "how_gpus_share_fields": ")" + word + R"(" })"), "the test").fieldSharing;
     };
     EXPECT_EQ(sharingOf("automatic"), FieldSharing::Automatic);
-    EXPECT_EQ(sharingOf("auto"), FieldSharing::Automatic);
     EXPECT_EQ(sharingOf("direct"), FieldSharing::Direct);
     EXPECT_EQ(sharingOf("copy"), FieldSharing::Copy);
-    EXPECT_EQ(sharingOf("staged"), FieldSharing::Copy);
     EXPECT_EQ(SimulationConfig::loadFromText(requiredText(""), "the test").fieldSharing, FieldSharing::Automatic);
 }
 
@@ -260,8 +258,8 @@
 
 /// @return The folder of a finished run of a small case that `sharing` says how to run, with every field on GPU 0 if `onOneGpu` and split as by default otherwise.
 std::filesystem::path finishedRun(const TemporaryFolder& folders, const std::string& name, FieldSharing sharing, bool onOneGpu) {
-    SimulationConfig config = SimulationConfig::loadFromText(requiredText(R"(, "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05,
-        "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03, "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 })"), "the test");
+    SimulationConfig config = SimulationConfig::loadFromText(requiredText(R"(, "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+        "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 })"), "the test");
     config.outputDirectory = folders.inside(name).string();
     config.fieldSharing = sharing;
     if (onOneGpu)
diff -ruN work13/Tests/cfdSolver/test_field_snapshots_during_run.cu work14/Tests/cfdSolver/test_field_snapshots_during_run.cu
--- work13/Tests/cfdSolver/test_field_snapshots_during_run.cu	2026-12-09 21:16:39.540914354 -0500
+++ work14/Tests/cfdSolver/test_field_snapshots_during_run.cu	2026-12-10 11:35:47.515936948 -0500
@@ -134,18 +134,18 @@
         restart = R"(, "restart": { "resume_from_this_restart_file": ")" + *settings.restartFile + R"(", "reset_clock_to_zero_after_reading": )" +
                   (settings.resetClock ? "true" : "false") + " }";
     return R"({
-  "grid": { "grid_length_x": )" + std::to_string(settings.intervals[0]) + R"(, "grid_length_y": )" + std::to_string(settings.intervals[1]) +
-           R"(, "grid_length_z": )" + std::to_string(settings.intervals[2]) + R"( },
+  "grid_length": { "x": )" + std::to_string(settings.intervals[0]) + R"(, "y": )" + std::to_string(settings.intervals[1]) +
+           R"(, "z": )" + std::to_string(settings.intervals[2]) + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
   "numerics": { "delta_t": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
   )" + output + restart + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work13/Tests/cfdSolver/test_golden_value.cpp work14/Tests/cfdSolver/test_golden_value.cpp
--- work13/Tests/cfdSolver/test_golden_value.cpp	2026-12-09 21:05:16.541889746 -0500
+++ work14/Tests/cfdSolver/test_golden_value.cpp	2026-12-10 11:32:46.052472507 -0500
@@ -24,12 +24,31 @@
 struct GoldenScenario { std::string name, cppConfigFileName; bool timeAveraging = false; bool writeFieldSnapshots = false; };
 
 /**
- * @brief Finds every golden_configs scenario (*.cpp.json) and records, per
- * scenario, whether its own time_averaging.enabled and
- * output.write_field_snapshots flags are on -- both are written only when
- * their flag is on, so the test body below knows which extra file
- * families to compare without failing on scenarios that legitimately
- * never produce them.
+ * @param path A scenario's configuration file, whose name ends in `suffix`.
+ * @param suffix The end of the name of a scenario's file.
+ * @return The scenario, with whether its own
+ * time_averaging.accumulate_time_averages_and_fourier_modes and
+ * output.write_tecplot_field_snapshots_at_end_of_run settings are on -- both
+ * are written only when their setting is on, so the test body below knows
+ * which extra file families to compare without failing on scenarios that
+ * legitimately never produce them. A file that cannot be loaded gives a
+ * scenario with both off; the test of that scenario loads the file again
+ * and says what is wrong with it.
+ */
+GoldenScenario scenarioOf(const fs::path& path, const std::string& suffix) {
+    const std::string name = path.filename().string();
+    GoldenScenario scenario{name.substr(0, name.size() - suffix.size()), name};
+    try {
+        const SimulationConfig config = SimulationConfig::loadFromFile(path.string());
+        scenario.timeAveraging = config.timeAveragingEnabled;
+        scenario.writeFieldSnapshots = config.writeFieldSnapshots;
+    } catch (const std::exception&) {
+    }
+    return scenario;
+}
+
+/**
+ * @brief Finds every golden_configs scenario (*.cpp.json).
  * @return Every discovered scenario, sorted by name.
  */
 std::vector<GoldenScenario> discoverGoldenScenarios() {
@@ -40,12 +59,8 @@
     for (const auto& entry : fs::directory_iterator(dir)) {
         const auto name = entry.path().filename().string();
         if (entry.is_regular_file() && name.size() > suffix.size() &&
-            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
-            const Json cfg = readJson(entry.path());
-            const bool ta = cfg.value("time_averaging", Json::object()).value("enabled", false);
-            const bool snap = cfg.value("output", Json::object()).value("write_field_snapshots", false);
-            scenarios.push_back({name.substr(0, name.size() - suffix.size()), name, ta, snap});
-        }
+            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
+            scenarios.push_back(scenarioOf(entry.path(), suffix));
     }
     std::sort(scenarios.begin(), scenarios.end(),
         [](const GoldenScenario& a, const GoldenScenario& b) { return a.name < b.name; });
@@ -72,17 +87,19 @@
     SCOPED_TRACE("Scenario " + scenario.name + "; retained inputs, outputs and logs: " + root.string());
     std::cout << "Golden comparison files: " << root << std::endl;
 
-    Json config = readJson(fs::path(CFD_GOLDEN_CONFIG_DIR) / scenario.cppConfigFileName);
+    const fs::path scenarioFile = fs::path(CFD_GOLDEN_CONFIG_DIR) / scenario.cppConfigFileName;
+    const Json config = readJson(scenarioFile);
+    const SimulationConfig settings = SimulationConfig::loadFromFile(scenarioFile.string());
     const auto cppConfig = cppDir / "config.json";
     writeText(cppConfig, config.dump(2) + "\n");
     /* Render and validate ALL inputs before either expensive solver starts. */
-    writeText(fortranDir / "Conv.dat", renderConvDat(config, fortranBaseConvDat()));
+    writeText(fortranDir / "Conv.dat", renderConvDat(settings, fortranBaseConvDat()));
     const auto fortranStart = std::chrono::steady_clock::now();
     ASSERT_EQ(0, runCommand(shellQuote(fs::absolute(fortranExecutable())) + " > " +
         shellQuote(fortranDir / "run.log") + " 2>&1", fortranDir)) << "Fortran failed; inspect run.log";
     const double fortranSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fortranStart).count();
 
-    const auto echo = verifyFortranEcho(fortranDir / "Conv.out", config);
+    const auto echo = verifyFortranEcho(fortranDir / "Conv.out", settings);
     ASSERT_EQ(0u, echo.mismatches) << echo.summary();
 
     const auto cppStart = std::chrono::steady_clock::now();
diff -ruN work13/Tests/cfdSolver/test_history_probes.cu work14/Tests/cfdSolver/test_history_probes.cu
--- work13/Tests/cfdSolver/test_history_probes.cu	2026-12-09 21:16:10.693885386 -0500
+++ work14/Tests/cfdSolver/test_history_probes.cu	2026-12-10 11:36:25.621450995 -0500
@@ -99,7 +99,7 @@
     std::string precision;      ///< `single` or `double`.
     double aspectRatio;         ///< physics.aspect_ratio.
     double widthRatio;          ///< physics.width_ratio.
-    std::string historyProbe;   ///< The entries of the history_probe section, each beginning with a comma, or nothing to leave the section out.
+    std::string historyProbe;   ///< Whole sections of the history probe settings, each beginning with a comma, or nothing to give none.
     std::string outputEntries;  ///< Further entries of the output section, each beginning with a comma, or nothing.
     double simulatedTime;       ///< numerics.delta_t, the time the run adds to its clock.
     int gpuOfVelocityZ;         ///< The GPU that holds the z velocity; every other field is on GPU 0.
@@ -119,13 +119,12 @@
     return text + "]";
 }
 
-/// @return The entries of the history_probe section that give the three lists, each beginning with a comma.
+/// @return The section history_probe_extra_positions that gives the three lists, beginning with a comma.
 std::string extraProbes(const ProbeLists& lists) {
-    return ", \"x_positions_of_extra_probes\": " + listText(lists.x) + ", \"y_positions_of_extra_probes\": " + listText(lists.y) +
-           ", \"z_positions_of_extra_probes\": " + listText(lists.z);
+    return ", \"history_probe_extra_positions\": { \"x\": " + listText(lists.x) + ", \"y\": " + listText(lists.y) + ", \"z\": " + listText(lists.z) + " }";
 }
 
-/// @return The settings of a run in double precision on a cavity of unit sides, with no history_probe entry.
+/// @return The settings of a run in double precision on a cavity of unit sides, with no history probe setting.
 RunSettings unitCavity(double simulatedTime) { return {"double", 1.0, 1.0, "", "", simulatedTime, 0}; }
 
 /// @return The settings of a run on a cavity of unit sides that gives `lists` and nothing else about the probes.
@@ -139,22 +138,21 @@
 std::string configText(const RunSettings& settings) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     const std::string velocityZDevice = R"({ "gpu_index_that_holds_and_solves_this_field": )" + std::to_string(settings.gpuOfVelocityZ) + " }";
-    const std::string probeSection = settings.historyProbe.empty() ? "" : ",\n  \"history_probe\": { " + settings.historyProbe.substr(1) + " }";
     return R"({
-  "grid": { "grid_length_x": )" + std::to_string(kIntervals[0]) + R"(, "grid_length_y": )" + std::to_string(kIntervals[1]) +
-           R"(, "grid_length_z": )" + std::to_string(kIntervals[2]) + R"( },
+  "grid_length": { "x": )" + std::to_string(kIntervals[0]) + R"(, "y": )" + std::to_string(kIntervals[1]) +
+           R"(, "z": )" + std::to_string(kIntervals[2]) + R"( },
   "physics": { "aspect_ratio": )" + exactText(settings.aspectRatio) + R"(, "width_ratio": )" + exactText(settings.widthRatio) +
            R"(, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
   "numerics": { "delta_t": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" +
            settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
-  "output": { "write_tecplot_field_snapshots_at_end_of_run": false)" + settings.outputEntries + R"( })" + probeSection + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + velocityZDevice +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
+  "output": { "write_tecplot_field_snapshots_at_end_of_run": false)" + settings.outputEntries + R"( })" + settings.historyProbe + R"(,
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + velocityZDevice +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
@@ -455,13 +453,13 @@
 /// A list must hold numbers, and a number alone is not a list; the messages are the ones every list setting gives.
 TEST(HistoryProbesSettingTest, AListThatIsNotAListOfNumbersIsRefusedByNamingTheSetting) {
     RunSettings text = unitCavity(kSixSteps);
-    text.historyProbe = R"(, "x_positions_of_extra_probes": [0.2, "middle"])";
+    text.historyProbe = R"(, "history_probe_extra_positions": { "x": [0.2, "middle"] })";
     const std::string notNumbers = problemsOf(text);
-    EXPECT_TRUE(contains(notNumbers, "(now named history_probe_extra_positions.x) must hold only numbers, but entry 2 is")) << notNumbers;
+    EXPECT_TRUE(contains(notNumbers, "history_probe_extra_positions.x must hold only numbers, but entry 2 is")) << notNumbers;
     RunSettings alone = unitCavity(kSixSteps);
-    alone.historyProbe = R"(, "z_positions_of_extra_probes": 0.3)";
+    alone.historyProbe = R"(, "history_probe_extra_positions": { "z": 0.3 })";
     const std::string notAList = problemsOf(alone);
-    EXPECT_TRUE(contains(notAList, "(now named history_probe_extra_positions.z) must be a list of numbers")) << notAList;
+    EXPECT_TRUE(contains(notAList, "history_probe_extra_positions.z must be a list of numbers")) << notAList;
 }
 
 /// Every problem of the lists is reported together, as every problem of a file is.
@@ -601,7 +599,7 @@
     if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
     const TemporaryFolder folders;
     RunSettings settings = unitCavity(kSixSteps);
-    settings.historyProbe = R"(, "z_position_of_probe": 1.0)";
+    settings.historyProbe = R"(, "history_probe_position": { "z": 1.0 })";
     const FinishedRun run = runOf(folders, "run", settings);
     expectFileToHoldTheCell<double>(run, "History.dat", XYZ<int>(1, 3, 7), kSameNumber);
 }
diff -ruN work13/Tests/cfdSolver/test_initial_fields_file.cpp work14/Tests/cfdSolver/test_initial_fields_file.cpp
--- work13/Tests/cfdSolver/test_initial_fields_file.cpp	2026-12-10 11:05:49.509284977 -0500
+++ work14/Tests/cfdSolver/test_initial_fields_file.cpp	2026-12-10 11:29:05.469114526 -0500
@@ -154,7 +154,7 @@
     reversed += "# the fields, in the reverse of the usual order\r\n";
     reversed += "PRS " + section("", kCentred, 400).substr(1);
     reversed += "Vmz,\t" + section("", kVelocityZ, 300).substr(1);
-    reversed += "velocity_y   # a comment after a name\r\n" + section("", kVelocityY, 200).substr(1);
+    reversed += "velocity.y   # a comment after a name\r\n" + section("", kVelocityY, 200).substr(1);
     reversed += "X_VELOCITY\r\n" + section("", kVelocityX, 100).substr(1);
     reversed += "Tmpr\n" + section("", kCentred, 0).substr(1);
     const InitialFieldsTestFile file("cfd_initial_fields_reversed.txt", reversed);
@@ -168,16 +168,14 @@
         << "the names are reported in the documentation's order, whatever the order of the file";
 }
 
-/// Every alias and every name of an earlier version names its own field, and this list has a line for each of them.
-TEST(InitialFieldsFileTest, EveryAliasAndEveryEarlierNameNamesItsOwnField) {
-    const std::vector<std::pair<std::string, Field>> aliases = {
-        {"tmpr", Field::TemperatureDeviation}, {"vmx", Field::VelocityX}, {"velocity.x", Field::VelocityX}, {"velocity_x", Field::VelocityX},
-        {"vmy", Field::VelocityY},             {"velocity.y", Field::VelocityY}, {"velocity_y", Field::VelocityY},
-        {"vmz", Field::VelocityZ},             {"velocity.z", Field::VelocityZ}, {"velocity_z", Field::VelocityZ},
-        {"prs", Field::Pressure}};
+/// Every alias names its own field, and this list has a line for each of them.
+TEST(InitialFieldsFileTest, EveryAliasNamesItsOwnField) {
+    const std::vector<std::pair<std::string, Field>> aliases = {{"tmpr", Field::TemperatureDeviation}, {"vmx", Field::VelocityX},  {"velocity.x", Field::VelocityX},
+                                                                {"vmy", Field::VelocityY},             {"velocity.y", Field::VelocityY}, {"vmz", Field::VelocityZ},
+                                                                {"velocity.z", Field::VelocityZ},      {"prs", Field::Pressure}};
     size_t accepted = 0;
-    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) accepted += known.aliases.size() + known.earlierNames.size();
-    EXPECT_EQ(aliases.size(), accepted) << "a spelling that the reader accepts has no line in this test";
+    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) accepted += known.aliases.size();
+    EXPECT_EQ(aliases.size(), accepted) << "an alias that the reader accepts has no line in this test";
     for (const auto& [alias, field] : aliases) {
         SCOPED_TRACE(alias);
         const XYZ<int> extents = initial_fields_file::extentsOf(field, kGrid);
@@ -373,7 +371,6 @@
     ASSERT_EQ(initial_fields_file::fieldNames().size(), 5u);
     for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
         std::vector<std::string> names = known.aliases;
-        names.insert(names.end(), known.earlierNames.begin(), known.earlierNames.end());
         names.push_back(known.name);
         for (const std::string& name : names) {
             EXPECT_TRUE(seen.insert(name).second) << name << " names two fields";
@@ -433,12 +430,12 @@
 /// @return A configuration of the 2 x 3 x 4 grid with `initialSection` as the text of its initial_conditions section (empty for none), `restartSection` as that of its restart section (empty for none) and `precision`.
 std::string configWith(const std::string& initialSection, const std::string& restartSection, const std::string& precision) {
     return std::string(R"({
-  "grid": { "grid_length_x": 2, "grid_length_y": 3, "grid_length_z": 4 },
+  "grid_length": { "x": 2, "y": 3, "z": 4 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 0.01, "floating_point_precision": ")") +
            precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })" +
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" +
            (initialSection.empty() ? "" : ",\n  \"initial_conditions\": " + initialSection) + (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
 }
 
diff -ruN work13/Tests/cfdSolver/test_initial_fields_run.cu work14/Tests/cfdSolver/test_initial_fields_run.cu
--- work13/Tests/cfdSolver/test_initial_fields_run.cu	2026-12-09 21:13:34.849697721 -0500
+++ work14/Tests/cfdSolver/test_initial_fields_run.cu	2026-12-10 11:36:44.069201483 -0500
@@ -105,7 +105,7 @@
 /// @brief What a test asks of a run.
 struct RunSettings {
     std::string precision;                       ///< `single` or `double`.
-    Constants constants;                         ///< The constants of the initial_conditions section.
+    Constants constants;                         ///< The constants of the initial_conditions and initial_velocity_everywhere sections.
     std::optional<std::string> initialFieldsFile; ///< The initial fields file, or none.
     std::optional<std::string> restartFile;       ///< The restart file, or none.
 };
@@ -116,21 +116,21 @@
     const std::string cells = std::to_string(kCells);
     const Constants& c = settings.constants;
     std::string initial = R"("initial_conditions": { "initial_temperature_deviation_everywhere": )" + exactText(c.temperature) +
-                          R"(, "initial_x_velocity_everywhere": )" + exactText(c.velocityX) + R"(, "initial_y_velocity_everywhere": )" + exactText(c.velocityY) +
-                          R"(, "initial_z_velocity_everywhere": )" + exactText(c.velocityZ) + R"(, "initial_pressure_everywhere": )" + exactText(c.pressure);
+                          R"(, "initial_pressure_everywhere": )" + exactText(c.pressure);
     if (settings.initialFieldsFile) initial += R"(, "read_initial_fields_from_this_file": ")" + *settings.initialFieldsFile + R"(")";
-    initial += " }";
+    initial += R"( }, "initial_velocity_everywhere": { "x": )" + exactText(c.velocityX) + R"(, "y": )" + exactText(c.velocityY) +
+               R"(, "z": )" + exactText(c.velocityZ) + " }";
     const std::string restart = settings.restartFile ? R"(, "restart": { "resume_from_this_restart_file": ")" + *settings.restartFile + R"(" })" : "";
     return R"({
-  "grid": { "grid_length_x": )" + cells + R"(, "grid_length_y": )" + cells + R"(, "grid_length_z": )" + cells + R"( },
+  "grid_length": { "x": )" + cells + R"(, "y": )" + cells + R"(, "z": )" + cells + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   )" + initial + restart + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work13/Tests/cfdSolver/test_measure_speed.cu work14/Tests/cfdSolver/test_measure_speed.cu
--- work13/Tests/cfdSolver/test_measure_speed.cu	2026-12-09 21:15:33.608427521 -0500
+++ work14/Tests/cfdSolver/test_measure_speed.cu	2026-12-10 11:37:12.060414958 -0500
@@ -133,23 +133,23 @@
 std::string configText(const std::string& precision, const std::string& moreSections) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     return R"({
-  "grid": { "grid_length_x": 4, "grid_length_y": 5, "grid_length_z": 6 },
+  "grid_length": { "x": 4, "y": 5, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( })" + moreSections + R"(
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( })" + moreSections + R"(
 })";
 }
 
 /// @brief The sections that switch on everything that a step does besides the time scheme.
 const char* const kEveryOptionalPartOfAStep =
     R"(, "time_averaging": { "accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114, 3.32] },
-  "history_probe": { "x_positions_of_extra_probes": [0.3, 0.6], "y_positions_of_extra_probes": [0.3, 0.6], "z_positions_of_extra_probes": [0.3, 0.6] },
+  "history_probe_extra_positions": { "x": [0.3, 0.6], "y": [0.3, 0.6], "z": [0.3, 0.6] },
   "diagnostics": { "print_conservation_checks_to_terminal": true, "conservation_check_every_this_many_time_steps": 2 })";
 
 /**
@@ -359,8 +359,8 @@
     if (deviceCount() < 2) GTEST_SKIP() << "fewer than two CUDA devices";
     const TemporaryFolder folders;
     std::string text = configText("double", kEveryOptionalPartOfAStep);
-    const std::string onDevice0 = R"("velocity_z": { "gpu_index_that_holds_and_solves_this_field": 0 })";
-    const std::string onDevice1 = R"("velocity_z": { "gpu_index_that_holds_and_solves_this_field": 1 })";
+    const std::string onDevice0 = R"("z": { "gpu_index_that_holds_and_solves_this_field": 0 })";
+    const std::string onDevice1 = R"("z": { "gpu_index_that_holds_and_solves_this_field": 1 })";
     ASSERT_NE(text.find(onDevice0), std::string::npos);
     text.replace(text.find(onDevice0), onDevice0.size(), onDevice1);
     SimulationConfig config = SimulationConfig::loadFromText(text, "the test");
@@ -409,7 +409,7 @@
 TEST_F(MeasureSpeedFileTest, AFileThatIsNotAcceptedIsAConfigurationErrorAndNothingIsTimed) {
     const TemporaryFolder folders;
     const std::filesystem::path file = folders.inside("bad.json");
-    writeFile(file, sayingToMeasureTheSpeed(R"({ "grid": { "grid_length_x": 4 } })"));
+    writeFile(file, sayingToMeasureTheSpeed(R"({ "grid_length": { "x": 4 } })"));
     const CommandResult result = runFile(file.string(), folders.inside("where_the_run_would_go"));
     EXPECT_EQ(result.status, 1);
     EXPECT_EQ(result.out, "");
diff -ruN work13/Tests/cfdSolver/test_mesh.cpp work14/Tests/cfdSolver/test_mesh.cpp
--- work13/Tests/cfdSolver/test_mesh.cpp	2026-11-26 14:45:14.000000000 -0500
+++ work14/Tests/cfdSolver/test_mesh.cpp	2026-12-10 11:32:49.932208479 -0500
@@ -71,7 +71,7 @@
     const std::vector<int> sizes = {4, 7, 12};
     /* 10.0 is the only value this project's golden-comparison harness ever
        actually uses (GoldenSupport.h's renderConvDat() hard-errors on any
-       other mesh.stretching_factor), but the formula itself is general, so
+       other mesh.tanh_clustering_strength_for_all_axes), but the formula itself is general, so
        this also sweeps two other stretch factors and a near-uniform one. */
     const std::vector<double> stretchFactors = {1.0, 3.0, 10.0};
     /* aspectRatio-like, widthRatio-like, and z's typically-1.0-like scales. */
diff -ruN work13/Tests/cfdSolver/test_residual_measurement.cu work14/Tests/cfdSolver/test_residual_measurement.cu
--- work13/Tests/cfdSolver/test_residual_measurement.cu	2026-12-10 09:42:05.478451909 -0500
+++ work14/Tests/cfdSolver/test_residual_measurement.cu	2026-12-10 11:37:21.242886806 -0500
@@ -140,14 +140,14 @@
 std::string fileStoppingBelow(const std::string& stopBelow) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     return R"({
-  "grid": { "grid_length_x": 6, "grid_length_y": 6, "grid_length_z": 6 },
+  "grid_length": { "x": 6, "y": 6, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": )" + stopBelow + R"(, "print_every_n_steps": 2 },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work13/Tests/cfdSolver/test_resource_estimate_runs.cu work14/Tests/cfdSolver/test_resource_estimate_runs.cu
--- work13/Tests/cfdSolver/test_resource_estimate_runs.cu	2026-12-10 11:01:14.355025811 -0500
+++ work14/Tests/cfdSolver/test_resource_estimate_runs.cu	2026-12-10 11:37:54.483654759 -0500
@@ -116,7 +116,7 @@
     std::string restartEntries;    ///< Entries of the restart section, each beginning with a comma, or nothing.
     std::string outputEntries;     ///< Entries of the output section, separated by commas; a test that adds one begins it with a comma.
     std::string timeAveraging;     ///< The entries of the time_averaging section, without the braces.
-    std::string historyProbe;      ///< The entries of the history_probe section, without the braces; empty for no extra probe.
+    std::string historyProbe;      ///< The entries of the history_probe_extra_positions section, without the braces; empty for no extra probe.
     std::string numericsEntries;   ///< Entries of the numerics section besides the duration, the precision and the printing, each beginning with a comma; they say when the run stops.
     int intervalsX, intervalsY, intervalsZ; ///< The grid.
     std::string gpuOfVelocityZAndPotential; ///< The index of the GPU that holds the z velocity and the potential, as JSON; every other field is on GPU 0.
@@ -127,21 +127,21 @@
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     const std::string onOtherDevice = R"({ "gpu_index_that_holds_and_solves_this_field": )" + options.gpuOfVelocityZAndPotential + " }";
     return R"({
-  "grid": { "grid_length_x": )" + std::to_string(options.intervalsX) + R"(, "grid_length_y": )" + std::to_string(options.intervalsY) + R"(, "grid_length_z": )" +
+  "grid_length": { "x": )" + std::to_string(options.intervalsX) + R"(, "y": )" + std::to_string(options.intervalsY) + R"(, "z": )" +
            std::to_string(options.intervalsZ) + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
   "numerics": { "delta_t": 5.5e-4, "floating_point_precision": ")" + options.precision + R"(", "print_every_n_steps": 2)" + options.numericsEntries + R"( },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
   "time_averaging": { )" + options.timeAveraging + R"( },
-  "history_probe": { )" + options.historyProbe + R"( },
+  "history_probe_extra_positions": { )" + options.historyProbe + R"( },
   "restart": { "write_checkpoint_every_this_many_time_steps": 3 )" + options.restartEntries + R"( },
   "output": { )" + options.outputEntries + R"( },
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onOtherDevice +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onOtherDevice + R"( }
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onOtherDevice +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onOtherDevice + R"( }
 })";
 }
 
@@ -152,7 +152,7 @@
             R"("write_tecplot_field_snapshots_at_end_of_run": true, "write_tecplot_field_snapshots_every_this_many_time_steps": 3, "write_steady_state_ddd_at_end_of_run": true, )"
             R"("write_pres_av_dat_pressure_average": true, "write_wall_clock_seconds_to_cpu_dat": true, "print_mesh_tables_to_conv_out": true)",
             R"("accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114, 3.32])",
-            R"("x_positions_of_extra_probes": [0.3, 0.6], "y_positions_of_extra_probes": [0.3, 0.6], "z_positions_of_extra_probes": [0.3, 0.6])",
+            R"("x": [0.3, 0.6], "y": [0.3, 0.6], "z": [0.3, 0.6])",
             R"(, "stop_early_when_largest_residual_is_below": 0)",
             4, 5, 6, "0"};
 }
@@ -785,7 +785,7 @@
     const std::filesystem::path file = folders.inside("bad.json");
     {
         std::ofstream out(file);
-        out << sayingToCheck(R"({ "grid": { "grid_length_x": 4 } })");
+        out << sayingToCheck(R"({ "grid_length": { "x": 4 } })");
     }
     const CommandResult result = runFile(file.string(), folders.inside("where_the_run_would_go"));
     EXPECT_EQ(result.status, 1);
diff -ruN work13/Tests/cfdSolver/test_single_precision.cu work14/Tests/cfdSolver/test_single_precision.cu
--- work13/Tests/cfdSolver/test_single_precision.cu	2026-12-09 21:13:34.849440994 -0500
+++ work14/Tests/cfdSolver/test_single_precision.cu	2026-12-10 11:37:59.846087057 -0500
@@ -296,15 +296,15 @@
     const std::string cells = std::to_string(settings.cells);
     const std::string restart = settings.restartFile.empty() ? "" : R"(, "restart": { "resume_from_this_restart_file": ")" + settings.restartFile + R"(" })";
     return R"({
-  "grid": { "grid_length_x": )" + cells + R"(, "grid_length_y": )" + cells + R"(, "grid_length_z": )" + cells + R"( },
+  "grid_length": { "x": )" + cells + R"(, "y": )" + cells + R"(, "z": )" + cells + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": )" + std::to_string(settings.clusteringStrength) + R"( },
   "numerics": { "delta_t": )" + std::to_string(settings.timeToAdvance) + R"(, "stop_early_when_largest_residual_is_below": 0,
                 "floating_point_precision": ")" + settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })" + restart + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" + restart + R"(,
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work13/docs/cfdSolver/README_Alex_CFD_ENGINE.md work14/docs/cfdSolver/README_Alex_CFD_ENGINE.md
--- work13/docs/cfdSolver/README_Alex_CFD_ENGINE.md	2026-12-10 11:07:07.486298804 -0500
+++ work14/docs/cfdSolver/README_Alex_CFD_ENGINE.md	2026-12-10 11:27:31.106436954 -0500
@@ -192,8 +192,7 @@
 <!-- Everything below this line is generated by `cfdSolver --reference-manual docs/cfdSolver/README_Alex_CFD_ENGINE.md` from the table of settings in the program. Change the table, not this text. -->
 
 The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting
-marked required has none: the file must give it. Under each setting, "Fortran" says which variable or line of the original program it replaces, and
-"Earlier names" lists the names that earlier files gave it, which are still accepted.
+marked required has none: the file must give it. Under each setting, "Fortran" says which variable or line of the original program it replaces.
 
 ### Contents
 
@@ -302,7 +301,6 @@
 
 - Type: number, greater than 0
 - Default: none, required
-- Earlier names, still accepted: `aspect_ratio_x_length_over_z_height`
 - Fortran: AspRa, Conv.dat
 
 The height of the cavity, along z, is 1 and sets the unit of length; x extends over this many heights. Gravity acts along z.
@@ -313,7 +311,6 @@
 
 - Type: number, greater than 0
 - Default: none, required
-- Earlier names, still accepted: `width_ratio_y_length_over_z_height`
 - Fortran: WidRa, Conv.dat
 
 y extends over this many heights. The magnetic-field strength of the electromagnetic force also scales with it: the force coefficient is g (Hartmann x width ratio)^2, as in the original's EM_forcing.f90.
@@ -324,7 +321,6 @@
 
 - Type: number, greater than 0
 - Default: none, required
-- Earlier names, still accepted: `grashof_number`
 - Fortran: Gr, Conv.dat
 
 It sets the velocity scale. The program works in units where the gravitational scale is g = 1/sqrt(Gr), which the original calls DGr, and every other coefficient (buoyancy, the Helmholtz shifts, the electromagnetic force) follows from it.
@@ -335,7 +331,6 @@
 
 - Type: number, at least 0
 - Default: none, required
-- Earlier names, still accepted: `prandtl_number`
 - Fortran: Prandtl, Conv.dat
 
 It scales the temperature equation, whose diffusion coefficient is Pr/g. When it is exactly 0 the temperature solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.
@@ -346,7 +341,6 @@
 
 - Type: number, at least 0
 - Default: none, required
-- Earlier names, still accepted: `hartmann_number`
 - Fortran: Hartmann, Conv.dat
 
 The electromagnetic force coefficient is g (Hartmann x width ratio)^2, so 0 removes the force.
@@ -374,7 +368,6 @@
 
 - Type: number, greater than 0
 - Default: `0.0001`
-- Earlier names, still accepted: `time_step`
 - Fortran: Htime, Conv.dat
 
 A smaller step is more accurate and needs more steps: a run takes delta_t divided by this many. The time scheme is second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.
@@ -385,7 +378,6 @@
 
 - Type: number, at least 0
 - Default: none, required
-- Earlier names, still accepted: `simulated_time_to_advance_in_this_run, run_duration`
 - Fortran: Time, Conv.dat (the original adds the starting clock Tstart to it in Solution_time_Q2D.f90)
 
 It is an interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is zero or comes from a restart file. Time averages divide by this interval. The run stops earlier if the test of stop_early_when_largest_residual_is_below is met.
@@ -396,7 +388,6 @@
 
 - Type: number, at least 0
 - Default: `1e-06`
-- Earlier names, still accepted: `eps_convergence`
 - Fortran: EpsCnv, Conv.dat
 - Cost: Five reductions over the fields, and the copy of their results to the host, at every step while this is above 0. At 0 they are made only at the steps that print a progress report.
 
@@ -418,10 +409,9 @@
 
 - Type: whole number, at least 1
 - Default: `9000`
-- Earlier names, still accepted: `max_iterations`
 - Fortran: ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)
 
-Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. The original reads and prints it and never compares anything with it, so here too it does nothing until that switch is on. Earlier versions of this program applied it whenever it was given, so a file written for them that relies on the limit must now turn that switch on.
+Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. The original reads and prints it and never compares anything with it, so here too it does nothing until that switch is on.
 
 #### `numerics.stop_run_when_maximum_number_of_time_steps_is_reached`
 
@@ -439,7 +429,6 @@
 
 - Type: whole number, at least 1
 - Default: `1000`
-- Earlier names, still accepted: `print_progress_every_this_many_time_steps, print_every`
 - Fortran: Iprint, Conv.dat (its magnitude)
 
 A report gives the step number, the time step, the clock, the end time and the five residuals RNSx, RNSy, RNSz, RTmpr and RDP, in the format of the original's progress lines. The original's Iprint also carried the restart choice in its sign (negative: read initial values from a file); here that is the separate setting resume_from_this_restart_file. The residuals are measured at the steps that print a report, and at every step while stop_early_when_largest_residual_is_below is above 0.
@@ -452,8 +441,8 @@
 - Default: `"double"`
 - Fortran: None. The original is double precision throughout (its constants are written like 1.85D7) and has no single precision mode.
 - Choices:
-  - "double" (also "double_precision" "64_bit"): 64-bit numbers, about 16 significant digits. What the original uses everywhere.
-  - "single" (also "single_precision" "32_bit" "float"): 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
+  - "double": 64-bit numbers, about 16 significant digits. What the original uses everywhere.
+  - "single": 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
 
 Double is what the original uses everywhere, and every comparison with the original's results assumes it. Single keeps about 7 significant digits instead of about 16. It needs about half the memory for the fields and the solvers, so a larger grid fits on a GPU, and it can be much faster on GPUs that do 64-bit arithmetic slowly, as most graphics cards do. The price is accuracy: rounding errors of about one part in ten million enter every step, so the residuals cannot be expected to fall much below 1e-6, a stop_early_when_largest_residual_is_below threshold near or below that may never be reached, the conservation checks show errors of that size instead of the tiny ones of double precision, and a flow that is sensitive to small disturbances, such as one at a high Grashof number or a long run, can drift away from the double precision result. A mesh with very narrow cells, such as the strong clustering of the original's default settings, can cost more digits than that, because the narrowest cells make the equations for the pressure and the temperature stiffer. Run a case in both precisions on a coarse grid or a short time and compare them before relying on single precision.
 
@@ -564,7 +553,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `stationary`
 - Fortran: Istat, Conv.dat (inverted: Istat = 0 is true here)
 
 The original's Istat is 0 for a stationary temperature and 1 for a time-dependent one. This switch is the other way round: true is stationary.
@@ -576,7 +564,7 @@
 
 "dirichlet" means the temperature deviation is zero on the wall: an isothermal wall held at the conduction profile. "neumann" means the temperature has zero gradient into the wall: an insulated wall. The usual differentially heated cavity has dirichlet on both walls along x, where the walls are held hot and cold, and neumann on the walls along y and z; that is the Conv.dat the original ships with (0, 1, 1, where 0 is dirichlet and 1 is neumann).
 
-The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both walls of an axis its value. A file whose two walls differ has no counterpart in the original to compare with. A file written for an earlier version may give one value per axis; the program sets both walls of the axis from it.
+The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both walls of an axis its value. A file whose two walls differ has no counterpart in the original to compare with.
 
 #### `temperature_boundary.x1`
 
@@ -663,7 +651,7 @@
 
 "dirichlet" means the potential is zero on the wall: a perfectly conducting wall. "neumann" means the potential has zero gradient into the wall: an electrically insulating wall. The Conv.dat the original ships with has neumann on all three axes (1, 1, 1, where 0 is dirichlet and 1 is neumann), which is what the example files show.
 
-The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value. A file written for an earlier version may give one value per axis; the program sets both walls of the axis from it.
+The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value.
 
 #### `electric_potential_boundary.x1`
 
@@ -754,7 +742,6 @@
 
 - Type: number, greater than 0
 - Default: `10.0`
-- Earlier names, still accepted: `stretching_factor`
 - Fortran: delta_x, delta_y, delta_z in MeshStretch.f90 (all 10)
 
 The original places the lines with a tanh law: delta = 10 on every axis in MeshStretch.f90. A larger value crowds more lines against the walls, where the boundary layers are, and leaves the core coarser; a value near 0 approaches uniform spacing. To set one axis differently, use mesh_tanh_clustering_strength_per_axis.
@@ -909,7 +896,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `enabled`
 - Fortran: I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)
 - Cost: Several extra passes over the fields every step, and extra N^3 buffers for the sums.
 
@@ -921,7 +907,6 @@
 
 - Type: list of numbers
 - Default: `[1.17114]`
-- Earlier names, still accepted: `fourier_frequencies`
 - Fortran: N_Fourier and Omega(i), Conv.dat
 
 One cosine and one sine amplitude per entry. The original gives the count as N_Fourier and then lists Omega(1) to Omega(N_Fourier) on the lines after it; here the count is the length of the list. The default is the one frequency that the original's shipped Conv.dat makes it read: its N_Fourier is 1, so it reads Omega1 = 1.17114, and the Omega2 = 3.32 below it is never read. The original can name at most three (its Title array stops at Omega3); this program takes any number, each of which costs two more buffers of the size of the temperature. The list is used only while accumulate_time_averages_and_fourier_modes is on.
@@ -937,7 +922,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `run_conservation_checks`
 - Fortran: Icheck, Conv.dat (inverted: Icheck = 0 is true here); the Check subroutine of check_3D.f90 and the routines it calls (FDdiv, GradPx/y/z, VgrTmp, VgrdVx/y/z)
 - Cost: Each check is a handful of passes over the grid on the GPU that holds the temperature, and the program waits for the answer before going on, so each check also costs one wait for the GPU. No extra memory beyond a few numbers. Use conservation_check_every_this_many_time_steps to check less often.
 
@@ -1075,7 +1059,6 @@
 
 - Type: text in quotes, or null for "not set"
 - Default: `null (not set)`
-- Earlier names, still accepted: `read_from_file`
 - Fortran: A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)
 - Cost: The whole file is read into host memory once and copied to the GPUs: about nine arrays of the file's grid. With interpolation the new grid's five arrays are held as well.
 
@@ -1095,9 +1078,9 @@
 - Default: `"detect_from_the_file_itself"`
 - Fortran: None. The original read only Conv.ddd.
 - Choices:
-  - "detect_from_the_file_itself" (also "detect"): Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
-  - "this_programs_checkpoint" (also "cfdc"): The file is checkpoint.cfdc, written by this program. The program stops if it is not.
-  - "original_fortran_conv_ddd" (also "alex_conv_ddd" "conv_ddd"): The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
+  - "detect_from_the_file_itself": Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
+  - "this_programs_checkpoint": The file is checkpoint.cfdc, written by this program. The program stops if it is not.
+  - "original_fortran_conv_ddd": The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
 
 Leave this at the default unless you want the program to refuse a file of the wrong kind. Naming a kind that the file is not stops the run at the start with a message, before anything is computed. The checkpoint holds the cells inside the walls only; Conv.ddd holds the original's arrays with a layer of wall cells on every side, and this program drops the layers when it reads it and puts them back when it writes it (see also_write_the_original_fortran_conv_ddd_beside_each_checkpoint).
 
@@ -1107,7 +1090,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `interpolate_restart_onto_this_grid`
 - Fortran: The program Mesh_Intrp.f90, which reads BasOld.ddd and writes BasNew.ddd, with the old and new grids typed into fromto.dat
 - Cost: Each cell of the new grid is visited once for each of the five fields, once, at the start: a few seconds for a grid of 10^8 cells. Host memory: the file's arrays and the new grid's five.
 
@@ -1135,7 +1117,6 @@
 
 - Type: whole number, at least 1
 - Default: `1000`
-- Earlier names, still accepted: `write_checkpoint_every`
 - Fortran: Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps
 - Cost: One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.
 
@@ -1147,7 +1128,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `also_write_conv_ddd`
 - Fortran: Outp (outp_3D.f90), which writes Conv.ddd, unit 3, every Iprint steps and at the end
 - Cost: At each checkpoint one more array of the grid at a time is built in host memory and written. The file is about the size of the checkpoint again: a little larger because every array carries its wall layers, and twice as large when this program computes in single precision, because the file is always double precision. For a 100 x 100 x 100 grid that is about 78 MB of disk writing per checkpoint, which is small beside the 1000 steps between checkpoints.
 
@@ -1168,7 +1148,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `write_serie_and_history`
 - Fortran: Write (25) and Write (26) in Solution_time_Q2D.f90
 - Cost: Two reductions and two probe reads, then a wait for the GPU, every step.
 
@@ -1213,7 +1192,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `write_field_snapshots`
 - Fortran: The commented `Call Point_Write` lines after label 880 of Solution_time_Q2D.f90
 - Cost: One host copy of every field, and file writing, at the end of the run.
 
@@ -1303,9 +1281,9 @@
 - Default: `"automatic"`
 - Fortran: None. The original ran on the CPU.
 - Choices:
-  - "automatic" (also "auto"): Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
-  - "direct" (also "peer_access" "peer_to_peer"): Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
-  - "copy" (also "copies" "staged"): Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
+  - "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
+  - "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
+  - "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
 
 Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory: GeForce cards often cannot, and some motherboards' chipsets do not allow it. `nvidia-smi topo -p2p r` shows OK between two GPUs that can and something else, such as CNS (chipset not supported), between two that cannot.
 
@@ -1322,7 +1300,6 @@
 
 - Type: whole number, at least 0
 - Default: `1`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1333,7 +1310,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (TmpNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
@@ -1356,7 +1332,6 @@
 
 - Type: whole number, at least 0
 - Default: `0`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1367,7 +1342,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
@@ -1385,7 +1359,6 @@
 
 - Type: whole number, at least 0
 - Default: `1`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1396,7 +1369,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
@@ -1414,7 +1386,6 @@
 
 - Type: whole number, at least 0
 - Default: `0`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1425,7 +1396,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
@@ -1443,7 +1413,6 @@
 
 - Type: whole number, at least 0
 - Default: `1`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1454,7 +1423,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVDmethod (Dprs ...` call in time_step_Q2D.f90, with the `EVD_Thomas (Dprs ...` call beside it commented out
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the full eigendecomposition in the original, so the default here is off.
@@ -1472,7 +1440,6 @@
 
 - Type: whole number, at least 0
 - Default: `0`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1483,7 +1450,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVDmethod (Potential ...` call in Get_Potential of EM_forcing.f90, with the `EVD_Thomas (Potential ...` call beside it commented out
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the full eigendecomposition in the original, so the default here is off.
diff -ruN work13/src/cfdSolver/SimulationConfig.h work14/src/cfdSolver/SimulationConfig.h
--- work13/src/cfdSolver/SimulationConfig.h	2026-12-10 11:01:00.508223549 -0500
+++ work14/src/cfdSolver/SimulationConfig.h	2026-12-10 11:42:07.637421771 -0500
@@ -15,8 +15,8 @@
  * beside the line of the original's source that decides it.
  *
  * The JSON file is the only interface the person who runs the solver has to it, so every setting
- * lives in one table (SimulationConfigSchema.h) that carries its long name, the names older files
- * used, the original's variable, its range and its documentation. The loader, the error messages,
+ * lives in one table (SimulationConfigSchema.h) that carries its name, the original's variable,
+ * its range and its documentation. The loader, the error messages,
  * the generated reference manual and the annotated example file all come from that table.
  */
 
diff -ruN work13/src/cfdSolver/SimulationConfigDocs.cpp work14/src/cfdSolver/SimulationConfigDocs.cpp
--- work13/src/cfdSolver/SimulationConfigDocs.cpp	2026-12-10 11:01:00.507877274 -0500
+++ work14/src/cfdSolver/SimulationConfigDocs.cpp	2026-12-10 11:24:10.919329407 -0500
@@ -74,31 +74,11 @@
     return describeValue(setting.valueOf(SimulationConfig{}));
 }
 
-/// @return The names earlier files gave the setting in its own section, separated by commas.
-std::string earlierNamesText(const Setting& setting) {
-    std::string names;
-    for (const std::string& earlier : setting.earlierNames) names += (names.empty() ? "" : ", ") + earlier;
-    return names;
-}
-
-/// @return The earlier names and the earlier full paths of the setting, separated by commas.
-std::string everyEarlierNameText(const Setting& setting) {
-    std::string names = earlierNamesText(setting);
-    for (const std::string& earlier : setting.earlierPaths) names += (names.empty() ? "" : ", ") + earlier;
-    return names;
-}
-
 /// @return The meaning of each choice, one per line, each line starting with `indent`.
 std::string choiceLines(const Setting& setting, const std::string& indent) {
     std::string text;
     for (const ChoiceOption& option : setting.choices) {
-        text += indent + "\"" + option.name + "\"";
-        if (!option.otherSpellings.empty()) {
-            text += " (also";
-            for (const std::string& other : option.otherSpellings) text += " \"" + other + "\"";
-            text += ")";
-        }
-        text += ": " + option.meaning + "\n";
+        text += indent + "\"" + option.name + "\": " + option.meaning + "\n";
     }
     return text;
 }
@@ -223,8 +203,7 @@
 /// @return The lines that open the reference manual, which say how to read an entry.
 std::string referenceIntroduction() {
     return "The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting\n"
-           "marked required has none: the file must give it. Under each setting, \"Fortran\" says which variable or line of the original program it replaces, and\n"
-           "\"Earlier names\" lists the names that earlier files gave it, which are still accepted.\n\n";
+           "marked required has none: the file must give it. Under each setting, \"Fortran\" says which variable or line of the original program it replaces.\n\n";
 }
 
 /// @return The list of the sections, each linked to its place in the reference manual.
@@ -235,12 +214,11 @@
     return contents;
 }
 
-/// @return The bulleted facts of a setting: its type, its default, its earlier names, its Fortran origin, its cost and its choices.
+/// @return The bulleted facts of a setting: its type, its default, its Fortran origin, its cost and its choices.
 std::string referenceFacts(const Setting& setting) {
     std::ostringstream out;
     out << "- Type: " << typeDescription(setting) << "\n";
     out << "- Default: " << (setting.isRequired ? "none, required" : "`" + defaultDescription(setting) + "`") << "\n";
-    if (!setting.earlierNames.empty()) out << "- Earlier names, still accepted: `" << earlierNamesText(setting) << "`\n";
     if (!setting.fortranOrigin.empty()) out << "- Fortran: " << setting.fortranOrigin << "\n";
     if (!setting.cost.empty()) out << "- Cost: " << setting.cost << "\n";
     if (setting.kind == ValueKind::Choice) out << "- Choices:\n" << choiceLines(setting, "  - ");
@@ -304,8 +282,6 @@
     out << setting.path() << "\n";
     out << "    Type:        " << typeDescription(setting) << "\n";
     out << "    Default:     " << defaultDescription(setting) << "\n";
-    const std::string earlierNames = everyEarlierNameText(setting);
-    if (!earlierNames.empty()) out << "    Earlier names: " << earlierNames << "\n";
     if (!setting.fortranOrigin.empty()) out << wrapText("Fortran: " + setting.fortranOrigin, 100, "    ");
     out << "\n" << wrapText(setting.summary, 100, "    ");
     if (setting.kind == ValueKind::Choice) out << "\n" << choiceLines(setting, "      ");
@@ -327,7 +303,7 @@
             out << wrapText(setting->summary, 100, "      ");
         }
     }
-    out << "\nRun `cfdSolver --explain <word>` for the full documentation of every setting whose name, earlier name, Fortran variable or summary contains the word.\n";
+    out << "\nRun `cfdSolver --explain <word>` for the full documentation of every setting whose name, Fortran variable or summary contains the word.\n";
     return out.str();
 }
 
@@ -336,17 +312,14 @@
     std::ostringstream out;
     size_t matches = 0;
     for (const Setting& setting : allSettings()) {
-        std::string haystack = lowered(setting.path() + " " + everyEarlierNameText(setting) + " " + setting.fortranOrigin + " " + setting.summary);
+        std::string haystack = lowered(setting.path() + " " + setting.fortranOrigin + " " + setting.summary);
         if (haystack.find(wanted) == std::string::npos) continue;
         if (matches++) out << "\n";
         out << renderSettingHelp(setting);
     }
     if (matches) return out.str();
     std::vector<std::string> names;
-    for (const Setting& setting : allSettings()) {
-        names.push_back(setting.name.size() > 2 ? setting.name : setting.path());
-        for (const std::string& earlier : setting.earlierNames) names.push_back(earlier);
-    }
+    for (const Setting& setting : allSettings()) names.push_back(setting.name.size() > 2 ? setting.name : setting.path());
     std::string text = "No setting mentions \"" + word + "\".";
     const std::vector<std::string> close = closestNames(word, names);
     if (!close.empty()) {
diff -ruN work13/src/cfdSolver/SimulationConfigLoader.cpp work14/src/cfdSolver/SimulationConfigLoader.cpp
--- work13/src/cfdSolver/SimulationConfigLoader.cpp	2026-12-09 21:06:35.490770395 -0500
+++ work14/src/cfdSolver/SimulationConfigLoader.cpp	2026-12-10 11:23:48.587621949 -0500
@@ -73,28 +73,6 @@
     return names.empty() ? "" : " Did you mean " + quoted(names) + "?";
 }
 
-/// @return `names` with each earlier section path replaced by its current path, and repeats removed.
-std::vector<std::string> currentSectionPaths(const std::vector<std::string>& names) {
-    std::vector<std::string> current;
-    for (const std::string& name : names) {
-        const SectionInfo* section = findSection(name);
-        const std::string path = section ? section->path : name;
-        if (std::find(current.begin(), current.end(), path) == current.end()) current.push_back(path);
-    }
-    return current;
-}
-
-/// @return `names`, which are names or earlier names of settings of `section`, with each earlier name replaced by the current one, and repeats removed.
-std::vector<std::string> currentSettingNames(const std::string& section, const std::vector<std::string>& names) {
-    std::vector<std::string> current;
-    for (const std::string& name : names) {
-        const Setting* setting = findSetting(section, name);
-        const std::string path = setting ? setting->name : name;
-        if (std::find(current.begin(), current.end(), path) == current.end()) current.push_back(path);
-    }
-    return current;
-}
-
 /// @return The name of a JSON value's type, with an article.
 std::string typeName(const json& value) {
     if (value.is_null()) return "null";
@@ -141,120 +119,92 @@
 /// @brief One value found in the file, tied to the setting it is for.
 struct Found {
     const Setting* setting;
-    std::string writtenPath;
     const json* value;
 };
 
 /// @brief What walking the file found.
 struct Walk {
     std::vector<Found> found;
-    std::set<std::string> sectionsPresent; ///< Canonical paths of the sections the file has.
+    std::set<std::string> sectionsPresent; ///< Paths of the sections the file has.
 };
 
-/// @return The paths and earlier paths of every section.
+/// @return The path of every section.
 std::vector<std::string> everySectionPath() {
     std::vector<std::string> paths;
-    for (const SectionInfo& section : allSections()) {
-        paths.push_back(section.path);
-        for (const std::string& earlier : section.earlierPaths) paths.push_back(earlier);
-    }
+    for (const SectionInfo& section : allSections()) paths.push_back(section.path);
     return paths;
 }
 
-/// @return The names and earlier names of the settings of the section `canonical`.
-std::vector<std::string> everyNameIn(const std::string& canonical) {
+/// @return The names of the settings of the section `path`.
+std::vector<std::string> everyNameIn(const std::string& path) {
     std::vector<std::string> names;
-    for (const Setting& setting : allSettings()) {
-        if (setting.section != canonical) continue;
-        names.push_back(setting.name);
-        for (const std::string& earlier : setting.earlierNames) names.push_back(earlier);
-    }
+    for (const Setting& setting : allSettings())
+        if (setting.section == path) names.push_back(setting.name);
     return names;
 }
 
-/// @return The settings, in any section, that go by `key`.
+/// @return The settings, in any section, that are named `key`.
 std::vector<const Setting*> settingsNamed(const std::string& key) {
     std::vector<const Setting*> named;
-    for (const Setting& setting : allSettings()) {
-        if (setting.name == key || std::find(setting.earlierNames.begin(), setting.earlierNames.end(), key) != setting.earlierNames.end())
-            named.push_back(&setting);
-    }
+    for (const Setting& setting : allSettings())
+        if (setting.name == key) named.push_back(&setting);
     return named;
 }
 
+/// @brief Notes an entry at the top level of the file that is not a section, and says where a setting of that name belongs.
+void noteTopLevelSetting(const std::string& key, Problems& problems) {
+    const std::vector<const Setting*> homes = settingsNamed(key);
+    std::string hint = homes.empty() ? "" : " \"" + key + "\" is a setting of the \"" + homes.front()->section + "\" section.";
+    problems.add("\"" + key + "\" sits at the top level of the file, where only sections belong." + hint +
+                 " A note to yourself is fine if its name starts with an underscore.");
+}
+
+/// @brief Notes an entry of the section `path` that no setting of that section is named.
+void noteUnknownSetting(const std::string& path, const std::string& key, Problems& problems) {
+    std::string hint = didYouMean(closestNames(key, everyNameIn(path)));
+    const std::vector<const Setting*> homes = settingsNamed(key);
+    if (!homes.empty()) hint += " A setting by that name belongs in the \"" + homes.front()->section + "\" section.";
+    problems.add("\"" + path + "." + key + "\" is not a setting the program knows." + hint);
+}
+
+void walk(const json& object, const std::string& path, Walk& result, Problems& problems);
+
+/// @brief Walks the object `value`, which the file gives as the section `path`; notes it if the program has no such section.
+void walkSection(const std::string& path, const json& value, Walk& result, Problems& problems) {
+    const SectionInfo* section = findSection(path);
+    if (!section) {
+        problems.add("\"" + path + "\" is not a section the program knows." + didYouMean(closestNames(path, everySectionPath())) + " Its contents were not checked.");
+        return;
+    }
+    result.sectionsPresent.insert(section->path);
+    walk(value, path, result, problems);
+}
+
 /**
- * @brief Walks one object of the file, collecting the settings it holds and noting what it cannot place.
+ * @brief Places one entry of the file: as a section to walk, as a setting found, or as a problem.
  *
  * An entry whose value is an object is a section, unless its name is that of a setting of the section it sits in: then it is a
  * setting given a value of the wrong type, and apply() says so, rather than the entry being called an unknown section.
  */
-void walk(const json& object, const std::string& path, Walk& result, Problems& problems) {
-    for (const auto& item : object.items()) {
-        const std::string& key = item.key();
-        if (!key.empty() && key[0] == '_') continue;
-        const std::string written = path.empty() ? key : path + "." + key;
-        const std::vector<const Setting*> movedHere = findSettingsEarlierWrittenAt(written);
-        if (!movedHere.empty()) {
-            for (const Setting* setting : movedHere) {
-                result.found.push_back({setting, written, &item.value()});
-                result.sectionsPresent.insert(setting->section);
-            }
-            continue;
-        }
-        const bool namesASetting = !path.empty() && findSetting(path, key) != nullptr;
-        if (item.value().is_object() && !namesASetting) {
-            const SectionInfo* section = findSection(written);
-            if (!section && isEarlierGroup(written)) {
-                walk(item.value(), written, result, problems);
-                continue;
-            }
-            if (!section) {
-                problems.add("\"" + written + "\" is not a section the program knows." + didYouMean(currentSectionPaths(closestNames(written, everySectionPath()))) +
-                             " Its contents were not checked.");
-                continue;
-            }
-            result.sectionsPresent.insert(section->path);
-            walk(item.value(), written, result, problems);
-            continue;
-        }
-        if (path.empty()) {
-            const std::vector<const Setting*> homes = settingsNamed(key);
-            std::string hint = homes.empty() ? "" : " \"" + key + "\" is a setting of the \"" + homes.front()->section + "\" section.";
-            problems.add("\"" + key + "\" sits at the top level of the file, where only sections belong." + hint +
-                         " A note to yourself is fine if its name starts with an underscore.");
-            continue;
-        }
-        const Setting* setting = findSetting(path, key);
-        if (!setting) {
-            const SectionInfo* section = findSection(path);
-            std::string hint = section ? didYouMean(currentSettingNames(section->path, closestNames(key, everyNameIn(section->path)))) : "";
-            const std::vector<const Setting*> homes = settingsNamed(key);
-            if (!homes.empty()) hint += " A setting by that name belongs in the \"" + homes.front()->section + "\" section.";
-            problems.add("\"" + written + "\" is not a setting the program knows." + hint);
-            continue;
-        }
-        result.found.push_back({setting, written, &item.value()});
-        if (key == setting->name) continue;
-        for (const Setting& other : allSettings())
-            if (&other != setting && other.section == setting->section &&
-                std::find(other.earlierNames.begin(), other.earlierNames.end(), key) != other.earlierNames.end())
-                result.found.push_back({&other, written, &item.value()});
-    }
+void walkEntry(const std::string& key, const json& value, const std::string& path, Walk& result, Problems& problems) {
+    const bool namesASetting = !path.empty() && findSetting(path, key) != nullptr;
+    if (value.is_object() && !namesASetting) walkSection(path.empty() ? key : path + "." + key, value, result, problems);
+    else if (path.empty()) noteTopLevelSetting(key, problems);
+    else if (const Setting* setting = findSetting(path, key)) result.found.push_back({setting, &value});
+    else noteUnknownSetting(path, key, problems);
 }
 
-/// @return `written`, with the setting's current path added when the file used an earlier name.
-std::string labelOf(const Setting& setting, const std::string& written) {
-    return written == setting.path() ? written : written + " (now named " + setting.path() + ")";
+/// @brief Walks one object of the file, collecting the settings it holds and noting what it cannot place. An entry whose name starts with an underscore is a note to the reader and is skipped.
+void walk(const json& object, const std::string& path, Walk& result, Problems& problems) {
+    for (const auto& item : object.items())
+        if (item.key().empty() || item.key()[0] != '_') walkEntry(item.key(), item.value(), path, result, problems);
 }
 
-/// @return The option a choice's value names, or nullptr.
+/// @return The option a choice's value names, ignoring the case of the letters, or nullptr.
 const ChoiceOption* matchOption(const Setting& setting, const std::string& typed) {
     const std::string wanted = lower(typed);
-    for (const ChoiceOption& option : setting.choices) {
+    for (const ChoiceOption& option : setting.choices)
         if (lower(option.name) == wanted) return &option;
-        for (const std::string& other : option.otherSpellings)
-            if (lower(other) == wanted) return &option;
-    }
     return nullptr;
 }
 
@@ -262,7 +212,7 @@
 void apply(const Found& found, SimulationConfig& config, Problems& problems) {
     const Setting& setting = *found.setting;
     const json& value = *found.value;
-    const std::string label = labelOf(setting, found.writtenPath);
+    const std::string label = setting.path();
     if (value.is_null()) {
         if (setting.mayBeNull) {
             setting.assign(config, value);
@@ -345,13 +295,9 @@
             const std::string typed = value.get<std::string>();
             const ChoiceOption* option = matchOption(setting, typed);
             if (!option) {
-                std::vector<std::string> names, spellings;
-                for (const ChoiceOption& each : setting.choices) {
-                    names.push_back(each.name);
-                    spellings.push_back(each.name);
-                    for (const std::string& other : each.otherSpellings) spellings.push_back(other);
-                }
-                problems.add(label + " = \"" + typed + "\" is not valid; it must be one of " + quoted(names) + "." + didYouMean(closestNames(typed, spellings)));
+                std::vector<std::string> names;
+                for (const ChoiceOption& each : setting.choices) names.push_back(each.name);
+                problems.add(label + " = \"" + typed + "\" is not valid; it must be one of " + quoted(names) + "." + didYouMean(closestNames(typed, names)));
                 return;
             }
             setting.assign(config, json(option->name));
@@ -374,9 +320,25 @@
             problems.add("config is missing the required \"" + section.path + "\" section, which must give: " + names + ".");
             continue;
         }
-        for (const Setting* setting : missing->second) {
-            std::string earlier = setting->earlierNames.empty() ? "" : " (earlier files called it \"" + setting->earlierNames.front() + "\")";
-            problems.add(setting->path() + " is required but missing from the config file" + earlier + ".");
+        for (const Setting* setting : missing->second) problems.add(setting->path() + " is required but missing from the config file.");
+    }
+}
+
+/// @return The settings the file gives; notes each that it gives twice, which a key written with dots at the top level can do.
+std::set<const Setting*> settingsGiven(const Walk& walked, Problems& problems) {
+    std::set<const Setting*> given;
+    for (const Found& found : walked.found)
+        if (!given.insert(found.setting).second) problems.add(found.setting->path() + " is given twice.");
+    return given;
+}
+
+/// @brief Checks and stores every value the file gave, setting by setting in the order of the table, and notes which settings the file gave.
+void applyInTableOrder(const Walk& walked, LoadedConfig& loaded, Problems& problems) {
+    for (const Setting& setting : allSettings()) {
+        for (const Found& found : walked.found) {
+            if (found.setting != &setting) continue;
+            apply(found, loaded.config, problems);
+            loaded.settingsGivenByFile.insert(setting.path());
         }
     }
 }
@@ -494,24 +456,8 @@
 
     LoadedConfig loaded;
     loaded.text = text;
-    std::map<const Setting*, std::string> writtenAs;
-    std::set<const Setting*> given;
-    for (const Found& found : walked.found) {
-        const auto earlier = writtenAs.find(found.setting);
-        if (earlier != writtenAs.end()) {
-            problems.add("\"" + found.writtenPath + "\" and \"" + earlier->second + "\" are the same setting, " + found.setting->path() + ", given twice.");
-            continue;
-        }
-        writtenAs[found.setting] = found.writtenPath;
-        given.insert(found.setting);
-    }
-    for (const Setting& setting : allSettings()) {
-        for (const Found& found : walked.found) {
-            if (found.setting != &setting || writtenAs[found.setting] != found.writtenPath) continue;
-            apply(found, loaded.config, problems);
-            loaded.settingsGivenByFile.insert(setting.path());
-        }
-    }
+    const std::set<const Setting*> given = settingsGiven(walked, problems);
+    applyInTableOrder(walked, loaded, problems);
     checkRequired(walked, given, problems);
     if (!problems.any()) {
         for (const std::string& problem : crossCheck(loaded.config)) problems.add(problem);
diff -ruN work13/src/cfdSolver/SimulationConfigSchema.cpp work14/src/cfdSolver/SimulationConfigSchema.cpp
--- work13/src/cfdSolver/SimulationConfigSchema.cpp	2026-12-10 11:01:00.506692364 -0500
+++ work14/src/cfdSolver/SimulationConfigSchema.cpp	2026-12-10 11:22:46.166984227 -0500
@@ -75,18 +75,6 @@
         setting_.name = name;
     }
 
-    /// @brief Names earlier files gave the setting.
-    Entry& earlier(std::vector<std::string> names) {
-        setting_.earlierNames = std::move(names);
-        return *this;
-    }
-
-    /// @brief Full dotted paths earlier files gave the setting, for a setting that has since moved to another section.
-    Entry& earlierPaths(std::vector<std::string> paths) {
-        setting_.earlierPaths = std::move(paths);
-        return *this;
-    }
-
     /// @brief Makes the setting required; `example` is what the example file shows for it.
     Entry& required(json example) {
         setting_.isRequired = true;
@@ -164,8 +152,8 @@
     }
 
     /// @brief Adds one legal value to a choice.
-    Entry& option(std::string name, std::vector<std::string> otherSpellings, std::string meaning) {
-        setting_.choices.push_back({std::move(name), std::move(otherSpellings), std::move(meaning)});
+    Entry& option(std::string name, std::string meaning) {
+        setting_.choices.push_back({std::move(name), std::move(meaning)});
         return *this;
     }
 
@@ -245,25 +233,25 @@
 /// @brief The sections, in presentation order.
 std::vector<SectionInfo> buildSections() {
     return {
-        {"program", {}, "What the program does with this file",
+        {"program", "What the program does with this file",
          "The program takes one argument, the name of this file, and this section says what it does with it. It runs the simulation, unless the "
          "file asks to be checked or to have a few steps timed first."},
-        {"grid_length", {}, "Grid",
+        {"grid_length", "Grid",
          "How finely the cavity is divided: the number of grid intervals along each axis. The cavity is a box whose height runs along z. "
          "Every run must say what grid it uses."},
-        {"physics", {}, "Physical problem",
+        {"physics", "Physical problem",
          "The cavity's shape and the dimensionless numbers of the problem."},
-        {"numerics", {}, "Time stepping and stopping",
+        {"numerics", "Time stepping and stopping",
          "How long one step is, how long the run lasts, and when it ends early."},
-        {"initial_conditions", {}, "Values of a fresh start",
+        {"initial_conditions", "Values of a fresh start",
          "What the temperature and the pressure hold at the start of a run that does not resume from a restart file (the velocity has its "
          "own section, initial_velocity_everywhere), and optionally a text file that gives some or all of the fields cell by cell. A run that resumes takes every field from its restart file, so it "
          "cannot also name a file here, and it ignores the constants."},
-        {"initial_velocity_everywhere", {}, "Velocity of a fresh start",
+        {"initial_velocity_everywhere", "Velocity of a fresh start",
          "The x, y and z velocity at every point at the start of a run that does not resume from a restart file."},
-        {"temperature", {}, "Temperature equation",
+        {"temperature", "Temperature equation",
          "Whether the temperature equation keeps its time derivative."},
-        {"temperature_boundary", {}, "Temperature at the walls",
+        {"temperature_boundary", "Temperature at the walls",
          "What the temperature does at each of the six walls. Wall x1 is the one at the smallest x and x2 the one at the largest; y1, y2, z1 "
          "and z2 likewise. Every run must say what it does at all six.\n\n"
          "\"dirichlet\" means the temperature deviation is zero on the wall: an isothermal wall held at the conduction profile. \"neumann\" means "
@@ -271,39 +259,37 @@
          "along x, where the walls are held hot and cold, and neumann on the walls along y and z; that is the Conv.dat the original ships with "
          "(0, 1, 1, where 0 is dirichlet and 1 is neumann).\n\n"
          "The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both walls of an axis its value. A file whose "
-         "two walls differ has no counterpart in the original to compare with. A file written for an earlier version may give one value per "
-         "axis; the program sets both walls of the axis from it."},
-        {"electric_potential_boundary", {}, "Electric potential at the walls",
+         "two walls differ has no counterpart in the original to compare with."},
+        {"electric_potential_boundary", "Electric potential at the walls",
          "The electromagnetic force comes from an electric potential, which is solved at every step (the original's Potential.dat). "
          "This section sets what that potential does at each of the six walls, named as in temperature_boundary. Every run must say it.\n\n"
          "\"dirichlet\" means the potential is zero on the wall: a perfectly conducting wall. \"neumann\" means the potential has zero gradient into the "
          "wall: an electrically insulating wall. The Conv.dat the original ships with has neumann on all three axes (1, 1, 1, where 0 is dirichlet "
          "and 1 is neumann), which is what the example files show.\n\n"
-         "The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value. A file "
-         "written for an earlier version may give one value per axis; the program sets both walls of the axis from it."},
-        {"mesh", {}, "Mesh spacing",
+         "The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value."},
+        {"mesh", "Mesh spacing",
          "Where the grid lines lie. The original packs lines towards the walls with a tanh law, and has a sine law in its source that it "
          "leaves switched off."},
-        {"mesh_tanh_clustering_strength_per_axis", {}, "Mesh: tanh clustering strength of one axis",
+        {"mesh_tanh_clustering_strength_per_axis", "Mesh: tanh clustering strength of one axis",
          "Gives one axis a tanh clustering strength of its own, in place of mesh.tanh_clustering_strength_for_all_axes. null leaves the axis with that value."},
-        {"mesh_sine_distortion_amplitude", {}, "Mesh: sine law amplitude",
+        {"mesh_sine_distortion_amplitude", "Mesh: sine law amplitude",
          "The amplitude of the sine law along each axis. Used only when mesh.apply_sine_distortion_before_tanh_clustering is on."},
-        {"mesh_sine_distortion_number_of_waves", {}, "Mesh: sine law waves",
+        {"mesh_sine_distortion_number_of_waves", "Mesh: sine law waves",
          "The number of whole waves of the sine law along each axis. Used only when mesh.apply_sine_distortion_before_tanh_clustering is on."},
-        {"time_averaging", {}, "Time averages and Fourier modes",
+        {"time_averaging", "Time averages and Fourier modes",
          "Accumulates running averages of the fields and Fourier amplitudes of the temperature while the run goes on."},
-        {"diagnostics", {}, "Checks and diagnostics",
+        {"diagnostics", "Checks and diagnostics",
          "Optional extra measurements. Each costs time, and none changes the solution."},
-        {"history_probe_position", {}, "History probe",
+        {"history_probe_position", "History probe",
          "The point of the cavity whose temperature and z velocity History.dat records at every step."},
-        {"history_probe_extra_positions", {}, "Extra history probes",
+        {"history_probe_extra_positions", "Extra history probes",
          "More points, each with a History file of its own."},
-        {"restart", {}, "Restart and checkpoints",
+        {"restart", "Restart and checkpoints",
          "Resuming a run from a file, and saving files to resume from."},
-        {"output", {}, "Output files",
+        {"output", "Output files",
          "Which files the run writes. Each run writes them into a new folder of its own, output_1 for the first run and then output_2, output_3 and so on, "
          "in the folder the program is run from, with a copy of the configuration file that started it."},
-        {"gpu", {}, "GPU placement",
+        {"gpu", "GPU placement",
          "Which GPU holds and solves each field, and how. The sections inside it name the fields.\n\n"
          "The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds "
          "velocity.x, velocity.z and electric_potential, and GPU 1 holds temperature, velocity.y and pressure. Each GPU then solves two "
@@ -316,13 +302,13 @@
          "about 4.1 s: avoid it. `bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on yours, and "
          "program.what_to_do_with_this_file set to \"measure_speed\" times any one. A run that fits on one GPU is faster on one GPU at small grids (the split took 1.07 to 1.10 times "
          "as long at 100 x 100 x 100): split only a large grid or one that does not fit."},
-        {"gpu.temperature", {}, "GPU: temperature", "Where the temperature is solved."},
-        {"gpu.velocity", {}, "GPU: velocity", "Where the three components of the velocity are solved. The sections x, y and z inside it name the components."},
-        {"gpu.velocity.x", {"gpu.velocity_x", "gpu.vx"}, "GPU: x velocity", "Where the x component of the velocity is solved."},
-        {"gpu.velocity.y", {"gpu.velocity_y", "gpu.vy"}, "GPU: y velocity", "Where the y component of the velocity is solved."},
-        {"gpu.velocity.z", {"gpu.velocity_z", "gpu.vz"}, "GPU: z velocity", "Where the z component of the velocity is solved."},
-        {"gpu.pressure", {}, "GPU: pressure", "Where the pressure correction is solved."},
-        {"gpu.electric_potential", {"gpu.potential"}, "GPU: electric potential", "Where the electric potential is solved."},
+        {"gpu.temperature", "GPU: temperature", "Where the temperature is solved."},
+        {"gpu.velocity", "GPU: velocity", "Where the three components of the velocity are solved. The sections x, y and z inside it name the components."},
+        {"gpu.velocity.x", "GPU: x velocity", "Where the x component of the velocity is solved."},
+        {"gpu.velocity.y", "GPU: y velocity", "Where the y component of the velocity is solved."},
+        {"gpu.velocity.z", "GPU: z velocity", "Where the z component of the velocity is solved."},
+        {"gpu.pressure", "GPU: pressure", "Where the pressure correction is solved."},
+        {"gpu.electric_potential", "GPU: electric potential", "Where the electric potential is solved."},
     };
 }
 
@@ -332,9 +318,9 @@
 void addFieldSharingSetting(std::vector<Setting>& settings) {
     settings.push_back(
         Entry("gpu", "how_gpus_share_fields")
-            .option("automatic", {"auto"}, "Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.")
-            .option("direct", {"peer_access", "peer_to_peer"}, "Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.")
-            .option("copy", {"copies", "staged"}, "Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.")
+            .option("automatic", "Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.")
+            .option("direct", "Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.")
+            .option("copy", "Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.")
             .exampleShows("automatic", "The solver finds out what the machine allows.")
             .summary("How a field on one GPU is made available to a GPU that needs to read it, when the fields are split over two GPUs.")
             .details("Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory: GeForce cards "
@@ -367,7 +353,6 @@
                     bool originalUsesThomas, const std::string& originalCall, DeviceAccess device, ThomasAccess thomas) {
     settings.push_back(
         Entry(section, "gpu_index_that_holds_and_solves_this_field")
-            .earlier({"device"})
             .atLeast(0)
             .exampleShowsOnOneGpu(0, "Every field on the first GPU runs on any computer that has a GPU; the placement over two GPUs needs two.")
             .summary("The GPU that stores the " + fieldName + " and solves its equation, numbered as nvidia-smi numbers them.")
@@ -379,7 +364,6 @@
             .bind(device));
     settings.push_back(
         Entry(section, "use_thomas_algorithm_instead_of_eigendecomposition_along_y")
-            .earlier({"use_thomas_algorithm"})
             .summary("Solve the " + fieldName + "'s " + fortranSolver + " with the Thomas algorithm along y.")
             .details(std::string("The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all "
                                  "three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms "
@@ -406,10 +390,10 @@
 
     // ---------------------------------------------------------------- program
     add(Entry("program", "what_to_do_with_this_file")
-            .option("run", {}, "Runs the simulation that the file describes.")
-            .option("check", {}, "Lists every setting with the value the run would use, says what the run will need beside what this computer has, and runs nothing.")
-            .option("measure_speed", {}, "Takes a few steps on this computer, times them and says how long the whole run will take; writes nothing.")
-            .option("find_largest_grid", {}, "Says the largest grid that this computer's GPUs hold with this file's settings, precision included; writes nothing.")
+            .option("run", "Runs the simulation that the file describes.")
+            .option("check", "Lists every setting with the value the run would use, says what the run will need beside what this computer has, and runs nothing.")
+            .option("measure_speed", "Takes a few steps on this computer, times them and says how long the whole run will take; writes nothing.")
+            .option("find_largest_grid", "Says the largest grid that this computer's GPUs hold with this file's settings, precision included; writes nothing.")
             .summary("What the program does when it is given this file: run the simulation, check the file, time a few steps, or find the largest grid that fits.")
             .details("The program takes one argument, the name of this file, and does what this setting says. Leave it at \"run\" to run the "
                      "simulation, which is what you want nearly always.\n\n"
@@ -440,56 +424,49 @@
         text.replace(text.find("%s"), 2, fortranName);
         return text;
     };
-    /// The paths earlier files used: every name in `names` inside every section in `sections`.
-    auto pathsOf = [](const std::vector<std::string>& sections, const std::vector<std::string>& names) {
-        std::vector<std::string> paths;
-        for (const std::string& section : sections)
-            for (const std::string& name : names) paths.push_back(section + "." + name);
-        return paths;
-    };
-    add(Entry("grid_length", "x").earlierPaths(pathsOf({"grid"}, {"grid_length_x", "number_of_grid_intervals_along_x", "Nx"})).required(100).atLeast(2)
+    add(Entry("grid_length", "x").required(100).atLeast(2)
             .summary("How many intervals the cavity is divided into along x.")
             .details("The number of grid intervals along the x axis." + gridText("Nx"))
             .fortran("Nx, Conv.dat")
             .bind([](auto& c) -> auto& { return c.gridIntervals.x; }));
-    add(Entry("grid_length", "y").earlierPaths(pathsOf({"grid"}, {"grid_length_y", "number_of_grid_intervals_along_y", "Ny"})).required(100).atLeast(2)
+    add(Entry("grid_length", "y").required(100).atLeast(2)
             .summary("How many intervals the cavity is divided into along y.")
             .details("The number of grid intervals along the y axis. It is the original's Ny; what the number means for memory and speed is the same as for grid_length.x.")
             .fortran("Ny, Conv.dat")
             .bind([](auto& c) -> auto& { return c.gridIntervals.y; }));
-    add(Entry("grid_length", "z").earlierPaths(pathsOf({"grid"}, {"grid_length_z", "number_of_grid_intervals_along_z", "Nz"})).required(100).atLeast(2)
+    add(Entry("grid_length", "z").required(100).atLeast(2)
             .summary("How many intervals the cavity is divided into along z, the vertical direction.")
             .details("The number of grid intervals along the z axis, the vertical one. It is the original's Nz; what the number means for memory and speed is the same as for grid_length.x.")
             .fortran("Nz, Conv.dat")
             .bind([](auto& c) -> auto& { return c.gridIntervals.z; }));
 
     // ------------------------------------------------------------- physics
-    add(Entry("physics", "aspect_ratio").earlier({"aspect_ratio_x_length_over_z_height"}).required(1.0).above(0)
+    add(Entry("physics", "aspect_ratio").required(1.0).above(0)
             .summary("The cavity's length along x divided by its height along z.")
             .details("The height of the cavity, along z, is 1 and sets the unit of length; x extends over this many heights. Gravity "
                      "acts along z.")
             .fortran("AspRa, Conv.dat")
             .bind([](auto& c) -> auto& { return c.aspectRatio; }));
-    add(Entry("physics", "width_ratio").earlier({"width_ratio_y_length_over_z_height"}).required(1.0).above(0)
+    add(Entry("physics", "width_ratio").required(1.0).above(0)
             .summary("The cavity's length along y divided by its height along z.")
             .details("y extends over this many heights. The magnetic-field strength of the electromagnetic force also scales with it: "
                      "the force coefficient is g (Hartmann x width ratio)^2, as in the original's EM_forcing.f90.")
             .fortran("WidRa, Conv.dat")
             .bind([](auto& c) -> auto& { return c.widthRatio; }));
-    add(Entry("physics", "grashof").earlier({"grashof_number"}).required(1.85185185e7).above(0)
+    add(Entry("physics", "grashof").required(1.85185185e7).above(0)
             .summary("The Grashof number: how strongly buoyancy drives the flow.")
             .details("It sets the velocity scale. The program works in units where the gravitational scale is g = 1/sqrt(Gr), which the "
                      "original calls DGr, and every other coefficient (buoyancy, the Helmholtz shifts, the electromagnetic "
                      "force) follows from it.")
             .fortran("Gr, Conv.dat")
             .bind([](auto& c) -> auto& { return c.grashof; }));
-    add(Entry("physics", "prandtl").earlier({"prandtl_number"}).required(0.054).atLeast(0)
+    add(Entry("physics", "prandtl").required(0.054).atLeast(0)
             .summary("The Prandtl number: momentum diffusivity over thermal diffusivity.")
             .details("It scales the temperature equation, whose diffusion coefficient is Pr/g. When it is exactly 0 the temperature "
                      "solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.")
             .fortran("Prandtl, Conv.dat")
             .bind([](auto& c) -> auto& { return c.prandtl; }));
-    add(Entry("physics", "hartmann").earlier({"hartmann_number"}).required(1000.0).atLeast(0)
+    add(Entry("physics", "hartmann").required(1000.0).atLeast(0)
             .summary("The Hartmann number: the strength of the imposed magnetic field.")
             .details("The electromagnetic force coefficient is g (Hartmann x width ratio)^2, so 0 removes the force.")
             .fortran("Hartmann, Conv.dat")
@@ -507,20 +484,20 @@
             .bind([](auto& c) -> auto& { return c.divideGravitationalScaleByHartmann; }));
 
     // ------------------------------------------------------------ numerics
-    add(Entry("numerics", "time_step_size").earlier({"time_step"}).above(0)
+    add(Entry("numerics", "time_step_size").above(0)
             .summary("The length of one time step.")
             .details("A smaller step is more accurate and needs more steps: a run takes delta_t divided by this many. The time scheme is "
                      "second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.")
             .fortran("Htime, Conv.dat")
             .bind([](auto& c) -> auto& { return c.timeStep; }));
-    add(Entry("numerics", "delta_t").earlier({"simulated_time_to_advance_in_this_run", "run_duration"}).required(0.1).atLeast(0)
+    add(Entry("numerics", "delta_t").required(0.1).atLeast(0)
             .summary("How much simulated time the whole run covers: not the length of one step (that is time_step_size).")
             .details("It is an interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is "
                      "zero or comes from a restart file. Time averages divide by this interval. The run stops earlier if the "
                      "test of stop_early_when_largest_residual_is_below is met.")
             .fortran("Time, Conv.dat (the original adds the starting clock Tstart to it in Solution_time_Q2D.f90)")
             .bind([](auto& c) -> auto& { return c.runDuration; }));
-    add(Entry("numerics", "stop_early_when_largest_residual_is_below").earlier({"eps_convergence"}).atLeast(0)
+    add(Entry("numerics", "stop_early_when_largest_residual_is_below").atLeast(0)
             .summary("End the run once the flow has stopped changing: when every residual is below this value.")
             .details("After each step the program measures how much each solved field changed over the step, as a relative difference: "
                      "RNSx, RNSy and RNSz for the three velocity components and RTmpr for the temperature. The run ends once the "
@@ -538,12 +515,11 @@
                      "which is stricter and ends steady-state runs later. Off reproduces the original.")
             .fortran("The comment at the end of line 107 of Solution_time_Q2D.f90")
             .bind([](auto& c) -> auto& { return c.includePressureCorrectionInConvergence; }));
-    add(Entry("numerics", "maximum_number_of_time_steps").earlier({"max_iterations"}).atLeast(1)
+    add(Entry("numerics", "maximum_number_of_time_steps").atLeast(1)
             .summary("The run ends after this many time steps, if stop_run_when_maximum_number_of_time_steps_is_reached is on.")
             .details("Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. "
                      "The original reads and prints it and never compares anything with it, so here too it does nothing until that switch "
-                     "is on. Earlier versions of this program applied it whenever it was given, so a file written for them that relies "
-                     "on the limit must now turn that switch on.")
+                     "is on.")
             .fortran("ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)")
             .bind([](auto& c) -> auto& { return c.maxIterations; }));
     add(Entry("numerics", "stop_run_when_maximum_number_of_time_steps_is_reached")
@@ -553,7 +529,7 @@
                      "ends this way has not reached its simulated time or steady state; the final report says so.")
             .fortran("None. ItMax of the original does nothing.")
             .bind([](auto& c) -> auto& { return c.enforceMaxIterations; }));
-    add(Entry("numerics", "print_every_n_steps").earlier({"print_progress_every_this_many_time_steps", "print_every"}).atLeast(1)
+    add(Entry("numerics", "print_every_n_steps").atLeast(1)
             .summary("How often a progress report goes to the terminal and to Conv.out.")
             .details("A report gives the step number, the time step, the clock, the end time and the five residuals RNSx, RNSy, RNSz, "
                      "RTmpr and RDP, in the format of the original's progress lines. The original's Iprint also carried the "
@@ -564,8 +540,8 @@
             .bind([](auto& c) -> auto& { return c.printEvery; }));
 
     add(Entry("numerics", "floating_point_precision")
-            .option("double", {"double_precision", "64_bit"}, "64-bit numbers, about 16 significant digits. What the original uses everywhere.")
-            .option("single", {"single_precision", "32_bit", "float"}, "32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.")
+            .option("double", "64-bit numbers, about 16 significant digits. What the original uses everywhere.")
+            .option("single", "32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.")
             .summary("Whether the run computes with 64-bit (double) or 32-bit (single) numbers.")
             .details("Double is what the original uses everywhere, and every comparison with the original's results assumes it. Single keeps "
                      "about 7 significant digits instead of about 16. It needs about half the memory for the fields and the solvers, so a "
@@ -601,18 +577,18 @@
                                  "flow develop from a tiny perturbation.") + startConstantsNote)
             .fortran("`Tmpr = 1.D-06` in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.initialTemperature; }));
-    add(Entry("initial_velocity_everywhere", "x").earlierPaths({"initial_conditions.initial_x_velocity_everywhere"})
+    add(Entry("initial_velocity_everywhere", "x")
             .summary("The x velocity at every point at the start of a fresh run.")
             .details(std::string("The original starts from 10e-6, ten times the others, which gives the flow a small preferred direction.") +
                      startConstantsNote)
             .fortran("`VMx = 10.D-06` in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.initialVelocityX; }));
-    add(Entry("initial_velocity_everywhere", "y").earlierPaths({"initial_conditions.initial_y_velocity_everywhere"})
+    add(Entry("initial_velocity_everywhere", "y")
             .summary("The y velocity at every point at the start of a fresh run.")
             .details(std::string("The original starts from 1e-6.") + startConstantsNote)
             .fortran("`VMy = 1.D-06` in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.initialVelocityY; }));
-    add(Entry("initial_velocity_everywhere", "z").earlierPaths({"initial_conditions.initial_z_velocity_everywhere"})
+    add(Entry("initial_velocity_everywhere", "z")
             .summary("The z velocity at every point at the start of a fresh run.")
             .details(std::string("The original starts from 1e-6.") + startConstantsNote)
             .fortran("`VMz = 1.D-06` in init_3D.f90")
@@ -678,7 +654,7 @@
             .bind([](auto& c) -> auto& { return c.initialFieldsFile; }));
 
     // --------------------------------------------------------- temperature
-    add(Entry("temperature", "solve_as_stationary_without_time_derivative").earlier({"stationary"})
+    add(Entry("temperature", "solve_as_stationary_without_time_derivative")
             .summary("Drop the temperature equation's time derivative, so each step solves the steady balance for the current flow.")
             .details("The original's Istat is 0 for a stationary temperature and 1 for a time-dependent one. This switch is the other "
                      "way round: true is stationary.")
@@ -688,17 +664,17 @@
     const XYZ<const char*> potentialWallFortran("EVD_Pot_X", "EVD_Pot_Y", "EVD_Pot_Z");
     /**
      * Each axis has two walls, named x1 and x2 (y1 and y2, z1 and z2): 1 is the wall at the smallest coordinate and 2 the one at the
-     * largest. The single setting an earlier file gave per axis is an earlier name of both walls, and the loader sets both from it.
+     * largest.
      */
     for (size_t axis = 0; axis < 3; ++axis) {
         const std::string letter = std::string(axisLetters[axis]);
         for (size_t end = 0; end < 2; ++end) {
             const std::string wall = letter + std::to_string(end + 1);
             const std::string which = end == 0 ? "smallest" : "largest";
-            add(Entry("temperature_boundary", wall).earlierPaths(pathsOf({"temperature"}, {"boundary_" + wall, "boundary_" + letter, "boundary_condition_on_" + letter + "_walls"}))
+            add(Entry("temperature_boundary", wall)
                     .required(axis == 0 ? "dirichlet" : "neumann")
-                    .option("dirichlet", {}, "The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.")
-                    .option("neumann", {}, "The temperature has zero gradient into this wall: an insulated wall.")
+                    .option("dirichlet", "The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.")
+                    .option("neumann", "The temperature has zero gradient into this wall: an insulated wall.")
                     .summary("What the temperature does at wall " + wall + ", the one at the " + which + " " + letter + ".")
                     .details("Wall " + wall + " is the one at the " + which + " " + letter + ". The section's introduction says what the two kinds mean and how they relate to Conv.dat.")
                     .fortran(std::string(temperatureWallFortran[axis]) + ", Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there")
@@ -713,10 +689,10 @@
         for (size_t end = 0; end < 2; ++end) {
             const std::string wall = letter + std::to_string(end + 1);
             const std::string which = end == 0 ? "smallest" : "largest";
-            add(Entry("electric_potential_boundary", wall).earlierPaths(pathsOf({"electric_potential", "potential"}, {"boundary_" + wall, "boundary_" + letter, "boundary_condition_on_" + letter + "_walls"}))
+            add(Entry("electric_potential_boundary", wall)
                     .required("neumann")
-                    .option("dirichlet", {}, "The potential is zero on this wall: a perfectly conducting wall.")
-                    .option("neumann", {}, "The potential has zero gradient into this wall: an electrically insulating wall.")
+                    .option("dirichlet", "The potential is zero on this wall: a perfectly conducting wall.")
+                    .option("neumann", "The potential has zero gradient into this wall: an electrically insulating wall.")
                     .summary("What the electric potential does at wall " + wall + ", the one at the " + which + " " + letter + ".")
                     .details("Wall " + wall + " is the one at the " + which + " " + letter + ". The section's introduction says what the two kinds mean and how they relate to Conv.dat.")
                     .fortran(std::string(potentialWallFortran[axis]) + ", Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there")
@@ -726,7 +702,7 @@
     }
 
     // ---------------------------------------------------------------- mesh
-    add(Entry("mesh", "tanh_clustering_strength_for_all_axes").earlier({"stretching_factor"}).above(0)
+    add(Entry("mesh", "tanh_clustering_strength_for_all_axes").above(0)
             .summary("How strongly grid lines crowd towards the walls, on every axis that has no strength of its own.")
             .details("The original places the lines with a tanh law: delta = 10 on every axis in MeshStretch.f90. A larger value crowds "
                      "more lines against the walls, where the boundary layers are, and leaves the core coarser; a value near 0 "
@@ -737,7 +713,7 @@
     const std::vector<std::pair<const char*, const char*>> deltaNames{{"x", "delta_x"}, {"y", "delta_y"}, {"z", "delta_z"}};
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("mesh_tanh_clustering_strength_per_axis", deltaNames[axis].first)
-                .earlierPaths({std::string("mesh.tanh_clustering_strength_along_") + deltaNames[axis].first + "_overriding_the_all_axes_value"}).above(0)
+                .above(0)
                 .summary(std::string("The tanh clustering strength along ") + deltaNames[axis].first + " alone; null uses the all-axes value.")
                 .details(std::string("Sets ") + deltaNames[axis].second + " of MeshStretch.f90 for this axis, which the original sets to 10 "
                          "together with the other two. Leave it null to follow mesh.tanh_clustering_strength_for_all_axes.")
@@ -761,7 +737,6 @@
     for (size_t axis = 0; axis < 3; ++axis) {
         const XYZ<const char*> constants("a", "b", "c");
         add(Entry("mesh_sine_distortion_amplitude", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("mesh.sine_distortion_amplitude_along_") + axisLetters[axis]})
                 .summary(std::string("Amplitude ") + constants[axis] + " of the sine law along " + axisLetters[axis] + "; used only when the sine law is on.")
                 .details(std::string("The constant ") + constants[axis] + " that the original's commented sine line would use, 0.12. Its magnitude must stay "
                          "below 1/(2 pi times the number of waves), about 0.159 for one wave.")
@@ -770,7 +745,7 @@
     }
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("mesh_sine_distortion_number_of_waves", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("mesh.sine_distortion_number_of_waves_along_") + axisLetters[axis]}).atLeast(1)
+                .atLeast(1)
                 .summary(std::string("Whole waves of the sine law along ") + axisLetters[axis] + "; used only when the sine law is on.")
                 .details(std::string("The wavelength of the sine law is the length of the ") + axisLetters[axis] + " axis divided by this number, so 1, the original's "
                          "`Sin(2 Pi X)`, is one wave across the whole axis and 2 is two waves, each half as long. The number is whole so that the law "
@@ -795,7 +770,7 @@
             .bind([](auto& c) -> auto& { return c.meshGridLinesFile; }));
 
     // ------------------------------------------------------- time averaging
-    add(Entry("time_averaging", "accumulate_time_averages_and_fourier_modes").earlier({"enabled"})
+    add(Entry("time_averaging", "accumulate_time_averages_and_fourier_modes")
             .summary("Accumulate running time averages and Fourier amplitudes during the run.")
             .details("When on, every step adds the velocity, temperature and pressure, each times the time step, to running sums, and adds "
                      "the temperature times cos(omega t) and sin(omega t) for each angular frequency in fourier_angular_frequencies. When the run ends "
@@ -807,7 +782,7 @@
             .cost("Several extra passes over the fields every step, and extra N^3 buffers for the sums.")
             .fortran("I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)")
             .bind([](auto& c) -> auto& { return c.timeAveragingEnabled; }));
-    add(Entry("time_averaging", "fourier_angular_frequencies").earlier({"fourier_frequencies"})
+    add(Entry("time_averaging", "fourier_angular_frequencies")
             .exampleShows(json::array({1.17114, 3.32}), "The Conv.dat that the original ships with lists these two frequencies, and the file shows both so "
                           "that the form of a list of several is plain; its N_Fourier is 1, so the original would read only the first. "
                           "They matter only while time averaging is on.")
@@ -822,7 +797,7 @@
             .bind([](auto& c) -> auto& { return c.fourierFrequencies; }));
 
     // --------------------------------------------------------- diagnostics
-    add(Entry("diagnostics", "print_conservation_checks_to_terminal").earlier({"run_conservation_checks"})
+    add(Entry("diagnostics", "print_conservation_checks_to_terminal")
             .summary("Print the original's checks of divergence and conservation to the terminal, as its Check routine does.")
             .details("The original's Check routine (check_3D.f90) is its test that a step conserves what it should. When this is on, the "
                      "program runs the same test in each step after the velocity has been corrected and the pressure updated, and before "
@@ -887,7 +862,7 @@
                                         "j_y_write = Ny2 / 2", "k_z_write = Nz2 / 2");
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("history_probe_position", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("history_probe.") + axisLetters[axis] + "_position_of_probe"}).atLeast(0)
+                .atLeast(0)
                 .summary(std::string("Where along ") + axisLetters[axis] + " History.dat samples the flow; null is the middle cell.")
                 .details(std::string(probeNote) + (axis == 0 ? " The original's x position is 0.05, which is the default." : "") + "\n\n" + probeFaceNote)
                 .fortran(std::string(probeFortran[axis]) + " in Solution_time_Q2D.f90")
@@ -914,7 +889,6 @@
         "shows then and not after hours of computing.";
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("history_probe_extra_positions", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("history_probe.") + axisLetters[axis] + "_positions_of_extra_probes"})
                 .summary(std::string("The ") + axisLetters[axis] + " positions of extra history probes, one entry per probe, each with a History file of its own.")
                 .details(std::string("This list is for ") + axisLetters[axis] + ". " + extraProbesNote)
                 .cost("Each extra probe adds two single-number copies on the GPUs to the reads of every recorded step, which are done together with "
@@ -925,7 +899,7 @@
     }
 
     // ------------------------------------------------------------- restart
-    add(Entry("restart", "resume_from_this_restart_file").earlier({"read_from_file"})
+    add(Entry("restart", "resume_from_this_restart_file")
             .summary("The file to resume from. A path resumes the run from that file; null starts a fresh run.")
             .details("This setting alone decides how the run starts. Given a path, the run resumes from that file. Given null, the run starts "
                      "fresh, from the constants of initial_conditions and initial_velocity_everywhere, or from the file that "
@@ -951,9 +925,9 @@
             .fortran("A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)")
             .bind([](auto& c) -> auto& { return c.restartFile; }));
     add(Entry("restart", "restart_file_format")
-            .option("detect_from_the_file_itself", {"detect"}, "Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.")
-            .option("this_programs_checkpoint", {"cfdc"}, "The file is checkpoint.cfdc, written by this program. The program stops if it is not.")
-            .option("original_fortran_conv_ddd", {"alex_conv_ddd", "conv_ddd"}, "The file is the original Fortran solver's Conv.ddd. The program stops if it is not.")
+            .option("detect_from_the_file_itself", "Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.")
+            .option("this_programs_checkpoint", "The file is checkpoint.cfdc, written by this program. The program stops if it is not.")
+            .option("original_fortran_conv_ddd", "The file is the original Fortran solver's Conv.ddd. The program stops if it is not.")
             .summary("Which kind of restart file resume_from_this_restart_file names. detect_from_the_file_itself finds out by itself.")
             .details("Leave this at the default unless you want the program to refuse a file of the wrong kind. Naming a kind that the "
                      "file is not stops the run at the start with a message, before anything is computed. The checkpoint holds "
@@ -962,7 +936,7 @@
             .fortran("None. The original read only Conv.ddd.")
             .bindChoice<RestartFormat>([](auto& c) -> auto& { return c.restartFormat; },
                                        {RestartFormat::DetectFromFile, RestartFormat::Cfdc, RestartFormat::AlexConvDdd}));
-    add(Entry("restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs").earlier({"interpolate_restart_onto_this_grid"})
+    add(Entry("restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")
             .summary("Resume from a file written for another grid by interpolating it onto this run's grid, as the original's Mesh_Intrp does.")
             .details("Use this to carry on a run on a finer or coarser grid, for example a 100 x 100 x 100 result on 200 x 200 x 200. "
                      "The original did it with a separate program, Mesh_Intrp, run before the solver on a new grid. With this switch on the "
@@ -997,7 +971,7 @@
                      "not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs: interpolation restarts the clock by itself.")
             .fortran("The commented `Tstart = 0.d0` after the restart reads in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.restartResetClock; }));
-    add(Entry("restart", "write_checkpoint_every_this_many_time_steps").earlier({"write_checkpoint_every"}).atLeast(1)
+    add(Entry("restart", "write_checkpoint_every_this_many_time_steps").atLeast(1)
             .summary("How many steps pass between checkpoints, which a later run can resume from.")
             .details("A checkpoint, checkpoint.cfdc in the output folder, is also written when the run ends. Each one replaces the last. "
                      "It is written beside its name and moved into place only when it is complete, so a power cut or a full disk during "
@@ -1006,7 +980,7 @@
             .cost("One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.")
             .fortran("Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps")
             .bind([](auto& c) -> auto& { return c.checkpointEvery; }));
-    add(Entry("restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint").earlier({"also_write_conv_ddd"})
+    add(Entry("restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint")
             .summary("Write Conv.ddd, the original Fortran solver's restart file, whenever a checkpoint is written.")
             .details("The original keeps its restart file Conv.ddd up to date: its Outp routine rewrites it every Iprint steps and at the "
                      "end of the run, and it is the only record of the flow that the original leaves. This program does the same by "
@@ -1035,7 +1009,7 @@
             .bind([](auto& c) -> auto& { return c.alsoWriteConvDdd; }));
 
     // -------------------------------------------------------------- output
-    add(Entry("output", "write_serie_dat_and_history_dat").earlier({"write_serie_and_history"})
+    add(Entry("output", "write_serie_dat_and_history_dat")
             .summary("Record Serie.dat and History.dat, one line per step.")
             .details("Each line of Serie.dat holds the clock, the kinetic energy and the Nusselt number (the original's Write (25)). Each "
                      "line of History.dat holds the clock and, at the probe point, the z velocity and the temperature (Write (26)). "
@@ -1068,7 +1042,7 @@
                      "the end of the run that wrote it. Turning it off saves two reductions and a wait for the GPU, once.")
             .fortran("`Write (*,*) ' Initial: Nu=', Nusselt(), '   Ekin=', Ekinem()` in Solution_time_Q2D.f90")
             .bind([](auto& c) -> auto& { return c.printInitialDiagnostics; }));
-    add(Entry("output", "write_tecplot_field_snapshots_at_end_of_run").earlier({"write_field_snapshots"})
+    add(Entry("output", "write_tecplot_field_snapshots_at_end_of_run")
             .summary("Write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat when the run ends.")
             .details("The original has these six writes in its source, in Solution_time_Q2D.f90 after the time loop, with the matching "
                      "Open statements in ConvMain_3D_Q2D.f90, but the writes are commented out, so its runs leave the files empty. "
@@ -1228,37 +1202,14 @@
 }
 
 const SectionInfo* findSection(const std::string& path) {
-    for (const SectionInfo& section : allSections()) {
+    for (const SectionInfo& section : allSections())
         if (section.path == path) return &section;
-        for (const std::string& earlier : section.earlierPaths)
-            if (earlier == path) return &section;
-    }
     return nullptr;
 }
 
-std::vector<const Setting*> findSettingsEarlierWrittenAt(const std::string& path) {
-    std::vector<const Setting*> found;
-    for (const Setting& setting : allSettings())
-        if (std::find(setting.earlierPaths.begin(), setting.earlierPaths.end(), path) != setting.earlierPaths.end()) found.push_back(&setting);
-    return found;
-}
-
-bool isEarlierGroup(const std::string& path) {
-    for (const Setting& setting : allSettings())
-        for (const std::string& earlier : setting.earlierPaths)
-            if (earlier.compare(0, path.size() + 1, path + ".") == 0) return true;
-    return false;
-}
-
 const Setting* findSetting(const std::string& section, const std::string& key) {
-    const SectionInfo* known = findSection(section);
-    if (!known) return nullptr;
-    for (const Setting& setting : allSettings()) {
-        if (setting.section != known->path) continue;
-        if (setting.name == key) return &setting;
-        for (const std::string& earlier : setting.earlierNames)
-            if (earlier == key) return &setting;
-    }
+    for (const Setting& setting : allSettings())
+        if (setting.section == section && setting.name == key) return &setting;
     return nullptr;
 }
 
diff -ruN work13/src/cfdSolver/SimulationConfigSchema.h work14/src/cfdSolver/SimulationConfigSchema.h
--- work13/src/cfdSolver/SimulationConfigSchema.h	2026-12-10 11:01:00.507642979 -0500
+++ work14/src/cfdSolver/SimulationConfigSchema.h	2026-12-10 11:22:46.167528795 -0500
@@ -4,8 +4,8 @@
  * @brief The table of every setting the JSON file can hold.
  *
  * Alex edits the JSON file and never the C++, so the file is the program's whole user interface. This
- * table is its single source of truth. Each entry carries a setting's long name, the names earlier
- * files gave it, the Fortran variable it replaces, its range, and its documentation. The loader,
+ * table is its single source of truth. Each entry carries a setting's long name, the Fortran
+ * variable it replaces, its range, and its documentation. The loader,
  * the error messages, `--explain`, `--list-settings`, the generated reference manual and the
  * annotated example file all read this table, so none of them can drift from the others or from the
  * defaults in SimulationConfig.
@@ -34,9 +34,8 @@
 
 /// @brief One legal value of a setting that picks from a list.
 struct ChoiceOption {
-    std::string name;                        ///< The value as the documentation writes it.
-    std::vector<std::string> otherSpellings; ///< Spellings earlier files used; still accepted.
-    std::string meaning;                     ///< What choosing it does.
+    std::string name;    ///< The value as the documentation writes it.
+    std::string meaning; ///< What choosing it does.
 };
 
 /// @brief The values a number may take.
@@ -57,8 +56,6 @@
 struct Setting {
     std::string section;                   ///< Dotted path of the section that holds it, such as "gpu.velocity.y".
     std::string name;                      ///< Its long name.
-    std::vector<std::string> earlierNames; ///< Names earlier files gave it in the same section; still accepted.
-    std::vector<std::string> earlierPaths; ///< Full dotted paths earlier files gave it, such as "grid.Nx"; still accepted.
     ValueKind kind = ValueKind::Text;      ///< The JSON type it holds.
     bool isRequired = false;               ///< Whether a file must give it.
     bool mayBeNull = false;                ///< Whether `null` means "not set".
@@ -95,10 +92,9 @@
 
 /// @brief One section of the JSON file: a named group of settings, possibly holding subsections.
 struct SectionInfo {
-    std::string path;                       ///< Dotted path, such as "gpu.velocity.y".
-    std::vector<std::string> earlierPaths;  ///< Paths earlier files used; still accepted.
-    std::string title;                      ///< Heading.
-    std::string description;                ///< What the section is for.
+    std::string path;        ///< Dotted path, such as "gpu.velocity.y".
+    std::string title;       ///< Heading.
+    std::string description; ///< What the section is for.
 };
 
 /// @return Every setting, in the order the documentation presents them.
@@ -107,16 +103,10 @@
 /// @return Every section, parents before their subsections, in the order the documentation presents them.
 const std::vector<SectionInfo>& allSections();
 
-/// @return The settings that an earlier file wrote at this full dotted path, such as "grid.grid_length_x"; empty if none.
-std::vector<const Setting*> findSettingsEarlierWrittenAt(const std::string& path);
-
-/// @return Whether `path` is a group that earlier files used, such as "grid", holding settings that now live elsewhere.
-bool isEarlierGroup(const std::string& path);
-
-/// @return The section with this dotted path or one of its earlier paths, or nullptr.
+/// @return The section with this dotted path, or nullptr.
 const SectionInfo* findSection(const std::string& path);
 
-/// @return The setting that `key` names in `section` (either may be an earlier name), or nullptr.
+/// @return The setting that `key` names in the section with the dotted path `section`, or nullptr.
 const Setting* findSetting(const std::string& section, const std::string& key);
 
 /**
@@ -162,7 +152,7 @@
 /// @return Every setting by section with its summary, for `--list-settings`.
 std::string renderSettingList();
 
-/// @return Every setting whose name, earlier name, Fortran variable or summary contains `word`, in full.
+/// @return Every setting whose name, Fortran variable or summary contains `word`, in full.
 std::string renderSearch(const std::string& word);
 
 /**
diff -ruN work13/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json work14/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json
--- work13/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json	2026-12-10 11:07:07.498298805 -0500
+++ work14/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json	2026-12-10 11:27:31.110436954 -0500
@@ -129,8 +129,8 @@
     // Fortran: None. The original is double precision throughout (its constants are written like
     // 1.85D7) and has no single precision mode.
     // Allowed: one of "double", "single".
-    //   "double" (also "double_precision" "64_bit"): 64-bit numbers, about 16 significant digits. What the original uses everywhere.
-    //   "single" (also "single_precision" "32_bit" "float"): 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
+    //   "double": 64-bit numbers, about 16 significant digits. What the original uses everywhere.
+    //   "single": 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
     "floating_point_precision": "double"
   },
 
@@ -194,8 +194,7 @@
   //
   // The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both
   // walls of an axis its value. A file whose two walls differ has no counterpart in the original to
-  // compare with. A file written for an earlier version may give one value per axis; the program
-  // sets both walls of the axis from it.
+  // compare with.
   "temperature_boundary": {
     // What the temperature does at wall x1, the one at the smallest x.
     // Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -251,8 +250,7 @@
   // and 1 is neumann), which is what the example files show.
   //
   // The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give
-  // both walls of an axis its value. A file written for an earlier version may give one value per
-  // axis; the program sets both walls of the axis from it.
+  // both walls of an axis its value.
   "electric_potential_boundary": {
     // What the electric potential does at wall x1, the one at the smallest x.
     // Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -463,9 +461,9 @@
     // finds out by itself.
     // Fortran: None. The original read only Conv.ddd.
     // Allowed: one of "detect_from_the_file_itself", "this_programs_checkpoint", "original_fortran_conv_ddd".
-    //   "detect_from_the_file_itself" (also "detect"): Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
-    //   "this_programs_checkpoint" (also "cfdc"): The file is checkpoint.cfdc, written by this program. The program stops if it is not.
-    //   "original_fortran_conv_ddd" (also "alex_conv_ddd" "conv_ddd"): The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
+    //   "detect_from_the_file_itself": Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
+    //   "this_programs_checkpoint": The file is checkpoint.cfdc, written by this program. The program stops if it is not.
+    //   "original_fortran_conv_ddd": The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
     "restart_file_format": "detect_from_the_file_itself",
 
     // Resume from a file written for another grid by interpolating it onto this run's grid, as the
@@ -569,9 +567,9 @@
     // split over two GPUs.
     // Fortran: None. The original ran on the CPU.
     // Allowed: one of "automatic", "direct", "copy".
-    //   "automatic" (also "auto"): Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
-    //   "direct" (also "peer_access" "peer_to_peer"): Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
-    //   "copy" (also "copies" "staged"): Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
+    //   "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
+    //   "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
+    //   "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
     "how_gpus_share_fields": "automatic",
 
     // ---- GPU: temperature ----
diff -ruN work13/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json work14/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json
--- work13/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json	2026-12-10 11:07:07.498298805 -0500
+++ work14/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json	2026-12-10 11:27:31.110436954 -0500
@@ -131,8 +131,8 @@
     // Fortran: None. The original is double precision throughout (its constants are written like
     // 1.85D7) and has no single precision mode.
     // Allowed: one of "double", "single".
-    //   "double" (also "double_precision" "64_bit"): 64-bit numbers, about 16 significant digits. What the original uses everywhere.
-    //   "single" (also "single_precision" "32_bit" "float"): 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
+    //   "double": 64-bit numbers, about 16 significant digits. What the original uses everywhere.
+    //   "single": 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
     "floating_point_precision": "double"
   },
 
@@ -196,8 +196,7 @@
   //
   // The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both
   // walls of an axis its value. A file whose two walls differ has no counterpart in the original to
-  // compare with. A file written for an earlier version may give one value per axis; the program
-  // sets both walls of the axis from it.
+  // compare with.
   "temperature_boundary": {
     // What the temperature does at wall x1, the one at the smallest x.
     // Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -253,8 +252,7 @@
   // and 1 is neumann), which is what the example files show.
   //
   // The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give
-  // both walls of an axis its value. A file written for an earlier version may give one value per
-  // axis; the program sets both walls of the axis from it.
+  // both walls of an axis its value.
   "electric_potential_boundary": {
     // What the electric potential does at wall x1, the one at the smallest x.
     // Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -465,9 +463,9 @@
     // finds out by itself.
     // Fortran: None. The original read only Conv.ddd.
     // Allowed: one of "detect_from_the_file_itself", "this_programs_checkpoint", "original_fortran_conv_ddd".
-    //   "detect_from_the_file_itself" (also "detect"): Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
-    //   "this_programs_checkpoint" (also "cfdc"): The file is checkpoint.cfdc, written by this program. The program stops if it is not.
-    //   "original_fortran_conv_ddd" (also "alex_conv_ddd" "conv_ddd"): The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
+    //   "detect_from_the_file_itself": Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
+    //   "this_programs_checkpoint": The file is checkpoint.cfdc, written by this program. The program stops if it is not.
+    //   "original_fortran_conv_ddd": The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
     "restart_file_format": "detect_from_the_file_itself",
 
     // Resume from a file written for another grid by interpolating it onto this run's grid, as the
@@ -571,9 +569,9 @@
     // split over two GPUs.
     // Fortran: None. The original ran on the CPU.
     // Allowed: one of "automatic", "direct", "copy".
-    //   "automatic" (also "auto"): Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
-    //   "direct" (also "peer_access" "peer_to_peer"): Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
-    //   "copy" (also "copies" "staged"): Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
+    //   "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
+    //   "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
+    //   "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
     "how_gpus_share_fields": "automatic",
 
     // ---- GPU: temperature ----
diff -ruN work13/src/cfdSolver/setup/InitialFieldsFile.cpp work14/src/cfdSolver/setup/InitialFieldsFile.cpp
--- work13/src/cfdSolver/setup/InitialFieldsFile.cpp	2026-12-10 11:05:49.508956180 -0500
+++ work14/src/cfdSolver/setup/InitialFieldsFile.cpp	2026-12-10 11:24:33.183460729 -0500
@@ -6,7 +6,6 @@
 
 #include "InitialFieldsFile.h"
 
-#include <algorithm>
 #include <cctype>
 #include <cmath>
 #include <cstdio>
@@ -21,11 +20,11 @@
 
 const std::vector<FieldName>& fieldNames() {
     static const std::vector<FieldName> names = {
-        {Field::TemperatureDeviation, "temperature_deviation", {"tmpr"}, {}},
-        {Field::VelocityX, "x_velocity", {"velocity.x", "vmx"}, {"velocity_x"}},
-        {Field::VelocityY, "y_velocity", {"velocity.y", "vmy"}, {"velocity_y"}},
-        {Field::VelocityZ, "z_velocity", {"velocity.z", "vmz"}, {"velocity_z"}},
-        {Field::Pressure, "pressure", {"prs"}, {}},
+        {Field::TemperatureDeviation, "temperature_deviation", {"tmpr"}},
+        {Field::VelocityX, "x_velocity", {"velocity.x", "vmx"}},
+        {Field::VelocityY, "y_velocity", {"velocity.y", "vmy"}},
+        {Field::VelocityZ, "z_velocity", {"velocity.z", "vmz"}},
+        {Field::Pressure, "pressure", {"prs"}},
     };
     return names;
 }
@@ -52,14 +51,14 @@
     return text;
 }
 
-/// @return Whether `name` is one of `names`.
-bool isOneOf(const std::string& name, const std::vector<std::string>& names) { return std::find(names.begin(), names.end(), name) != names.end(); }
-
-/// @return The field that `word` names in any case of letters: by the name the documentation uses, by one of its aliases or by a name of an earlier version.
+/// @return The field that `word` names in any case of letters, by the name the documentation uses or by one of its aliases.
 std::optional<Field> fieldNamed(const std::string& word) {
     const std::string wanted = lowerCase(word);
-    for (const FieldName& known : fieldNames())
-        if (wanted == known.name || isOneOf(wanted, known.aliases) || isOneOf(wanted, known.earlierNames)) return known.field;
+    for (const FieldName& known : fieldNames()) {
+        if (wanted == known.name) return known.field;
+        for (const std::string& alias : known.aliases)
+            if (wanted == alias) return known.field;
+    }
     return std::nullopt;
 }
 
diff -ruN work13/src/cfdSolver/setup/InitialFieldsFile.h work14/src/cfdSolver/setup/InitialFieldsFile.h
--- work13/src/cfdSolver/setup/InitialFieldsFile.h	2026-12-10 11:05:49.508416225 -0500
+++ work14/src/cfdSolver/setup/InitialFieldsFile.h	2026-12-10 11:24:33.183114458 -0500
@@ -43,10 +43,9 @@
 
 /// @brief How a file names one field.
 struct FieldName {
-    Field field;                           ///< The field.
-    std::string name;                      ///< The name the documentation uses.
-    std::vector<std::string> aliases;      ///< The other names the documentation gives: the original's variable among them.
-    std::vector<std::string> earlierNames; ///< Names that an earlier version documented. A file that uses one is still read; the documentation no longer names it.
+    Field field;                      ///< The field.
+    std::string name;                 ///< The name the documentation uses.
+    std::vector<std::string> aliases; ///< The other names a file may use: the original's variable among them.
 };
 
 /// @return Every field a file can set, with its names, in the order the documentation lists them.
diff -ruN work13/src/cfdSolver/snapshot_test_config.json work14/src/cfdSolver/snapshot_test_config.json
--- work13/src/cfdSolver/snapshot_test_config.json	2026-12-08 18:55:32.000000000 -0500
+++ work14/src/cfdSolver/snapshot_test_config.json	1969-12-31 19:00:00.000000000 -0500
@@ -1,31 +0,0 @@
-{
-  "grid": { "Nx": 20, "Ny": 20, "Nz": 20 },
-  "physics": {
-    "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 18518518.5,
-    "prandtl": 0.054, "hartmann": 1000.0
-  },
-  "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
-  },
-  "diagnostics": { "run_conservation_checks": false },
-  "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
-  "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 0, "use_thomas_algorithm": true },
-    "vz":          { "device": 0, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 0, "use_thomas_algorithm": false }
-  },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "directory": "./snapshot_test_output", "write_serie_and_history": true, "write_field_snapshots": true }
-}
__END_OF_PATCH_A__

cat > "$work/before_dotted_axes.patch" <<'__END_OF_PATCH_B__'
diff -ruN work12/Tests/cfdSolver/GoldenSupport.h work14/Tests/cfdSolver/GoldenSupport.h
--- work12/Tests/cfdSolver/GoldenSupport.h	2026-12-08 18:55:32.000000000 -0500
+++ work14/Tests/cfdSolver/GoldenSupport.h	2026-12-10 11:31:28.918813533 -0500
@@ -7,6 +7,7 @@
  * (plain 3-column tables, 3D Tecplot blocks, and the Conv.out/History.dat
  * iteration report) within numeric tolerance.
  */
+#include "SimulationConfig.h"
 #include "third_party/json.hpp"
 #include <algorithm>
 #include <atomic>
@@ -115,66 +116,63 @@
     return s;
 }
 
-/// @brief Maps a JSON boundary-kind string to Conv.dat's 0/1 (dirichlet/neumann) code.
-inline int boundary(const Json& j, const char* key) {
-    const auto s = j.at(key).get<std::string>();
-    if (s == "dirichlet") return 0;
-    if (s == "neumann") return 1;
-    throw std::runtime_error(std::string("Invalid boundary: ") + key + "=" + s);
+/**
+ * @param walls The kind of every wall.
+ * @param axis The axis, 0 for x, 1 for y and 2 for z.
+ * @return Conv.dat's code for the kind of both walls of the axis: 0 for dirichlet and 1 for neumann. The original has one kind per axis, so the two walls must agree.
+ */
+inline int boundary(const WallBoundaries& walls, size_t axis) {
+    if (walls.low[axis] != walls.high[axis])
+        throw std::runtime_error("Golden comparison requires the same kind on both walls of an axis, as the reference Fortran has one kind per axis");
+    return walls.low[axis] == BoundaryKind::Dirichlet ? 0 : 1;
 }
 
 /**
- * @brief Renders a scenario's JSON config as a full Conv.dat input file.
+ * @brief Renders a scenario's configuration as a full Conv.dat input file.
  *
  * Covers every Conv.dat physics/numerics/BC/averaging input. Only Ncpus
  * comes from the baseline; the supplied Fortran overrides it anyway.
+ * @param config The scenario's configuration, as the program loads it.
+ * @param baseline The Conv.dat of the Fortran project.
+ * @return The text of the Conv.dat.
  */
-inline std::string renderConvDat(const Json& j, const fs::path& baseline) {
+inline std::string renderConvDat(const SimulationConfig& config, const fs::path& baseline) {
     std::ifstream in(baseline);
     if (!in) throw std::runtime_error("Cannot open baseline " + baseline.string());
     std::vector<std::string> base;
     for (std::string s; std::getline(in, s);) base.push_back(s);
     if (base.size() < 27) throw std::runtime_error("Baseline Conv.dat needs at least 27 lines");
-    const auto n = j.value("numerics", Json::object());
-    const auto d = j.value("diagnostics", Json::object());
-    const auto ta = j.value("time_averaging", Json::object());
-    const auto restart = j.value("restart", Json::object());
-    const auto mesh = j.value("mesh", Json::object());
-    const auto output = j.value("output", Json::object());
-    if (restart.contains("read_from_file") && !restart.at("read_from_file").is_null())
-        throw std::runtime_error("Golden comparison requires fresh starts on both engines");
-    if (mesh.value("stretching_factor", 10.0) != 10.0)
-        throw std::runtime_error("Reference Fortran hardcodes mesh stretching_factor=10");
-    if (!output.value("write_serie_and_history", true))
-        throw std::runtime_error("Golden comparison requires Serie.dat and History.dat");
-    if (n.value("print_every", 1000) < 1)
-        throw std::runtime_error("print_every must be positive (negative means restart in Fortran)");
+    if (config.restartFile) throw std::runtime_error("Golden comparison requires fresh starts on both engines");
+    if (config.meshStretchingFactor != 10.0) throw std::runtime_error("Reference Fortran hardcodes a mesh tanh clustering strength of 10");
+    if (!config.writeSerieAndHistory) throw std::runtime_error("Golden comparison requires Serie.dat and History.dat");
+    if (config.printEvery < 1) throw std::runtime_error("print_every_n_steps must be positive (negative means restart in Fortran)");
 
     std::vector<std::string> lines;
     const auto real = [&](double x) { lines.push_back(fortranReal(x)); };
     const auto integer = [&](int x) { lines.push_back(fortranInt(x)); };
     /* cfdSolver has no setting for the Biot number, which nothing in the original uses, so Conv.dat gets the 0 that its shipped file has. */
-    for (const char* k : {"aspect_ratio", "width_ratio", "grashof"}) real(j.at("physics").at(k).get<double>());
+    real(config.aspectRatio);
+    real(config.widthRatio);
+    real(config.grashof);
     real(0.0);
-    for (const char* k : {"prandtl", "hartmann"}) real(j.at("physics").at(k).get<double>());
-    for (const char* k : {"Nx", "Ny", "Nz"}) integer(j.at("grid").at(k).get<int>());
-    real(n.value("eps", 1e-7));
-    real(n.value("eps_convergence", 1e-6));
-    integer(n.value("max_iterations", 9000));
-    real(n.value("time_step", 1e-4));
-    real(n.at("run_duration").get<double>());
-    integer(n.value("print_every", 1000));
-    integer(d.value("run_conservation_checks", false) ? 0 : 1);
+    real(config.prandtl);
+    real(config.hartmann);
+    for (size_t axis = 0; axis < 3; ++axis) integer(config.gridIntervals[axis]);
+    real(1e-7); /* Eps, which cfdSolver has no setting for. */
+    real(config.epsConvergence);
+    integer(config.maxIterations);
+    real(config.timeStep);
+    real(config.runDuration);
+    integer(config.printEvery);
+    integer(config.runConservationChecks ? 0 : 1);
     integer(0);
-    integer(j.at("temperature").value("stationary", false) ? 0 : 1);
-    for (const char* section : {"temperature", "potential"})
-        for (const char* k : {"boundary_x", "boundary_y", "boundary_z"})
-            integer(boundary(j.at(section), k));
+    integer(config.temperatureStationary ? 0 : 1);
+    for (const WallBoundaries* walls : {&config.temperatureBoundaries, &config.potentialBoundaries})
+        for (size_t axis = 0; axis < 3; ++axis) integer(boundary(*walls, axis));
     lines.push_back(base.at(24)); /* Ncpus, not a physical parameter. */
-    integer(ta.value("enabled", false) ? 0 : 1);
-    const auto frequencies = ta.value("fourier_frequencies", std::vector<double>{});
-    integer(static_cast<int>(frequencies.size()));
-    for (double f : frequencies) real(f);
+    integer(config.timeAveragingEnabled ? 0 : 1);
+    integer(static_cast<int>(config.fourierFrequencies.size()));
+    for (double f : config.fourierFrequencies) real(f);
     std::ostringstream out;
     for (const auto& line : lines) out << line << '\n';
     return out.str();
@@ -501,7 +499,7 @@
  *
  * Catches e.g. G15.8/I5 truncation or using a different executable.
  */
-inline Comparison verifyFortranEcho(const fs::path& report, const Json& j) {
+inline Comparison verifyFortranEcho(const fs::path& report, const SimulationConfig& config) {
     Comparison result;
     const auto r = readReport(report);
     const auto check = [&](const char* label, double expected) {
@@ -515,14 +513,13 @@
             compareNumber(result, std::string("Fortran input echo: ") + label, it->second, exact.str(), false, 1e-7);
         }
     };
-    const std::vector<std::pair<const char*, const char*>> physics = {
-        {"Aspect Ratio", "aspect_ratio"}, {"Width Ratio", "width_ratio"}, {"Grashof number", "grashof"},
-        {"Prandtl number", "prandtl"}, {"Hartmann number", "hartmann"}};
-    for (const auto& p : physics) check(p.first, j.at("physics").at(p.second).get<double>());
-    const auto n = j.at("numerics");
-    check("Initial time step", n.value("time_step", 1e-4));
-    check("Time interval", n.at("run_duration").get<double>());
-    check("Print step", n.value("print_every", 1000));
+    const std::vector<std::pair<const char*, double>> physics = {
+        {"Aspect Ratio", config.aspectRatio}, {"Width Ratio", config.widthRatio}, {"Grashof number", config.grashof},
+        {"Prandtl number", config.prandtl}, {"Hartmann number", config.hartmann}};
+    for (const auto& p : physics) check(p.first, p.second);
+    check("Initial time step", config.timeStep);
+    check("Time interval", config.runDuration);
+    check("Print step", config.printEvery);
     return result;
 }
 } // namespace cfd_golden
diff -ruN work12/Tests/cfdSolver/golden_configs/all_3d.cpp.json work14/Tests/cfdSolver/golden_configs/all_3d.cpp.json
--- work12/Tests/cfdSolver/golden_configs/all_3d.cpp.json	2026-12-09 21:05:02.158464038 -0500
+++ work14/Tests/cfdSolver/golden_configs/all_3d.cpp.json	2026-12-10 11:19:43.095014656 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": false
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": false
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/base_example_config.json work14/Tests/cfdSolver/golden_configs/base_example_config.json
--- work12/Tests/cfdSolver/golden_configs/base_example_config.json	2026-12-09 21:05:08.847487603 -0500
+++ work14/Tests/cfdSolver/golden_configs/base_example_config.json	2026-12-10 11:19:43.108864365 -0500
@@ -1,31 +1,88 @@
 {
-  "grid": { "Nx": 100, "Ny": 100, "Nz": 100 },
+  "grid_length": {
+    "x": 100,
+    "y": 100,
+    "z": 100
+  },
   "physics": {
-    "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1.85185185e7,
-    "prandtl": 0.054, "hartmann": 1000.0
+    "aspect_ratio": 1.0,
+    "width_ratio": 1.0,
+    "grashof": 18518518.5,
+    "prandtl": 0.054,
+    "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
-  "diagnostics": { "run_conservation_checks": false },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
+  },
+  "time_averaging": {
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
+      1.17114,
+      3.32
+    ]
+  },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
   },
-  "potential": {
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
+  "output": {
+    "write_serie_dat_and_history_dat": true
   },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
   "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 0, "use_thomas_algorithm": true },
-    "vz":          { "device": 0, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 0, "use_thomas_algorithm": false }
-  },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "write_serie_and_history": true }
+    "temperature": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+    },
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
+    },
+    "pressure": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+    },
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
+    }
+  }
 }
diff -ruN work12/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json work14/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json
--- work12/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json	2026-12-09 21:05:02.158699406 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json	2026-12-10 11:19:43.121008599 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "neumann",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "neumann",
+    "x2": "neumann",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json work14/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json
--- work12/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json	2026-12-09 21:05:02.158857571 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json	2026-12-10 11:19:43.132174591 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "dirichlet",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "dirichlet",
+    "y2": "dirichlet",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json work14/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json
--- work12/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json	2026-12-09 21:05:02.159028125 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json	2026-12-10 11:19:43.143632795 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "dirichlet"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "dirichlet",
+    "z2": "dirichlet"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json work14/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json
--- work12/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json	2026-12-09 21:05:02.159174995 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json	2026-12-10 11:19:43.155635689 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "neumann",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "neumann",
+    "x2": "neumann",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json work14/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json
--- work12/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json	2026-12-09 21:05:02.159322783 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json	2026-12-10 11:19:43.167827101 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "dirichlet",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "dirichlet",
+    "y2": "dirichlet",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json work14/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json
--- work12/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json	2026-12-09 21:05:02.159469001 -0500
+++ work14/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json	2026-12-10 11:19:43.179420145 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "dirichlet"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "dirichlet",
+    "z2": "dirichlet"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/box_ratios.cpp.json work14/Tests/cfdSolver/golden_configs/box_ratios.cpp.json
--- work12/Tests/cfdSolver/golden_configs/box_ratios.cpp.json	2026-12-09 21:05:02.159611187 -0500
+++ work14/Tests/cfdSolver/golden_configs/box_ratios.cpp.json	2026-12-10 11:19:43.190350700 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 2.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json work14/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json
--- work12/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json	2026-12-09 21:05:02.159756878 -0500
+++ work14/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json	2026-12-10 11:19:43.202607198 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,68 +12,78 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true,
+    "write_tecplot_field_snapshots_at_end_of_run": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true,
-    "write_field_snapshots": true
   }
 }
diff -ruN work12/Tests/cfdSolver/golden_configs/gr_high.cpp.json work14/Tests/cfdSolver/golden_configs/gr_high.cpp.json
--- work12/Tests/cfdSolver/golden_configs/gr_high.cpp.json	2026-12-09 21:05:02.159901149 -0500
+++ work14/Tests/cfdSolver/golden_configs/gr_high.cpp.json	2026-12-10 11:19:43.214553100 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/gr_low.cpp.json work14/Tests/cfdSolver/golden_configs/gr_low.cpp.json
--- work12/Tests/cfdSolver/golden_configs/gr_low.cpp.json	2026-12-09 21:05:02.160111923 -0500
+++ work14/Tests/cfdSolver/golden_configs/gr_low.cpp.json	2026-12-10 11:19:43.226330011 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/grid_030.cpp.json work14/Tests/cfdSolver/golden_configs/grid_030.cpp.json
--- work12/Tests/cfdSolver/golden_configs/grid_030.cpp.json	2026-12-09 21:05:02.160298150 -0500
+++ work14/Tests/cfdSolver/golden_configs/grid_030.cpp.json	2026-12-10 11:19:43.237671189 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 30,
-    "Ny": 30,
-    "Nz": 30
+  "grid_length": {
+    "x": 30,
+    "y": 30,
+    "z": 30
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/grid_050.cpp.json work14/Tests/cfdSolver/golden_configs/grid_050.cpp.json
--- work12/Tests/cfdSolver/golden_configs/grid_050.cpp.json	2026-12-09 21:05:02.160464355 -0500
+++ work14/Tests/cfdSolver/golden_configs/grid_050.cpp.json	2026-12-10 11:19:43.249711017 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 50,
-    "Ny": 50,
-    "Nz": 50
+  "grid_length": {
+    "x": 50,
+    "y": 50,
+    "z": 50
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/grid_100.cpp.json work14/Tests/cfdSolver/golden_configs/grid_100.cpp.json
--- work12/Tests/cfdSolver/golden_configs/grid_100.cpp.json	2026-12-09 21:05:02.160609453 -0500
+++ work14/Tests/cfdSolver/golden_configs/grid_100.cpp.json	2026-12-10 11:19:43.262048385 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 100,
-    "Ny": 100,
-    "Nz": 100
+  "grid_length": {
+    "x": 100,
+    "y": 100,
+    "z": 100
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/ha_high.cpp.json work14/Tests/cfdSolver/golden_configs/ha_high.cpp.json
--- work12/Tests/cfdSolver/golden_configs/ha_high.cpp.json	2026-12-09 21:05:02.160757209 -0500
+++ work14/Tests/cfdSolver/golden_configs/ha_high.cpp.json	2026-12-10 11:19:43.282428798 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 2000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/ha_low.cpp.json work14/Tests/cfdSolver/golden_configs/ha_low.cpp.json
--- work12/Tests/cfdSolver/golden_configs/ha_low.cpp.json	2026-12-09 21:05:02.160896296 -0500
+++ work14/Tests/cfdSolver/golden_configs/ha_low.cpp.json	2026-12-10 11:19:43.295179469 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 500.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/non_cubic.cpp.json work14/Tests/cfdSolver/golden_configs/non_cubic.cpp.json
--- work12/Tests/cfdSolver/golden_configs/non_cubic.cpp.json	2026-12-09 21:05:02.161067081 -0500
+++ work14/Tests/cfdSolver/golden_configs/non_cubic.cpp.json	2026-12-10 11:19:43.306241643 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 30,
-    "Ny": 40,
-    "Nz": 50
+  "grid_length": {
+    "x": 30,
+    "y": 40,
+    "z": 50
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json work14/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json
--- work12/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json	2026-12-09 21:05:02.161210964 -0500
+++ work14/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json	2026-12-10 11:19:43.318027600 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json work14/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json
--- work12/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json	2026-12-09 21:05:02.161355804 -0500
+++ work14/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json	2026-12-10 11:19:43.331323370 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,68 +12,78 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true,
+    "write_tecplot_field_snapshots_at_end_of_run": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true,
-    "write_field_snapshots": true
   }
 }
diff -ruN work12/Tests/cfdSolver/golden_configs/pr_high.cpp.json work14/Tests/cfdSolver/golden_configs/pr_high.cpp.json
--- work12/Tests/cfdSolver/golden_configs/pr_high.cpp.json	2026-12-09 21:05:02.161502685 -0500
+++ work14/Tests/cfdSolver/golden_configs/pr_high.cpp.json	2026-12-10 11:19:43.344624875 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/pr_low.cpp.json work14/Tests/cfdSolver/golden_configs/pr_low.cpp.json
--- work12/Tests/cfdSolver/golden_configs/pr_low.cpp.json	2026-12-09 21:05:02.161658474 -0500
+++ work14/Tests/cfdSolver/golden_configs/pr_low.cpp.json	2026-12-10 11:19:43.358143258 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/print_every_100.cpp.json work14/Tests/cfdSolver/golden_configs/print_every_100.cpp.json
--- work12/Tests/cfdSolver/golden_configs/print_every_100.cpp.json	2026-12-09 21:05:02.161837928 -0500
+++ work14/Tests/cfdSolver/golden_configs/print_every_100.cpp.json	2026-12-10 11:19:43.372188443 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 100
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 100
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json work14/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json
--- work12/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json	2026-12-09 21:05:02.162004749 -0500
+++ work14/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json	2026-12-10 11:19:43.386148658 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": true,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": true
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/golden_configs/time_averaging.cpp.json work14/Tests/cfdSolver/golden_configs/time_averaging.cpp.json
--- work12/Tests/cfdSolver/golden_configs/time_averaging.cpp.json	2026-12-09 21:05:02.162161356 -0500
+++ work14/Tests/cfdSolver/golden_configs/time_averaging.cpp.json	2026-12-10 11:19:43.398715845 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 0.0001,
-    "run_duration": 0.1,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 0.0001,
+    "delta_t": 0.1,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": true,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": true,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
 }
diff -ruN work12/Tests/cfdSolver/golden_configs/time_step_half.cpp.json work14/Tests/cfdSolver/golden_configs/time_step_half.cpp.json
--- work12/Tests/cfdSolver/golden_configs/time_step_half.cpp.json	2026-12-09 21:05:02.162299571 -0500
+++ work14/Tests/cfdSolver/golden_configs/time_step_half.cpp.json	2026-12-10 11:19:43.412631143 -0500
@@ -1,8 +1,8 @@
 {
-  "grid": {
-    "Nx": 40,
-    "Ny": 40,
-    "Nz": 40
+  "grid_length": {
+    "x": 40,
+    "y": 40,
+    "z": 40
   },
   "physics": {
     "aspect_ratio": 1.0,
@@ -12,67 +12,77 @@
     "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 1e-06,
-    "max_iterations": 9000,
-    "time_step": 5e-05,
-    "run_duration": 0.05,
-    "print_every": 1000
-  },
-  "diagnostics": {
-    "run_conservation_checks": false
+    "time_step_size": 5e-05,
+    "delta_t": 0.05,
+    "stop_early_when_largest_residual_is_below": 1e-06,
+    "maximum_number_of_time_steps": 9000,
+    "print_every_n_steps": 1000
   },
   "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet",
-    "boundary_y": "neumann",
-    "boundary_z": "neumann"
+    "solve_as_stationary_without_time_derivative": false
+  },
+  "temperature_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "electric_potential_boundary": {
+    "x1": "dirichlet",
+    "x2": "dirichlet",
+    "y1": "neumann",
+    "y2": "neumann",
+    "z1": "neumann",
+    "z2": "neumann"
+  },
+  "mesh": {
+    "tanh_clustering_strength_for_all_axes": 10.0
   },
   "time_averaging": {
-    "enabled": false,
-    "fourier_frequencies": [
+    "accumulate_time_averages_and_fourier_modes": false,
+    "fourier_angular_frequencies": [
       1.17114,
       3.32
     ]
   },
+  "diagnostics": {
+    "print_conservation_checks_to_terminal": false
+  },
+  "restart": {
+    "resume_from_this_restart_file": null,
+    "write_checkpoint_every_this_many_time_steps": 1000
+  },
+  "output": {
+    "write_serie_dat_and_history_dat": true
+  },
   "gpu": {
     "temperature": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vx": {
-      "device": 0,
-      "use_thomas_algorithm": true
-    },
-    "vy": {
-      "device": 0,
-      "use_thomas_algorithm": true
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
-    "vz": {
-      "device": 0,
-      "use_thomas_algorithm": true
+    "velocity": {
+      "x": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "y": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+      "z": {
+        "gpu_index_that_holds_and_solves_this_field": 0,
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
     "pressure": {
-      "device": 0,
-      "use_thomas_algorithm": false
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     },
-    "potential": {
-      "device": 0,
-      "use_thomas_algorithm": false
+    "electric_potential": {
+      "gpu_index_that_holds_and_solves_this_field": 0,
+      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false
     }
-  },
-  "mesh": {
-    "stretching_factor": 10.0
-  },
-  "restart": {
-    "read_from_file": null,
-    "write_checkpoint_every": 1000
-  },
-  "output": {
-    "write_serie_and_history": true
   }
-}
\ No newline at end of file
+}
diff -ruN work12/Tests/cfdSolver/gpu_placement_trial.sh work14/Tests/cfdSolver/gpu_placement_trial.sh
--- work12/Tests/cfdSolver/gpu_placement_trial.sh	2026-12-09 21:23:48.012249517 -0500
+++ work14/Tests/cfdSolver/gpu_placement_trial.sh	2026-12-10 11:02:08.215478461 -0500
@@ -33,8 +33,11 @@
         /^[ \t]*"what_to_do_with_this_file"[ \t]*:/ { sub(/: *"[a-z_]+"/, ": \"measure_speed\"") }
         /^\{[ \t]*$/ && !has_what && !opened { print; print "  \"program\": { \"what_to_do_with_this_file\": \"measure_speed\" },"; opened = 1; next }
         /^[ \t]*"gpu"[ \t]*:/ { in_gpu = 1 }
-        in_gpu && /^[ \t]*"(temperature|velocity_x|velocity_y|velocity_z|pressure|electric_potential)"[ \t]*:[ \t]*\{/ {
-            match($0, /"[a-z_]+"/); field = substr($0, RSTART + 1, RLENGTH - 2)
+        in_gpu && /^[ \t]*"(temperature|velocity|pressure|electric_potential)"[ \t]*:[ \t]*\{/ {
+            match($0, /"[a-z_]+"/); group = substr($0, RSTART + 1, RLENGTH - 2); field = group
+        }
+        in_gpu && group == "velocity" && /^[ \t]*"[xyz]"[ \t]*:[ \t]*\{/ {
+            match($0, /"[xyz]"/); field = "velocity." substr($0, RSTART + 1, 1)
         }
         in_gpu && /^[ \t]*"gpu_index_that_holds_and_solves_this_field"[ \t]*:/ {
             sub(/: *[0-9]+/, ": " (index(on_gpu_0, "," field ",") ? 0 : 1))
@@ -52,7 +55,7 @@
         BEGIN { scale["ms"] = 0.001; scale["s"] = 1; scale["min"] = 60; scale["h"] = 3600; scale["days"] = 86400; printf "%.4g\n", value * scale[unit] }'
 }
 
-THOMAS=(temperature velocity_x velocity_y velocity_z)
+THOMAS=(temperature velocity.x velocity.y velocity.z)
 RESULTS="$WORK/results.txt"
 : > "$RESULTS"
 echo "Timing the twelve placements on a $GRID^3 grid, double precision (about a minute each)..." >&2
@@ -69,7 +72,7 @@
 done
 {
     echo "== gpu placements on a $GRID^3 grid, double precision, seconds per step, fastest first ($(hostname), $(date '+%Y-%m-%d %H:%M'))"
-    echo "   the fields not named hold GPU 1; the default placement is GPU 0: velocity_x,velocity_z,electric_potential"
+    echo "   the fields not named hold GPU 1; the default placement is GPU 0: velocity.x,velocity.z,electric_potential"
     nvidia-smi --query-gpu=index,name --format=csv,noheader | sed 's/^/   GPU /'
     sort -g "$RESULTS"
 } | tee "$LOG"
diff -ruN work12/Tests/cfdSolver/multi_gpu_check.sh work14/Tests/cfdSolver/multi_gpu_check.sh
--- work12/Tests/cfdSolver/multi_gpu_check.sh	2026-12-09 21:23:48.012541676 -0500
+++ work14/Tests/cfdSolver/multi_gpu_check.sh	2026-12-10 11:02:08.215893175 -0500
@@ -162,11 +162,14 @@
         /^[ \t]*"what_to_do_with_this_file"[ \t]*:/ { sub(/: *"[a-z_]+"/, ": \"" what "\"") }
         /^\{[ \t]*$/ && !has_what && !opened { print; print "  \"program\": { \"what_to_do_with_this_file\": \"" what "\" },"; opened = 1; next }
         /^[ \t]*"gpu"[ \t]*:/ { in_gpu = 1 }
-        in_gpu && /^[ \t]*"(temperature|velocity_x|velocity_y|velocity_z|pressure|electric_potential)"[ \t]*:[ \t]*\{/ {
-            match($0, /"[a-z_]+"/); field = substr($0, RSTART + 1, RLENGTH - 2)
+        in_gpu && /^[ \t]*"(temperature|velocity|pressure|electric_potential)"[ \t]*:[ \t]*\{/ {
+            match($0, /"[a-z_]+"/); group = substr($0, RSTART + 1, RLENGTH - 2); field = group
+        }
+        in_gpu && group == "velocity" && /^[ \t]*"[xyz]"[ \t]*:[ \t]*\{/ {
+            match($0, /"[xyz]"/); field = "velocity." substr($0, RSTART + 1, 1)
         }
         in_gpu && /^[ \t]*"gpu_index_that_holds_and_solves_this_field"[ \t]*:/ {
-            on_gpu_1 = placement == "split" && (field == "temperature" || field == "velocity_y" || field == "pressure")
+            on_gpu_1 = placement == "split" && (field == "temperature" || field == "velocity.y" || field == "pressure")
             sub(/: *[0-9]+/, ": " (on_gpu_1 ? 1 : 0))
         }
         { print }' "$BASE_CONFIG" > "$1"
diff -ruN work12/Tests/cfdSolver/test_alex_defaults.cpp work14/Tests/cfdSolver/test_alex_defaults.cpp
--- work12/Tests/cfdSolver/test_alex_defaults.cpp	2026-12-09 21:08:19.155476621 -0500
+++ work14/Tests/cfdSolver/test_alex_defaults.cpp	2026-12-10 11:01:14.317365878 -0500
@@ -300,12 +300,12 @@
 
         {"gpu.temperature.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(1), "the original ran on the CPU", {}, {}},
         {"gpu.temperature.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":46 `Call EVD_Thomas (TmpNew`", {}, {}},
-        {"gpu.velocity_x.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(0), "the original ran on the CPU", {}, {}},
-        {"gpu.velocity_x.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":106 `Call EVD_Thomas (VMxNew`", {}, {}},
-        {"gpu.velocity_y.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(1), "the original ran on the CPU", {}, {}},
-        {"gpu.velocity_y.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":115 `Call EVD_Thomas (VMyNew`", {}, {}},
-        {"gpu.velocity_z.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(0), "the original ran on the CPU", {}, {}},
-        {"gpu.velocity_z.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":124 `Call EVD_Thomas (VMzNew`", {}, {}},
+        {"gpu.velocity.x.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(0), "the original ran on the CPU", {}, {}},
+        {"gpu.velocity.x.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":106 `Call EVD_Thomas (VMxNew`", {}, {}},
+        {"gpu.velocity.y.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(1), "the original ran on the CPU", {}, {}},
+        {"gpu.velocity.y.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":115 `Call EVD_Thomas (VMyNew`", {}, {}},
+        {"gpu.velocity.z.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(0), "the original ran on the CPU", {}, {}},
+        {"gpu.velocity.z.use_thomas_algorithm_instead_of_eigendecomposition_along_y", Kind::DecidedBySource, constant(true), step + ":124 `Call EVD_Thomas (VMzNew`", {}, {}},
         {"program.what_to_do_with_this_file", Kind::NothingLikeItThere, constant("run"), "the original did one thing, which was to run the simulation", {}, {}},
         {"gpu.how_gpus_share_fields", Kind::NothingLikeItThere, constant("automatic"), "the original ran on the CPU", {}, {}},
         {"gpu.pressure.gpu_index_that_holds_and_solves_this_field", Kind::NothingLikeItThere, constant(1), "the original ran on the CPU", {}, {}},
diff -ruN work12/Tests/cfdSolver/test_config.cpp work14/Tests/cfdSolver/test_config.cpp
--- work12/Tests/cfdSolver/test_config.cpp	2026-12-09 21:08:19.155155491 -0500
+++ work14/Tests/cfdSolver/test_config.cpp	2026-12-10 11:28:29.978730047 -0500
@@ -13,6 +13,8 @@
 #include <fstream>
 #include <set>
 #include <string>
+#include <utility>
+#include <vector>
 
 namespace {
 
@@ -31,36 +33,43 @@
     std::string path_;
 };
 
+/// @return The JSON of a section that gives both walls of each axis one kind: `x` for the two walls along x, `y` for those along y and `z` for those along z.
+std::string wallsJson(const std::string& x, const std::string& y, const std::string& z) {
+    const std::vector<std::pair<std::string, std::string>> kinds = {{"x", x}, {"y", y}, {"z", z}};
+    std::string json;
+    for (const auto& [axis, kind] : kinds)
+        for (const char* wall : {"1", "2"}) json += (json.empty() ? "{" : ",") + std::string("\"") + axis + wall + "\":\"" + kind + "\"";
+    return json + "}";
+}
+
 constexpr const char* kRealSettingsJson = R"({
-  "grid": { "Nx": 100, "Ny": 100, "Nz": 100 },
+  "grid_length": { "x": 100, "y": 100, "z": 100 },
   "physics": {
     "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1.85185185e7,
     "prandtl": 0.054, "hartmann": 1000.0
   },
   "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
-  },
-  "diagnostics": { "run_conservation_checks": false },
-  "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "neumann", "boundary_y": "neumann", "boundary_z": "neumann"
+    "stop_early_when_largest_residual_is_below": 0.000001, "maximum_number_of_time_steps": 9000,
+    "time_step_size": 0.0001, "delta_t": 0.1, "print_every_n_steps": 1000
   },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
+  "diagnostics": { "print_conservation_checks_to_terminal": false },
+  "temperature": { "solve_as_stationary_without_time_derivative": false },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "time_averaging": { "accumulate_time_averages_and_fourier_modes": false, "fourier_angular_frequencies": [1.17114, 3.32] },
   "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 1, "use_thomas_algorithm": true },
-    "vz":          { "device": 1, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 1, "use_thomas_algorithm": false }
+    "temperature": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
+    "velocity": {
+      "x": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
+      "y": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
+      "z": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true }
+    },
+    "pressure": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false },
+    "electric_potential": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false }
   },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "write_serie_and_history": true }
+  "mesh": { "tanh_clustering_strength_for_all_axes": 10.0 },
+  "restart": { "resume_from_this_restart_file": null, "write_checkpoint_every_this_many_time_steps": 1000 },
+  "output": { "write_serie_dat_and_history_dat": true }
 })";
 
 } // namespace
@@ -120,9 +129,9 @@
 TEST(SimulationConfigTest, MissingRequiredSectionThrowsClearError) {
     TempJsonFile file("test_missing_grid.json",
         R"({"physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
-        R"("temperature":{"boundary_x":"dirichlet","boundary_y":"dirichlet","boundary_z":"dirichlet"},)"
-        R"("potential":{"boundary_x":"neumann","boundary_y":"neumann","boundary_z":"neumann"},)"
-        R"("numerics":{"run_duration":0.1}})");
+        R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
+        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "," +
+        R"("numerics":{"delta_t":0.1}})");
 
     try {
         SimulationConfig::loadFromFile(file.path());
@@ -134,11 +143,11 @@
 
 TEST(SimulationConfigTest, BadBoundaryKindThrowsClearError) {
     TempJsonFile file("test_bad_bc.json",
-        R"({"grid":{"Nx":10,"Ny":10,"Nz":10},)"
+        R"({"grid_length":{"x":10,"y":10,"z":10},)"
         R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
-        R"("numerics":{"run_duration":0.1},)"
-        R"("temperature":{"boundary_x":"neuman","boundary_y":"dirichlet","boundary_z":"dirichlet"},)"
-        R"("potential":{"boundary_x":"neumann","boundary_y":"neumann","boundary_z":"neumann"}})");
+        R"("numerics":{"delta_t":0.1},)"
+        R"("temperature_boundary":)" + wallsJson("neuman", "dirichlet", "dirichlet") + "," +
+        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");
 
     try {
         SimulationConfig::loadFromFile(file.path());
@@ -151,11 +160,11 @@
 
 TEST(SimulationConfigTest, DefaultsApplyForMinimalConfig) {
     TempJsonFile file("test_minimal.json",
-        R"({"grid":{"Nx":20,"Ny":20,"Nz":20},)"
+        R"({"grid_length":{"x":20,"y":20,"z":20},)"
         R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1e7,"prandtl":0.054,"hartmann":1000},)"
-        R"("numerics":{"run_duration":0.05},)"
-        R"("temperature":{"boundary_x":"dirichlet","boundary_y":"dirichlet","boundary_z":"dirichlet"},)"
-        R"("potential":{"boundary_x":"neumann","boundary_y":"neumann","boundary_z":"neumann"}})");
+        R"("numerics":{"delta_t":0.05},)"
+        R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
+        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");
 
     SimulationConfig minimal = SimulationConfig::loadFromFile(file.path());
 
diff -ruN work12/Tests/cfdSolver/test_config_restart.cpp work14/Tests/cfdSolver/test_config_restart.cpp
--- work12/Tests/cfdSolver/test_config_restart.cpp	2026-12-08 18:55:32.000000000 -0500
+++ work14/Tests/cfdSolver/test_config_restart.cpp	2026-12-10 11:28:55.597221193 -0500
@@ -1,7 +1,7 @@
 /**
  * @file test_config_restart.cpp
- * @brief GoogleTest suite for the restart section of the configuration: the defaults, every setting by its long name and by the
- * names older files used, the spellings of the file formats, and the combinations that the configuration refuses.
+ * @brief GoogleTest suite for the restart section of the configuration: the defaults, every setting by its long name, the names of the
+ * file formats, and the combinations that the configuration refuses.
  *
  * The configurations are written as JSON text and loaded as a person's file would be, so these tests
  * go through the table that documents the settings as well as through the loader.
@@ -15,12 +15,12 @@
 /// @return A configuration with only what is required, with `restartSection` as the text of the restart section (or empty for none).
 std::string configWith(const std::string& restartSection) {
     return std::string(R"({
-  "grid": { "grid_length_x": 8, "grid_length_y": 8, "grid_length_z": 8 },
+  "grid_length": { "x": 8, "y": 8, "z": 8 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 0.01 },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })") +
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })") +
            (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
 }
 
@@ -69,28 +69,13 @@
     EXPECT_FALSE(config.alsoWriteConvDdd) << "the default is on, so a file that says false must be what turns it off";
 }
 
-TEST(RestartConfigTest, TheNamesOlderFilesUsedStillWork) {
-    const SimulationConfig config = load(R"({
-      "read_from_file": "old.cfdc",
-      "interpolate_restart_onto_this_grid": true,
-      "write_checkpoint_every": 40,
-      "also_write_conv_ddd": false })");
-    ASSERT_TRUE(config.restartFile.has_value());
-    EXPECT_EQ(*config.restartFile, "old.cfdc");
-    EXPECT_TRUE(config.interpolateRestartOntoThisGrid);
-    EXPECT_EQ(config.checkpointEvery, 40);
-    EXPECT_FALSE(config.alsoWriteConvDdd) << "the default is on, so the old name must be what turns it off";
-}
-
-TEST(RestartConfigTest, EachSpellingOfEachFileFormatIsAccepted) {
-    const std::pair<const char*, RestartFormat> spellings[] = {
-        {"detect_from_the_file_itself", RestartFormat::DetectFromFile}, {"detect", RestartFormat::DetectFromFile},
-        {"this_programs_checkpoint", RestartFormat::Cfdc},              {"cfdc", RestartFormat::Cfdc},
-        {"original_fortran_conv_ddd", RestartFormat::AlexConvDdd},      {"alex_conv_ddd", RestartFormat::AlexConvDdd},
-        {"conv_ddd", RestartFormat::AlexConvDdd}};
-    for (const auto& [spelling, expected] : spellings) {
-        const SimulationConfig config = load(std::string(R"({ "resume_from_this_restart_file": "f", "restart_file_format": ")") + spelling + "\" }");
-        EXPECT_EQ(config.restartFormat, expected) << spelling;
+TEST(RestartConfigTest, EachFileFormatIsAcceptedByItsName) {
+    const std::pair<const char*, RestartFormat> names[] = {{"detect_from_the_file_itself", RestartFormat::DetectFromFile},
+                                                           {"this_programs_checkpoint", RestartFormat::Cfdc},
+                                                           {"original_fortran_conv_ddd", RestartFormat::AlexConvDdd}};
+    for (const auto& [name, expected] : names) {
+        const SimulationConfig config = load(std::string(R"({ "resume_from_this_restart_file": "f", "restart_file_format": ")") + name + "\" }");
+        EXPECT_EQ(config.restartFormat, expected) << name;
     }
 }
 
@@ -110,10 +95,10 @@
     const std::string interpolate = problemsOf(R"({ "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
     EXPECT_TRUE(contains(interpolate, "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")) << interpolate;
 
-    const std::string format = problemsOf(R"({ "restart_file_format": "cfdc" })");
+    const std::string format = problemsOf(R"({ "restart_file_format": "this_programs_checkpoint" })");
     EXPECT_TRUE(contains(format, "restart.restart_file_format")) << format;
 
-    const std::string all = problemsOf(R"({ "reset_clock_to_zero_after_reading": true, "restart_file_format": "cfdc",
+    const std::string all = problemsOf(R"({ "reset_clock_to_zero_after_reading": true, "restart_file_format": "this_programs_checkpoint",
                                            "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
     EXPECT_TRUE(contains(all, "3 problems")) << all;
 }
@@ -125,7 +110,7 @@
 }
 
 TEST(RestartConfigTest, ARestartFileMayBeNamedWithAnyOfTheOptionsTogether) {
-    const SimulationConfig config = load(R"({ "resume_from_this_restart_file": "x.ddd", "restart_file_format": "conv_ddd",
+    const SimulationConfig config = load(R"({ "resume_from_this_restart_file": "x.ddd", "restart_file_format": "original_fortran_conv_ddd",
         "reset_clock_to_zero_after_reading": true, "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
     EXPECT_TRUE(config.restartFile.has_value());
     EXPECT_TRUE(config.restartResetClock);
diff -ruN work12/Tests/cfdSolver/test_config_schema.cpp work14/Tests/cfdSolver/test_config_schema.cpp
--- work12/Tests/cfdSolver/test_config_schema.cpp	2026-12-09 21:11:20.626917587 -0500
+++ work14/Tests/cfdSolver/test_config_schema.cpp	2026-12-10 11:38:29.327938182 -0500
@@ -142,30 +142,6 @@
     return document;
 }
 
-/// @return `document` with the section at the dotted path `from` moved to the dotted path `to`.
-json withSectionMoved(json document, const std::string& from, const std::string& to) {
-    const auto parentOf = [&document](const std::string& path, bool create) -> json* {
-        json* node = &document;
-        std::stringstream parts(path);
-        std::string part, next;
-        std::getline(parts, part, '.');
-        while (std::getline(parts, next, '.')) {
-            if (!create && !node->contains(part)) return nullptr;
-            node = &(*node)[part];
-            part = next;
-        }
-        return node;
-    };
-    const auto lastPart = [](const std::string& path) { return path.substr(path.find_last_of('.') == std::string::npos ? 0 : path.find_last_of('.') + 1); };
-    json* source = parentOf(from, false);
-    EXPECT_NE(source, nullptr) << from;
-    if (!source) return document;
-    const json moved = (*source)[lastPart(from)];
-    source->erase(lastPart(from));
-    (*parentOf(to, true))[lastPart(to)] = moved;
-    return document;
-}
-
 /// @return A value for the setting that is legal and differs from `current`. A list's numbers lie between 0 and 1, which is inside the cavity of every document here, because the lists of extra history probe positions must.
 json alternativeValue(const Setting& setting, const json& current) {
     switch (setting.kind) {
@@ -307,28 +283,16 @@
             << "names are lower case words joined by underscores";
         EXPECT_TRUE(setting.name[0] >= 'a' && setting.name[0] <= 'z');
         EXPECT_TRUE(seen.insert(setting.path()).second) << "two settings share this path";
-        for (const std::string& earlier : setting.earlierNames) {
-            EXPECT_TRUE(seen.insert(setting.section + "." + earlier).second) << "earlier name " << earlier << " is also in use";
-        }
     }
 }
 
-TEST(ConfigSchemaTest, EverySettingCanBeFoundByItsNameAndByEachEarlierName) {
+TEST(ConfigSchemaTest, EverySettingAndEverySectionCanBeFoundByItsName) {
     for (const Setting& setting : config_schema::allSettings()) {
         EXPECT_EQ(config_schema::findSetting(setting.section, setting.name), &setting) << setting.path();
-        for (const std::string& earlier : setting.earlierNames) {
-            EXPECT_EQ(config_schema::findSetting(setting.section, earlier), &setting) << setting.path() << " as " << earlier;
-        }
-        const config_schema::SectionInfo* section = config_schema::findSection(setting.section);
-        ASSERT_NE(section, nullptr);
-        for (const std::string& earlierSection : section->earlierPaths)
-            EXPECT_EQ(config_schema::findSetting(earlierSection, setting.name), &setting) << setting.path() << " under " << earlierSection;
-    }
-    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
-        EXPECT_EQ(config_schema::findSection(section.path), &section) << section.path;
-        for (const std::string& earlier : section.earlierPaths) EXPECT_EQ(config_schema::findSection(earlier), &section) << earlier;
+        EXPECT_NE(config_schema::findSection(setting.section), nullptr) << setting.path();
     }
-    EXPECT_EQ(config_schema::findSetting("grid", "no_such_setting"), nullptr);
+    for (const config_schema::SectionInfo& section : config_schema::allSections()) EXPECT_EQ(config_schema::findSection(section.path), &section) << section.path;
+    EXPECT_EQ(config_schema::findSetting("grid_length", "no_such_setting"), nullptr);
     EXPECT_EQ(config_schema::findSetting("no_such_section", "grid_size"), nullptr);
     EXPECT_EQ(config_schema::findSection("no_such_section"), nullptr);
 }
@@ -449,47 +413,23 @@
         const config_schema::LoadedConfig loaded = config_schema::loadConfig(with(document, setting.section, setting.name, wanted).dump(), "the test");
         EXPECT_EQ(setting.valueOf(loaded.config), wanted);
         EXPECT_TRUE(loaded.settingsGivenByFile.count(setting.path()));
-        for (const std::string& earlier : setting.earlierNames) {
-            const config_schema::LoadedConfig byEarlierName =
-                config_schema::loadConfig(with(without(document, setting.section, setting.name), setting.section, earlier, wanted).dump(), "the test");
-            EXPECT_EQ(setting.valueOf(byEarlierName.config), wanted) << "earlier name " << earlier;
-            EXPECT_TRUE(byEarlierName.settingsGivenByFile.count(setting.path())) << "the earlier name " << earlier << " is reported under the current one";
-        }
     }
 }
 
-TEST(ConfigSchemaTest, EverySectionIsAlsoReadUnderEachEarlierPath) {
-    const json canonical = documentWithWhatTheSwitchesNeed();
-    const SimulationConfig expected = load(canonical);
-    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
-        for (const std::string& earlier : section.earlierPaths) {
-            SCOPED_TRACE(section.path + " as " + earlier);
-            const SimulationConfig moved = load(withSectionMoved(canonical, section.path, earlier));
-            for (const Setting& setting : config_schema::allSettings())
-                EXPECT_EQ(setting.valueOf(moved), setting.valueOf(expected)) << setting.path();
-        }
-    }
-}
-
-TEST(ConfigSchemaTest, ChoicesAreCaseInsensitiveAndAcceptTheSpellingsEarlierFilesUsed) {
-    bool anySpelling = false;
+TEST(ConfigSchemaTest, ChoicesAreCaseInsensitive) {
     for (const Setting& setting : config_schema::allSettings()) {
         if (setting.kind != ValueKind::Choice) continue;
         for (const config_schema::ChoiceOption& option : setting.choices) {
             SCOPED_TRACE(setting.path() + " = " + option.name);
             std::string upper = option.name;
             std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) { return (char)std::toupper(c); });
-            std::vector<std::string> spellings = {option.name, upper};
-            for (const std::string& other : option.otherSpellings) spellings.push_back(other);
-            anySpelling = anySpelling || !option.otherSpellings.empty();
-            for (const std::string& spelling : spellings) {
+            for (const std::string& spelling : {option.name, upper}) {
                 const config_schema::LoadedConfig loaded =
                     config_schema::loadConfig(with(documentWithWhatTheSwitchesNeed(), setting.section, setting.name, spelling).dump(), "the test");
                 EXPECT_EQ(setting.valueOf(loaded.config), json(option.name)) << "spelled \"" << spelling << "\"";
             }
         }
     }
-    EXPECT_TRUE(anySpelling);
 }
 
 // ------------------------------------------------------------------------------------------------------------------
@@ -646,11 +586,7 @@
             EXPECT_TRUE(printsSentence(printed, setting.details)) << "the whole story is printed, not a part";
             if (!setting.fortranOrigin.empty()) EXPECT_TRUE(printsSentence(printed, "Fortran: " + setting.fortranOrigin));
             if (!setting.cost.empty()) EXPECT_TRUE(printsSentence(printed, "Cost: " + setting.cost));
-            for (const std::string& earlier : setting.earlierNames) EXPECT_TRUE(contains(printed, earlier)) << "the earlier name " << earlier;
-            for (const config_schema::ChoiceOption& option : setting.choices) {
-                EXPECT_TRUE(printsSentence(printed, option.meaning)) << option.name;
-                for (const std::string& other : option.otherSpellings) EXPECT_TRUE(contains(printed, "\"" + other + "\"")) << option.name << " also spelt " << other;
-            }
+            for (const config_schema::ChoiceOption& option : setting.choices) EXPECT_TRUE(printsSentence(printed, option.meaning)) << option.name;
         }
         EXPECT_FALSE(contains(list, "(required)")) << "the list names the settings and says nothing of defaults";
     }
@@ -688,14 +624,12 @@
     EXPECT_TRUE(contains(found, "numerics.print_every_n_steps")) << found;
     EXPECT_EQ(config_schema::renderSearch("IPRINT"), found) << "the search ignores case";
     EXPECT_TRUE(contains(config_schema::renderSearch("Mesh_Intrp"), "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs"));
-    EXPECT_TRUE(contains(config_schema::renderSearch("run_conservation_checks"), "diagnostics.print_conservation_checks_to_terminal"))
-        << "a name an earlier file used finds the setting that now has it";
 }
 
 TEST(ConfigSchemaTest, SearchAlsoReadsTheOneLineSummaries) {
     const std::string found = config_schema::renderSearch("helmholtz");
     EXPECT_TRUE(contains(found, "gpu.temperature.use_thomas_algorithm_instead_of_eigendecomposition_along_y")) << found;
-    EXPECT_TRUE(contains(found, "gpu.velocity_x.use_thomas_algorithm_instead_of_eigendecomposition_along_y")) << found;
+    EXPECT_TRUE(contains(found, "gpu.velocity.x.use_thomas_algorithm_instead_of_eigendecomposition_along_y")) << found;
     EXPECT_FALSE(contains(found, "gpu.pressure.use_thomas")) << "the pressure's equation is a Poisson equation";
 }
 
@@ -726,16 +660,13 @@
 
 /**
  * The original reads ItMax and never compares anything with it, so a run of the original has no step limit. The limit is therefore off
- * unless the file turns it on, and giving the number alone, under its old name or its new one, must not end a run: a file that does
- * that asks for what the original does. Files written for earlier versions of this program, which applied the number whenever it
- * was given, have to say so with the switch.
+ * unless the file turns it on, and giving the number alone must not end a run: a file that does that asks for what the original does.
  */
 TEST(ConfigSchemaTest, TheStepLimitEndsARunOnlyWhenTheFileTurnsItOn) {
     json document = fullDocument();
     document["numerics"].erase("stop_run_when_maximum_number_of_time_steps_is_reached");
-    document["numerics"].erase("maximum_number_of_time_steps");
 
-    document["numerics"]["max_iterations"] = 7;
+    document["numerics"]["maximum_number_of_time_steps"] = 7;
     const SimulationConfig numberAlone = load(document);
     EXPECT_EQ(numberAlone.maxIterations, 7);
     EXPECT_FALSE(numberAlone.enforceMaxIterations) << "the number alone must not end a run, as ItMax does not end the original's";
@@ -942,17 +873,17 @@
     EXPECT_FALSE(contains(problems, "restart")) << "nothing optional is demanded";
 }
 
-TEST(ConfigSchemaTest, TheSameSettingGivenByItsNameAndByAnEarlierNameIsRefused) {
-    json document = fullDocument();
-    document["grid"]["Nx"] = 12;
+/// A section may also be written as one key that holds its dots, which gives the same settings; a setting given both ways is refused.
+TEST(ConfigSchemaTest, ASectionWrittenAsOneKeyWithDotsGivesTheSameSettingsAndASettingGivenBothWaysIsRefused) {
+    json document = without(fullDocument(), "gpu", "velocity");
+    document["gpu.velocity.y"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
+    document["gpu"]["velocity"]["x"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
+    document["gpu"]["velocity"]["z"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
+    EXPECT_EQ(problemsOf(document), "");
+    document["gpu"]["velocity"]["y"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 1}});
     const std::string problems = problemsOf(document);
     EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
-    EXPECT_TRUE(contains(problems, "are the same setting, grid_length.x, given twice.")) << problems;
-}
-
-TEST(ConfigSchemaTest, AnEarlierNameIsAcceptedAndTheProblemNamesTheCurrentOne) {
-    const std::string problems = problemsOf(with(without(fullDocument(), "grid_length", "x"), "grid", "Nx", 1));
-    EXPECT_TRUE(contains(problems, "grid.Nx (now named grid_length.x) must be at least 2, but the file gives 1.")) << problems;
+    EXPECT_TRUE(contains(problems, "gpu.velocity.y.gpu_index_that_holds_and_solves_this_field is given twice.")) << problems;
 }
 
 TEST(ConfigSchemaTest, CommentsAreAllowedAndSoAreNotesWhoseNamesBeginWithAnUnderscore) {
@@ -960,14 +891,14 @@
     noted.insert(noted.find('{') + 1, "\n \"_note_to_myself\": \"this entry is ignored\", /* and so is this comment */");
     EXPECT_NO_THROW(config_schema::loadConfig(noted, "the test"));
     json document = fullDocument();
-    document["grid"]["_why_this_grid"] = "chosen to match the Fortran run";
+    document["grid_length"]["_why_this_grid"] = "chosen to match the Fortran run";
     document["_notes"] = json::object({{"anything", json::array({1, 2, 3})}});
     EXPECT_EQ(problemsOf(document), "");
 }
 
 TEST(ConfigSchemaTest, MalformedJsonAndRepeatedKeysAreReportedAsProblemsOfTheFile) {
     try {
-        config_schema::loadConfig("{ \"grid\": { ", "broken.json");
+        config_schema::loadConfig("{ \"grid_length\": { ", "broken.json");
         FAIL() << "malformed JSON must be refused";
     } catch (const std::runtime_error& error) {
         EXPECT_TRUE(contains(error.what(), "Malformed JSON in broken.json")) << error.what();
@@ -1084,9 +1015,9 @@
 
 TEST(ConfigSchemaTest, TheFloatingPointPrecisionIsDoubleUnlessSingleIsChosen) {
     EXPECT_EQ(load(fullDocument()).precision, Precision::Double);
-    for (const char* spelling : {"single", "single_precision", "32_bit", "float", "SINGLE", "Float"})
+    for (const char* spelling : {"single", "SINGLE", "Single"})
         EXPECT_EQ(load(with(fullDocument(), "numerics", "floating_point_precision", spelling)).precision, Precision::Single) << spelling;
-    for (const char* spelling : {"double", "double_precision", "64_bit", "Double"})
+    for (const char* spelling : {"double", "DOUBLE", "Double"})
         EXPECT_EQ(load(with(fullDocument(), "numerics", "floating_point_precision", spelling)).precision, Precision::Double) << spelling;
 }
 
@@ -1297,39 +1228,6 @@
 
 } // namespace
 
-/// The example file that shipped before the default configurations for one and for two GPUs replaced it, in the names it used.
-const char* const kOldExampleConfig = R"JSON({
-  "grid": { "Nx": 100, "Ny": 100, "Nz": 100 },
-  "physics": {
-    "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1.85185185e7,
-    "prandtl": 0.054, "hartmann": 1000.0
-  },
-  "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
-  },
-  "diagnostics": { "run_conservation_checks": false },
-  "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
-  "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 0, "use_thomas_algorithm": true },
-    "vz":          { "device": 0, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 0, "use_thomas_algorithm": false }
-  },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "write_serie_and_history": true, "write_field_snapshots": false }
-})JSON";
-
 /// Every wall has a setting of its own, so a file can give the two walls of an axis different kinds.
 TEST(ConfigSchemaTest, TheTwoWallsOfAnAxisTakeTheirOwnKinds) {
     json document = fullDocument();
@@ -1348,41 +1246,20 @@
     }
 }
 
-/// A file from before the walls were separate gave one kind per axis, under either of its earlier names; both walls of the axis take it.
-TEST(ConfigSchemaTest, AnEarlierFilesSingleKindPerAxisSetsBothWalls) {
-    for (const char* name : {"boundary_x", "boundary_condition_on_x_walls"}) {
-        json document = fullDocument();
-        document.erase("temperature_boundary");
-        document["temperature_boundary"]["y1"] = "neumann";
-        document["temperature_boundary"]["y2"] = "neumann";
-        document["temperature_boundary"]["z1"] = "neumann";
-        document["temperature_boundary"]["z2"] = "neumann";
-        document["temperature"][name] = "neumann";
-        const config_schema::LoadedConfig loaded = config_schema::loadConfig(document.dump(), "the test");
-        EXPECT_EQ(loaded.config.temperatureBoundaries.low.x, BoundaryKind::Neumann) << name;
-        EXPECT_EQ(loaded.config.temperatureBoundaries.high.x, BoundaryKind::Neumann) << name;
-        EXPECT_TRUE(loaded.settingsGivenByFile.count("temperature_boundary.x1")) << name;
-        EXPECT_TRUE(loaded.settingsGivenByFile.count("temperature_boundary.x2")) << name;
+/// Each velocity component has a GPU section of its own, found under gpu.velocity by the letter of its axis.
+TEST(ConfigSchemaTest, EachVelocityComponentIsPlacedUnderGpuVelocityAndItsAxis) {
+    json document = fullDocument();
+    for (size_t axis = 0; axis < 3; ++axis) {
+        json& component = document["gpu"]["velocity"][std::string(1, "xyz"[axis])];
+        component["gpu_index_that_holds_and_solves_this_field"] = (int)axis + 1;
+        component["use_thomas_algorithm_instead_of_eigendecomposition_along_y"] = axis == 1;
     }
-}
-
-/// Every file written for an earlier version must still load: each earlier path gives the same setting a value, and a section the program no longer has is an earlier group.
-TEST(ConfigSchemaTest, EveryEarlierPathLoadsAsTheSettingItNames) {
-    for (const Setting& setting : config_schema::allSettings()) {
-        for (const std::string& earlier : setting.earlierPaths) {
-            SCOPED_TRACE(setting.path() + " written as " + earlier);
-            const std::vector<const Setting*> sharing = config_schema::findSettingsEarlierWrittenAt(earlier);
-            ASSERT_FALSE(sharing.empty());
-            if (sharing.size() > 1) continue; // a single value for several walls: the test above
-            json document = fullDocument();
-            document[setting.section].erase(setting.name);
-            if (document[setting.section].empty()) document.erase(setting.section);
-            const size_t dot = earlier.find('.');
-            document[earlier.substr(0, dot)][earlier.substr(dot + 1)] = setting.valueOf(config_schema::loadConfig(fullDocument().dump(), "the test").config);
-            const config_schema::LoadedConfig loaded = config_schema::loadConfig(document.dump(), "the test");
-            EXPECT_TRUE(loaded.settingsGivenByFile.count(setting.path()));
-            EXPECT_EQ(setting.valueOf(loaded.config), setting.valueOf(config_schema::loadConfig(fullDocument().dump(), "the test").config));
-        }
+    const config_schema::LoadedConfig loaded = config_schema::loadConfig(document.dump(), "the test");
+    for (size_t axis = 0; axis < 3; ++axis) {
+        SCOPED_TRACE(std::string(1, "xyz"[axis]));
+        EXPECT_EQ(loaded.config.gpuVelocity[axis].device, (int)axis + 1);
+        EXPECT_EQ(loaded.config.gpuVelocity[axis].useThomasAlgorithm, axis == 1);
+        EXPECT_TRUE(loaded.settingsGivenByFile.count(std::string("gpu.velocity.") + "xyz"[axis] + ".gpu_index_that_holds_and_solves_this_field"));
     }
 }
 
@@ -1592,10 +1469,7 @@
             span.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos;
         if (looksLikeALongName) {
             bool exists = false;
-            for (const auto& setting : config_schema::allSettings()) {
-                exists |= setting.name == span;
-                for (const auto& earlier : setting.earlierNames) exists |= earlier == span;
-            }
+            for (const auto& setting : config_schema::allSettings()) exists |= setting.name == span;
             EXPECT_TRUE(exists) << fileName << " names " << span << ", which no setting is called";
             ++found.bareNames;
         }
@@ -1704,38 +1578,6 @@
     EXPECT_GT(marker, after) << "the settings come under the heading of section 5, which is the last";
 }
 
-/**
- * Alex starts from the default configuration for his computer, so rewriting it must not change the case it describes, except where it has been
- * made to follow the Conv.dat that the original ships with. The old example ran on a machine with one GPU, where every field has to be on GPU 0,
- * so it is the file for one GPU that has to mean what it meant; the file for two GPUs differs from it in the GPU of each field and in nothing else.
- *
- * One such change has been made: the electric potential's boundary on both x walls was dirichlet in the old file and is neumann in the
- * Conv.dat, whose EVD_Pot is 1 on every axis. The old file's max_iterations, which earlier versions applied as a step limit, is now
- * only a number that nothing applies unless the switch for the limit is on, as the original's ItMax is; the old file never turned the
- * switch on, because it had none.
- */
-TEST(ShippedConfigFilesTest, TheDefaultConfigFileForOneGpuMeansWhatTheOldExampleMeantExceptWhereItNowFollowsTheOriginalsConvDat) {
-    const config_schema::LoadedConfig before = config_schema::loadConfig(kOldExampleConfig, "the old example_config.json");
-    const std::string fileName = config_schema::exampleFileName(config_schema::ExampleFor::OneGpu);
-    const config_schema::LoadedConfig after = config_schema::loadConfig(wholeFile(shippedExampleFilePath(config_schema::ExampleFor::OneGpu)), fileName);
-    const std::map<std::string, std::pair<json, json>> changedToFollowConvDat = {
-        {"electric_potential_boundary.x1", {json("dirichlet"), json("neumann")}},
-        {"electric_potential_boundary.x2", {json("dirichlet"), json("neumann")}}};
-    for (const Setting& setting : config_schema::allSettings()) {
-        const auto changed = changedToFollowConvDat.find(setting.path());
-        if (changed == changedToFollowConvDat.end()) {
-            EXPECT_EQ(setting.valueOf(after.config), setting.valueOf(before.config)) << setting.path();
-        } else {
-            EXPECT_EQ(setting.valueOf(before.config), changed->second.first) << setting.path() << " in the old example";
-            EXPECT_EQ(setting.valueOf(after.config), changed->second.second) << setting.path() << " in the new example";
-        }
-    }
-    EXPECT_FALSE(before.config.enforceMaxIterations) << "the old example gave the number alone, which no longer ends a run";
-    EXPECT_FALSE(after.config.enforceMaxIterations);
-    EXPECT_EQ(after.config.maxIterations, before.config.maxIterations);
-    EXPECT_EQ(after.config.fieldDevices(), std::set<int>{0}) << "the example would not run on a machine with one GPU";
-}
-
 namespace {
 
 /**
@@ -1804,5 +1646,5 @@
         EXPECT_EQ(setting.exampleValueFor(config_schema::ExampleFor::TwoGpus), defaultValue) << setting.path();
         if (setting.exampleValueFor(config_schema::ExampleFor::OneGpu) != defaultValue) movedToTheFirstGpu.insert(setting.section);
     }
-    EXPECT_EQ(movedToTheFirstGpu, (std::set<std::string>{"gpu.temperature", "gpu.velocity_y", "gpu.pressure"}));
+    EXPECT_EQ(movedToTheFirstGpu, (std::set<std::string>{"gpu.temperature", "gpu.velocity.y", "gpu.pressure"}));
 }
diff -ruN work12/Tests/cfdSolver/test_default_run.cu work14/Tests/cfdSolver/test_default_run.cu
--- work12/Tests/cfdSolver/test_default_run.cu	2026-12-09 21:12:42.295210193 -0500
+++ work14/Tests/cfdSolver/test_default_run.cu	2026-12-10 11:35:12.860103524 -0500
@@ -81,14 +81,14 @@
 std::string fileGivingOnlyWhatConvDatMustGive(const MoreSettings& more) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     return R"({
-  "grid": { "grid_length_x": 6, "grid_length_y": 6, "grid_length_z": 6 },
+  "grid_length": { "x": 6, "y": 6, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0)" + more.numerics + R"( },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })" + outputSectionHolding(more.output) + more.restartSection + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 +
-           R"(, "velocity_z": )" + onDevice0 + R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" + outputSectionHolding(more.output) + more.restartSection + R"(,
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 +
+           R"(, "z": )" + onDevice0 + R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work12/Tests/cfdSolver/test_field_sharing.cu work14/Tests/cfdSolver/test_field_sharing.cu
--- work12/Tests/cfdSolver/test_field_sharing.cu	2026-12-10 09:37:52.151284814 -0500
+++ work14/Tests/cfdSolver/test_field_sharing.cu	2026-12-10 11:35:31.298595669 -0500
@@ -72,11 +72,11 @@
 
 /// @return The text of a file that gives what every file must give, with `more` after it: further entries, each beginning with a comma.
 std::string requiredText(const std::string& more) {
-    const std::string neumann = R"({ "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })";
-    return R"({ "grid": { "grid_length_x": 8, "grid_length_y": 9, "grid_length_z": 10 },
+    const std::string neumann = R"({ "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })";
+    return R"({ "grid_length": { "x": 8, "y": 9, "z": 10 },
         "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
         "numerics": { "delta_t": 0.002, "stop_early_when_largest_residual_is_below": 0 },
-        "temperature": )" + neumann + R"(, "electric_potential": )" + neumann + more + " }";
+        "temperature_boundary": )" + neumann + R"(, "electric_potential_boundary": )" + neumann + more + " }";
 }
 
 /// @return The text with every run of white space replaced by one space, so that a phrase that the report wrapped can be found.
@@ -170,17 +170,15 @@
     EXPECT_TRUE(copiesFields(FieldSharing::Automatic, false));
 }
 
-/// The file names the three ways, and its other spellings, and a file that does not name it shares automatically.
+/// The file names the three ways, and a file that does not name it shares automatically.
 TEST(FieldSharingTest, TheSettingTakesEachWayByNameAndDefaultsToAutomatic) {
     EXPECT_EQ(SimulationConfig{}.fieldSharing, FieldSharing::Automatic);
     const auto sharingOf = [](const std::string& word) {
         return SimulationConfig::loadFromText(requiredText(R"(, "gpu": { "how_gpus_share_fields": ")" + word + R"(" })"), "the test").fieldSharing;
     };
     EXPECT_EQ(sharingOf("automatic"), FieldSharing::Automatic);
-    EXPECT_EQ(sharingOf("auto"), FieldSharing::Automatic);
     EXPECT_EQ(sharingOf("direct"), FieldSharing::Direct);
     EXPECT_EQ(sharingOf("copy"), FieldSharing::Copy);
-    EXPECT_EQ(sharingOf("staged"), FieldSharing::Copy);
     EXPECT_EQ(SimulationConfig::loadFromText(requiredText(""), "the test").fieldSharing, FieldSharing::Automatic);
 }
 
@@ -260,8 +258,8 @@
 
 /// @return The folder of a finished run of a small case that `sharing` says how to run, with every field on GPU 0 if `onOneGpu` and split as by default otherwise.
 std::filesystem::path finishedRun(const TemporaryFolder& folders, const std::string& name, FieldSharing sharing, bool onOneGpu) {
-    SimulationConfig config = SimulationConfig::loadFromText(requiredText(R"(, "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05,
-        "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03, "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 })"), "the test");
+    SimulationConfig config = SimulationConfig::loadFromText(requiredText(R"(, "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+        "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 })"), "the test");
     config.outputDirectory = folders.inside(name).string();
     config.fieldSharing = sharing;
     if (onOneGpu)
diff -ruN work12/Tests/cfdSolver/test_field_snapshots_during_run.cu work14/Tests/cfdSolver/test_field_snapshots_during_run.cu
--- work12/Tests/cfdSolver/test_field_snapshots_during_run.cu	2026-12-09 21:16:39.540914354 -0500
+++ work14/Tests/cfdSolver/test_field_snapshots_during_run.cu	2026-12-10 11:35:47.515936948 -0500
@@ -134,18 +134,18 @@
         restart = R"(, "restart": { "resume_from_this_restart_file": ")" + *settings.restartFile + R"(", "reset_clock_to_zero_after_reading": )" +
                   (settings.resetClock ? "true" : "false") + " }";
     return R"({
-  "grid": { "grid_length_x": )" + std::to_string(settings.intervals[0]) + R"(, "grid_length_y": )" + std::to_string(settings.intervals[1]) +
-           R"(, "grid_length_z": )" + std::to_string(settings.intervals[2]) + R"( },
+  "grid_length": { "x": )" + std::to_string(settings.intervals[0]) + R"(, "y": )" + std::to_string(settings.intervals[1]) +
+           R"(, "z": )" + std::to_string(settings.intervals[2]) + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
   "numerics": { "delta_t": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
   )" + output + restart + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work12/Tests/cfdSolver/test_golden_value.cpp work14/Tests/cfdSolver/test_golden_value.cpp
--- work12/Tests/cfdSolver/test_golden_value.cpp	2026-12-09 21:05:16.541889746 -0500
+++ work14/Tests/cfdSolver/test_golden_value.cpp	2026-12-10 11:32:46.052472507 -0500
@@ -24,12 +24,31 @@
 struct GoldenScenario { std::string name, cppConfigFileName; bool timeAveraging = false; bool writeFieldSnapshots = false; };
 
 /**
- * @brief Finds every golden_configs scenario (*.cpp.json) and records, per
- * scenario, whether its own time_averaging.enabled and
- * output.write_field_snapshots flags are on -- both are written only when
- * their flag is on, so the test body below knows which extra file
- * families to compare without failing on scenarios that legitimately
- * never produce them.
+ * @param path A scenario's configuration file, whose name ends in `suffix`.
+ * @param suffix The end of the name of a scenario's file.
+ * @return The scenario, with whether its own
+ * time_averaging.accumulate_time_averages_and_fourier_modes and
+ * output.write_tecplot_field_snapshots_at_end_of_run settings are on -- both
+ * are written only when their setting is on, so the test body below knows
+ * which extra file families to compare without failing on scenarios that
+ * legitimately never produce them. A file that cannot be loaded gives a
+ * scenario with both off; the test of that scenario loads the file again
+ * and says what is wrong with it.
+ */
+GoldenScenario scenarioOf(const fs::path& path, const std::string& suffix) {
+    const std::string name = path.filename().string();
+    GoldenScenario scenario{name.substr(0, name.size() - suffix.size()), name};
+    try {
+        const SimulationConfig config = SimulationConfig::loadFromFile(path.string());
+        scenario.timeAveraging = config.timeAveragingEnabled;
+        scenario.writeFieldSnapshots = config.writeFieldSnapshots;
+    } catch (const std::exception&) {
+    }
+    return scenario;
+}
+
+/**
+ * @brief Finds every golden_configs scenario (*.cpp.json).
  * @return Every discovered scenario, sorted by name.
  */
 std::vector<GoldenScenario> discoverGoldenScenarios() {
@@ -40,12 +59,8 @@
     for (const auto& entry : fs::directory_iterator(dir)) {
         const auto name = entry.path().filename().string();
         if (entry.is_regular_file() && name.size() > suffix.size() &&
-            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
-            const Json cfg = readJson(entry.path());
-            const bool ta = cfg.value("time_averaging", Json::object()).value("enabled", false);
-            const bool snap = cfg.value("output", Json::object()).value("write_field_snapshots", false);
-            scenarios.push_back({name.substr(0, name.size() - suffix.size()), name, ta, snap});
-        }
+            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
+            scenarios.push_back(scenarioOf(entry.path(), suffix));
     }
     std::sort(scenarios.begin(), scenarios.end(),
         [](const GoldenScenario& a, const GoldenScenario& b) { return a.name < b.name; });
@@ -72,17 +87,19 @@
     SCOPED_TRACE("Scenario " + scenario.name + "; retained inputs, outputs and logs: " + root.string());
     std::cout << "Golden comparison files: " << root << std::endl;
 
-    Json config = readJson(fs::path(CFD_GOLDEN_CONFIG_DIR) / scenario.cppConfigFileName);
+    const fs::path scenarioFile = fs::path(CFD_GOLDEN_CONFIG_DIR) / scenario.cppConfigFileName;
+    const Json config = readJson(scenarioFile);
+    const SimulationConfig settings = SimulationConfig::loadFromFile(scenarioFile.string());
     const auto cppConfig = cppDir / "config.json";
     writeText(cppConfig, config.dump(2) + "\n");
     /* Render and validate ALL inputs before either expensive solver starts. */
-    writeText(fortranDir / "Conv.dat", renderConvDat(config, fortranBaseConvDat()));
+    writeText(fortranDir / "Conv.dat", renderConvDat(settings, fortranBaseConvDat()));
     const auto fortranStart = std::chrono::steady_clock::now();
     ASSERT_EQ(0, runCommand(shellQuote(fs::absolute(fortranExecutable())) + " > " +
         shellQuote(fortranDir / "run.log") + " 2>&1", fortranDir)) << "Fortran failed; inspect run.log";
     const double fortranSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fortranStart).count();
 
-    const auto echo = verifyFortranEcho(fortranDir / "Conv.out", config);
+    const auto echo = verifyFortranEcho(fortranDir / "Conv.out", settings);
     ASSERT_EQ(0u, echo.mismatches) << echo.summary();
 
     const auto cppStart = std::chrono::steady_clock::now();
diff -ruN work12/Tests/cfdSolver/test_gpu_placement.cpp work14/Tests/cfdSolver/test_gpu_placement.cpp
--- work12/Tests/cfdSolver/test_gpu_placement.cpp	2026-12-09 15:15:58.471709373 -0500
+++ work14/Tests/cfdSolver/test_gpu_placement.cpp	2026-12-10 11:01:44.606009102 -0500
@@ -21,10 +21,10 @@
 namespace {
 
 /// @brief The fields of a run, by the name of their section of the file.
-const std::vector<std::string> kFields = {"temperature", "velocity_x", "velocity_y", "velocity_z", "pressure", "electric_potential"};
+const std::vector<std::string> kFields = {"temperature", "velocity.x", "velocity.y", "velocity.z", "pressure", "electric_potential"};
 
 /// @brief The fields that the recommended placement puts on GPU 0; the others go on GPU 1.
-const std::vector<std::string> kRecommendedOnGpuZero = {"velocity_x", "velocity_z", "electric_potential"};
+const std::vector<std::string> kRecommendedOnGpuZero = {"velocity.x", "velocity.z", "electric_potential"};
 
 /// @return Whether `field` is among the fields that the recommended placement puts on GPU 0.
 bool recommendedOnGpuZero(const std::string& field) {
@@ -34,9 +34,9 @@
 /// @return The settings of the field called `field`, so that the placement can be changed through the name of its section.
 FieldGpuConfig& gpuSettingsOf(SimulationConfig& config, const std::string& field) {
     if (field == "temperature") return config.gpuTemperature;
-    if (field == "velocity_x") return config.gpuVelocity.x;
-    if (field == "velocity_y") return config.gpuVelocity.y;
-    if (field == "velocity_z") return config.gpuVelocity.z;
+    if (field == "velocity.x") return config.gpuVelocity.x;
+    if (field == "velocity.y") return config.gpuVelocity.y;
+    if (field == "velocity.z") return config.gpuVelocity.z;
     if (field == "pressure") return config.gpuPressure;
     return config.gpuPotential;
 }
@@ -57,7 +57,7 @@
 /// @return The same run with the split that was the program's default before the recommended placement replaced it: temperature, x velocity and pressure on GPU 0, the rest on GPU 1.
 SimulationConfig previousSplit() {
     SimulationConfig config = programsDefault();
-    for (const std::string& field : kFields) gpuSettingsOf(config, field).device = (field == "temperature" || field == "velocity_x" || field == "pressure") ? 0 : 1;
+    for (const std::string& field : kFields) gpuSettingsOf(config, field).device = (field == "temperature" || field == "velocity.x" || field == "pressure") ? 0 : 1;
     return config;
 }
 
diff -ruN work12/Tests/cfdSolver/test_history_probes.cu work14/Tests/cfdSolver/test_history_probes.cu
--- work12/Tests/cfdSolver/test_history_probes.cu	2026-12-09 21:16:10.693885386 -0500
+++ work14/Tests/cfdSolver/test_history_probes.cu	2026-12-10 11:36:25.621450995 -0500
@@ -99,7 +99,7 @@
     std::string precision;      ///< `single` or `double`.
     double aspectRatio;         ///< physics.aspect_ratio.
     double widthRatio;          ///< physics.width_ratio.
-    std::string historyProbe;   ///< The entries of the history_probe section, each beginning with a comma, or nothing to leave the section out.
+    std::string historyProbe;   ///< Whole sections of the history probe settings, each beginning with a comma, or nothing to give none.
     std::string outputEntries;  ///< Further entries of the output section, each beginning with a comma, or nothing.
     double simulatedTime;       ///< numerics.delta_t, the time the run adds to its clock.
     int gpuOfVelocityZ;         ///< The GPU that holds the z velocity; every other field is on GPU 0.
@@ -119,13 +119,12 @@
     return text + "]";
 }
 
-/// @return The entries of the history_probe section that give the three lists, each beginning with a comma.
+/// @return The section history_probe_extra_positions that gives the three lists, beginning with a comma.
 std::string extraProbes(const ProbeLists& lists) {
-    return ", \"x_positions_of_extra_probes\": " + listText(lists.x) + ", \"y_positions_of_extra_probes\": " + listText(lists.y) +
-           ", \"z_positions_of_extra_probes\": " + listText(lists.z);
+    return ", \"history_probe_extra_positions\": { \"x\": " + listText(lists.x) + ", \"y\": " + listText(lists.y) + ", \"z\": " + listText(lists.z) + " }";
 }
 
-/// @return The settings of a run in double precision on a cavity of unit sides, with no history_probe entry.
+/// @return The settings of a run in double precision on a cavity of unit sides, with no history probe setting.
 RunSettings unitCavity(double simulatedTime) { return {"double", 1.0, 1.0, "", "", simulatedTime, 0}; }
 
 /// @return The settings of a run on a cavity of unit sides that gives `lists` and nothing else about the probes.
@@ -139,22 +138,21 @@
 std::string configText(const RunSettings& settings) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     const std::string velocityZDevice = R"({ "gpu_index_that_holds_and_solves_this_field": )" + std::to_string(settings.gpuOfVelocityZ) + " }";
-    const std::string probeSection = settings.historyProbe.empty() ? "" : ",\n  \"history_probe\": { " + settings.historyProbe.substr(1) + " }";
     return R"({
-  "grid": { "grid_length_x": )" + std::to_string(kIntervals[0]) + R"(, "grid_length_y": )" + std::to_string(kIntervals[1]) +
-           R"(, "grid_length_z": )" + std::to_string(kIntervals[2]) + R"( },
+  "grid_length": { "x": )" + std::to_string(kIntervals[0]) + R"(, "y": )" + std::to_string(kIntervals[1]) +
+           R"(, "z": )" + std::to_string(kIntervals[2]) + R"( },
   "physics": { "aspect_ratio": )" + exactText(settings.aspectRatio) + R"(, "width_ratio": )" + exactText(settings.widthRatio) +
            R"(, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
   "numerics": { "delta_t": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" +
            settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
-  "output": { "write_tecplot_field_snapshots_at_end_of_run": false)" + settings.outputEntries + R"( })" + probeSection + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + velocityZDevice +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
+  "output": { "write_tecplot_field_snapshots_at_end_of_run": false)" + settings.outputEntries + R"( })" + settings.historyProbe + R"(,
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + velocityZDevice +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
@@ -455,13 +453,13 @@
 /// A list must hold numbers, and a number alone is not a list; the messages are the ones every list setting gives.
 TEST(HistoryProbesSettingTest, AListThatIsNotAListOfNumbersIsRefusedByNamingTheSetting) {
     RunSettings text = unitCavity(kSixSteps);
-    text.historyProbe = R"(, "x_positions_of_extra_probes": [0.2, "middle"])";
+    text.historyProbe = R"(, "history_probe_extra_positions": { "x": [0.2, "middle"] })";
     const std::string notNumbers = problemsOf(text);
-    EXPECT_TRUE(contains(notNumbers, "(now named history_probe_extra_positions.x) must hold only numbers, but entry 2 is")) << notNumbers;
+    EXPECT_TRUE(contains(notNumbers, "history_probe_extra_positions.x must hold only numbers, but entry 2 is")) << notNumbers;
     RunSettings alone = unitCavity(kSixSteps);
-    alone.historyProbe = R"(, "z_positions_of_extra_probes": 0.3)";
+    alone.historyProbe = R"(, "history_probe_extra_positions": { "z": 0.3 })";
     const std::string notAList = problemsOf(alone);
-    EXPECT_TRUE(contains(notAList, "(now named history_probe_extra_positions.z) must be a list of numbers")) << notAList;
+    EXPECT_TRUE(contains(notAList, "history_probe_extra_positions.z must be a list of numbers")) << notAList;
 }
 
 /// Every problem of the lists is reported together, as every problem of a file is.
@@ -601,7 +599,7 @@
     if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
     const TemporaryFolder folders;
     RunSettings settings = unitCavity(kSixSteps);
-    settings.historyProbe = R"(, "z_position_of_probe": 1.0)";
+    settings.historyProbe = R"(, "history_probe_position": { "z": 1.0 })";
     const FinishedRun run = runOf(folders, "run", settings);
     expectFileToHoldTheCell<double>(run, "History.dat", XYZ<int>(1, 3, 7), kSameNumber);
 }
diff -ruN work12/Tests/cfdSolver/test_initial_fields_file.cpp work14/Tests/cfdSolver/test_initial_fields_file.cpp
--- work12/Tests/cfdSolver/test_initial_fields_file.cpp	2026-12-08 18:55:32.000000000 -0500
+++ work14/Tests/cfdSolver/test_initial_fields_file.cpp	2026-12-10 11:29:05.469114526 -0500
@@ -154,7 +154,7 @@
     reversed += "# the fields, in the reverse of the usual order\r\n";
     reversed += "PRS " + section("", kCentred, 400).substr(1);
     reversed += "Vmz,\t" + section("", kVelocityZ, 300).substr(1);
-    reversed += "velocity_y   # a comment after a name\r\n" + section("", kVelocityY, 200).substr(1);
+    reversed += "velocity.y   # a comment after a name\r\n" + section("", kVelocityY, 200).substr(1);
     reversed += "X_VELOCITY\r\n" + section("", kVelocityX, 100).substr(1);
     reversed += "Tmpr\n" + section("", kCentred, 0).substr(1);
     const InitialFieldsTestFile file("cfd_initial_fields_reversed.txt", reversed);
@@ -168,10 +168,14 @@
         << "the names are reported in the documentation's order, whatever the order of the file";
 }
 
+/// Every alias names its own field, and this list has a line for each of them.
 TEST(InitialFieldsFileTest, EveryAliasNamesItsOwnField) {
-    const std::vector<std::pair<std::string, Field>> aliases = {{"tmpr", Field::TemperatureDeviation}, {"vmx", Field::VelocityX},  {"velocity_x", Field::VelocityX},
-                                                                {"vmy", Field::VelocityY},             {"velocity_y", Field::VelocityY}, {"vmz", Field::VelocityZ},
-                                                                {"velocity_z", Field::VelocityZ},      {"prs", Field::Pressure}};
+    const std::vector<std::pair<std::string, Field>> aliases = {{"tmpr", Field::TemperatureDeviation}, {"vmx", Field::VelocityX},  {"velocity.x", Field::VelocityX},
+                                                                {"vmy", Field::VelocityY},             {"velocity.y", Field::VelocityY}, {"vmz", Field::VelocityZ},
+                                                                {"velocity.z", Field::VelocityZ},      {"prs", Field::Pressure}};
+    size_t accepted = 0;
+    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) accepted += known.aliases.size();
+    EXPECT_EQ(aliases.size(), accepted) << "an alias that the reader accepts has no line in this test";
     for (const auto& [alias, field] : aliases) {
         SCOPED_TRACE(alias);
         const XYZ<int> extents = initial_fields_file::extentsOf(field, kGrid);
@@ -370,7 +374,7 @@
         names.push_back(known.name);
         for (const std::string& name : names) {
             EXPECT_TRUE(seen.insert(name).second) << name << " names two fields";
-            for (const char c : name) EXPECT_TRUE(std::islower((unsigned char)c) || std::isdigit((unsigned char)c) || c == '_') << name;
+            for (const char c : name) EXPECT_TRUE(std::islower((unsigned char)c) || std::isdigit((unsigned char)c) || c == '_' || c == '.') << name;
         }
     }
 }
@@ -426,12 +430,12 @@
 /// @return A configuration of the 2 x 3 x 4 grid with `initialSection` as the text of its initial_conditions section (empty for none), `restartSection` as that of its restart section (empty for none) and `precision`.
 std::string configWith(const std::string& initialSection, const std::string& restartSection, const std::string& precision) {
     return std::string(R"({
-  "grid": { "grid_length_x": 2, "grid_length_y": 3, "grid_length_z": 4 },
+  "grid_length": { "x": 2, "y": 3, "z": 4 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 0.01, "floating_point_precision": ")") +
            precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })" +
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" +
            (initialSection.empty() ? "" : ",\n  \"initial_conditions\": " + initialSection) + (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
 }
 
diff -ruN work12/Tests/cfdSolver/test_initial_fields_run.cu work14/Tests/cfdSolver/test_initial_fields_run.cu
--- work12/Tests/cfdSolver/test_initial_fields_run.cu	2026-12-09 21:13:34.849697721 -0500
+++ work14/Tests/cfdSolver/test_initial_fields_run.cu	2026-12-10 11:36:44.069201483 -0500
@@ -105,7 +105,7 @@
 /// @brief What a test asks of a run.
 struct RunSettings {
     std::string precision;                       ///< `single` or `double`.
-    Constants constants;                         ///< The constants of the initial_conditions section.
+    Constants constants;                         ///< The constants of the initial_conditions and initial_velocity_everywhere sections.
     std::optional<std::string> initialFieldsFile; ///< The initial fields file, or none.
     std::optional<std::string> restartFile;       ///< The restart file, or none.
 };
@@ -116,21 +116,21 @@
     const std::string cells = std::to_string(kCells);
     const Constants& c = settings.constants;
     std::string initial = R"("initial_conditions": { "initial_temperature_deviation_everywhere": )" + exactText(c.temperature) +
-                          R"(, "initial_x_velocity_everywhere": )" + exactText(c.velocityX) + R"(, "initial_y_velocity_everywhere": )" + exactText(c.velocityY) +
-                          R"(, "initial_z_velocity_everywhere": )" + exactText(c.velocityZ) + R"(, "initial_pressure_everywhere": )" + exactText(c.pressure);
+                          R"(, "initial_pressure_everywhere": )" + exactText(c.pressure);
     if (settings.initialFieldsFile) initial += R"(, "read_initial_fields_from_this_file": ")" + *settings.initialFieldsFile + R"(")";
-    initial += " }";
+    initial += R"( }, "initial_velocity_everywhere": { "x": )" + exactText(c.velocityX) + R"(, "y": )" + exactText(c.velocityY) +
+               R"(, "z": )" + exactText(c.velocityZ) + " }";
     const std::string restart = settings.restartFile ? R"(, "restart": { "resume_from_this_restart_file": ")" + *settings.restartFile + R"(" })" : "";
     return R"({
-  "grid": { "grid_length_x": )" + cells + R"(, "grid_length_y": )" + cells + R"(, "grid_length_z": )" + cells + R"( },
+  "grid_length": { "x": )" + cells + R"(, "y": )" + cells + R"(, "z": )" + cells + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   )" + initial + restart + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work12/Tests/cfdSolver/test_measure_speed.cu work14/Tests/cfdSolver/test_measure_speed.cu
--- work12/Tests/cfdSolver/test_measure_speed.cu	2026-12-09 21:15:33.608427521 -0500
+++ work14/Tests/cfdSolver/test_measure_speed.cu	2026-12-10 11:37:12.060414958 -0500
@@ -133,23 +133,23 @@
 std::string configText(const std::string& precision, const std::string& moreSections) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     return R"({
-  "grid": { "grid_length_x": 4, "grid_length_y": 5, "grid_length_z": 6 },
+  "grid_length": { "x": 4, "y": 5, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( })" + moreSections + R"(
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( })" + moreSections + R"(
 })";
 }
 
 /// @brief The sections that switch on everything that a step does besides the time scheme.
 const char* const kEveryOptionalPartOfAStep =
     R"(, "time_averaging": { "accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114, 3.32] },
-  "history_probe": { "x_positions_of_extra_probes": [0.3, 0.6], "y_positions_of_extra_probes": [0.3, 0.6], "z_positions_of_extra_probes": [0.3, 0.6] },
+  "history_probe_extra_positions": { "x": [0.3, 0.6], "y": [0.3, 0.6], "z": [0.3, 0.6] },
   "diagnostics": { "print_conservation_checks_to_terminal": true, "conservation_check_every_this_many_time_steps": 2 })";
 
 /**
@@ -359,8 +359,8 @@
     if (deviceCount() < 2) GTEST_SKIP() << "fewer than two CUDA devices";
     const TemporaryFolder folders;
     std::string text = configText("double", kEveryOptionalPartOfAStep);
-    const std::string onDevice0 = R"("velocity_z": { "gpu_index_that_holds_and_solves_this_field": 0 })";
-    const std::string onDevice1 = R"("velocity_z": { "gpu_index_that_holds_and_solves_this_field": 1 })";
+    const std::string onDevice0 = R"("z": { "gpu_index_that_holds_and_solves_this_field": 0 })";
+    const std::string onDevice1 = R"("z": { "gpu_index_that_holds_and_solves_this_field": 1 })";
     ASSERT_NE(text.find(onDevice0), std::string::npos);
     text.replace(text.find(onDevice0), onDevice0.size(), onDevice1);
     SimulationConfig config = SimulationConfig::loadFromText(text, "the test");
@@ -409,7 +409,7 @@
 TEST_F(MeasureSpeedFileTest, AFileThatIsNotAcceptedIsAConfigurationErrorAndNothingIsTimed) {
     const TemporaryFolder folders;
     const std::filesystem::path file = folders.inside("bad.json");
-    writeFile(file, sayingToMeasureTheSpeed(R"({ "grid": { "grid_length_x": 4 } })"));
+    writeFile(file, sayingToMeasureTheSpeed(R"({ "grid_length": { "x": 4 } })"));
     const CommandResult result = runFile(file.string(), folders.inside("where_the_run_would_go"));
     EXPECT_EQ(result.status, 1);
     EXPECT_EQ(result.out, "");
diff -ruN work12/Tests/cfdSolver/test_mesh.cpp work14/Tests/cfdSolver/test_mesh.cpp
--- work12/Tests/cfdSolver/test_mesh.cpp	2026-11-26 14:45:14.000000000 -0500
+++ work14/Tests/cfdSolver/test_mesh.cpp	2026-12-10 11:32:49.932208479 -0500
@@ -71,7 +71,7 @@
     const std::vector<int> sizes = {4, 7, 12};
     /* 10.0 is the only value this project's golden-comparison harness ever
        actually uses (GoldenSupport.h's renderConvDat() hard-errors on any
-       other mesh.stretching_factor), but the formula itself is general, so
+       other mesh.tanh_clustering_strength_for_all_axes), but the formula itself is general, so
        this also sweeps two other stretch factors and a near-uniform one. */
     const std::vector<double> stretchFactors = {1.0, 3.0, 10.0};
     /* aspectRatio-like, widthRatio-like, and z's typically-1.0-like scales. */
diff -ruN work12/Tests/cfdSolver/test_residual_measurement.cu work14/Tests/cfdSolver/test_residual_measurement.cu
--- work12/Tests/cfdSolver/test_residual_measurement.cu	2026-12-10 09:42:05.478451909 -0500
+++ work14/Tests/cfdSolver/test_residual_measurement.cu	2026-12-10 11:37:21.242886806 -0500
@@ -140,14 +140,14 @@
 std::string fileStoppingBelow(const std::string& stopBelow) {
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     return R"({
-  "grid": { "grid_length_x": 6, "grid_length_y": 6, "grid_length_z": 6 },
+  "grid_length": { "x": 6, "y": 6, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
   "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": )" + stopBelow + R"(, "print_every_n_steps": 2 },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work12/Tests/cfdSolver/test_resource_estimate.cpp work14/Tests/cfdSolver/test_resource_estimate.cpp
--- work12/Tests/cfdSolver/test_resource_estimate.cpp	2026-12-09 21:08:19.155741446 -0500
+++ work14/Tests/cfdSolver/test_resource_estimate.cpp	2026-12-10 11:01:14.341649805 -0500
@@ -251,7 +251,7 @@
     ASSERT_EQ(estimate.gpus.size(), 1u);
     const GpuUse& gpu = estimate.gpus[0];
     EXPECT_EQ(gpu.device, 0);
-    EXPECT_EQ(gpu.holds, (std::vector<std::string>{"gpu.temperature", "gpu.velocity_x", "gpu.velocity_y", "gpu.velocity_z", "gpu.pressure", "gpu.electric_potential"}));
+    EXPECT_EQ(gpu.holds, (std::vector<std::string>{"gpu.temperature", "gpu.velocity.x", "gpu.velocity.y", "gpu.velocity.z", "gpu.pressure", "gpu.electric_potential"}));
     EXPECT_EQ(gpu.fieldBytes, 1810u * 8u);
     EXPECT_EQ(gpu.solverBytes, 895u * 8u);
     EXPECT_EQ(gpu.meshBytes, 40u * 8u);
@@ -295,8 +295,8 @@
     EXPECT_EQ(estimate.gpus[1].device, 1);
     EXPECT_EQ(estimate.gpus[2].device, 2);
     EXPECT_EQ(gpuRow(estimate, 0).holds, (std::vector<std::string>{"gpu.temperature", "gpu.pressure"}));
-    EXPECT_EQ(gpuRow(estimate, 1).holds, (std::vector<std::string>{"gpu.velocity_x", "gpu.velocity_y"}));
-    EXPECT_EQ(gpuRow(estimate, 2).holds, (std::vector<std::string>{"gpu.velocity_z", "gpu.electric_potential"}));
+    EXPECT_EQ(gpuRow(estimate, 1).holds, (std::vector<std::string>{"gpu.velocity.x", "gpu.velocity.y"}));
+    EXPECT_EQ(gpuRow(estimate, 2).holds, (std::vector<std::string>{"gpu.velocity.z", "gpu.electric_potential"}));
     EXPECT_EQ(gpuRow(estimate, 0).fieldBytes, 6000u);
     EXPECT_EQ(gpuRow(estimate, 0).solverBytes, 2640u);
     EXPECT_EQ(gpuRow(estimate, 0).meshBytes, 320u);
@@ -578,7 +578,7 @@
     const std::string text = render(estimate, oneGpu(kPlentiful));
     EXPECT_TRUE(says(text, "GPU memory, in double precision on a grid of 4 x 4 x 4 intervals:")) << text;
     EXPECT_TRUE(says(text, "GPU 0: 21.4 KiB (fields 14.1 KiB, solver matrices 6.99 KiB, mesh 320 B)")) << text;
-    EXPECT_TRUE(says(text, "holding gpu.temperature, gpu.velocity_x, gpu.velocity_y, gpu.velocity_z, gpu.pressure, gpu.electric_potential.")) << text;
+    EXPECT_TRUE(says(text, "holding gpu.temperature, gpu.velocity.x, gpu.velocity.y, gpu.velocity.z, gpu.pressure, gpu.electric_potential.")) << text;
     EXPECT_TRUE(says(text, "Time steps: at most 1000 (numerics.delta_t 0.1 divided by numerics.time_step_size 0.0001)")) << text;
 }
 
@@ -760,10 +760,10 @@
     EXPECT_EQ(lackingGpusMessage(estimate, 4), "");
 
     EXPECT_EQ(lackingGpusMessage(estimate, 2),
-              "The configuration puts fields on GPU 2 (gpu.velocity_y, gpu.velocity_z), and this computer has 2 GPUs, numbered 0 to 1. "
+              "The configuration puts fields on GPU 2 (gpu.velocity.y, gpu.velocity.z), and this computer has 2 GPUs, numbered 0 to 1. "
               "Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.");
-    EXPECT_TRUE(says(lackingGpusMessage(estimate, 1), "GPU 1 (gpu.velocity_x) and GPU 2 (gpu.velocity_y, gpu.velocity_z), and this computer has 1 GPU, numbered 0."));
-    EXPECT_TRUE(says(lackingGpusMessage(estimate, 0), "GPU 0 (gpu.temperature, gpu.pressure, gpu.electric_potential), GPU 1 (gpu.velocity_x) and GPU 2 (gpu.velocity_y, gpu.velocity_z), "
+    EXPECT_TRUE(says(lackingGpusMessage(estimate, 1), "GPU 1 (gpu.velocity.x) and GPU 2 (gpu.velocity.y, gpu.velocity.z), and this computer has 1 GPU, numbered 0."));
+    EXPECT_TRUE(says(lackingGpusMessage(estimate, 0), "GPU 0 (gpu.temperature, gpu.pressure, gpu.electric_potential), GPU 1 (gpu.velocity.x) and GPU 2 (gpu.velocity.y, gpu.velocity.z), "
                                                     "and this computer has no CUDA GPU."));
     expectSettingNamesToExist(lackingGpusMessage(estimate, 0));
     expectSettingNamesToExist(lackingGpusMessage(estimate, 1));
diff -ruN work12/Tests/cfdSolver/test_resource_estimate_runs.cu work14/Tests/cfdSolver/test_resource_estimate_runs.cu
--- work12/Tests/cfdSolver/test_resource_estimate_runs.cu	2026-12-09 21:17:24.812660422 -0500
+++ work14/Tests/cfdSolver/test_resource_estimate_runs.cu	2026-12-10 11:37:54.483654759 -0500
@@ -116,7 +116,7 @@
     std::string restartEntries;    ///< Entries of the restart section, each beginning with a comma, or nothing.
     std::string outputEntries;     ///< Entries of the output section, separated by commas; a test that adds one begins it with a comma.
     std::string timeAveraging;     ///< The entries of the time_averaging section, without the braces.
-    std::string historyProbe;      ///< The entries of the history_probe section, without the braces; empty for no extra probe.
+    std::string historyProbe;      ///< The entries of the history_probe_extra_positions section, without the braces; empty for no extra probe.
     std::string numericsEntries;   ///< Entries of the numerics section besides the duration, the precision and the printing, each beginning with a comma; they say when the run stops.
     int intervalsX, intervalsY, intervalsZ; ///< The grid.
     std::string gpuOfVelocityZAndPotential; ///< The index of the GPU that holds the z velocity and the potential, as JSON; every other field is on GPU 0.
@@ -127,21 +127,21 @@
     const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
     const std::string onOtherDevice = R"({ "gpu_index_that_holds_and_solves_this_field": )" + options.gpuOfVelocityZAndPotential + " }";
     return R"({
-  "grid": { "grid_length_x": )" + std::to_string(options.intervalsX) + R"(, "grid_length_y": )" + std::to_string(options.intervalsY) + R"(, "grid_length_z": )" +
+  "grid_length": { "x": )" + std::to_string(options.intervalsX) + R"(, "y": )" + std::to_string(options.intervalsY) + R"(, "z": )" +
            std::to_string(options.intervalsZ) + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
   "numerics": { "delta_t": 5.5e-4, "floating_point_precision": ")" + options.precision + R"(", "print_every_n_steps": 2)" + options.numericsEntries + R"( },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
-                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
+  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
   "time_averaging": { )" + options.timeAveraging + R"( },
-  "history_probe": { )" + options.historyProbe + R"( },
+  "history_probe_extra_positions": { )" + options.historyProbe + R"( },
   "restart": { "write_checkpoint_every_this_many_time_steps": 3 )" + options.restartEntries + R"( },
   "output": { )" + options.outputEntries + R"( },
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onOtherDevice +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onOtherDevice + R"( }
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onOtherDevice +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onOtherDevice + R"( }
 })";
 }
 
@@ -152,7 +152,7 @@
             R"("write_tecplot_field_snapshots_at_end_of_run": true, "write_tecplot_field_snapshots_every_this_many_time_steps": 3, "write_steady_state_ddd_at_end_of_run": true, )"
             R"("write_pres_av_dat_pressure_average": true, "write_wall_clock_seconds_to_cpu_dat": true, "print_mesh_tables_to_conv_out": true)",
             R"("accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114, 3.32])",
-            R"("x_positions_of_extra_probes": [0.3, 0.6], "y_positions_of_extra_probes": [0.3, 0.6], "z_positions_of_extra_probes": [0.3, 0.6])",
+            R"("x": [0.3, 0.6], "y": [0.3, 0.6], "z": [0.3, 0.6])",
             R"(, "stop_early_when_largest_residual_is_below": 0)",
             4, 5, 6, "0"};
 }
@@ -694,7 +694,7 @@
     RunOptions options = everythingOff();
     options.gpuOfVelocityZAndPotential = std::to_string(count + 4);
     const SimulationConfig config = configOf(folders.inside("far").string(), options);
-    const std::string expected = "The configuration puts fields on GPU " + std::to_string(count + 4) + " (gpu.velocity_z, gpu.electric_potential), and this computer has " +
+    const std::string expected = "The configuration puts fields on GPU " + std::to_string(count + 4) + " (gpu.velocity.z, gpu.electric_potential), and this computer has " +
                                  whatTheComputerHas(count) + ". Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.";
     EXPECT_EQ(lackingGpusMessage(config), expected);
     EXPECT_EQ(lackingGpusMessage(resource_estimate::estimate(config), count), expected) << "the configuration's message is the estimate's message for the GPUs that CUDA reports";
@@ -785,7 +785,7 @@
     const std::filesystem::path file = folders.inside("bad.json");
     {
         std::ofstream out(file);
-        out << sayingToCheck(R"({ "grid": { "grid_length_x": 4 } })");
+        out << sayingToCheck(R"({ "grid_length": { "x": 4 } })");
     }
     const CommandResult result = runFile(file.string(), folders.inside("where_the_run_would_go"));
     EXPECT_EQ(result.status, 1);
diff -ruN work12/Tests/cfdSolver/test_single_precision.cu work14/Tests/cfdSolver/test_single_precision.cu
--- work12/Tests/cfdSolver/test_single_precision.cu	2026-12-09 21:13:34.849440994 -0500
+++ work14/Tests/cfdSolver/test_single_precision.cu	2026-12-10 11:37:59.846087057 -0500
@@ -296,15 +296,15 @@
     const std::string cells = std::to_string(settings.cells);
     const std::string restart = settings.restartFile.empty() ? "" : R"(, "restart": { "resume_from_this_restart_file": ")" + settings.restartFile + R"(" })";
     return R"({
-  "grid": { "grid_length_x": )" + cells + R"(, "grid_length_y": )" + cells + R"(, "grid_length_z": )" + cells + R"( },
+  "grid_length": { "x": )" + cells + R"(, "y": )" + cells + R"(, "z": )" + cells + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": )" + std::to_string(settings.clusteringStrength) + R"( },
   "numerics": { "delta_t": )" + std::to_string(settings.timeToAdvance) + R"(, "stop_early_when_largest_residual_is_below": 0,
                 "floating_point_precision": ")" + settings.precision + R"(" },
-  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
-  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })" + restart + R"(,
-  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
-           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
+  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
+  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" + restart + R"(,
+  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
+           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
 })";
 }
 
diff -ruN work12/docs/cfdSolver/README_Alex_CFD_ENGINE.md work14/docs/cfdSolver/README_Alex_CFD_ENGINE.md
--- work12/docs/cfdSolver/README_Alex_CFD_ENGINE.md	2026-12-10 09:46:25.494467365 -0500
+++ work14/docs/cfdSolver/README_Alex_CFD_ENGINE.md	2026-12-10 11:27:31.106436954 -0500
@@ -192,8 +192,7 @@
 <!-- Everything below this line is generated by `cfdSolver --reference-manual docs/cfdSolver/README_Alex_CFD_ENGINE.md` from the table of settings in the program. Change the table, not this text. -->
 
 The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting
-marked required has none: the file must give it. Under each setting, "Fortran" says which variable or line of the original program it replaces, and
-"Earlier names" lists the names that earlier files gave it, which are still accepted.
+marked required has none: the file must give it. Under each setting, "Fortran" says which variable or line of the original program it replaces.
 
 ### Contents
 
@@ -218,9 +217,10 @@
 - [Output files](#section-output) (`output`)
 - [GPU placement](#section-gpu) (`gpu`)
 - [GPU: temperature](#section-gpu.temperature) (`gpu.temperature`)
-- [GPU: x velocity](#section-gpu.velocity_x) (`gpu.velocity_x`)
-- [GPU: y velocity](#section-gpu.velocity_y) (`gpu.velocity_y`)
-- [GPU: z velocity](#section-gpu.velocity_z) (`gpu.velocity_z`)
+- [GPU: velocity](#section-gpu.velocity) (`gpu.velocity`)
+- [GPU: x velocity](#section-gpu.velocity.x) (`gpu.velocity.x`)
+- [GPU: y velocity](#section-gpu.velocity.y) (`gpu.velocity.y`)
+- [GPU: z velocity](#section-gpu.velocity.z) (`gpu.velocity.z`)
 - [GPU: pressure](#section-gpu.pressure) (`gpu.pressure`)
 - [GPU: electric potential](#section-gpu.electric_potential) (`gpu.electric_potential`)
 
@@ -301,7 +301,6 @@
 
 - Type: number, greater than 0
 - Default: none, required
-- Earlier names, still accepted: `aspect_ratio_x_length_over_z_height`
 - Fortran: AspRa, Conv.dat
 
 The height of the cavity, along z, is 1 and sets the unit of length; x extends over this many heights. Gravity acts along z.
@@ -312,7 +311,6 @@
 
 - Type: number, greater than 0
 - Default: none, required
-- Earlier names, still accepted: `width_ratio_y_length_over_z_height`
 - Fortran: WidRa, Conv.dat
 
 y extends over this many heights. The magnetic-field strength of the electromagnetic force also scales with it: the force coefficient is g (Hartmann x width ratio)^2, as in the original's EM_forcing.f90.
@@ -323,7 +321,6 @@
 
 - Type: number, greater than 0
 - Default: none, required
-- Earlier names, still accepted: `grashof_number`
 - Fortran: Gr, Conv.dat
 
 It sets the velocity scale. The program works in units where the gravitational scale is g = 1/sqrt(Gr), which the original calls DGr, and every other coefficient (buoyancy, the Helmholtz shifts, the electromagnetic force) follows from it.
@@ -334,7 +331,6 @@
 
 - Type: number, at least 0
 - Default: none, required
-- Earlier names, still accepted: `prandtl_number`
 - Fortran: Prandtl, Conv.dat
 
 It scales the temperature equation, whose diffusion coefficient is Pr/g. When it is exactly 0 the temperature solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.
@@ -345,7 +341,6 @@
 
 - Type: number, at least 0
 - Default: none, required
-- Earlier names, still accepted: `hartmann_number`
 - Fortran: Hartmann, Conv.dat
 
 The electromagnetic force coefficient is g (Hartmann x width ratio)^2, so 0 removes the force.
@@ -373,7 +368,6 @@
 
 - Type: number, greater than 0
 - Default: `0.0001`
-- Earlier names, still accepted: `time_step`
 - Fortran: Htime, Conv.dat
 
 A smaller step is more accurate and needs more steps: a run takes delta_t divided by this many. The time scheme is second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.
@@ -384,7 +378,6 @@
 
 - Type: number, at least 0
 - Default: none, required
-- Earlier names, still accepted: `simulated_time_to_advance_in_this_run, run_duration`
 - Fortran: Time, Conv.dat (the original adds the starting clock Tstart to it in Solution_time_Q2D.f90)
 
 It is an interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is zero or comes from a restart file. Time averages divide by this interval. The run stops earlier if the test of stop_early_when_largest_residual_is_below is met.
@@ -395,7 +388,6 @@
 
 - Type: number, at least 0
 - Default: `1e-06`
-- Earlier names, still accepted: `eps_convergence`
 - Fortran: EpsCnv, Conv.dat
 - Cost: Five reductions over the fields, and the copy of their results to the host, at every step while this is above 0. At 0 they are made only at the steps that print a progress report.
 
@@ -417,10 +409,9 @@
 
 - Type: whole number, at least 1
 - Default: `9000`
-- Earlier names, still accepted: `max_iterations`
 - Fortran: ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)
 
-Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. The original reads and prints it and never compares anything with it, so here too it does nothing until that switch is on. Earlier versions of this program applied it whenever it was given, so a file written for them that relies on the limit must now turn that switch on.
+Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. The original reads and prints it and never compares anything with it, so here too it does nothing until that switch is on.
 
 #### `numerics.stop_run_when_maximum_number_of_time_steps_is_reached`
 
@@ -438,7 +429,6 @@
 
 - Type: whole number, at least 1
 - Default: `1000`
-- Earlier names, still accepted: `print_progress_every_this_many_time_steps, print_every`
 - Fortran: Iprint, Conv.dat (its magnitude)
 
 A report gives the step number, the time step, the clock, the end time and the five residuals RNSx, RNSy, RNSz, RTmpr and RDP, in the format of the original's progress lines. The original's Iprint also carried the restart choice in its sign (negative: read initial values from a file); here that is the separate setting resume_from_this_restart_file. The residuals are measured at the steps that print a report, and at every step while stop_early_when_largest_residual_is_below is above 0.
@@ -451,8 +441,8 @@
 - Default: `"double"`
 - Fortran: None. The original is double precision throughout (its constants are written like 1.85D7) and has no single precision mode.
 - Choices:
-  - "double" (also "double_precision" "64_bit"): 64-bit numbers, about 16 significant digits. What the original uses everywhere.
-  - "single" (also "single_precision" "32_bit" "float"): 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
+  - "double": 64-bit numbers, about 16 significant digits. What the original uses everywhere.
+  - "single": 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
 
 Double is what the original uses everywhere, and every comparison with the original's results assumes it. Single keeps about 7 significant digits instead of about 16. It needs about half the memory for the fields and the solvers, so a larger grid fits on a GPU, and it can be much faster on GPUs that do 64-bit arithmetic slowly, as most graphics cards do. The price is accuracy: rounding errors of about one part in ten million enter every step, so the residuals cannot be expected to fall much below 1e-6, a stop_early_when_largest_residual_is_below threshold near or below that may never be reached, the conservation checks show errors of that size instead of the tiny ones of double precision, and a flow that is sensitive to small disturbances, such as one at a high Grashof number or a long run, can drift away from the double precision result. A mesh with very narrow cells, such as the strong clustering of the original's default settings, can cost more digits than that, because the narrowest cells make the equations for the pressure and the temperature stiffer. Run a case in both precisions on a coarse grid or a short time and compare them before relying on single precision.
 
@@ -496,7 +486,7 @@
 
 Use it to start from a flow that you have made yourself: a chosen disturbance, a field from another program, or the fields of an earlier run that you have edited. Each field that the file sets replaces the constant of that field; a field that the file leaves out starts from its constant. The file cannot be combined with restart.resume_from_this_restart_file, which already holds every field, and the program refuses the combination.
 
-The file has one section for each field it sets. A section begins with the field's name, and the field's values follow, on the same line or the lines after it, one value for each cell inside the walls, separated by spaces, tabs, commas or line ends. The names are temperature_deviation, x_velocity, y_velocity, z_velocity and pressure, in any case of letters; the original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity_x, velocity_y and velocity_z. The sections come in any order, each at most once. A # begins a comment that runs to the end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06.
+The file has one section for each field it sets. A section begins with the field's name, and the field's values follow, on the same line or the lines after it, one value for each cell inside the walls, separated by spaces, tabs, commas or line ends. The names are temperature_deviation, x_velocity, y_velocity, z_velocity and pressure, in any case of letters; the original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity.x, velocity.y and velocity.z. The sections come in any order, each at most once. A # begins a comment that runs to the end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06.
 
 The values run with x fastest, then y, then z, which is the order of the original's arrays, whose first index runs fastest: first the cells along x at the smallest y and z, then the next row along y, then the next plane along z. With Nx, Ny and Nz the grid_length.x, grid_length.y and grid_length.z of this run, the temperature deviation and the pressure have a value at the centre of each of (Nx+1) x (Ny+1) x (Nz+1) cells. A velocity component has one value fewer along its own axis, because it lives on the faces between the cells: the x velocity has Nx x (Ny+1) x (Nz+1) values, the y velocity (Nx+1) x Ny x (Nz+1), and the z velocity (Nx+1) x (Ny+1) x Nz. Number the grid lines along an axis from 0 at the wall where the axis begins, as the file of mesh.read_grid_line_positions_from_this_file does: then the k-th value along an axis, counting from 1, lies at the centre of the cell between grid lines k-1 and k, except for a velocity component along its own axis, whose k-th value lies on grid line k. The mesh tables that Conv.out holds (output.print_mesh_tables_to_conv_out) give the positions. The wall layers of the original's arrays are not in the file; the velocity on the faces at the walls is zero.
 
@@ -563,7 +553,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `stationary`
 - Fortran: Istat, Conv.dat (inverted: Istat = 0 is true here)
 
 The original's Istat is 0 for a stationary temperature and 1 for a time-dependent one. This switch is the other way round: true is stationary.
@@ -575,7 +564,7 @@
 
 "dirichlet" means the temperature deviation is zero on the wall: an isothermal wall held at the conduction profile. "neumann" means the temperature has zero gradient into the wall: an insulated wall. The usual differentially heated cavity has dirichlet on both walls along x, where the walls are held hot and cold, and neumann on the walls along y and z; that is the Conv.dat the original ships with (0, 1, 1, where 0 is dirichlet and 1 is neumann).
 
-The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both walls of an axis its value. A file whose two walls differ has no counterpart in the original to compare with. A file written for an earlier version may give one value per axis, as temperature.boundary_x; the program sets both walls of the axis from it.
+The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both walls of an axis its value. A file whose two walls differ has no counterpart in the original to compare with.
 
 #### `temperature_boundary.x1`
 
@@ -662,7 +651,7 @@
 
 "dirichlet" means the potential is zero on the wall: a perfectly conducting wall. "neumann" means the potential has zero gradient into the wall: an electrically insulating wall. The Conv.dat the original ships with has neumann on all three axes (1, 1, 1, where 0 is dirichlet and 1 is neumann), which is what the example files show.
 
-The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value. A file written for an earlier version may give one value per axis, as electric_potential.boundary_x; the program sets both walls of the axis from it.
+The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value.
 
 #### `electric_potential_boundary.x1`
 
@@ -753,7 +742,6 @@
 
 - Type: number, greater than 0
 - Default: `10.0`
-- Earlier names, still accepted: `stretching_factor`
 - Fortran: delta_x, delta_y, delta_z in MeshStretch.f90 (all 10)
 
 The original places the lines with a tanh law: delta = 10 on every axis in MeshStretch.f90. A larger value crowds more lines against the walls, where the boundary layers are, and leaves the core coarser; a value near 0 approaches uniform spacing. To set one axis differently, use mesh_tanh_clustering_strength_per_axis.
@@ -908,7 +896,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `enabled`
 - Fortran: I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)
 - Cost: Several extra passes over the fields every step, and extra N^3 buffers for the sums.
 
@@ -920,7 +907,6 @@
 
 - Type: list of numbers
 - Default: `[1.17114]`
-- Earlier names, still accepted: `fourier_frequencies`
 - Fortran: N_Fourier and Omega(i), Conv.dat
 
 One cosine and one sine amplitude per entry. The original gives the count as N_Fourier and then lists Omega(1) to Omega(N_Fourier) on the lines after it; here the count is the length of the list. The default is the one frequency that the original's shipped Conv.dat makes it read: its N_Fourier is 1, so it reads Omega1 = 1.17114, and the Omega2 = 3.32 below it is never read. The original can name at most three (its Title array stops at Omega3); this program takes any number, each of which costs two more buffers of the size of the temperature. The list is used only while accumulate_time_averages_and_fourier_modes is on.
@@ -936,7 +922,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `run_conservation_checks`
 - Fortran: Icheck, Conv.dat (inverted: Icheck = 0 is true here); the Check subroutine of check_3D.f90 and the routines it calls (FDdiv, GradPx/y/z, VgrTmp, VgrdVx/y/z)
 - Cost: Each check is a handful of passes over the grid on the GPU that holds the temperature, and the program waits for the answer before going on, so each check also costs one wait for the GPU. No extra memory beyond a few numbers. Use conservation_check_every_this_many_time_steps to check less often.
 
@@ -1074,7 +1059,6 @@
 
 - Type: text in quotes, or null for "not set"
 - Default: `null (not set)`
-- Earlier names, still accepted: `read_from_file`
 - Fortran: A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)
 - Cost: The whole file is read into host memory once and copied to the GPUs: about nine arrays of the file's grid. With interpolation the new grid's five arrays are held as well.
 
@@ -1094,9 +1078,9 @@
 - Default: `"detect_from_the_file_itself"`
 - Fortran: None. The original read only Conv.ddd.
 - Choices:
-  - "detect_from_the_file_itself" (also "detect"): Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
-  - "this_programs_checkpoint" (also "cfdc"): The file is checkpoint.cfdc, written by this program. The program stops if it is not.
-  - "original_fortran_conv_ddd" (also "alex_conv_ddd" "conv_ddd"): The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
+  - "detect_from_the_file_itself": Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
+  - "this_programs_checkpoint": The file is checkpoint.cfdc, written by this program. The program stops if it is not.
+  - "original_fortran_conv_ddd": The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
 
 Leave this at the default unless you want the program to refuse a file of the wrong kind. Naming a kind that the file is not stops the run at the start with a message, before anything is computed. The checkpoint holds the cells inside the walls only; Conv.ddd holds the original's arrays with a layer of wall cells on every side, and this program drops the layers when it reads it and puts them back when it writes it (see also_write_the_original_fortran_conv_ddd_beside_each_checkpoint).
 
@@ -1106,7 +1090,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `interpolate_restart_onto_this_grid`
 - Fortran: The program Mesh_Intrp.f90, which reads BasOld.ddd and writes BasNew.ddd, with the old and new grids typed into fromto.dat
 - Cost: Each cell of the new grid is visited once for each of the five fields, once, at the start: a few seconds for a grid of 10^8 cells. Host memory: the file's arrays and the new grid's five.
 
@@ -1134,7 +1117,6 @@
 
 - Type: whole number, at least 1
 - Default: `1000`
-- Earlier names, still accepted: `write_checkpoint_every`
 - Fortran: Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps
 - Cost: One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.
 
@@ -1146,7 +1128,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `also_write_conv_ddd`
 - Fortran: Outp (outp_3D.f90), which writes Conv.ddd, unit 3, every Iprint steps and at the end
 - Cost: At each checkpoint one more array of the grid at a time is built in host memory and written. The file is about the size of the checkpoint again: a little larger because every array carries its wall layers, and twice as large when this program computes in single precision, because the file is always double precision. For a 100 x 100 x 100 grid that is about 78 MB of disk writing per checkpoint, which is small beside the 1000 steps between checkpoints.
 
@@ -1167,7 +1148,6 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `write_serie_and_history`
 - Fortran: Write (25) and Write (26) in Solution_time_Q2D.f90
 - Cost: Two reductions and two probe reads, then a wait for the GPU, every step.
 
@@ -1212,7 +1192,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `write_field_snapshots`
 - Fortran: The commented `Call Point_Write` lines after label 880 of Solution_time_Q2D.f90
 - Cost: One host copy of every field, and file writing, at the end of the run.
 
@@ -1290,9 +1269,9 @@
 
 Which GPU holds and solves each field, and how. The sections inside it name the fields.
 
-The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds velocity_x, velocity_z and electric_potential, and GPU 1 holds temperature, velocity_y and pressure. Each GPU then solves two fields by the Thomas algorithm and one by eigendecomposition, and the two GPUs need the same memory. default_config_two_gpu_machine.json writes that placement out. On a computer with one GPU every field goes on GPU 0, which default_config_one_gpu_machine.json does.
+The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds velocity.x, velocity.z and electric_potential, and GPU 1 holds temperature, velocity.y and pressure. Each GPU then solves two fields by the Thomas algorithm and one by eigendecomposition, and the two GPUs need the same memory. default_config_two_gpu_machine.json writes that placement out. On a computer with one GPU every field goes on GPU 0, which default_config_one_gpu_machine.json does.
 
-Measured at 448 x 448 x 448 in double precision on one machine, one run of each placement: 2.90 s per step for that placement, 3.20 s for the split the program used before (temperature, velocity_x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one GPU. The split {temperature, velocity_y, electric_potential} against {velocity_x, velocity_z, pressure}, in either order, measured about 4.1 s: avoid it. `bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on yours, and program.what_to_do_with_this_file set to "measure_speed" times any one. A run that fits on one GPU is faster on one GPU at small grids (the split took 1.07 to 1.10 times as long at 100 x 100 x 100): split only a large grid or one that does not fit.
+Measured at 448 x 448 x 448 in double precision on one machine, one run of each placement: 2.90 s per step for that placement, 3.20 s for the split the program used before (temperature, velocity.x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one GPU. The split {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure}, in either order, measured about 4.1 s: avoid it. `bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on yours, and program.what_to_do_with_this_file set to "measure_speed" times any one. A run that fits on one GPU is faster on one GPU at small grids (the split took 1.07 to 1.10 times as long at 100 x 100 x 100): split only a large grid or one that does not fit.
 
 #### `gpu.how_gpus_share_fields`
 
@@ -1302,9 +1281,9 @@
 - Default: `"automatic"`
 - Fortran: None. The original ran on the CPU.
 - Choices:
-  - "automatic" (also "auto"): Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
-  - "direct" (also "peer_access" "peer_to_peer"): Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
-  - "copy" (also "copies" "staged"): Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
+  - "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
+  - "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
+  - "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
 
 Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory: GeForce cards often cannot, and some motherboards' chipsets do not allow it. `nvidia-smi topo -p2p r` shows OK between two GPUs that can and something else, such as CNS (chipset not supported), between two that cannot.
 
@@ -1321,7 +1300,6 @@
 
 - Type: whole number, at least 0
 - Default: `1`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1332,94 +1310,92 @@
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (TmpNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
 
 Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.
 
-<a id="section-gpu.velocity_x"></a>
-### GPU: x velocity (`gpu.velocity_x`)
+<a id="section-gpu.velocity"></a>
+### GPU: velocity (`gpu.velocity`)
+
+Where the three components of the velocity are solved. The sections x, y and z inside it name the components.
+
+<a id="section-gpu.velocity.x"></a>
+### GPU: x velocity (`gpu.velocity.x`)
 
 Where the x component of the velocity is solved.
 
-#### `gpu.velocity_x.gpu_index_that_holds_and_solves_this_field`
+#### `gpu.velocity.x.gpu_index_that_holds_and_solves_this_field`
 
 **The GPU that stores the x velocity and solves its equation, numbered as nvidia-smi numbers them.**
 
 - Type: whole number, at least 0
 - Default: `0`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
 
-#### `gpu.velocity_x.use_thomas_algorithm_instead_of_eigendecomposition_along_y`
+#### `gpu.velocity.x.use_thomas_algorithm_instead_of_eigendecomposition_along_y`
 
 **Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.**
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
 
 Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.
 
-<a id="section-gpu.velocity_y"></a>
-### GPU: y velocity (`gpu.velocity_y`)
+<a id="section-gpu.velocity.y"></a>
+### GPU: y velocity (`gpu.velocity.y`)
 
 Where the y component of the velocity is solved.
 
-#### `gpu.velocity_y.gpu_index_that_holds_and_solves_this_field`
+#### `gpu.velocity.y.gpu_index_that_holds_and_solves_this_field`
 
 **The GPU that stores the y velocity and solves its equation, numbered as nvidia-smi numbers them.**
 
 - Type: whole number, at least 0
 - Default: `1`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
 
-#### `gpu.velocity_y.use_thomas_algorithm_instead_of_eigendecomposition_along_y`
+#### `gpu.velocity.y.use_thomas_algorithm_instead_of_eigendecomposition_along_y`
 
 **Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.**
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
 
 Both ways solve the same equation exactly, so they give the same answer to rounding error. They differ in which axis carries the tridiagonal solve: the original's Thomas routine solves along x and transforms along y and z, and this program, whose arrays lie differently on the GPU, solves along y and transforms along x and z. Thomas is faster; the full eigendecomposition is slower but transforms every axis alike. The pressure and the electric potential are determined only up to a constant, and the Thomas route chooses a different constant than the eigendecomposition route; the velocity and temperature fields do not depend on that constant, but a Pres.dat or Potential.dat file written with the other setting will differ by a uniform offset.
 
-<a id="section-gpu.velocity_z"></a>
-### GPU: z velocity (`gpu.velocity_z`)
+<a id="section-gpu.velocity.z"></a>
+### GPU: z velocity (`gpu.velocity.z`)
 
 Where the z component of the velocity is solved.
 
-#### `gpu.velocity_z.gpu_index_that_holds_and_solves_this_field`
+#### `gpu.velocity.z.gpu_index_that_holds_and_solves_this_field`
 
 **The GPU that stores the z velocity and solves its equation, numbered as nvidia-smi numbers them.**
 
 - Type: whole number, at least 0
 - Default: `0`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
 
-#### `gpu.velocity_z.use_thomas_algorithm_instead_of_eigendecomposition_along_y`
+#### `gpu.velocity.z.use_thomas_algorithm_instead_of_eigendecomposition_along_y`
 
 **Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.**
 
 - Type: true or false
 - Default: `true`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the Thomas routine in the original, so the default here is on.
@@ -1437,7 +1413,6 @@
 
 - Type: whole number, at least 0
 - Default: `1`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1448,7 +1423,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVDmethod (Dprs ...` call in time_step_Q2D.f90, with the `EVD_Thomas (Dprs ...` call beside it commented out
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the full eigendecomposition in the original, so the default here is off.
@@ -1466,7 +1440,6 @@
 
 - Type: whole number, at least 0
 - Default: `0`
-- Earlier names, still accepted: `device`
 - Fortran: None. The original ran on the CPU.
 
 Each field lives wholly on one GPU, and fields on different GPUs are solved at the same time. On a computer with one GPU every field must be on GPU 0, as in default_config_one_gpu_machine.json. The default puts the x velocity, z velocity and electric potential on GPU 0 and the temperature, y velocity and pressure on GPU 1, which measured fastest on two GPUs (see "GPU placement"). A run that asks for a GPU the computer lacks stops with an error before it starts.
@@ -1477,7 +1450,6 @@
 
 - Type: true or false
 - Default: `false`
-- Earlier names, still accepted: `use_thomas_algorithm`
 - Fortran: The `EVDmethod (Potential ...` call in Get_Potential of EM_forcing.f90, with the `EVD_Thomas (Potential ...` call beside it commented out
 
 The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms along only two axes and solves the third as a tridiagonal system with the Thomas algorithm, which saves one of the three transforms. The original solves the temperature and the three velocity components with the Thomas routine and the pressure correction and the electric potential with the full eigendecomposition. This field is solved with the full eigendecomposition in the original, so the default here is off.
diff -ruN work12/src/cfdSolver/ResourceEstimate.cpp work14/src/cfdSolver/ResourceEstimate.cpp
--- work12/src/cfdSolver/ResourceEstimate.cpp	2026-12-09 21:04:19.554928728 -0500
+++ work14/src/cfdSolver/ResourceEstimate.cpp	2026-12-10 11:01:00.508099429 -0500
@@ -62,9 +62,9 @@
 std::vector<Placement> placementsOf(const SimulationConfig& config) {
     const StaggeredGrid grid(config);
     return {{"gpu.temperature", config.gpuTemperature.device, grid.cellCentred(), kBuffersOfATimeDependentField},
-            {"gpu.velocity_x", config.gpuVelocity.x.device, grid.velocity(0), kBuffersOfATimeDependentField},
-            {"gpu.velocity_y", config.gpuVelocity.y.device, grid.velocity(1), kBuffersOfATimeDependentField},
-            {"gpu.velocity_z", config.gpuVelocity.z.device, grid.velocity(2), kBuffersOfATimeDependentField},
+            {"gpu.velocity.x", config.gpuVelocity.x.device, grid.velocity(0), kBuffersOfATimeDependentField},
+            {"gpu.velocity.y", config.gpuVelocity.y.device, grid.velocity(1), kBuffersOfATimeDependentField},
+            {"gpu.velocity.z", config.gpuVelocity.z.device, grid.velocity(2), kBuffersOfATimeDependentField},
             {"gpu.pressure", config.gpuPressure.device, grid.cellCentred(), kBuffersOfASolvedField + 1},
             {"gpu.electric_potential", config.gpuPotential.device, grid.potential(), kBuffersOfASolvedField}};
 }
diff -ruN work12/src/cfdSolver/SimulationConfig.h work14/src/cfdSolver/SimulationConfig.h
--- work12/src/cfdSolver/SimulationConfig.h	2026-12-10 09:38:40.118381818 -0500
+++ work14/src/cfdSolver/SimulationConfig.h	2026-12-10 11:42:07.637421771 -0500
@@ -15,8 +15,8 @@
  * beside the line of the original's source that decides it.
  *
  * The JSON file is the only interface the person who runs the solver has to it, so every setting
- * lives in one table (SimulationConfigSchema.h) that carries its long name, the names older files
- * used, the original's variable, its range and its documentation. The loader, the error messages,
+ * lives in one table (SimulationConfigSchema.h) that carries its name, the original's variable,
+ * its range and its documentation. The loader, the error messages,
  * the generated reference manual and the annotated example file all come from that table.
  */
 
@@ -133,7 +133,7 @@
     std::vector<double> fourierFrequencies{1.17114};
 
     /// Where each field lives and how it is solved. The placement is the one measured fastest on two GPUs, and the one that gives them the same memory:
-    /// velocity_x, velocity_z and electric_potential on GPU 0; temperature, velocity_y and pressure on GPU 1. A run on one GPU puts every field on GPU 0.
+    /// velocity.x, velocity.z and electric_potential on GPU 0; temperature, velocity.y and pressure on GPU 1. A run on one GPU puts every field on GPU 0.
     FieldGpuConfig gpuTemperature{1, true};
     XYZ<FieldGpuConfig> gpuVelocity{FieldGpuConfig{0, true}, FieldGpuConfig{1, true}, FieldGpuConfig{0, true}}; ///< The three velocity components.
     FieldGpuConfig gpuPressure{1, false};
diff -ruN work12/src/cfdSolver/SimulationConfigDocs.cpp work14/src/cfdSolver/SimulationConfigDocs.cpp
--- work12/src/cfdSolver/SimulationConfigDocs.cpp	2026-12-09 15:09:33.989949396 -0500
+++ work14/src/cfdSolver/SimulationConfigDocs.cpp	2026-12-10 11:24:10.919329407 -0500
@@ -74,31 +74,11 @@
     return describeValue(setting.valueOf(SimulationConfig{}));
 }
 
-/// @return The names earlier files gave the setting in its own section, separated by commas.
-std::string earlierNamesText(const Setting& setting) {
-    std::string names;
-    for (const std::string& earlier : setting.earlierNames) names += (names.empty() ? "" : ", ") + earlier;
-    return names;
-}
-
-/// @return The earlier names and the earlier full paths of the setting, separated by commas.
-std::string everyEarlierNameText(const Setting& setting) {
-    std::string names = earlierNamesText(setting);
-    for (const std::string& earlier : setting.earlierPaths) names += (names.empty() ? "" : ", ") + earlier;
-    return names;
-}
-
 /// @return The meaning of each choice, one per line, each line starting with `indent`.
 std::string choiceLines(const Setting& setting, const std::string& indent) {
     std::string text;
     for (const ChoiceOption& option : setting.choices) {
-        text += indent + "\"" + option.name + "\"";
-        if (!option.otherSpellings.empty()) {
-            text += " (also";
-            for (const std::string& other : option.otherSpellings) text += " \"" + other + "\"";
-            text += ")";
-        }
-        text += ": " + option.meaning + "\n";
+        text += indent + "\"" + option.name + "\": " + option.meaning + "\n";
     }
     return text;
 }
@@ -177,11 +157,11 @@
 
 /// @return Every field with its GPU in `config`, in the order of the gpu section of the file.
 std::vector<FieldOnGpu> fieldsOf(const SimulationConfig& config) {
-    return {{"temperature", config.gpuTemperature.device}, {"velocity_x", config.gpuVelocity.x.device}, {"velocity_y", config.gpuVelocity.y.device},
-            {"velocity_z", config.gpuVelocity.z.device},   {"pressure", config.gpuPressure.device},    {"electric_potential", config.gpuPotential.device}};
+    return {{"temperature", config.gpuTemperature.device}, {"velocity.x", config.gpuVelocity.x.device}, {"velocity.y", config.gpuVelocity.y.device},
+            {"velocity.z", config.gpuVelocity.z.device},   {"pressure", config.gpuPressure.device},    {"electric_potential", config.gpuPotential.device}};
 }
 
-/// @return The fields that `config` puts on GPU `device`, written as a sentence would, such as "velocity_x, velocity_z and electric_potential".
+/// @return The fields that `config` puts on GPU `device`, written as a sentence would, such as "velocity.x, velocity.z and electric_potential".
 std::string fieldsOnGpu(const SimulationConfig& config, int device) {
     std::vector<std::string> names;
     for (const FieldOnGpu& field : fieldsOf(config))
@@ -223,8 +203,7 @@
 /// @return The lines that open the reference manual, which say how to read an entry.
 std::string referenceIntroduction() {
     return "The names are long on purpose: each says what the setting does. A setting that the file leaves out takes the default listed here, and a setting\n"
-           "marked required has none: the file must give it. Under each setting, \"Fortran\" says which variable or line of the original program it replaces, and\n"
-           "\"Earlier names\" lists the names that earlier files gave it, which are still accepted.\n\n";
+           "marked required has none: the file must give it. Under each setting, \"Fortran\" says which variable or line of the original program it replaces.\n\n";
 }
 
 /// @return The list of the sections, each linked to its place in the reference manual.
@@ -235,12 +214,11 @@
     return contents;
 }
 
-/// @return The bulleted facts of a setting: its type, its default, its earlier names, its Fortran origin, its cost and its choices.
+/// @return The bulleted facts of a setting: its type, its default, its Fortran origin, its cost and its choices.
 std::string referenceFacts(const Setting& setting) {
     std::ostringstream out;
     out << "- Type: " << typeDescription(setting) << "\n";
     out << "- Default: " << (setting.isRequired ? "none, required" : "`" + defaultDescription(setting) + "`") << "\n";
-    if (!setting.earlierNames.empty()) out << "- Earlier names, still accepted: `" << earlierNamesText(setting) << "`\n";
     if (!setting.fortranOrigin.empty()) out << "- Fortran: " << setting.fortranOrigin << "\n";
     if (!setting.cost.empty()) out << "- Cost: " << setting.cost << "\n";
     if (setting.kind == ValueKind::Choice) out << "- Choices:\n" << choiceLines(setting, "  - ");
@@ -304,8 +282,6 @@
     out << setting.path() << "\n";
     out << "    Type:        " << typeDescription(setting) << "\n";
     out << "    Default:     " << defaultDescription(setting) << "\n";
-    const std::string earlierNames = everyEarlierNameText(setting);
-    if (!earlierNames.empty()) out << "    Earlier names: " << earlierNames << "\n";
     if (!setting.fortranOrigin.empty()) out << wrapText("Fortran: " + setting.fortranOrigin, 100, "    ");
     out << "\n" << wrapText(setting.summary, 100, "    ");
     if (setting.kind == ValueKind::Choice) out << "\n" << choiceLines(setting, "      ");
@@ -327,7 +303,7 @@
             out << wrapText(setting->summary, 100, "      ");
         }
     }
-    out << "\nRun `cfdSolver --explain <word>` for the full documentation of every setting whose name, earlier name, Fortran variable or summary contains the word.\n";
+    out << "\nRun `cfdSolver --explain <word>` for the full documentation of every setting whose name, Fortran variable or summary contains the word.\n";
     return out.str();
 }
 
@@ -336,17 +312,14 @@
     std::ostringstream out;
     size_t matches = 0;
     for (const Setting& setting : allSettings()) {
-        std::string haystack = lowered(setting.path() + " " + everyEarlierNameText(setting) + " " + setting.fortranOrigin + " " + setting.summary);
+        std::string haystack = lowered(setting.path() + " " + setting.fortranOrigin + " " + setting.summary);
         if (haystack.find(wanted) == std::string::npos) continue;
         if (matches++) out << "\n";
         out << renderSettingHelp(setting);
     }
     if (matches) return out.str();
     std::vector<std::string> names;
-    for (const Setting& setting : allSettings()) {
-        names.push_back(setting.name.size() > 2 ? setting.name : setting.path());
-        for (const std::string& earlier : setting.earlierNames) names.push_back(earlier);
-    }
+    for (const Setting& setting : allSettings()) names.push_back(setting.name.size() > 2 ? setting.name : setting.path());
     std::string text = "No setting mentions \"" + word + "\".";
     const std::vector<std::string> close = closestNames(word, names);
     if (!close.empty()) {
diff -ruN work12/src/cfdSolver/SimulationConfigLoader.cpp work14/src/cfdSolver/SimulationConfigLoader.cpp
--- work12/src/cfdSolver/SimulationConfigLoader.cpp	2026-12-09 21:06:35.490770395 -0500
+++ work14/src/cfdSolver/SimulationConfigLoader.cpp	2026-12-10 11:23:48.587621949 -0500
@@ -73,28 +73,6 @@
     return names.empty() ? "" : " Did you mean " + quoted(names) + "?";
 }
 
-/// @return `names` with each earlier section path replaced by its current path, and repeats removed.
-std::vector<std::string> currentSectionPaths(const std::vector<std::string>& names) {
-    std::vector<std::string> current;
-    for (const std::string& name : names) {
-        const SectionInfo* section = findSection(name);
-        const std::string path = section ? section->path : name;
-        if (std::find(current.begin(), current.end(), path) == current.end()) current.push_back(path);
-    }
-    return current;
-}
-
-/// @return `names`, which are names or earlier names of settings of `section`, with each earlier name replaced by the current one, and repeats removed.
-std::vector<std::string> currentSettingNames(const std::string& section, const std::vector<std::string>& names) {
-    std::vector<std::string> current;
-    for (const std::string& name : names) {
-        const Setting* setting = findSetting(section, name);
-        const std::string path = setting ? setting->name : name;
-        if (std::find(current.begin(), current.end(), path) == current.end()) current.push_back(path);
-    }
-    return current;
-}
-
 /// @return The name of a JSON value's type, with an article.
 std::string typeName(const json& value) {
     if (value.is_null()) return "null";
@@ -141,120 +119,92 @@
 /// @brief One value found in the file, tied to the setting it is for.
 struct Found {
     const Setting* setting;
-    std::string writtenPath;
     const json* value;
 };
 
 /// @brief What walking the file found.
 struct Walk {
     std::vector<Found> found;
-    std::set<std::string> sectionsPresent; ///< Canonical paths of the sections the file has.
+    std::set<std::string> sectionsPresent; ///< Paths of the sections the file has.
 };
 
-/// @return The paths and earlier paths of every section.
+/// @return The path of every section.
 std::vector<std::string> everySectionPath() {
     std::vector<std::string> paths;
-    for (const SectionInfo& section : allSections()) {
-        paths.push_back(section.path);
-        for (const std::string& earlier : section.earlierPaths) paths.push_back(earlier);
-    }
+    for (const SectionInfo& section : allSections()) paths.push_back(section.path);
     return paths;
 }
 
-/// @return The names and earlier names of the settings of the section `canonical`.
-std::vector<std::string> everyNameIn(const std::string& canonical) {
+/// @return The names of the settings of the section `path`.
+std::vector<std::string> everyNameIn(const std::string& path) {
     std::vector<std::string> names;
-    for (const Setting& setting : allSettings()) {
-        if (setting.section != canonical) continue;
-        names.push_back(setting.name);
-        for (const std::string& earlier : setting.earlierNames) names.push_back(earlier);
-    }
+    for (const Setting& setting : allSettings())
+        if (setting.section == path) names.push_back(setting.name);
     return names;
 }
 
-/// @return The settings, in any section, that go by `key`.
+/// @return The settings, in any section, that are named `key`.
 std::vector<const Setting*> settingsNamed(const std::string& key) {
     std::vector<const Setting*> named;
-    for (const Setting& setting : allSettings()) {
-        if (setting.name == key || std::find(setting.earlierNames.begin(), setting.earlierNames.end(), key) != setting.earlierNames.end())
-            named.push_back(&setting);
-    }
+    for (const Setting& setting : allSettings())
+        if (setting.name == key) named.push_back(&setting);
     return named;
 }
 
+/// @brief Notes an entry at the top level of the file that is not a section, and says where a setting of that name belongs.
+void noteTopLevelSetting(const std::string& key, Problems& problems) {
+    const std::vector<const Setting*> homes = settingsNamed(key);
+    std::string hint = homes.empty() ? "" : " \"" + key + "\" is a setting of the \"" + homes.front()->section + "\" section.";
+    problems.add("\"" + key + "\" sits at the top level of the file, where only sections belong." + hint +
+                 " A note to yourself is fine if its name starts with an underscore.");
+}
+
+/// @brief Notes an entry of the section `path` that no setting of that section is named.
+void noteUnknownSetting(const std::string& path, const std::string& key, Problems& problems) {
+    std::string hint = didYouMean(closestNames(key, everyNameIn(path)));
+    const std::vector<const Setting*> homes = settingsNamed(key);
+    if (!homes.empty()) hint += " A setting by that name belongs in the \"" + homes.front()->section + "\" section.";
+    problems.add("\"" + path + "." + key + "\" is not a setting the program knows." + hint);
+}
+
+void walk(const json& object, const std::string& path, Walk& result, Problems& problems);
+
+/// @brief Walks the object `value`, which the file gives as the section `path`; notes it if the program has no such section.
+void walkSection(const std::string& path, const json& value, Walk& result, Problems& problems) {
+    const SectionInfo* section = findSection(path);
+    if (!section) {
+        problems.add("\"" + path + "\" is not a section the program knows." + didYouMean(closestNames(path, everySectionPath())) + " Its contents were not checked.");
+        return;
+    }
+    result.sectionsPresent.insert(section->path);
+    walk(value, path, result, problems);
+}
+
 /**
- * @brief Walks one object of the file, collecting the settings it holds and noting what it cannot place.
+ * @brief Places one entry of the file: as a section to walk, as a setting found, or as a problem.
  *
  * An entry whose value is an object is a section, unless its name is that of a setting of the section it sits in: then it is a
  * setting given a value of the wrong type, and apply() says so, rather than the entry being called an unknown section.
  */
-void walk(const json& object, const std::string& path, Walk& result, Problems& problems) {
-    for (const auto& item : object.items()) {
-        const std::string& key = item.key();
-        if (!key.empty() && key[0] == '_') continue;
-        const std::string written = path.empty() ? key : path + "." + key;
-        const std::vector<const Setting*> movedHere = findSettingsEarlierWrittenAt(written);
-        if (!movedHere.empty()) {
-            for (const Setting* setting : movedHere) {
-                result.found.push_back({setting, written, &item.value()});
-                result.sectionsPresent.insert(setting->section);
-            }
-            continue;
-        }
-        const bool namesASetting = !path.empty() && findSetting(path, key) != nullptr;
-        if (item.value().is_object() && !namesASetting) {
-            const SectionInfo* section = findSection(written);
-            if (!section && isEarlierGroup(written)) {
-                walk(item.value(), written, result, problems);
-                continue;
-            }
-            if (!section) {
-                problems.add("\"" + written + "\" is not a section the program knows." + didYouMean(currentSectionPaths(closestNames(written, everySectionPath()))) +
-                             " Its contents were not checked.");
-                continue;
-            }
-            result.sectionsPresent.insert(section->path);
-            walk(item.value(), written, result, problems);
-            continue;
-        }
-        if (path.empty()) {
-            const std::vector<const Setting*> homes = settingsNamed(key);
-            std::string hint = homes.empty() ? "" : " \"" + key + "\" is a setting of the \"" + homes.front()->section + "\" section.";
-            problems.add("\"" + key + "\" sits at the top level of the file, where only sections belong." + hint +
-                         " A note to yourself is fine if its name starts with an underscore.");
-            continue;
-        }
-        const Setting* setting = findSetting(path, key);
-        if (!setting) {
-            const SectionInfo* section = findSection(path);
-            std::string hint = section ? didYouMean(currentSettingNames(section->path, closestNames(key, everyNameIn(section->path)))) : "";
-            const std::vector<const Setting*> homes = settingsNamed(key);
-            if (!homes.empty()) hint += " A setting by that name belongs in the \"" + homes.front()->section + "\" section.";
-            problems.add("\"" + written + "\" is not a setting the program knows." + hint);
-            continue;
-        }
-        result.found.push_back({setting, written, &item.value()});
-        if (key == setting->name) continue;
-        for (const Setting& other : allSettings())
-            if (&other != setting && other.section == setting->section &&
-                std::find(other.earlierNames.begin(), other.earlierNames.end(), key) != other.earlierNames.end())
-                result.found.push_back({&other, written, &item.value()});
-    }
+void walkEntry(const std::string& key, const json& value, const std::string& path, Walk& result, Problems& problems) {
+    const bool namesASetting = !path.empty() && findSetting(path, key) != nullptr;
+    if (value.is_object() && !namesASetting) walkSection(path.empty() ? key : path + "." + key, value, result, problems);
+    else if (path.empty()) noteTopLevelSetting(key, problems);
+    else if (const Setting* setting = findSetting(path, key)) result.found.push_back({setting, &value});
+    else noteUnknownSetting(path, key, problems);
 }
 
-/// @return `written`, with the setting's current path added when the file used an earlier name.
-std::string labelOf(const Setting& setting, const std::string& written) {
-    return written == setting.path() ? written : written + " (now named " + setting.path() + ")";
+/// @brief Walks one object of the file, collecting the settings it holds and noting what it cannot place. An entry whose name starts with an underscore is a note to the reader and is skipped.
+void walk(const json& object, const std::string& path, Walk& result, Problems& problems) {
+    for (const auto& item : object.items())
+        if (item.key().empty() || item.key()[0] != '_') walkEntry(item.key(), item.value(), path, result, problems);
 }
 
-/// @return The option a choice's value names, or nullptr.
+/// @return The option a choice's value names, ignoring the case of the letters, or nullptr.
 const ChoiceOption* matchOption(const Setting& setting, const std::string& typed) {
     const std::string wanted = lower(typed);
-    for (const ChoiceOption& option : setting.choices) {
+    for (const ChoiceOption& option : setting.choices)
         if (lower(option.name) == wanted) return &option;
-        for (const std::string& other : option.otherSpellings)
-            if (lower(other) == wanted) return &option;
-    }
     return nullptr;
 }
 
@@ -262,7 +212,7 @@
 void apply(const Found& found, SimulationConfig& config, Problems& problems) {
     const Setting& setting = *found.setting;
     const json& value = *found.value;
-    const std::string label = labelOf(setting, found.writtenPath);
+    const std::string label = setting.path();
     if (value.is_null()) {
         if (setting.mayBeNull) {
             setting.assign(config, value);
@@ -345,13 +295,9 @@
             const std::string typed = value.get<std::string>();
             const ChoiceOption* option = matchOption(setting, typed);
             if (!option) {
-                std::vector<std::string> names, spellings;
-                for (const ChoiceOption& each : setting.choices) {
-                    names.push_back(each.name);
-                    spellings.push_back(each.name);
-                    for (const std::string& other : each.otherSpellings) spellings.push_back(other);
-                }
-                problems.add(label + " = \"" + typed + "\" is not valid; it must be one of " + quoted(names) + "." + didYouMean(closestNames(typed, spellings)));
+                std::vector<std::string> names;
+                for (const ChoiceOption& each : setting.choices) names.push_back(each.name);
+                problems.add(label + " = \"" + typed + "\" is not valid; it must be one of " + quoted(names) + "." + didYouMean(closestNames(typed, names)));
                 return;
             }
             setting.assign(config, json(option->name));
@@ -374,9 +320,25 @@
             problems.add("config is missing the required \"" + section.path + "\" section, which must give: " + names + ".");
             continue;
         }
-        for (const Setting* setting : missing->second) {
-            std::string earlier = setting->earlierNames.empty() ? "" : " (earlier files called it \"" + setting->earlierNames.front() + "\")";
-            problems.add(setting->path() + " is required but missing from the config file" + earlier + ".");
+        for (const Setting* setting : missing->second) problems.add(setting->path() + " is required but missing from the config file.");
+    }
+}
+
+/// @return The settings the file gives; notes each that it gives twice, which a key written with dots at the top level can do.
+std::set<const Setting*> settingsGiven(const Walk& walked, Problems& problems) {
+    std::set<const Setting*> given;
+    for (const Found& found : walked.found)
+        if (!given.insert(found.setting).second) problems.add(found.setting->path() + " is given twice.");
+    return given;
+}
+
+/// @brief Checks and stores every value the file gave, setting by setting in the order of the table, and notes which settings the file gave.
+void applyInTableOrder(const Walk& walked, LoadedConfig& loaded, Problems& problems) {
+    for (const Setting& setting : allSettings()) {
+        for (const Found& found : walked.found) {
+            if (found.setting != &setting) continue;
+            apply(found, loaded.config, problems);
+            loaded.settingsGivenByFile.insert(setting.path());
         }
     }
 }
@@ -494,24 +456,8 @@
 
     LoadedConfig loaded;
     loaded.text = text;
-    std::map<const Setting*, std::string> writtenAs;
-    std::set<const Setting*> given;
-    for (const Found& found : walked.found) {
-        const auto earlier = writtenAs.find(found.setting);
-        if (earlier != writtenAs.end()) {
-            problems.add("\"" + found.writtenPath + "\" and \"" + earlier->second + "\" are the same setting, " + found.setting->path() + ", given twice.");
-            continue;
-        }
-        writtenAs[found.setting] = found.writtenPath;
-        given.insert(found.setting);
-    }
-    for (const Setting& setting : allSettings()) {
-        for (const Found& found : walked.found) {
-            if (found.setting != &setting || writtenAs[found.setting] != found.writtenPath) continue;
-            apply(found, loaded.config, problems);
-            loaded.settingsGivenByFile.insert(setting.path());
-        }
-    }
+    const std::set<const Setting*> given = settingsGiven(walked, problems);
+    applyInTableOrder(walked, loaded, problems);
     checkRequired(walked, given, problems);
     if (!problems.any()) {
         for (const std::string& problem : crossCheck(loaded.config)) problems.add(problem);
diff -ruN work12/src/cfdSolver/SimulationConfigSchema.cpp work14/src/cfdSolver/SimulationConfigSchema.cpp
--- work12/src/cfdSolver/SimulationConfigSchema.cpp	2026-12-10 09:43:43.107758110 -0500
+++ work14/src/cfdSolver/SimulationConfigSchema.cpp	2026-12-10 11:22:46.166984227 -0500
@@ -75,18 +75,6 @@
         setting_.name = name;
     }
 
-    /// @brief Names earlier files gave the setting.
-    Entry& earlier(std::vector<std::string> names) {
-        setting_.earlierNames = std::move(names);
-        return *this;
-    }
-
-    /// @brief Full dotted paths earlier files gave the setting, for a setting that has since moved to another section.
-    Entry& earlierPaths(std::vector<std::string> paths) {
-        setting_.earlierPaths = std::move(paths);
-        return *this;
-    }
-
     /// @brief Makes the setting required; `example` is what the example file shows for it.
     Entry& required(json example) {
         setting_.isRequired = true;
@@ -164,8 +152,8 @@
     }
 
     /// @brief Adds one legal value to a choice.
-    Entry& option(std::string name, std::vector<std::string> otherSpellings, std::string meaning) {
-        setting_.choices.push_back({std::move(name), std::move(otherSpellings), std::move(meaning)});
+    Entry& option(std::string name, std::string meaning) {
+        setting_.choices.push_back({std::move(name), std::move(meaning)});
         return *this;
     }
 
@@ -245,25 +233,25 @@
 /// @brief The sections, in presentation order.
 std::vector<SectionInfo> buildSections() {
     return {
-        {"program", {}, "What the program does with this file",
+        {"program", "What the program does with this file",
          "The program takes one argument, the name of this file, and this section says what it does with it. It runs the simulation, unless the "
          "file asks to be checked or to have a few steps timed first."},
-        {"grid_length", {}, "Grid",
+        {"grid_length", "Grid",
          "How finely the cavity is divided: the number of grid intervals along each axis. The cavity is a box whose height runs along z. "
          "Every run must say what grid it uses."},
-        {"physics", {}, "Physical problem",
+        {"physics", "Physical problem",
          "The cavity's shape and the dimensionless numbers of the problem."},
-        {"numerics", {}, "Time stepping and stopping",
+        {"numerics", "Time stepping and stopping",
          "How long one step is, how long the run lasts, and when it ends early."},
-        {"initial_conditions", {}, "Values of a fresh start",
+        {"initial_conditions", "Values of a fresh start",
          "What the temperature and the pressure hold at the start of a run that does not resume from a restart file (the velocity has its "
          "own section, initial_velocity_everywhere), and optionally a text file that gives some or all of the fields cell by cell. A run that resumes takes every field from its restart file, so it "
          "cannot also name a file here, and it ignores the constants."},
-        {"initial_velocity_everywhere", {}, "Velocity of a fresh start",
+        {"initial_velocity_everywhere", "Velocity of a fresh start",
          "The x, y and z velocity at every point at the start of a run that does not resume from a restart file."},
-        {"temperature", {}, "Temperature equation",
+        {"temperature", "Temperature equation",
          "Whether the temperature equation keeps its time derivative."},
-        {"temperature_boundary", {}, "Temperature at the walls",
+        {"temperature_boundary", "Temperature at the walls",
          "What the temperature does at each of the six walls. Wall x1 is the one at the smallest x and x2 the one at the largest; y1, y2, z1 "
          "and z2 likewise. Every run must say what it does at all six.\n\n"
          "\"dirichlet\" means the temperature deviation is zero on the wall: an isothermal wall held at the conduction profile. \"neumann\" means "
@@ -271,58 +259,56 @@
          "along x, where the walls are held hot and cold, and neumann on the walls along y and z; that is the Conv.dat the original ships with "
          "(0, 1, 1, where 0 is dirichlet and 1 is neumann).\n\n"
          "The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both walls of an axis its value. A file whose "
-         "two walls differ has no counterpart in the original to compare with. A file written for an earlier version may give one value per "
-         "axis, as temperature.boundary_x; the program sets both walls of the axis from it."},
-        {"electric_potential_boundary", {}, "Electric potential at the walls",
+         "two walls differ has no counterpart in the original to compare with."},
+        {"electric_potential_boundary", "Electric potential at the walls",
          "The electromagnetic force comes from an electric potential, which is solved at every step (the original's Potential.dat). "
          "This section sets what that potential does at each of the six walls, named as in temperature_boundary. Every run must say it.\n\n"
          "\"dirichlet\" means the potential is zero on the wall: a perfectly conducting wall. \"neumann\" means the potential has zero gradient into the "
          "wall: an electrically insulating wall. The Conv.dat the original ships with has neumann on all three axes (1, 1, 1, where 0 is dirichlet "
          "and 1 is neumann), which is what the example files show.\n\n"
-         "The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value. A file "
-         "written for an earlier version may give one value per axis, as electric_potential.boundary_x; the program sets both walls of the axis "
-         "from it."},
-        {"mesh", {}, "Mesh spacing",
+         "The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give both walls of an axis its value."},
+        {"mesh", "Mesh spacing",
          "Where the grid lines lie. The original packs lines towards the walls with a tanh law, and has a sine law in its source that it "
          "leaves switched off."},
-        {"mesh_tanh_clustering_strength_per_axis", {}, "Mesh: tanh clustering strength of one axis",
+        {"mesh_tanh_clustering_strength_per_axis", "Mesh: tanh clustering strength of one axis",
          "Gives one axis a tanh clustering strength of its own, in place of mesh.tanh_clustering_strength_for_all_axes. null leaves the axis with that value."},
-        {"mesh_sine_distortion_amplitude", {}, "Mesh: sine law amplitude",
+        {"mesh_sine_distortion_amplitude", "Mesh: sine law amplitude",
          "The amplitude of the sine law along each axis. Used only when mesh.apply_sine_distortion_before_tanh_clustering is on."},
-        {"mesh_sine_distortion_number_of_waves", {}, "Mesh: sine law waves",
+        {"mesh_sine_distortion_number_of_waves", "Mesh: sine law waves",
          "The number of whole waves of the sine law along each axis. Used only when mesh.apply_sine_distortion_before_tanh_clustering is on."},
-        {"time_averaging", {}, "Time averages and Fourier modes",
+        {"time_averaging", "Time averages and Fourier modes",
          "Accumulates running averages of the fields and Fourier amplitudes of the temperature while the run goes on."},
-        {"diagnostics", {}, "Checks and diagnostics",
+        {"diagnostics", "Checks and diagnostics",
          "Optional extra measurements. Each costs time, and none changes the solution."},
-        {"history_probe_position", {}, "History probe",
+        {"history_probe_position", "History probe",
          "The point of the cavity whose temperature and z velocity History.dat records at every step."},
-        {"history_probe_extra_positions", {}, "Extra history probes",
+        {"history_probe_extra_positions", "Extra history probes",
          "More points, each with a History file of its own."},
-        {"restart", {}, "Restart and checkpoints",
+        {"restart", "Restart and checkpoints",
          "Resuming a run from a file, and saving files to resume from."},
-        {"output", {}, "Output files",
+        {"output", "Output files",
          "Which files the run writes. Each run writes them into a new folder of its own, output_1 for the first run and then output_2, output_3 and so on, "
          "in the folder the program is run from, with a copy of the configuration file that started it."},
-        {"gpu", {}, "GPU placement",
+        {"gpu", "GPU placement",
          "Which GPU holds and solves each field, and how. The sections inside it name the fields.\n\n"
          "The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds "
-         "velocity_x, velocity_z and electric_potential, and GPU 1 holds temperature, velocity_y and pressure. Each GPU then solves two "
+         "velocity.x, velocity.z and electric_potential, and GPU 1 holds temperature, velocity.y and pressure. Each GPU then solves two "
          "fields by the Thomas algorithm and one by eigendecomposition, and the two GPUs need the same memory. "
          "default_config_two_gpu_machine.json writes that placement out. On a computer with one GPU every field goes on GPU 0, which "
          "default_config_one_gpu_machine.json does.\n\n"
          "Measured at 448 x 448 x 448 in double precision on one machine, one run of each placement: 2.90 s per step for that placement, "
-         "3.20 s for the split the program used before (temperature, velocity_x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one "
-         "GPU. The split {temperature, velocity_y, electric_potential} against {velocity_x, velocity_z, pressure}, in either order, measured "
+         "3.20 s for the split the program used before (temperature, velocity.x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one "
+         "GPU. The split {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure}, in either order, measured "
          "about 4.1 s: avoid it. `bash Tests/cfdSolver/gpu_placement_trial.sh` times the twelve placements on yours, and "
          "program.what_to_do_with_this_file set to \"measure_speed\" times any one. A run that fits on one GPU is faster on one GPU at small grids (the split took 1.07 to 1.10 times "
          "as long at 100 x 100 x 100): split only a large grid or one that does not fit."},
-        {"gpu.temperature", {}, "GPU: temperature", "Where the temperature is solved."},
-        {"gpu.velocity_x", {"gpu.vx"}, "GPU: x velocity", "Where the x component of the velocity is solved."},
-        {"gpu.velocity_y", {"gpu.vy"}, "GPU: y velocity", "Where the y component of the velocity is solved."},
-        {"gpu.velocity_z", {"gpu.vz"}, "GPU: z velocity", "Where the z component of the velocity is solved."},
-        {"gpu.pressure", {}, "GPU: pressure", "Where the pressure correction is solved."},
-        {"gpu.electric_potential", {"gpu.potential"}, "GPU: electric potential", "Where the electric potential is solved."},
+        {"gpu.temperature", "GPU: temperature", "Where the temperature is solved."},
+        {"gpu.velocity", "GPU: velocity", "Where the three components of the velocity are solved. The sections x, y and z inside it name the components."},
+        {"gpu.velocity.x", "GPU: x velocity", "Where the x component of the velocity is solved."},
+        {"gpu.velocity.y", "GPU: y velocity", "Where the y component of the velocity is solved."},
+        {"gpu.velocity.z", "GPU: z velocity", "Where the z component of the velocity is solved."},
+        {"gpu.pressure", "GPU: pressure", "Where the pressure correction is solved."},
+        {"gpu.electric_potential", "GPU: electric potential", "Where the electric potential is solved."},
     };
 }
 
@@ -332,9 +318,9 @@
 void addFieldSharingSetting(std::vector<Setting>& settings) {
     settings.push_back(
         Entry("gpu", "how_gpus_share_fields")
-            .option("automatic", {"auto"}, "Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.")
-            .option("direct", {"peer_access", "peer_to_peer"}, "Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.")
-            .option("copy", {"copies", "staged"}, "Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.")
+            .option("automatic", "Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.")
+            .option("direct", "Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.")
+            .option("copy", "Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.")
             .exampleShows("automatic", "The solver finds out what the machine allows.")
             .summary("How a field on one GPU is made available to a GPU that needs to read it, when the fields are split over two GPUs.")
             .details("Only a run that places fields on more than one GPU is affected. Some GPUs cannot read each other's memory: GeForce cards "
@@ -367,7 +353,6 @@
                     bool originalUsesThomas, const std::string& originalCall, DeviceAccess device, ThomasAccess thomas) {
     settings.push_back(
         Entry(section, "gpu_index_that_holds_and_solves_this_field")
-            .earlier({"device"})
             .atLeast(0)
             .exampleShowsOnOneGpu(0, "Every field on the first GPU runs on any computer that has a GPU; the placement over two GPUs needs two.")
             .summary("The GPU that stores the " + fieldName + " and solves its equation, numbered as nvidia-smi numbers them.")
@@ -379,7 +364,6 @@
             .bind(device));
     settings.push_back(
         Entry(section, "use_thomas_algorithm_instead_of_eigendecomposition_along_y")
-            .earlier({"use_thomas_algorithm"})
             .summary("Solve the " + fieldName + "'s " + fortranSolver + " with the Thomas algorithm along y.")
             .details(std::string("The original has two ways to solve these equations. The full eigendecomposition (its EVDmethod) transforms along all "
                                  "three axes, solves in the transformed space, and transforms back. Its Thomas routine (EVD_Thomas) transforms "
@@ -406,10 +390,10 @@
 
     // ---------------------------------------------------------------- program
     add(Entry("program", "what_to_do_with_this_file")
-            .option("run", {}, "Runs the simulation that the file describes.")
-            .option("check", {}, "Lists every setting with the value the run would use, says what the run will need beside what this computer has, and runs nothing.")
-            .option("measure_speed", {}, "Takes a few steps on this computer, times them and says how long the whole run will take; writes nothing.")
-            .option("find_largest_grid", {}, "Says the largest grid that this computer's GPUs hold with this file's settings, precision included; writes nothing.")
+            .option("run", "Runs the simulation that the file describes.")
+            .option("check", "Lists every setting with the value the run would use, says what the run will need beside what this computer has, and runs nothing.")
+            .option("measure_speed", "Takes a few steps on this computer, times them and says how long the whole run will take; writes nothing.")
+            .option("find_largest_grid", "Says the largest grid that this computer's GPUs hold with this file's settings, precision included; writes nothing.")
             .summary("What the program does when it is given this file: run the simulation, check the file, time a few steps, or find the largest grid that fits.")
             .details("The program takes one argument, the name of this file, and does what this setting says. Leave it at \"run\" to run the "
                      "simulation, which is what you want nearly always.\n\n"
@@ -440,56 +424,49 @@
         text.replace(text.find("%s"), 2, fortranName);
         return text;
     };
-    /// The paths earlier files used: every name in `names` inside every section in `sections`.
-    auto pathsOf = [](const std::vector<std::string>& sections, const std::vector<std::string>& names) {
-        std::vector<std::string> paths;
-        for (const std::string& section : sections)
-            for (const std::string& name : names) paths.push_back(section + "." + name);
-        return paths;
-    };
-    add(Entry("grid_length", "x").earlierPaths(pathsOf({"grid"}, {"grid_length_x", "number_of_grid_intervals_along_x", "Nx"})).required(100).atLeast(2)
+    add(Entry("grid_length", "x").required(100).atLeast(2)
             .summary("How many intervals the cavity is divided into along x.")
             .details("The number of grid intervals along the x axis." + gridText("Nx"))
             .fortran("Nx, Conv.dat")
             .bind([](auto& c) -> auto& { return c.gridIntervals.x; }));
-    add(Entry("grid_length", "y").earlierPaths(pathsOf({"grid"}, {"grid_length_y", "number_of_grid_intervals_along_y", "Ny"})).required(100).atLeast(2)
+    add(Entry("grid_length", "y").required(100).atLeast(2)
             .summary("How many intervals the cavity is divided into along y.")
             .details("The number of grid intervals along the y axis. It is the original's Ny; what the number means for memory and speed is the same as for grid_length.x.")
             .fortran("Ny, Conv.dat")
             .bind([](auto& c) -> auto& { return c.gridIntervals.y; }));
-    add(Entry("grid_length", "z").earlierPaths(pathsOf({"grid"}, {"grid_length_z", "number_of_grid_intervals_along_z", "Nz"})).required(100).atLeast(2)
+    add(Entry("grid_length", "z").required(100).atLeast(2)
             .summary("How many intervals the cavity is divided into along z, the vertical direction.")
             .details("The number of grid intervals along the z axis, the vertical one. It is the original's Nz; what the number means for memory and speed is the same as for grid_length.x.")
             .fortran("Nz, Conv.dat")
             .bind([](auto& c) -> auto& { return c.gridIntervals.z; }));
 
     // ------------------------------------------------------------- physics
-    add(Entry("physics", "aspect_ratio").earlier({"aspect_ratio_x_length_over_z_height"}).required(1.0).above(0)
+    add(Entry("physics", "aspect_ratio").required(1.0).above(0)
             .summary("The cavity's length along x divided by its height along z.")
             .details("The height of the cavity, along z, is 1 and sets the unit of length; x extends over this many heights. Gravity "
                      "acts along z.")
             .fortran("AspRa, Conv.dat")
             .bind([](auto& c) -> auto& { return c.aspectRatio; }));
-    add(Entry("physics", "width_ratio").earlier({"width_ratio_y_length_over_z_height"}).required(1.0).above(0)
+    add(Entry("physics", "width_ratio").required(1.0).above(0)
             .summary("The cavity's length along y divided by its height along z.")
             .details("y extends over this many heights. The magnetic-field strength of the electromagnetic force also scales with it: "
                      "the force coefficient is g (Hartmann x width ratio)^2, as in the original's EM_forcing.f90.")
             .fortran("WidRa, Conv.dat")
             .bind([](auto& c) -> auto& { return c.widthRatio; }));
-    add(Entry("physics", "grashof").earlier({"grashof_number"}).required(1.85185185e7).above(0)
+    add(Entry("physics", "grashof").required(1.85185185e7).above(0)
             .summary("The Grashof number: how strongly buoyancy drives the flow.")
             .details("It sets the velocity scale. The program works in units where the gravitational scale is g = 1/sqrt(Gr), which the "
                      "original calls DGr, and every other coefficient (buoyancy, the Helmholtz shifts, the electromagnetic "
                      "force) follows from it.")
             .fortran("Gr, Conv.dat")
             .bind([](auto& c) -> auto& { return c.grashof; }));
-    add(Entry("physics", "prandtl").earlier({"prandtl_number"}).required(0.054).atLeast(0)
+    add(Entry("physics", "prandtl").required(0.054).atLeast(0)
             .summary("The Prandtl number: momentum diffusivity over thermal diffusivity.")
             .details("It scales the temperature equation, whose diffusion coefficient is Pr/g. When it is exactly 0 the temperature "
                      "solver's Helmholtz shift uses 1 in its place, as the original's EVD_laptmpr_3D.f90 does.")
             .fortran("Prandtl, Conv.dat")
             .bind([](auto& c) -> auto& { return c.prandtl; }));
-    add(Entry("physics", "hartmann").earlier({"hartmann_number"}).required(1000.0).atLeast(0)
+    add(Entry("physics", "hartmann").required(1000.0).atLeast(0)
             .summary("The Hartmann number: the strength of the imposed magnetic field.")
             .details("The electromagnetic force coefficient is g (Hartmann x width ratio)^2, so 0 removes the force.")
             .fortran("Hartmann, Conv.dat")
@@ -507,20 +484,20 @@
             .bind([](auto& c) -> auto& { return c.divideGravitationalScaleByHartmann; }));
 
     // ------------------------------------------------------------ numerics
-    add(Entry("numerics", "time_step_size").earlier({"time_step"}).above(0)
+    add(Entry("numerics", "time_step_size").above(0)
             .summary("The length of one time step.")
             .details("A smaller step is more accurate and needs more steps: a run takes delta_t divided by this many. The time scheme is "
                      "second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.")
             .fortran("Htime, Conv.dat")
             .bind([](auto& c) -> auto& { return c.timeStep; }));
-    add(Entry("numerics", "delta_t").earlier({"simulated_time_to_advance_in_this_run", "run_duration"}).required(0.1).atLeast(0)
+    add(Entry("numerics", "delta_t").required(0.1).atLeast(0)
             .summary("How much simulated time the whole run covers: not the length of one step (that is time_step_size).")
             .details("It is an interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is "
                      "zero or comes from a restart file. Time averages divide by this interval. The run stops earlier if the "
                      "test of stop_early_when_largest_residual_is_below is met.")
             .fortran("Time, Conv.dat (the original adds the starting clock Tstart to it in Solution_time_Q2D.f90)")
             .bind([](auto& c) -> auto& { return c.runDuration; }));
-    add(Entry("numerics", "stop_early_when_largest_residual_is_below").earlier({"eps_convergence"}).atLeast(0)
+    add(Entry("numerics", "stop_early_when_largest_residual_is_below").atLeast(0)
             .summary("End the run once the flow has stopped changing: when every residual is below this value.")
             .details("After each step the program measures how much each solved field changed over the step, as a relative difference: "
                      "RNSx, RNSy and RNSz for the three velocity components and RTmpr for the temperature. The run ends once the "
@@ -538,12 +515,11 @@
                      "which is stricter and ends steady-state runs later. Off reproduces the original.")
             .fortran("The comment at the end of line 107 of Solution_time_Q2D.f90")
             .bind([](auto& c) -> auto& { return c.includePressureCorrectionInConvergence; }));
-    add(Entry("numerics", "maximum_number_of_time_steps").earlier({"max_iterations"}).atLeast(1)
+    add(Entry("numerics", "maximum_number_of_time_steps").atLeast(1)
             .summary("The run ends after this many time steps, if stop_run_when_maximum_number_of_time_steps_is_reached is on.")
             .details("Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. "
                      "The original reads and prints it and never compares anything with it, so here too it does nothing until that switch "
-                     "is on. Earlier versions of this program applied it whenever it was given, so a file written for them that relies "
-                     "on the limit must now turn that switch on.")
+                     "is on.")
             .fortran("ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)")
             .bind([](auto& c) -> auto& { return c.maxIterations; }));
     add(Entry("numerics", "stop_run_when_maximum_number_of_time_steps_is_reached")
@@ -553,7 +529,7 @@
                      "ends this way has not reached its simulated time or steady state; the final report says so.")
             .fortran("None. ItMax of the original does nothing.")
             .bind([](auto& c) -> auto& { return c.enforceMaxIterations; }));
-    add(Entry("numerics", "print_every_n_steps").earlier({"print_progress_every_this_many_time_steps", "print_every"}).atLeast(1)
+    add(Entry("numerics", "print_every_n_steps").atLeast(1)
             .summary("How often a progress report goes to the terminal and to Conv.out.")
             .details("A report gives the step number, the time step, the clock, the end time and the five residuals RNSx, RNSy, RNSz, "
                      "RTmpr and RDP, in the format of the original's progress lines. The original's Iprint also carried the "
@@ -564,8 +540,8 @@
             .bind([](auto& c) -> auto& { return c.printEvery; }));
 
     add(Entry("numerics", "floating_point_precision")
-            .option("double", {"double_precision", "64_bit"}, "64-bit numbers, about 16 significant digits. What the original uses everywhere.")
-            .option("single", {"single_precision", "32_bit", "float"}, "32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.")
+            .option("double", "64-bit numbers, about 16 significant digits. What the original uses everywhere.")
+            .option("single", "32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.")
             .summary("Whether the run computes with 64-bit (double) or 32-bit (single) numbers.")
             .details("Double is what the original uses everywhere, and every comparison with the original's results assumes it. Single keeps "
                      "about 7 significant digits instead of about 16. It needs about half the memory for the fields and the solvers, so a "
@@ -601,18 +577,18 @@
                                  "flow develop from a tiny perturbation.") + startConstantsNote)
             .fortran("`Tmpr = 1.D-06` in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.initialTemperature; }));
-    add(Entry("initial_velocity_everywhere", "x").earlierPaths({"initial_conditions.initial_x_velocity_everywhere"})
+    add(Entry("initial_velocity_everywhere", "x")
             .summary("The x velocity at every point at the start of a fresh run.")
             .details(std::string("The original starts from 10e-6, ten times the others, which gives the flow a small preferred direction.") +
                      startConstantsNote)
             .fortran("`VMx = 10.D-06` in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.initialVelocityX; }));
-    add(Entry("initial_velocity_everywhere", "y").earlierPaths({"initial_conditions.initial_y_velocity_everywhere"})
+    add(Entry("initial_velocity_everywhere", "y")
             .summary("The y velocity at every point at the start of a fresh run.")
             .details(std::string("The original starts from 1e-6.") + startConstantsNote)
             .fortran("`VMy = 1.D-06` in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.initialVelocityY; }));
-    add(Entry("initial_velocity_everywhere", "z").earlierPaths({"initial_conditions.initial_z_velocity_everywhere"})
+    add(Entry("initial_velocity_everywhere", "z")
             .summary("The z velocity at every point at the start of a fresh run.")
             .details(std::string("The original starts from 1e-6.") + startConstantsNote)
             .fortran("`VMz = 1.D-06` in init_3D.f90")
@@ -632,8 +608,8 @@
                      "The file has one section for each field it sets. A section begins with the field's name, and the field's values follow, "
                      "on the same line or the lines after it, one value for each cell inside the walls, separated by spaces, tabs, commas "
                      "or line ends. The names are temperature_deviation, x_velocity, y_velocity, z_velocity and pressure, in any case of "
-                     "letters; the original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity_x, "
-                     "velocity_y and velocity_z. The sections come in any order, each at most once. A # begins a comment that runs to the "
+                     "letters; the original's variable names are accepted too (tmpr, vmx, vmy, vmz and prs), and so are velocity.x, "
+                     "velocity.y and velocity.z. The sections come in any order, each at most once. A # begins a comment that runs to the "
                      "end of the line, and a number may be written with a Fortran exponent, as in 1.0D-06.\n\n"
                      "The values run with x fastest, then y, then z, which is the order of the original's arrays, whose first index runs "
                      "fastest: first the cells along x at the smallest y and z, then the next row along y, then the next plane along z. "
@@ -678,7 +654,7 @@
             .bind([](auto& c) -> auto& { return c.initialFieldsFile; }));
 
     // --------------------------------------------------------- temperature
-    add(Entry("temperature", "solve_as_stationary_without_time_derivative").earlier({"stationary"})
+    add(Entry("temperature", "solve_as_stationary_without_time_derivative")
             .summary("Drop the temperature equation's time derivative, so each step solves the steady balance for the current flow.")
             .details("The original's Istat is 0 for a stationary temperature and 1 for a time-dependent one. This switch is the other "
                      "way round: true is stationary.")
@@ -688,17 +664,17 @@
     const XYZ<const char*> potentialWallFortran("EVD_Pot_X", "EVD_Pot_Y", "EVD_Pot_Z");
     /**
      * Each axis has two walls, named x1 and x2 (y1 and y2, z1 and z2): 1 is the wall at the smallest coordinate and 2 the one at the
-     * largest. The single setting an earlier file gave per axis is an earlier name of both walls, and the loader sets both from it.
+     * largest.
      */
     for (size_t axis = 0; axis < 3; ++axis) {
         const std::string letter = std::string(axisLetters[axis]);
         for (size_t end = 0; end < 2; ++end) {
             const std::string wall = letter + std::to_string(end + 1);
             const std::string which = end == 0 ? "smallest" : "largest";
-            add(Entry("temperature_boundary", wall).earlierPaths(pathsOf({"temperature"}, {"boundary_" + wall, "boundary_" + letter, "boundary_condition_on_" + letter + "_walls"}))
+            add(Entry("temperature_boundary", wall)
                     .required(axis == 0 ? "dirichlet" : "neumann")
-                    .option("dirichlet", {}, "The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.")
-                    .option("neumann", {}, "The temperature has zero gradient into this wall: an insulated wall.")
+                    .option("dirichlet", "The temperature deviation is zero on this wall: an isothermal wall held at the conduction profile.")
+                    .option("neumann", "The temperature has zero gradient into this wall: an insulated wall.")
                     .summary("What the temperature does at wall " + wall + ", the one at the " + which + " " + letter + ".")
                     .details("Wall " + wall + " is the one at the " + which + " " + letter + ". The section's introduction says what the two kinds mean and how they relate to Conv.dat.")
                     .fortran(std::string(temperatureWallFortran[axis]) + ", Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there")
@@ -713,10 +689,10 @@
         for (size_t end = 0; end < 2; ++end) {
             const std::string wall = letter + std::to_string(end + 1);
             const std::string which = end == 0 ? "smallest" : "largest";
-            add(Entry("electric_potential_boundary", wall).earlierPaths(pathsOf({"electric_potential", "potential"}, {"boundary_" + wall, "boundary_" + letter, "boundary_condition_on_" + letter + "_walls"}))
+            add(Entry("electric_potential_boundary", wall)
                     .required("neumann")
-                    .option("dirichlet", {}, "The potential is zero on this wall: a perfectly conducting wall.")
-                    .option("neumann", {}, "The potential has zero gradient into this wall: an electrically insulating wall.")
+                    .option("dirichlet", "The potential is zero on this wall: a perfectly conducting wall.")
+                    .option("neumann", "The potential has zero gradient into this wall: an electrically insulating wall.")
                     .summary("What the electric potential does at wall " + wall + ", the one at the " + which + " " + letter + ".")
                     .details("Wall " + wall + " is the one at the " + which + " " + letter + ". The section's introduction says what the two kinds mean and how they relate to Conv.dat.")
                     .fortran(std::string(potentialWallFortran[axis]) + ", Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there")
@@ -726,7 +702,7 @@
     }
 
     // ---------------------------------------------------------------- mesh
-    add(Entry("mesh", "tanh_clustering_strength_for_all_axes").earlier({"stretching_factor"}).above(0)
+    add(Entry("mesh", "tanh_clustering_strength_for_all_axes").above(0)
             .summary("How strongly grid lines crowd towards the walls, on every axis that has no strength of its own.")
             .details("The original places the lines with a tanh law: delta = 10 on every axis in MeshStretch.f90. A larger value crowds "
                      "more lines against the walls, where the boundary layers are, and leaves the core coarser; a value near 0 "
@@ -737,7 +713,7 @@
     const std::vector<std::pair<const char*, const char*>> deltaNames{{"x", "delta_x"}, {"y", "delta_y"}, {"z", "delta_z"}};
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("mesh_tanh_clustering_strength_per_axis", deltaNames[axis].first)
-                .earlierPaths({std::string("mesh.tanh_clustering_strength_along_") + deltaNames[axis].first + "_overriding_the_all_axes_value"}).above(0)
+                .above(0)
                 .summary(std::string("The tanh clustering strength along ") + deltaNames[axis].first + " alone; null uses the all-axes value.")
                 .details(std::string("Sets ") + deltaNames[axis].second + " of MeshStretch.f90 for this axis, which the original sets to 10 "
                          "together with the other two. Leave it null to follow mesh.tanh_clustering_strength_for_all_axes.")
@@ -761,7 +737,6 @@
     for (size_t axis = 0; axis < 3; ++axis) {
         const XYZ<const char*> constants("a", "b", "c");
         add(Entry("mesh_sine_distortion_amplitude", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("mesh.sine_distortion_amplitude_along_") + axisLetters[axis]})
                 .summary(std::string("Amplitude ") + constants[axis] + " of the sine law along " + axisLetters[axis] + "; used only when the sine law is on.")
                 .details(std::string("The constant ") + constants[axis] + " that the original's commented sine line would use, 0.12. Its magnitude must stay "
                          "below 1/(2 pi times the number of waves), about 0.159 for one wave.")
@@ -770,7 +745,7 @@
     }
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("mesh_sine_distortion_number_of_waves", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("mesh.sine_distortion_number_of_waves_along_") + axisLetters[axis]}).atLeast(1)
+                .atLeast(1)
                 .summary(std::string("Whole waves of the sine law along ") + axisLetters[axis] + "; used only when the sine law is on.")
                 .details(std::string("The wavelength of the sine law is the length of the ") + axisLetters[axis] + " axis divided by this number, so 1, the original's "
                          "`Sin(2 Pi X)`, is one wave across the whole axis and 2 is two waves, each half as long. The number is whole so that the law "
@@ -795,7 +770,7 @@
             .bind([](auto& c) -> auto& { return c.meshGridLinesFile; }));
 
     // ------------------------------------------------------- time averaging
-    add(Entry("time_averaging", "accumulate_time_averages_and_fourier_modes").earlier({"enabled"})
+    add(Entry("time_averaging", "accumulate_time_averages_and_fourier_modes")
             .summary("Accumulate running time averages and Fourier amplitudes during the run.")
             .details("When on, every step adds the velocity, temperature and pressure, each times the time step, to running sums, and adds "
                      "the temperature times cos(omega t) and sin(omega t) for each angular frequency in fourier_angular_frequencies. When the run ends "
@@ -807,7 +782,7 @@
             .cost("Several extra passes over the fields every step, and extra N^3 buffers for the sums.")
             .fortran("I_Fourier, Conv.dat (inverted: I_Fourier = 0 is true here)")
             .bind([](auto& c) -> auto& { return c.timeAveragingEnabled; }));
-    add(Entry("time_averaging", "fourier_angular_frequencies").earlier({"fourier_frequencies"})
+    add(Entry("time_averaging", "fourier_angular_frequencies")
             .exampleShows(json::array({1.17114, 3.32}), "The Conv.dat that the original ships with lists these two frequencies, and the file shows both so "
                           "that the form of a list of several is plain; its N_Fourier is 1, so the original would read only the first. "
                           "They matter only while time averaging is on.")
@@ -822,7 +797,7 @@
             .bind([](auto& c) -> auto& { return c.fourierFrequencies; }));
 
     // --------------------------------------------------------- diagnostics
-    add(Entry("diagnostics", "print_conservation_checks_to_terminal").earlier({"run_conservation_checks"})
+    add(Entry("diagnostics", "print_conservation_checks_to_terminal")
             .summary("Print the original's checks of divergence and conservation to the terminal, as its Check routine does.")
             .details("The original's Check routine (check_3D.f90) is its test that a step conserves what it should. When this is on, the "
                      "program runs the same test in each step after the velocity has been corrected and the pressure updated, and before "
@@ -887,7 +862,7 @@
                                         "j_y_write = Ny2 / 2", "k_z_write = Nz2 / 2");
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("history_probe_position", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("history_probe.") + axisLetters[axis] + "_position_of_probe"}).atLeast(0)
+                .atLeast(0)
                 .summary(std::string("Where along ") + axisLetters[axis] + " History.dat samples the flow; null is the middle cell.")
                 .details(std::string(probeNote) + (axis == 0 ? " The original's x position is 0.05, which is the default." : "") + "\n\n" + probeFaceNote)
                 .fortran(std::string(probeFortran[axis]) + " in Solution_time_Q2D.f90")
@@ -914,7 +889,6 @@
         "shows then and not after hours of computing.";
     for (size_t axis = 0; axis < 3; ++axis) {
         add(Entry("history_probe_extra_positions", std::string(axisLetters[axis]))
-                .earlierPaths({std::string("history_probe.") + axisLetters[axis] + "_positions_of_extra_probes"})
                 .summary(std::string("The ") + axisLetters[axis] + " positions of extra history probes, one entry per probe, each with a History file of its own.")
                 .details(std::string("This list is for ") + axisLetters[axis] + ". " + extraProbesNote)
                 .cost("Each extra probe adds two single-number copies on the GPUs to the reads of every recorded step, which are done together with "
@@ -925,7 +899,7 @@
     }
 
     // ------------------------------------------------------------- restart
-    add(Entry("restart", "resume_from_this_restart_file").earlier({"read_from_file"})
+    add(Entry("restart", "resume_from_this_restart_file")
             .summary("The file to resume from. A path resumes the run from that file; null starts a fresh run.")
             .details("This setting alone decides how the run starts. Given a path, the run resumes from that file. Given null, the run starts "
                      "fresh, from the constants of initial_conditions and initial_velocity_everywhere, or from the file that "
@@ -951,9 +925,9 @@
             .fortran("A negative Iprint in Conv.dat, with the file Conv.ddd read by Init (init_3D.f90)")
             .bind([](auto& c) -> auto& { return c.restartFile; }));
     add(Entry("restart", "restart_file_format")
-            .option("detect_from_the_file_itself", {"detect"}, "Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.")
-            .option("this_programs_checkpoint", {"cfdc"}, "The file is checkpoint.cfdc, written by this program. The program stops if it is not.")
-            .option("original_fortran_conv_ddd", {"alex_conv_ddd", "conv_ddd"}, "The file is the original Fortran solver's Conv.ddd. The program stops if it is not.")
+            .option("detect_from_the_file_itself", "Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.")
+            .option("this_programs_checkpoint", "The file is checkpoint.cfdc, written by this program. The program stops if it is not.")
+            .option("original_fortran_conv_ddd", "The file is the original Fortran solver's Conv.ddd. The program stops if it is not.")
             .summary("Which kind of restart file resume_from_this_restart_file names. detect_from_the_file_itself finds out by itself.")
             .details("Leave this at the default unless you want the program to refuse a file of the wrong kind. Naming a kind that the "
                      "file is not stops the run at the start with a message, before anything is computed. The checkpoint holds "
@@ -962,7 +936,7 @@
             .fortran("None. The original read only Conv.ddd.")
             .bindChoice<RestartFormat>([](auto& c) -> auto& { return c.restartFormat; },
                                        {RestartFormat::DetectFromFile, RestartFormat::Cfdc, RestartFormat::AlexConvDdd}));
-    add(Entry("restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs").earlier({"interpolate_restart_onto_this_grid"})
+    add(Entry("restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")
             .summary("Resume from a file written for another grid by interpolating it onto this run's grid, as the original's Mesh_Intrp does.")
             .details("Use this to carry on a run on a finer or coarser grid, for example a 100 x 100 x 100 result on 200 x 200 x 200. "
                      "The original did it with a separate program, Mesh_Intrp, run before the solver on a new grid. With this switch on the "
@@ -997,7 +971,7 @@
                      "not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs: interpolation restarts the clock by itself.")
             .fortran("The commented `Tstart = 0.d0` after the restart reads in init_3D.f90")
             .bind([](auto& c) -> auto& { return c.restartResetClock; }));
-    add(Entry("restart", "write_checkpoint_every_this_many_time_steps").earlier({"write_checkpoint_every"}).atLeast(1)
+    add(Entry("restart", "write_checkpoint_every_this_many_time_steps").atLeast(1)
             .summary("How many steps pass between checkpoints, which a later run can resume from.")
             .details("A checkpoint, checkpoint.cfdc in the output folder, is also written when the run ends. Each one replaces the last. "
                      "It is written beside its name and moved into place only when it is complete, so a power cut or a full disk during "
@@ -1006,7 +980,7 @@
             .cost("One copy of every field from the GPUs to the host, and about nine arrays of the grid written to disk, per checkpoint.")
             .fortran("Iprint, Conv.dat: the original rewrites Conv.ddd every Iprint steps")
             .bind([](auto& c) -> auto& { return c.checkpointEvery; }));
-    add(Entry("restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint").earlier({"also_write_conv_ddd"})
+    add(Entry("restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint")
             .summary("Write Conv.ddd, the original Fortran solver's restart file, whenever a checkpoint is written.")
             .details("The original keeps its restart file Conv.ddd up to date: its Outp routine rewrites it every Iprint steps and at the "
                      "end of the run, and it is the only record of the flow that the original leaves. This program does the same by "
@@ -1035,7 +1009,7 @@
             .bind([](auto& c) -> auto& { return c.alsoWriteConvDdd; }));
 
     // -------------------------------------------------------------- output
-    add(Entry("output", "write_serie_dat_and_history_dat").earlier({"write_serie_and_history"})
+    add(Entry("output", "write_serie_dat_and_history_dat")
             .summary("Record Serie.dat and History.dat, one line per step.")
             .details("Each line of Serie.dat holds the clock, the kinetic energy and the Nusselt number (the original's Write (25)). Each "
                      "line of History.dat holds the clock and, at the probe point, the z velocity and the temperature (Write (26)). "
@@ -1068,7 +1042,7 @@
                      "the end of the run that wrote it. Turning it off saves two reductions and a wait for the GPU, once.")
             .fortran("`Write (*,*) ' Initial: Nu=', Nusselt(), '   Ekin=', Ekinem()` in Solution_time_Q2D.f90")
             .bind([](auto& c) -> auto& { return c.printInitialDiagnostics; }));
-    add(Entry("output", "write_tecplot_field_snapshots_at_end_of_run").earlier({"write_field_snapshots"})
+    add(Entry("output", "write_tecplot_field_snapshots_at_end_of_run")
             .summary("Write Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Pres.dat and Potential.dat when the run ends.")
             .details("The original has these six writes in its source, in Solution_time_Q2D.f90 after the time loop, with the matching "
                      "Open statements in ConvMain_3D_Q2D.f90, but the writes are commented out, so its runs leave the files empty. "
@@ -1163,13 +1137,13 @@
     addGpuSettings(settings, "gpu.temperature", "temperature", "Helmholtz equation", true,
                    "The `EVD_Thomas (TmpNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90",
                    [](auto& c) -> auto& { return c.gpuTemperature.device; }, [](auto& c) -> auto& { return c.gpuTemperature.useThomasAlgorithm; });
-    addGpuSettings(settings, "gpu.velocity_x", "x velocity", "Helmholtz equation", true,
+    addGpuSettings(settings, "gpu.velocity.x", "x velocity", "Helmholtz equation", true,
                    "The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90",
                    [](auto& c) -> auto& { return c.gpuVelocity.x.device; }, [](auto& c) -> auto& { return c.gpuVelocity.x.useThomasAlgorithm; });
-    addGpuSettings(settings, "gpu.velocity_y", "y velocity", "Helmholtz equation", true,
+    addGpuSettings(settings, "gpu.velocity.y", "y velocity", "Helmholtz equation", true,
                    "The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90",
                    [](auto& c) -> auto& { return c.gpuVelocity.y.device; }, [](auto& c) -> auto& { return c.gpuVelocity.y.useThomasAlgorithm; });
-    addGpuSettings(settings, "gpu.velocity_z", "z velocity", "Helmholtz equation", true,
+    addGpuSettings(settings, "gpu.velocity.z", "z velocity", "Helmholtz equation", true,
                    "The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses EVD_Thomas3D_dgemm_OMP_v2_time.f90",
                    [](auto& c) -> auto& { return c.gpuVelocity.z.device; }, [](auto& c) -> auto& { return c.gpuVelocity.z.useThomasAlgorithm; });
     addGpuSettings(settings, "gpu.pressure", "pressure", "Poisson equation", false,
@@ -1228,37 +1202,14 @@
 }
 
 const SectionInfo* findSection(const std::string& path) {
-    for (const SectionInfo& section : allSections()) {
+    for (const SectionInfo& section : allSections())
         if (section.path == path) return &section;
-        for (const std::string& earlier : section.earlierPaths)
-            if (earlier == path) return &section;
-    }
     return nullptr;
 }
 
-std::vector<const Setting*> findSettingsEarlierWrittenAt(const std::string& path) {
-    std::vector<const Setting*> found;
-    for (const Setting& setting : allSettings())
-        if (std::find(setting.earlierPaths.begin(), setting.earlierPaths.end(), path) != setting.earlierPaths.end()) found.push_back(&setting);
-    return found;
-}
-
-bool isEarlierGroup(const std::string& path) {
-    for (const Setting& setting : allSettings())
-        for (const std::string& earlier : setting.earlierPaths)
-            if (earlier.compare(0, path.size() + 1, path + ".") == 0) return true;
-    return false;
-}
-
 const Setting* findSetting(const std::string& section, const std::string& key) {
-    const SectionInfo* known = findSection(section);
-    if (!known) return nullptr;
-    for (const Setting& setting : allSettings()) {
-        if (setting.section != known->path) continue;
-        if (setting.name == key) return &setting;
-        for (const std::string& earlier : setting.earlierNames)
-            if (earlier == key) return &setting;
-    }
+    for (const Setting& setting : allSettings())
+        if (setting.section == section && setting.name == key) return &setting;
     return nullptr;
 }
 
diff -ruN work12/src/cfdSolver/SimulationConfigSchema.h work14/src/cfdSolver/SimulationConfigSchema.h
--- work12/src/cfdSolver/SimulationConfigSchema.h	2026-12-09 21:06:35.490514885 -0500
+++ work14/src/cfdSolver/SimulationConfigSchema.h	2026-12-10 11:22:46.167528795 -0500
@@ -4,8 +4,8 @@
  * @brief The table of every setting the JSON file can hold.
  *
  * Alex edits the JSON file and never the C++, so the file is the program's whole user interface. This
- * table is its single source of truth. Each entry carries a setting's long name, the names earlier
- * files gave it, the Fortran variable it replaces, its range, and its documentation. The loader,
+ * table is its single source of truth. Each entry carries a setting's long name, the Fortran
+ * variable it replaces, its range, and its documentation. The loader,
  * the error messages, `--explain`, `--list-settings`, the generated reference manual and the
  * annotated example file all read this table, so none of them can drift from the others or from the
  * defaults in SimulationConfig.
@@ -34,9 +34,8 @@
 
 /// @brief One legal value of a setting that picks from a list.
 struct ChoiceOption {
-    std::string name;                        ///< The value as the documentation writes it.
-    std::vector<std::string> otherSpellings; ///< Spellings earlier files used; still accepted.
-    std::string meaning;                     ///< What choosing it does.
+    std::string name;    ///< The value as the documentation writes it.
+    std::string meaning; ///< What choosing it does.
 };
 
 /// @brief The values a number may take.
@@ -55,10 +54,8 @@
 
 /// @brief One setting of the JSON file.
 struct Setting {
-    std::string section;                   ///< Dotted path of the section that holds it, such as "gpu.velocity_y".
+    std::string section;                   ///< Dotted path of the section that holds it, such as "gpu.velocity.y".
     std::string name;                      ///< Its long name.
-    std::vector<std::string> earlierNames; ///< Names earlier files gave it in the same section; still accepted.
-    std::vector<std::string> earlierPaths; ///< Full dotted paths earlier files gave it, such as "grid.Nx"; still accepted.
     ValueKind kind = ValueKind::Text;      ///< The JSON type it holds.
     bool isRequired = false;               ///< Whether a file must give it.
     bool mayBeNull = false;                ///< Whether `null` means "not set".
@@ -95,10 +92,9 @@
 
 /// @brief One section of the JSON file: a named group of settings, possibly holding subsections.
 struct SectionInfo {
-    std::string path;                       ///< Dotted path, such as "gpu.velocity_y".
-    std::vector<std::string> earlierPaths;  ///< Paths earlier files used; still accepted.
-    std::string title;                      ///< Heading.
-    std::string description;                ///< What the section is for.
+    std::string path;        ///< Dotted path, such as "gpu.velocity.y".
+    std::string title;       ///< Heading.
+    std::string description; ///< What the section is for.
 };
 
 /// @return Every setting, in the order the documentation presents them.
@@ -107,16 +103,10 @@
 /// @return Every section, parents before their subsections, in the order the documentation presents them.
 const std::vector<SectionInfo>& allSections();
 
-/// @return The settings that an earlier file wrote at this full dotted path, such as "grid.grid_length_x"; empty if none.
-std::vector<const Setting*> findSettingsEarlierWrittenAt(const std::string& path);
-
-/// @return Whether `path` is a group that earlier files used, such as "grid", holding settings that now live elsewhere.
-bool isEarlierGroup(const std::string& path);
-
-/// @return The section with this dotted path or one of its earlier paths, or nullptr.
+/// @return The section with this dotted path, or nullptr.
 const SectionInfo* findSection(const std::string& path);
 
-/// @return The setting that `key` names in `section` (either may be an earlier name), or nullptr.
+/// @return The setting that `key` names in the section with the dotted path `section`, or nullptr.
 const Setting* findSetting(const std::string& section, const std::string& key);
 
 /**
@@ -162,7 +152,7 @@
 /// @return Every setting by section with its summary, for `--list-settings`.
 std::string renderSettingList();
 
-/// @return Every setting whose name, earlier name, Fortran variable or summary contains `word`, in full.
+/// @return Every setting whose name, Fortran variable or summary contains `word`, in full.
 std::string renderSearch(const std::string& word);
 
 /**
diff -ruN work12/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json work14/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json
--- work12/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json	2026-12-09 21:24:54.182684871 -0500
+++ work14/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json	2026-12-10 11:27:31.110436954 -0500
@@ -129,8 +129,8 @@
     // Fortran: None. The original is double precision throughout (its constants are written like
     // 1.85D7) and has no single precision mode.
     // Allowed: one of "double", "single".
-    //   "double" (also "double_precision" "64_bit"): 64-bit numbers, about 16 significant digits. What the original uses everywhere.
-    //   "single" (also "single_precision" "32_bit" "float"): 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
+    //   "double": 64-bit numbers, about 16 significant digits. What the original uses everywhere.
+    //   "single": 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
     "floating_point_precision": "double"
   },
 
@@ -194,8 +194,7 @@
   //
   // The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both
   // walls of an axis its value. A file whose two walls differ has no counterpart in the original to
-  // compare with. A file written for an earlier version may give one value per axis, as
-  // temperature.boundary_x; the program sets both walls of the axis from it.
+  // compare with.
   "temperature_boundary": {
     // What the temperature does at wall x1, the one at the smallest x.
     // Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -251,8 +250,7 @@
   // and 1 is neumann), which is what the example files show.
   //
   // The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give
-  // both walls of an axis its value. A file written for an earlier version may give one value per
-  // axis, as electric_potential.boundary_x; the program sets both walls of the axis from it.
+  // both walls of an axis its value.
   "electric_potential_boundary": {
     // What the electric potential does at wall x1, the one at the smallest x.
     // Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -463,9 +461,9 @@
     // finds out by itself.
     // Fortran: None. The original read only Conv.ddd.
     // Allowed: one of "detect_from_the_file_itself", "this_programs_checkpoint", "original_fortran_conv_ddd".
-    //   "detect_from_the_file_itself" (also "detect"): Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
-    //   "this_programs_checkpoint" (also "cfdc"): The file is checkpoint.cfdc, written by this program. The program stops if it is not.
-    //   "original_fortran_conv_ddd" (also "alex_conv_ddd" "conv_ddd"): The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
+    //   "detect_from_the_file_itself": Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
+    //   "this_programs_checkpoint": The file is checkpoint.cfdc, written by this program. The program stops if it is not.
+    //   "original_fortran_conv_ddd": The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
     "restart_file_format": "detect_from_the_file_itself",
 
     // Resume from a file written for another grid by interpolating it onto this run's grid, as the
@@ -548,8 +546,8 @@
   // ---- GPU placement ----
   // Which GPU holds and solves each field, and how. The sections inside it name the fields.
   //
-  // The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds velocity_x,
-  // velocity_z and electric_potential, and GPU 1 holds temperature, velocity_y and pressure. Each
+  // The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds velocity.x,
+  // velocity.z and electric_potential, and GPU 1 holds temperature, velocity.y and pressure. Each
   // GPU then solves two fields by the Thomas algorithm and one by eigendecomposition, and the two
   // GPUs need the same memory. default_config_two_gpu_machine.json writes that placement out. On a
   // computer with one GPU every field goes on GPU 0, which default_config_one_gpu_machine.json
@@ -557,8 +555,8 @@
   //
   // Measured at 448 x 448 x 448 in double precision on one machine, one run of each placement: 2.90
   // s per step for that placement, 3.20 s for the split the program used before (temperature,
-  // velocity_x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one GPU. The split
-  // {temperature, velocity_y, electric_potential} against {velocity_x, velocity_z, pressure}, in
+  // velocity.x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one GPU. The split
+  // {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure}, in
   // either order, measured about 4.1 s: avoid it. `bash Tests/cfdSolver/gpu_placement_trial.sh`
   // times the twelve placements on yours, and program.what_to_do_with_this_file set to
   // "measure_speed" times any one. A run that fits on one GPU is faster on one GPU at small grids
@@ -569,9 +567,9 @@
     // split over two GPUs.
     // Fortran: None. The original ran on the CPU.
     // Allowed: one of "automatic", "direct", "copy".
-    //   "automatic" (also "auto"): Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
-    //   "direct" (also "peer_access" "peer_to_peer"): Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
-    //   "copy" (also "copies" "staged"): Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
+    //   "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
+    //   "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
+    //   "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
     "how_gpus_share_fields": "automatic",
 
     // ---- GPU: temperature ----
@@ -591,51 +589,56 @@
       "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
 
-    // ---- GPU: x velocity ----
-    // Where the x component of the velocity is solved.
-    "velocity_x": {
-      // The GPU that stores the x velocity and solves its equation, numbered as nvidia-smi numbers
-      // them.
-      // Fortran: None. The original ran on the CPU.
-      // Allowed: whole number, at least 0.
-      "gpu_index_that_holds_and_solves_this_field": 0,
-
-      // Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.
-      // Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses
-      // EVD_Thomas3D_dgemm_OMP_v2_time.f90
-      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
-    },
-
-    // ---- GPU: y velocity ----
-    // Where the y component of the velocity is solved.
-    "velocity_y": {
-      // The GPU that stores the y velocity and solves its equation, numbered as nvidia-smi numbers
-      // them.
-      // Fortran: None. The original ran on the CPU.
-      // Allowed: whole number, at least 0.
-      // Every field on the first GPU runs on any computer that has a GPU; the placement over two
-      // GPUs needs two.
-      "gpu_index_that_holds_and_solves_this_field": 0,
-
-      // Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.
-      // Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses
-      // EVD_Thomas3D_dgemm_OMP_v2_time.f90
-      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
-    },
-
-    // ---- GPU: z velocity ----
-    // Where the z component of the velocity is solved.
-    "velocity_z": {
-      // The GPU that stores the z velocity and solves its equation, numbered as nvidia-smi numbers
-      // them.
-      // Fortran: None. The original ran on the CPU.
-      // Allowed: whole number, at least 0.
-      "gpu_index_that_holds_and_solves_this_field": 0,
-
-      // Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.
-      // Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses
-      // EVD_Thomas3D_dgemm_OMP_v2_time.f90
-      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+    // ---- GPU: velocity ----
+    // Where the three components of the velocity are solved. The sections x, y and z inside it name
+    // the components.
+    "velocity": {
+      // ---- GPU: x velocity ----
+      // Where the x component of the velocity is solved.
+      "x": {
+        // The GPU that stores the x velocity and solves its equation, numbered as nvidia-smi
+        // numbers them.
+        // Fortran: None. The original ran on the CPU.
+        // Allowed: whole number, at least 0.
+        "gpu_index_that_holds_and_solves_this_field": 0,
+
+        // Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.
+        // Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses
+        // EVD_Thomas3D_dgemm_OMP_v2_time.f90
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+
+      // ---- GPU: y velocity ----
+      // Where the y component of the velocity is solved.
+      "y": {
+        // The GPU that stores the y velocity and solves its equation, numbered as nvidia-smi
+        // numbers them.
+        // Fortran: None. The original ran on the CPU.
+        // Allowed: whole number, at least 0.
+        // Every field on the first GPU runs on any computer that has a GPU; the placement over two
+        // GPUs needs two.
+        "gpu_index_that_holds_and_solves_this_field": 0,
+
+        // Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.
+        // Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses
+        // EVD_Thomas3D_dgemm_OMP_v2_time.f90
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+
+      // ---- GPU: z velocity ----
+      // Where the z component of the velocity is solved.
+      "z": {
+        // The GPU that stores the z velocity and solves its equation, numbered as nvidia-smi
+        // numbers them.
+        // Fortran: None. The original ran on the CPU.
+        // Allowed: whole number, at least 0.
+        "gpu_index_that_holds_and_solves_this_field": 0,
+
+        // Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.
+        // Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses
+        // EVD_Thomas3D_dgemm_OMP_v2_time.f90
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
 
     // ---- GPU: pressure ----
diff -ruN work12/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json work14/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json
--- work12/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json	2026-12-09 21:24:54.186684871 -0500
+++ work14/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json	2026-12-10 11:27:31.110436954 -0500
@@ -2,8 +2,8 @@
 // CONFIGURATION FOR A COMPUTER WITH TWO GPUS
 // ================================================================================================
 //
-// GPU 0 solves velocity_x, velocity_z and electric_potential, and GPU 1 solves temperature,
-// velocity_y and pressure. This placement measured fastest on two GPUs, and gives them the same
+// GPU 0 solves velocity.x, velocity.z and electric_potential, and GPU 1 solves temperature,
+// velocity.y and pressure. This placement measured fastest on two GPUs, and gives them the same
 // memory. A computer with one GPU starts from default_config_one_gpu_machine.json instead, which
 // has every field on GPU 0.
 //
@@ -131,8 +131,8 @@
     // Fortran: None. The original is double precision throughout (its constants are written like
     // 1.85D7) and has no single precision mode.
     // Allowed: one of "double", "single".
-    //   "double" (also "double_precision" "64_bit"): 64-bit numbers, about 16 significant digits. What the original uses everywhere.
-    //   "single" (also "single_precision" "32_bit" "float"): 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
+    //   "double": 64-bit numbers, about 16 significant digits. What the original uses everywhere.
+    //   "single": 32-bit numbers, about 7 significant digits. About half the memory and often much faster, with less accuracy.
     "floating_point_precision": "double"
   },
 
@@ -196,8 +196,7 @@
   //
   // The original has one value per axis (EVD_BCx, EVD_BCy, EVD_BCz), so to reproduce it give both
   // walls of an axis its value. A file whose two walls differ has no counterpart in the original to
-  // compare with. A file written for an earlier version may give one value per axis, as
-  // temperature.boundary_x; the program sets both walls of the axis from it.
+  // compare with.
   "temperature_boundary": {
     // What the temperature does at wall x1, the one at the smallest x.
     // Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -253,8 +252,7 @@
   // and 1 is neumann), which is what the example files show.
   //
   // The original has one value per axis (EVD_Pot_X, EVD_Pot_Y, EVD_Pot_Z), so to reproduce it give
-  // both walls of an axis its value. A file written for an earlier version may give one value per
-  // axis, as electric_potential.boundary_x; the program sets both walls of the axis from it.
+  // both walls of an axis its value.
   "electric_potential_boundary": {
     // What the electric potential does at wall x1, the one at the smallest x.
     // Fortran: EVD_Pot_X, Conv.dat (0 is dirichlet, 1 is neumann); one value per axis there
@@ -465,9 +463,9 @@
     // finds out by itself.
     // Fortran: None. The original read only Conv.ddd.
     // Allowed: one of "detect_from_the_file_itself", "this_programs_checkpoint", "original_fortran_conv_ddd".
-    //   "detect_from_the_file_itself" (also "detect"): Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
-    //   "this_programs_checkpoint" (also "cfdc"): The file is checkpoint.cfdc, written by this program. The program stops if it is not.
-    //   "original_fortran_conv_ddd" (also "alex_conv_ddd" "conv_ddd"): The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
+    //   "detect_from_the_file_itself": Look at the file: this program's checkpoint starts with a mark that the original's Conv.ddd cannot have.
+    //   "this_programs_checkpoint": The file is checkpoint.cfdc, written by this program. The program stops if it is not.
+    //   "original_fortran_conv_ddd": The file is the original Fortran solver's Conv.ddd. The program stops if it is not.
     "restart_file_format": "detect_from_the_file_itself",
 
     // Resume from a file written for another grid by interpolating it onto this run's grid, as the
@@ -550,8 +548,8 @@
   // ---- GPU placement ----
   // Which GPU holds and solves each field, and how. The sections inside it name the fields.
   //
-  // The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds velocity_x,
-  // velocity_z and electric_potential, and GPU 1 holds temperature, velocity_y and pressure. Each
+  // The placement that measured fastest on two GPUs needs two GPUs: GPU 0 holds velocity.x,
+  // velocity.z and electric_potential, and GPU 1 holds temperature, velocity.y and pressure. Each
   // GPU then solves two fields by the Thomas algorithm and one by eigendecomposition, and the two
   // GPUs need the same memory. default_config_two_gpu_machine.json writes that placement out. On a
   // computer with one GPU every field goes on GPU 0, which default_config_one_gpu_machine.json
@@ -559,8 +557,8 @@
   //
   // Measured at 448 x 448 x 448 in double precision on one machine, one run of each placement: 2.90
   // s per step for that placement, 3.20 s for the split the program used before (temperature,
-  // velocity_x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one GPU. The split
-  // {temperature, velocity_y, electric_potential} against {velocity_x, velocity_z, pressure}, in
+  // velocity.x and pressure on GPU 0; the rest on GPU 1) and 3.47 s on one GPU. The split
+  // {temperature, velocity.y, electric_potential} against {velocity.x, velocity.z, pressure}, in
   // either order, measured about 4.1 s: avoid it. `bash Tests/cfdSolver/gpu_placement_trial.sh`
   // times the twelve placements on yours, and program.what_to_do_with_this_file set to
   // "measure_speed" times any one. A run that fits on one GPU is faster on one GPU at small grids
@@ -571,9 +569,9 @@
     // split over two GPUs.
     // Fortran: None. The original ran on the CPU.
     // Allowed: one of "automatic", "direct", "copy".
-    //   "automatic" (also "auto"): Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
-    //   "direct" (also "peer_access" "peer_to_peer"): Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
-    //   "copy" (also "copies" "staged"): Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
+    //   "automatic": Reads directly if the machine's GPUs can read each other's memory, and copies if they cannot.
+    //   "direct": Each GPU reads the other's memory in place. Stops with an error on a machine where the GPUs cannot.
+    //   "copy": Each GPU first copies what it needs from the other, through the computer's memory if need be. Works on any machine.
     "how_gpus_share_fields": "automatic",
 
     // ---- GPU: temperature ----
@@ -591,49 +589,54 @@
       "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
     },
 
-    // ---- GPU: x velocity ----
-    // Where the x component of the velocity is solved.
-    "velocity_x": {
-      // The GPU that stores the x velocity and solves its equation, numbered as nvidia-smi numbers
-      // them.
-      // Fortran: None. The original ran on the CPU.
-      // Allowed: whole number, at least 0.
-      "gpu_index_that_holds_and_solves_this_field": 0,
-
-      // Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.
-      // Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses
-      // EVD_Thomas3D_dgemm_OMP_v2_time.f90
-      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
-    },
-
-    // ---- GPU: y velocity ----
-    // Where the y component of the velocity is solved.
-    "velocity_y": {
-      // The GPU that stores the y velocity and solves its equation, numbered as nvidia-smi numbers
-      // them.
-      // Fortran: None. The original ran on the CPU.
-      // Allowed: whole number, at least 0.
-      "gpu_index_that_holds_and_solves_this_field": 1,
-
-      // Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.
-      // Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses
-      // EVD_Thomas3D_dgemm_OMP_v2_time.f90
-      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
-    },
-
-    // ---- GPU: z velocity ----
-    // Where the z component of the velocity is solved.
-    "velocity_z": {
-      // The GPU that stores the z velocity and solves its equation, numbered as nvidia-smi numbers
-      // them.
-      // Fortran: None. The original ran on the CPU.
-      // Allowed: whole number, at least 0.
-      "gpu_index_that_holds_and_solves_this_field": 0,
-
-      // Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.
-      // Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses
-      // EVD_Thomas3D_dgemm_OMP_v2_time.f90
-      "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+    // ---- GPU: velocity ----
+    // Where the three components of the velocity are solved. The sections x, y and z inside it name
+    // the components.
+    "velocity": {
+      // ---- GPU: x velocity ----
+      // Where the x component of the velocity is solved.
+      "x": {
+        // The GPU that stores the x velocity and solves its equation, numbered as nvidia-smi
+        // numbers them.
+        // Fortran: None. The original ran on the CPU.
+        // Allowed: whole number, at least 0.
+        "gpu_index_that_holds_and_solves_this_field": 0,
+
+        // Solve the x velocity's Helmholtz equation with the Thomas algorithm along y.
+        // Fortran: The `EVD_Thomas (VMxNew ...` call in time_step_Q2D.f90, which uses
+        // EVD_Thomas3D_dgemm_OMP_v2_time.f90
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+
+      // ---- GPU: y velocity ----
+      // Where the y component of the velocity is solved.
+      "y": {
+        // The GPU that stores the y velocity and solves its equation, numbered as nvidia-smi
+        // numbers them.
+        // Fortran: None. The original ran on the CPU.
+        // Allowed: whole number, at least 0.
+        "gpu_index_that_holds_and_solves_this_field": 1,
+
+        // Solve the y velocity's Helmholtz equation with the Thomas algorithm along y.
+        // Fortran: The `EVD_Thomas (VMyNew ...` call in time_step_Q2D.f90, which uses
+        // EVD_Thomas3D_dgemm_OMP_v2_time.f90
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      },
+
+      // ---- GPU: z velocity ----
+      // Where the z component of the velocity is solved.
+      "z": {
+        // The GPU that stores the z velocity and solves its equation, numbered as nvidia-smi
+        // numbers them.
+        // Fortran: None. The original ran on the CPU.
+        // Allowed: whole number, at least 0.
+        "gpu_index_that_holds_and_solves_this_field": 0,
+
+        // Solve the z velocity's Helmholtz equation with the Thomas algorithm along y.
+        // Fortran: The `EVD_Thomas (VMzNew ...` call in time_step_Q2D.f90, which uses
+        // EVD_Thomas3D_dgemm_OMP_v2_time.f90
+        "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true
+      }
     },
 
     // ---- GPU: pressure ----
diff -ruN work12/src/cfdSolver/setup/InitialFieldsFile.cpp work14/src/cfdSolver/setup/InitialFieldsFile.cpp
--- work12/src/cfdSolver/setup/InitialFieldsFile.cpp	2026-11-26 11:25:38.000000000 -0500
+++ work14/src/cfdSolver/setup/InitialFieldsFile.cpp	2026-12-10 11:24:33.183460729 -0500
@@ -21,9 +21,9 @@
 const std::vector<FieldName>& fieldNames() {
     static const std::vector<FieldName> names = {
         {Field::TemperatureDeviation, "temperature_deviation", {"tmpr"}},
-        {Field::VelocityX, "x_velocity", {"velocity_x", "vmx"}},
-        {Field::VelocityY, "y_velocity", {"velocity_y", "vmy"}},
-        {Field::VelocityZ, "z_velocity", {"velocity_z", "vmz"}},
+        {Field::VelocityX, "x_velocity", {"velocity.x", "vmx"}},
+        {Field::VelocityY, "y_velocity", {"velocity.y", "vmy"}},
+        {Field::VelocityZ, "z_velocity", {"velocity.z", "vmz"}},
         {Field::Pressure, "pressure", {"prs"}},
     };
     return names;
diff -ruN work12/src/cfdSolver/snapshot_test_config.json work14/src/cfdSolver/snapshot_test_config.json
--- work12/src/cfdSolver/snapshot_test_config.json	2026-12-08 18:55:32.000000000 -0500
+++ work14/src/cfdSolver/snapshot_test_config.json	1969-12-31 19:00:00.000000000 -0500
@@ -1,31 +0,0 @@
-{
-  "grid": { "Nx": 20, "Ny": 20, "Nz": 20 },
-  "physics": {
-    "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 18518518.5,
-    "prandtl": 0.054, "hartmann": 1000.0
-  },
-  "numerics": {
-    "eps_convergence": 0.000001, "max_iterations": 9000,
-    "time_step": 0.0001, "run_duration": 0.1, "print_every": 1000
-  },
-  "diagnostics": { "run_conservation_checks": false },
-  "temperature": {
-    "stationary": false,
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "potential": {
-    "boundary_x": "dirichlet", "boundary_y": "neumann", "boundary_z": "neumann"
-  },
-  "time_averaging": { "enabled": false, "fourier_frequencies": [1.17114, 3.32] },
-  "gpu": {
-    "temperature": { "device": 0, "use_thomas_algorithm": true },
-    "vx":          { "device": 0, "use_thomas_algorithm": true },
-    "vy":          { "device": 0, "use_thomas_algorithm": true },
-    "vz":          { "device": 0, "use_thomas_algorithm": true },
-    "pressure":    { "device": 0, "use_thomas_algorithm": false },
-    "potential":   { "device": 0, "use_thomas_algorithm": false }
-  },
-  "mesh": { "stretching_factor": 10.0 },
-  "restart": { "read_from_file": null, "write_checkpoint_every": 1000 },
-  "output": { "directory": "./snapshot_test_output", "write_serie_and_history": true, "write_field_snapshots": true }
-}
__END_OF_PATCH_B__

echo "Checking that the files are as they were when this was made..."
if patch -p1 --fuzz=0 --dry-run < "$work/after_dotted_axes.patch" > "$work/dry_after.txt" 2>&1; then
    chosen="$work/after_dotted_axes.patch"
elif patch -p1 --fuzz=0 --dry-run < "$work/before_dotted_axes.patch" > "$work/dry_before.txt" 2>&1; then
    chosen="$work/before_dotted_axes.patch"
else
    echo "--- if install_dotted_axes.sh was applied:" >&2
    cat "$work/dry_after.txt" >&2
    echo "--- if it was not:" >&2
    cat "$work/dry_before.txt" >&2
    echo "Nothing was changed: a file of src/cfdSolver, Tests/cfdSolver or docs/cfdSolver is not as it was when this was made." >&2
    exit 1
fi
patch -p1 --fuzz=0 --no-backup-if-mismatch < "$chosen" > /dev/null
echo "Done: $(grep -c '^+++ ' "$chosen") files changed, added or deleted."
echo "Build and test it with the commands you were given."
