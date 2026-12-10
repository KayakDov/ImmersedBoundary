#!/bin/bash
# Renames numerics.delta_t to numerics.total_time, and removes the two settings for a limit on the number of steps.
#
# numerics.total_time is what numerics.delta_t was: how much simulated time the whole run covers (the clock at its start
# plus this value is where it ends; on a restart it is added to the file's clock). Its description now says so, and says
# that the number of steps follows from it and numerics.time_step_size. A file that still says delta_t is refused, with the
# message that total_time is missing.
#
# Removed: numerics.maximum_number_of_time_steps and numerics.stop_run_when_maximum_number_of_time_steps_is_reached. The
# original reads ItMax and never uses it, so a run ends when its simulated time has been covered or the residuals are small,
# and the limit was an addition of this program that nothing needed: the number of steps is total_time divided by
# time_step_size. A run of exactly N steps is total_time = (N - 0.5) * time_step_size. A file that still names either
# setting is refused like any file that names a setting the program does not know. The program no longer ends a run with
# "Stopped after N steps", and the estimate and the speed report no longer speak of a step limit.
#
# Changed to match: the README and the two example files, regenerated from the table of settings; the 26 configurations in
# Tests/cfdSolver/golden_configs; every configuration that a test builds; the two check scripts in Tests/cfdSolver; and the
# tests of the removed limit: seven are deleted and two are added for what they also checked (the estimate's wording and the
# speed report's arithmetic), so ctest should count 612 where it counted 617.
#
# Run it from the project folder, the one that holds CMakeLists.txt:
#
#     bash install_total_time.sh
#
# It changes nothing unless every file that it would change is as it was after install_no_old_spellings.sh.
set -euo pipefail

if [ ! -f CMakeLists.txt ] || [ ! -d src/cfdSolver ] || [ ! -d Tests/cfdSolver ] || [ ! -d docs/cfdSolver ]; then
    echo "Run this from the project folder: the one that holds CMakeLists.txt, src/cfdSolver, Tests/cfdSolver and docs/cfdSolver." >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/change.patch" <<'__END_OF_PATCH__'
diff -ruN work14/Tests/cfdSolver/GoldenSupport.h work15/Tests/cfdSolver/GoldenSupport.h
--- work14/Tests/cfdSolver/GoldenSupport.h	2026-12-10 11:31:28.918813533 -0500
+++ work15/Tests/cfdSolver/GoldenSupport.h	2026-12-10 12:54:24.923622601 -0500
@@ -160,7 +160,7 @@
     for (size_t axis = 0; axis < 3; ++axis) integer(config.gridIntervals[axis]);
     real(1e-7); /* Eps, which cfdSolver has no setting for. */
     real(config.epsConvergence);
-    integer(config.maxIterations);
+    integer(9000); /* ItMax, which the original never uses and cfdSolver has no setting for, so Conv.dat gets the 9000 that its shipped file has. */
     real(config.timeStep);
     real(config.runDuration);
     integer(config.printEvery);
diff -ruN work14/Tests/cfdSolver/check_largest_grid.py work15/Tests/cfdSolver/check_largest_grid.py
--- work14/Tests/cfdSolver/check_largest_grid.py	2026-12-09 21:22:46.829168035 -0500
+++ work15/Tests/cfdSolver/check_largest_grid.py	2026-12-10 12:52:50.202084273 -0500
@@ -26,7 +26,7 @@
     config["numerics"]["floating_point_precision"] = os.environ.get("PRECISION", "double")
     if grid:
         config["grid_length"] = {"x": grid[0], "y": grid[1], "z": grid[2]}
-        config["numerics"]["delta_t"] = 3.5 * config["numerics"]["time_step_size"]
+        config["numerics"]["total_time"] = 3.5 * config["numerics"]["time_step_size"]
         config["numerics"]["stop_early_when_largest_residual_is_below"] = 1e-300
     path = os.path.join(folder, name)
     with open(path, "w") as f:
diff -ruN work14/Tests/cfdSolver/check_speed_prediction.py work15/Tests/cfdSolver/check_speed_prediction.py
--- work14/Tests/cfdSolver/check_speed_prediction.py	2026-12-09 21:22:46.829643514 -0500
+++ work15/Tests/cfdSolver/check_speed_prediction.py	2026-12-10 12:54:24.924249927 -0500
@@ -48,9 +48,8 @@
     config = json.loads(json.dumps(base))
     config["program"] = {"what_to_do_with_this_file": what}
     config["grid_length"] = {"x": grid, "y": grid, "z": grid}
-    config["numerics"]["delta_t"] = (steps + 0.5) * config["numerics"]["time_step_size"]
+    config["numerics"]["total_time"] = (steps + 0.5) * config["numerics"]["time_step_size"]
     config["numerics"]["stop_early_when_largest_residual_is_below"] = 1e-300
-    config["numerics"]["stop_run_when_maximum_number_of_time_steps_is_reached"] = False
     config["numerics"]["floating_point_precision"] = precision
     path = os.path.join(folder, "case_%d_%d_%s.json" % (grid, steps, what))
     with open(path, "w") as f:
diff -ruN work14/Tests/cfdSolver/golden_configs/all_3d.cpp.json work15/Tests/cfdSolver/golden_configs/all_3d.cpp.json
--- work14/Tests/cfdSolver/golden_configs/all_3d.cpp.json	2026-12-10 11:19:43.095014656 -0500
+++ work15/Tests/cfdSolver/golden_configs/all_3d.cpp.json	2026-12-10 12:54:12.813027640 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/base_example_config.json work15/Tests/cfdSolver/golden_configs/base_example_config.json
--- work14/Tests/cfdSolver/golden_configs/base_example_config.json	2026-12-10 11:19:43.108864365 -0500
+++ work15/Tests/cfdSolver/golden_configs/base_example_config.json	2026-12-10 12:54:12.813914921 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json work15/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json
--- work14/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json	2026-12-10 11:19:43.121008599 -0500
+++ work15/Tests/cfdSolver/golden_configs/bc_potential_x.cpp.json	2026-12-10 12:54:12.814245953 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json work15/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json
--- work14/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json	2026-12-10 11:19:43.132174591 -0500
+++ work15/Tests/cfdSolver/golden_configs/bc_potential_y.cpp.json	2026-12-10 12:54:12.814580635 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json work15/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json
--- work14/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json	2026-12-10 11:19:43.143632795 -0500
+++ work15/Tests/cfdSolver/golden_configs/bc_potential_z.cpp.json	2026-12-10 12:54:12.814895772 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json work15/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json
--- work14/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json	2026-12-10 11:19:43.155635689 -0500
+++ work15/Tests/cfdSolver/golden_configs/bc_temperature_x.cpp.json	2026-12-10 12:54:12.815092187 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json work15/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json
--- work14/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json	2026-12-10 11:19:43.167827101 -0500
+++ work15/Tests/cfdSolver/golden_configs/bc_temperature_y.cpp.json	2026-12-10 12:54:12.815388410 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json work15/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json
--- work14/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json	2026-12-10 11:19:43.179420145 -0500
+++ work15/Tests/cfdSolver/golden_configs/bc_temperature_z.cpp.json	2026-12-10 12:54:12.815700451 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/box_ratios.cpp.json work15/Tests/cfdSolver/golden_configs/box_ratios.cpp.json
--- work14/Tests/cfdSolver/golden_configs/box_ratios.cpp.json	2026-12-10 11:19:43.190350700 -0500
+++ work15/Tests/cfdSolver/golden_configs/box_ratios.cpp.json	2026-12-10 12:54:12.815981537 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json work15/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json
--- work14/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json	2026-12-10 11:19:43.202607198 -0500
+++ work15/Tests/cfdSolver/golden_configs/field_snapshots.cpp.json	2026-12-10 12:54:12.816323739 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/gr_high.cpp.json work15/Tests/cfdSolver/golden_configs/gr_high.cpp.json
--- work14/Tests/cfdSolver/golden_configs/gr_high.cpp.json	2026-12-10 11:19:43.214553100 -0500
+++ work15/Tests/cfdSolver/golden_configs/gr_high.cpp.json	2026-12-10 12:54:12.816675961 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/gr_low.cpp.json work15/Tests/cfdSolver/golden_configs/gr_low.cpp.json
--- work14/Tests/cfdSolver/golden_configs/gr_low.cpp.json	2026-12-10 11:19:43.226330011 -0500
+++ work15/Tests/cfdSolver/golden_configs/gr_low.cpp.json	2026-12-10 12:54:12.816907442 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/grid_030.cpp.json work15/Tests/cfdSolver/golden_configs/grid_030.cpp.json
--- work14/Tests/cfdSolver/golden_configs/grid_030.cpp.json	2026-12-10 11:19:43.237671189 -0500
+++ work15/Tests/cfdSolver/golden_configs/grid_030.cpp.json	2026-12-10 12:54:12.817078359 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/grid_050.cpp.json work15/Tests/cfdSolver/golden_configs/grid_050.cpp.json
--- work14/Tests/cfdSolver/golden_configs/grid_050.cpp.json	2026-12-10 11:19:43.249711017 -0500
+++ work15/Tests/cfdSolver/golden_configs/grid_050.cpp.json	2026-12-10 12:54:12.817349377 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/grid_100.cpp.json work15/Tests/cfdSolver/golden_configs/grid_100.cpp.json
--- work14/Tests/cfdSolver/golden_configs/grid_100.cpp.json	2026-12-10 11:19:43.262048385 -0500
+++ work15/Tests/cfdSolver/golden_configs/grid_100.cpp.json	2026-12-10 12:54:12.820606583 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/ha_high.cpp.json work15/Tests/cfdSolver/golden_configs/ha_high.cpp.json
--- work14/Tests/cfdSolver/golden_configs/ha_high.cpp.json	2026-12-10 11:19:43.282428798 -0500
+++ work15/Tests/cfdSolver/golden_configs/ha_high.cpp.json	2026-12-10 12:54:12.821158062 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/ha_low.cpp.json work15/Tests/cfdSolver/golden_configs/ha_low.cpp.json
--- work14/Tests/cfdSolver/golden_configs/ha_low.cpp.json	2026-12-10 11:19:43.295179469 -0500
+++ work15/Tests/cfdSolver/golden_configs/ha_low.cpp.json	2026-12-10 12:54:12.821939626 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/non_cubic.cpp.json work15/Tests/cfdSolver/golden_configs/non_cubic.cpp.json
--- work14/Tests/cfdSolver/golden_configs/non_cubic.cpp.json	2026-12-10 11:19:43.306241643 -0500
+++ work15/Tests/cfdSolver/golden_configs/non_cubic.cpp.json	2026-12-10 12:54:12.822685340 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json work15/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json
--- work14/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json	2026-12-10 11:19:43.318027600 -0500
+++ work15/Tests/cfdSolver/golden_configs/phys_baseline.cpp.json	2026-12-10 12:54:12.824114411 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json work15/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json
--- work14/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json	2026-12-10 11:19:43.331323370 -0500
+++ work15/Tests/cfdSolver/golden_configs/potential_thomas.cpp.json	2026-12-10 12:54:12.825147979 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/pr_high.cpp.json work15/Tests/cfdSolver/golden_configs/pr_high.cpp.json
--- work14/Tests/cfdSolver/golden_configs/pr_high.cpp.json	2026-12-10 11:19:43.344624875 -0500
+++ work15/Tests/cfdSolver/golden_configs/pr_high.cpp.json	2026-12-10 12:54:12.825488458 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/pr_low.cpp.json work15/Tests/cfdSolver/golden_configs/pr_low.cpp.json
--- work14/Tests/cfdSolver/golden_configs/pr_low.cpp.json	2026-12-10 11:19:43.358143258 -0500
+++ work15/Tests/cfdSolver/golden_configs/pr_low.cpp.json	2026-12-10 12:54:12.825784080 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/print_every_100.cpp.json work15/Tests/cfdSolver/golden_configs/print_every_100.cpp.json
--- work14/Tests/cfdSolver/golden_configs/print_every_100.cpp.json	2026-12-10 11:19:43.372188443 -0500
+++ work15/Tests/cfdSolver/golden_configs/print_every_100.cpp.json	2026-12-10 12:54:12.825964501 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 100
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json work15/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json
--- work14/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json	2026-12-10 11:19:43.386148658 -0500
+++ work15/Tests/cfdSolver/golden_configs/temperature_stationary.cpp.json	2026-12-10 12:54:12.826178578 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/time_averaging.cpp.json work15/Tests/cfdSolver/golden_configs/time_averaging.cpp.json
--- work14/Tests/cfdSolver/golden_configs/time_averaging.cpp.json	2026-12-10 11:19:43.398715845 -0500
+++ work15/Tests/cfdSolver/golden_configs/time_averaging.cpp.json	2026-12-10 12:54:12.826346426 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 0.0001,
-    "delta_t": 0.1,
+    "total_time": 0.1,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/golden_configs/time_step_half.cpp.json work15/Tests/cfdSolver/golden_configs/time_step_half.cpp.json
--- work14/Tests/cfdSolver/golden_configs/time_step_half.cpp.json	2026-12-10 11:19:43.412631143 -0500
+++ work15/Tests/cfdSolver/golden_configs/time_step_half.cpp.json	2026-12-10 12:54:12.826522998 -0500
@@ -13,9 +13,8 @@
   },
   "numerics": {
     "time_step_size": 5e-05,
-    "delta_t": 0.05,
+    "total_time": 0.05,
     "stop_early_when_largest_residual_is_below": 1e-06,
-    "maximum_number_of_time_steps": 9000,
     "print_every_n_steps": 1000
   },
   "temperature": {
diff -ruN work14/Tests/cfdSolver/test_alex_defaults.cpp work15/Tests/cfdSolver/test_alex_defaults.cpp
--- work14/Tests/cfdSolver/test_alex_defaults.cpp	2026-12-10 11:01:14.317365878 -0500
+++ work15/Tests/cfdSolver/test_alex_defaults.cpp	2026-12-10 12:55:30.471840683 -0500
@@ -192,15 +192,11 @@
          main + ":76 `DGr = DGr / Hartmann` is a comment", {}, {}},
 
         {"numerics.time_step_size", Kind::ReadFromConvDat, convDat("Htime"), main + ":55 reads Htime from Conv.dat", {"Htime"}, {}},
-        {"numerics.delta_t", Kind::MustBeGiven, convDat("Time"), main + ":55 reads Time from Conv.dat", {"Time"}, {}},
+        {"numerics.total_time", Kind::MustBeGiven, convDat("Time"), main + ":55 reads Time from Conv.dat", {"Time"}, {}},
         {"numerics.stop_early_when_largest_residual_is_below", Kind::ReadFromConvDat, convDat("EpsCnv"),
          main + ":53 reads EpsCnv from Conv.dat; " + time + ":109 stops once the largest residual is below it", {"EpsCnv"}, {}},
         {"numerics.include_pressure_correction_residual_in_stop_test", Kind::DecidedBySource, constant(false),
          time + ":107 tests max(RNSx, RNSy, RNSz, RTmpr); the variant with RDP is a comment", {}, {}},
-        {"numerics.maximum_number_of_time_steps", Kind::ReadFromConvDat, convDatWholeNumber("ItMax"),
-         main + ":54 reads ItMax from Conv.dat", {"ItMax"}, {}},
-        {"numerics.stop_run_when_maximum_number_of_time_steps_is_reached", Kind::DecidedBySource, constant(false),
-         main + ":54 reads ItMax and lines 67 and 72 print it; " + time + ":109 and :111 are the only two ways out of the time loop and neither looks at it", {}, {}},
         {"numerics.print_every_n_steps", Kind::ReadFromConvDat, convDatWholeNumber("Iprint"),
          main + ":56 reads Iprint from Conv.dat; " + time + ":93 to :103 print every Iprint steps", {"Iprint"}, {}},
         {"numerics.floating_point_precision", Kind::NothingLikeItThere, constant("double"),
@@ -398,7 +394,8 @@
 
 /**
  * Every setting is placed in one of the original's three ways of deciding things, exactly once, and every variable that Conv.dat
- * gives has a setting except the number of CPUs, which has no meaning on a GPU.
+ * gives has a setting except the ones that nothing in the original uses (ItMax among them: the original has no limit on steps) and
+ * the number of CPUs, which has no meaning on a GPU.
  */
 TEST(AlexDefaultsTest, EverySettingIsPlacedExactlyOnceAndEveryConvDatVariableHasASetting) {
     std::set<std::string> placed;
@@ -409,7 +406,7 @@
     }
     for (const Setting& setting : config_schema::allSettings()) EXPECT_TRUE(placed.count(setting.path())) << setting.path() << " is not in the table of what the original does";
 
-    std::set<std::string> covered{"Ncpus", "Eps", "Bi", "Iexcl"}; // The original reads these and nothing uses them, so this program has no setting for them.
+    std::set<std::string> covered{"Ncpus", "Eps", "Bi", "Iexcl", "ItMax"}; // The original reads these and nothing uses them, so this program has no setting for them.
     for (const Row& row : theOriginalsBehaviour())
         for (const std::string& variable : row.convDatVariables) covered.insert(variable);
     EXPECT_EQ(covered, ConvDat(kOriginalConvDat).names()) << "a variable that Conv.dat gives has no setting, or the table names one it does not give";
@@ -448,9 +445,6 @@
         ASSERT_NE(setting, nullptr) << row.path;
         EXPECT_EQ(setting->fortranOrigin.rfind("None", 0), 0u) << row.path << " is documented as replacing: " << setting->fortranOrigin;
     }
-    const Setting* stepLimit = settingAt("numerics.stop_run_when_maximum_number_of_time_steps_is_reached");
-    ASSERT_NE(stepLimit, nullptr);
-    EXPECT_EQ(stepLimit->fortranOrigin.rfind("None", 0), 0u) << "the original has no step limit, so the switch for one is new";
 }
 
 /**
diff -ruN work14/Tests/cfdSolver/test_config.cpp work15/Tests/cfdSolver/test_config.cpp
--- work14/Tests/cfdSolver/test_config.cpp	2026-12-10 11:28:29.978730047 -0500
+++ work15/Tests/cfdSolver/test_config.cpp	2026-12-10 12:54:24.924609579 -0500
@@ -49,8 +49,8 @@
     "prandtl": 0.054, "hartmann": 1000.0
   },
   "numerics": {
-    "stop_early_when_largest_residual_is_below": 0.000001, "maximum_number_of_time_steps": 9000,
-    "time_step_size": 0.0001, "delta_t": 0.1, "print_every_n_steps": 1000
+    "stop_early_when_largest_residual_is_below": 0.000001,
+    "time_step_size": 0.0001, "total_time": 0.1, "print_every_n_steps": 1000
   },
   "diagnostics": { "print_conservation_checks_to_terminal": false },
   "temperature": { "solve_as_stationary_without_time_derivative": false },
@@ -87,7 +87,6 @@
     EXPECT_EQ(cfg.prandtl, 0.054);
     EXPECT_EQ(cfg.hartmann, 1000.0);
     EXPECT_EQ(cfg.epsConvergence, 0.000001);
-    EXPECT_EQ(cfg.maxIterations, 9000);
     EXPECT_EQ(cfg.timeStep, 0.0001);
     EXPECT_EQ(cfg.runDuration, 0.1);
     EXPECT_EQ(cfg.printEvery, 1000);
@@ -131,7 +130,7 @@
         R"({"physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
         R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
         R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "," +
-        R"("numerics":{"delta_t":0.1}})");
+        R"("numerics":{"total_time":0.1}})");
 
     try {
         SimulationConfig::loadFromFile(file.path());
@@ -145,7 +144,7 @@
     TempJsonFile file("test_bad_bc.json",
         R"({"grid_length":{"x":10,"y":10,"z":10},)"
         R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
-        R"("numerics":{"delta_t":0.1},)"
+        R"("numerics":{"total_time":0.1},)"
         R"("temperature_boundary":)" + wallsJson("neuman", "dirichlet", "dirichlet") + "," +
         R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");
 
@@ -162,7 +161,7 @@
     TempJsonFile file("test_minimal.json",
         R"({"grid_length":{"x":20,"y":20,"z":20},)"
         R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1e7,"prandtl":0.054,"hartmann":1000},)"
-        R"("numerics":{"delta_t":0.05},)"
+        R"("numerics":{"total_time":0.05},)"
         R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
         R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");
 
diff -ruN work14/Tests/cfdSolver/test_config_restart.cpp work15/Tests/cfdSolver/test_config_restart.cpp
--- work14/Tests/cfdSolver/test_config_restart.cpp	2026-12-10 11:28:55.597221193 -0500
+++ work15/Tests/cfdSolver/test_config_restart.cpp	2026-12-10 12:52:50.204156815 -0500
@@ -18,7 +18,7 @@
   "grid_length": { "x": 8, "y": 8, "z": 8 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
-  "numerics": { "delta_t": 0.01 },
+  "numerics": { "total_time": 0.01 },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })") +
            (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
diff -ruN work14/Tests/cfdSolver/test_config_schema.cpp work15/Tests/cfdSolver/test_config_schema.cpp
--- work14/Tests/cfdSolver/test_config_schema.cpp	2026-12-10 11:38:29.327938182 -0500
+++ work15/Tests/cfdSolver/test_config_schema.cpp	2026-12-10 12:54:36.649261023 -0500
@@ -658,37 +658,6 @@
     }
 }
 
-/**
- * The original reads ItMax and never compares anything with it, so a run of the original has no step limit. The limit is therefore off
- * unless the file turns it on, and giving the number alone must not end a run: a file that does that asks for what the original does.
- */
-TEST(ConfigSchemaTest, TheStepLimitEndsARunOnlyWhenTheFileTurnsItOn) {
-    json document = fullDocument();
-    document["numerics"].erase("stop_run_when_maximum_number_of_time_steps_is_reached");
-
-    document["numerics"]["maximum_number_of_time_steps"] = 7;
-    const SimulationConfig numberAlone = load(document);
-    EXPECT_EQ(numberAlone.maxIterations, 7);
-    EXPECT_FALSE(numberAlone.enforceMaxIterations) << "the number alone must not end a run, as ItMax does not end the original's";
-
-    document["numerics"]["stop_run_when_maximum_number_of_time_steps_is_reached"] = true;
-    const SimulationConfig switchedOn = load(document);
-    EXPECT_EQ(switchedOn.maxIterations, 7);
-    EXPECT_TRUE(switchedOn.enforceMaxIterations);
-
-    document["numerics"]["stop_run_when_maximum_number_of_time_steps_is_reached"] = false;
-    EXPECT_FALSE(load(document).enforceMaxIterations);
-
-    EXPECT_FALSE(SimulationConfig{}.enforceMaxIterations);
-    EXPECT_EQ(SimulationConfig{}.maxIterations, 9000) << "the ItMax of the Conv.dat the original ships with";
-    const Setting* limit = nullptr;
-    for (const Setting& setting : config_schema::allSettings())
-        if (setting.name == "stop_run_when_maximum_number_of_time_steps_is_reached") limit = &setting;
-    ASSERT_NE(limit, nullptr);
-    EXPECT_FALSE(limit->valueOf(SimulationConfig{}).get<bool>()) << "the documented default must be the program's";
-    for (config_schema::ExampleFor machine : bothMachines()) EXPECT_FALSE(limit->exampleValueFor(machine).get<bool>()) << "the example files must show the default";
-}
-
 TEST(ConfigSchemaTest, RangesKnowTheirLimitsAndDescribeThemInWords) {
     config_schema::Range unbounded;
     EXPECT_TRUE(unbounded.contains(-1e300));
@@ -743,7 +712,7 @@
 }
 
 TEST(ConfigSchemaTest, ClosestNamesSuggestsSimilarNamesAndNothingForUnrelatedOnes) {
-    const std::vector<std::string> names = {"time_step_size", "total_time_to_run", "maximum_number_of_time_steps"};
+    const std::vector<std::string> names = {"time_step_size", "total_time", "write_checkpoint_every_this_many_time_steps"};
     const std::vector<std::string> close = config_schema::closestNames("time_step_siz", names);
     ASSERT_FALSE(close.empty());
     EXPECT_EQ(close.front(), "time_step_size");
diff -ruN work14/Tests/cfdSolver/test_default_run.cu work15/Tests/cfdSolver/test_default_run.cu
--- work14/Tests/cfdSolver/test_default_run.cu	2026-12-10 11:35:12.860103524 -0500
+++ work15/Tests/cfdSolver/test_default_run.cu	2026-12-10 12:53:56.443159387 -0500
@@ -84,7 +84,7 @@
   "grid_length": { "x": 6, "y": 6, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
-  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0)" + more.numerics + R"( },
+  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": 0)" + more.numerics + R"( },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" + outputSectionHolding(more.output) + more.restartSection + R"(,
   "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 +
@@ -213,7 +213,7 @@
  */
 std::vector<Change> theTinyCase() {
     return {{"/grid_length/x", 6}, {"/grid_length/y", 6}, {"/grid_length/z", 6}, {"/physics/grashof", 1000.0}, {"/physics/hartmann", 10.0},
-            {"/numerics/delta_t", 5.5e-4}, {"/numerics/stop_early_when_largest_residual_is_below", 0}, {"/numerics/print_every_n_steps", 2}};
+            {"/numerics/total_time", 5.5e-4}, {"/numerics/stop_early_when_largest_residual_is_below", 0}, {"/numerics/print_every_n_steps", 2}};
 }
 
 /**
@@ -284,13 +284,13 @@
  * With nothing but what Conv.dat must give, a run is the original's run: the screen shows the starting Nusselt number and kinetic
  * energy and, at the end, how long the integration took; Conv.out holds the three mesh tables; every step adds a line to Serie.dat
  * and to History.dat; the restart file is written in the original's format as well as this program's own; the files the original
- * opens and never writes exist and are empty; no check of conservation is printed; and the run goes on past ItMax, which the
- * original never looks at, until the simulated time has been advanced.
+ * opens and never writes exist and are empty; no check of conservation is printed; and the run goes on until the simulated time
+ * has been advanced.
  */
 TEST(DefaultRunTest, AFileThatGivesOnlyWhatConvDatMustGiveRunsAsTheOriginalDoes) {
     if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
     const TemporaryFolder folders;
-    const FinishedRun run = runOf(folders, "defaults", {R"(, "maximum_number_of_time_steps": 3)", "", ""});
+    const FinishedRun run = runOf(folders, "defaults", {"", "", ""});
 
     EXPECT_TRUE(contains(run.terminal, " Initial: Nu=")) << run.terminal;
     EXPECT_TRUE(contains(run.terminal, "   Ekin=")) << run.terminal;
@@ -305,9 +305,8 @@
     EXPECT_TRUE(contains(run.convOut, "          Y mesh\n")) << run.convOut;
     EXPECT_TRUE(contains(run.convOut, "          Z mesh\n")) << run.convOut;
     EXPECT_TRUE(contains(run.convOut, "Nusselt number  =")) << run.convOut;
-    EXPECT_FALSE(contains(run.convOut, "Stopped after")) << "nothing in the original stops a run at ItMax";
 
-    EXPECT_EQ(run.linesOf("Serie.dat"), 6) << "one line per step, and the run does not stop at the 3 steps that ItMax names";
+    EXPECT_EQ(run.linesOf("Serie.dat"), 6) << "one line per step, and the simulated time of these tests takes six steps";
     EXPECT_EQ(run.linesOf("History.dat"), 6);
 
     EXPECT_TRUE(run.left("checkpoint.cfdc"));
@@ -354,32 +353,6 @@
 }
 
 /**
- * The original has no step limit, so a file may add one: with the switch on, a run ends at the limit, says so in Conv.out, and
- * has written the lines of the steps it took.
- */
-TEST(DefaultRunTest, TheStepLimitEndsARunWhenTheFileTurnsItOn) {
-    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
-    const TemporaryFolder folders;
-    const FinishedRun run = runOf(folders, "step_limit", {R"(, "maximum_number_of_time_steps": 3, "stop_run_when_maximum_number_of_time_steps_is_reached": true)", "", ""});
-    EXPECT_EQ(run.linesOf("Serie.dat"), 3);
-    EXPECT_TRUE(contains(run.convOut, "Stopped after 3 steps")) << run.convOut;
-    EXPECT_TRUE(run.left("checkpoint.cfdc")) << "a run that ends at the limit still writes its final state";
-}
-
-/**
- * The step that reaches the limit may also be the step that completes the simulated time. The run has then done everything it was
- * asked, so it says nothing of a limit that stopped it. The six steps are those that the simulated time of these tests takes at the
- * default time step.
- */
-TEST(DefaultRunTest, ALimitReachedOnTheStepThatCompletesTheTimeIsNotReportedAsAStop) {
-    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
-    const TemporaryFolder folders;
-    const FinishedRun run = runOf(folders, "limit_and_end_together", {R"(, "maximum_number_of_time_steps": 6, "stop_run_when_maximum_number_of_time_steps_is_reached": true)", "", ""});
-    EXPECT_EQ(run.linesOf("Serie.dat"), 6);
-    EXPECT_FALSE(contains(run.convOut, "Stopped after")) << run.convOut;
-}
-
-/**
  * The original opens Cpu.dat and writes nothing to it, so by default it is empty; the setting that fills it puts the integration's
  * wall-clock seconds in it, one line, and the screen line is there whether or not the file is filled.
  */
diff -ruN work14/Tests/cfdSolver/test_field_sharing.cu work15/Tests/cfdSolver/test_field_sharing.cu
--- work14/Tests/cfdSolver/test_field_sharing.cu	2026-12-10 11:35:31.298595669 -0500
+++ work15/Tests/cfdSolver/test_field_sharing.cu	2026-12-10 12:52:50.202500968 -0500
@@ -75,7 +75,7 @@
     const std::string neumann = R"({ "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })";
     return R"({ "grid_length": { "x": 8, "y": 9, "z": 10 },
         "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
-        "numerics": { "delta_t": 0.002, "stop_early_when_largest_residual_is_below": 0 },
+        "numerics": { "total_time": 0.002, "stop_early_when_largest_residual_is_below": 0 },
         "temperature_boundary": )" + neumann + R"(, "electric_potential_boundary": )" + neumann + more + " }";
 }
 
diff -ruN work14/Tests/cfdSolver/test_field_snapshots_during_run.cu work15/Tests/cfdSolver/test_field_snapshots_during_run.cu
--- work14/Tests/cfdSolver/test_field_snapshots_during_run.cu	2026-12-10 11:35:47.515936948 -0500
+++ work15/Tests/cfdSolver/test_field_snapshots_during_run.cu	2026-12-10 12:52:50.204581082 -0500
@@ -49,9 +49,9 @@
 
 constexpr double kBytesPerPoint = 54.0; ///< What each grid point of a snapshot file costs, as the documentation says: three positions and the value, each in the format 12.5E, on two lines.
 
-constexpr double kSixSteps = 5.5e-4;  ///< numerics.delta_t of a run of six steps: at the default step of 1e-4 the sixth is the first whose clock is not below it.
-constexpr double kFourSteps = 3.5e-4; ///< numerics.delta_t of a run of four steps.
-constexpr double kTwoSteps = 1.5e-4;  ///< numerics.delta_t of a run of two steps.
+constexpr double kSixSteps = 5.5e-4;  ///< numerics.total_time of a run of six steps: at the default step of 1e-4 the sixth is the first whose clock is not below it.
+constexpr double kFourSteps = 3.5e-4; ///< numerics.total_time of a run of four steps.
+constexpr double kTwoSteps = 1.5e-4;  ///< numerics.total_time of a run of two steps.
 
 constexpr double kSameFlow = 1e-4; ///< How closely two files of one flow must agree, as a fraction of the largest value in them: the files carry six digits, so rounding alone is a twentieth of this, and room is left for a GPU whose sums are not reproduced to the last digit.
 constexpr double kSameRun = 1e-10; ///< How closely two runs that go through the same arithmetic must agree.
@@ -98,7 +98,7 @@
     std::array<int, 3> intervals;             ///< The grid.
     std::optional<int> snapshotEvery;         ///< The setting under test; none leaves it out of the file.
     bool endOfRunSnapshots;                   ///< output.write_tecplot_field_snapshots_at_end_of_run.
-    double simulatedTime;                     ///< numerics.delta_t, the time the run adds to its clock.
+    double simulatedTime;                     ///< numerics.total_time, the time the run adds to its clock.
     std::optional<std::string> restartFile;   ///< The restart file to resume from, or none for a fresh start.
     bool resetClock;                          ///< restart.reset_clock_to_zero_after_reading, which counts only with a restart file.
 };
@@ -138,7 +138,7 @@
            R"(, "z": )" + std::to_string(settings.intervals[2]) + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
-  "numerics": { "delta_t": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
+  "numerics": { "total_time": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
diff -ruN work14/Tests/cfdSolver/test_history_probes.cu work15/Tests/cfdSolver/test_history_probes.cu
--- work14/Tests/cfdSolver/test_history_probes.cu	2026-12-10 11:36:25.621450995 -0500
+++ work15/Tests/cfdSolver/test_history_probes.cu	2026-12-10 12:52:50.206672544 -0500
@@ -44,8 +44,8 @@
 
 constexpr std::array<int, 3> kIntervals = {4, 5, 6}; ///< Intervals along x, y and z of the tests' grid, all different so that the three axes cannot be mixed up.
 
-constexpr double kSixSteps = 5.5e-4; ///< numerics.delta_t of a run of six steps: at the default step of 1e-4 the sixth is the first whose clock is not below it.
-constexpr double kTwoSteps = 1.5e-4; ///< numerics.delta_t of a run of two steps.
+constexpr double kSixSteps = 5.5e-4; ///< numerics.total_time of a run of six steps: at the default step of 1e-4 the sixth is the first whose clock is not below it.
+constexpr double kTwoSteps = 1.5e-4; ///< numerics.total_time of a run of two steps.
 
 constexpr double kSameNumber = 1e-13; ///< How closely a number printed with 15 significant digits agrees with the number it was printed from.
 constexpr double kSameRun = 1e-10;    ///< How closely two runs that go through the same arithmetic must agree.
@@ -101,7 +101,7 @@
     double widthRatio;          ///< physics.width_ratio.
     std::string historyProbe;   ///< Whole sections of the history probe settings, each beginning with a comma, or nothing to give none.
     std::string outputEntries;  ///< Further entries of the output section, each beginning with a comma, or nothing.
-    double simulatedTime;       ///< numerics.delta_t, the time the run adds to its clock.
+    double simulatedTime;       ///< numerics.total_time, the time the run adds to its clock.
     int gpuOfVelocityZ;         ///< The GPU that holds the z velocity; every other field is on GPU 0.
 };
 
@@ -144,7 +144,7 @@
   "physics": { "aspect_ratio": )" + exactText(settings.aspectRatio) + R"(, "width_ratio": )" + exactText(settings.widthRatio) +
            R"(, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
-  "numerics": { "delta_t": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" +
+  "numerics": { "total_time": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" +
            settings.precision + R"(" },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
diff -ruN work14/Tests/cfdSolver/test_initial_fields_file.cpp work15/Tests/cfdSolver/test_initial_fields_file.cpp
--- work14/Tests/cfdSolver/test_initial_fields_file.cpp	2026-12-10 11:29:05.469114526 -0500
+++ work15/Tests/cfdSolver/test_initial_fields_file.cpp	2026-12-10 12:52:50.202957146 -0500
@@ -432,7 +432,7 @@
     return std::string(R"({
   "grid_length": { "x": 2, "y": 3, "z": 4 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
-  "numerics": { "delta_t": 0.01, "floating_point_precision": ")") +
+  "numerics": { "total_time": 0.01, "floating_point_precision": ")") +
            precision + R"(" },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" +
diff -ruN work14/Tests/cfdSolver/test_initial_fields_run.cu work15/Tests/cfdSolver/test_initial_fields_run.cu
--- work14/Tests/cfdSolver/test_initial_fields_run.cu	2026-12-10 11:36:44.069201483 -0500
+++ work15/Tests/cfdSolver/test_initial_fields_run.cu	2026-12-10 12:52:50.204894871 -0500
@@ -125,7 +125,7 @@
   "grid_length": { "x": )" + cells + R"(, "y": )" + cells + R"(, "z": )" + cells + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
-  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
+  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   )" + initial + restart + R"(,
diff -ruN work14/Tests/cfdSolver/test_measure_speed.cu work15/Tests/cfdSolver/test_measure_speed.cu
--- work14/Tests/cfdSolver/test_measure_speed.cu	2026-12-10 11:37:12.060414958 -0500
+++ work15/Tests/cfdSolver/test_measure_speed.cu	2026-12-10 12:52:50.203949696 -0500
@@ -136,7 +136,7 @@
   "grid_length": { "x": 4, "y": 5, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
-  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + precision + R"(" },
+  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + precision + R"(" },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
diff -ruN work14/Tests/cfdSolver/test_residual_measurement.cu work15/Tests/cfdSolver/test_residual_measurement.cu
--- work14/Tests/cfdSolver/test_residual_measurement.cu	2026-12-10 11:37:21.242886806 -0500
+++ work15/Tests/cfdSolver/test_residual_measurement.cu	2026-12-10 12:52:50.204319354 -0500
@@ -143,7 +143,7 @@
   "grid_length": { "x": 6, "y": 6, "z": 6 },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
                "prandtl": 0.054, "hartmann": 10.0 },
-  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": )" + stopBelow + R"(, "print_every_n_steps": 2 },
+  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": )" + stopBelow + R"(, "print_every_n_steps": 2 },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
diff -ruN work14/Tests/cfdSolver/test_resource_estimate.cpp work15/Tests/cfdSolver/test_resource_estimate.cpp
--- work14/Tests/cfdSolver/test_resource_estimate.cpp	2026-12-10 11:01:14.341649805 -0500
+++ work15/Tests/cfdSolver/test_resource_estimate.cpp	2026-12-10 12:55:03.720673373 -0500
@@ -119,7 +119,7 @@
 /**
  * @brief Expects every setting named in `text` to exist.
  *
- * A word is taken as the name of a setting when it joins a section's name to a setting's name with a dot, as `numerics.delta_t` does, or when it has the
+ * A word is taken as the name of a setting when it joins a section's name to a setting's name with a dot, as `numerics.total_time` does, or when it has the
  * long snake-case shape that the settings have; the first kind must be a setting's path or a section's, and the second a setting's name.
  */
 void expectSettingNamesToExist(const std::string& text) {
@@ -223,28 +223,6 @@
     EXPECT_NEAR((double)steps, 1e13, 1e13 * 1e-9) << "ten trillion steps are not stepped through to be counted";
 }
 
-TEST(ResourceEstimateTest, TheStepLimitCapsTheCountWhenTheRunEnforcesIt) {
-    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
-    Estimate estimate = resource_estimate::estimate(config);
-    EXPECT_EQ(estimate.steps, 1000);
-    EXPECT_FALSE(estimate.stopsAtStepLimit);
-
-    config.maxIterations = 50;
-    estimate = resource_estimate::estimate(config);
-    EXPECT_EQ(estimate.steps, 1000) << "a limit that the run does not enforce stops nothing, as in the original";
-    EXPECT_FALSE(estimate.stopsAtStepLimit);
-
-    config.enforceMaxIterations = true;
-    estimate = resource_estimate::estimate(config);
-    EXPECT_EQ(estimate.steps, 50);
-    EXPECT_TRUE(estimate.stopsAtStepLimit);
-
-    config.maxIterations = 5000;
-    estimate = resource_estimate::estimate(config);
-    EXPECT_EQ(estimate.steps, 1000) << "a limit above the number of steps changes nothing";
-    EXPECT_FALSE(estimate.stopsAtStepLimit);
-}
-
 TEST(ResourceEstimateTest, GpuMemoryOfASmallGridIsTheSumOfItsArrays) {
     SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
     const Estimate estimate = resource_estimate::estimate(config);
@@ -579,7 +557,7 @@
     EXPECT_TRUE(says(text, "GPU memory, in double precision on a grid of 4 x 4 x 4 intervals:")) << text;
     EXPECT_TRUE(says(text, "GPU 0: 21.4 KiB (fields 14.1 KiB, solver matrices 6.99 KiB, mesh 320 B)")) << text;
     EXPECT_TRUE(says(text, "holding gpu.temperature, gpu.velocity.x, gpu.velocity.y, gpu.velocity.z, gpu.pressure, gpu.electric_potential.")) << text;
-    EXPECT_TRUE(says(text, "Time steps: at most 1000 (numerics.delta_t 0.1 divided by numerics.time_step_size 0.0001)")) << text;
+    EXPECT_TRUE(says(text, "Time steps: at most 1000 (numerics.total_time 0.1 divided by numerics.time_step_size 0.0001)")) << text;
 }
 
 TEST(ResourceEstimateTest, TheReportWritesTheDurationAndTheTimeStepWithFourSignificantDigits) {
@@ -588,7 +566,7 @@
     config.timeStep = 0.0001234567;
     const Estimate estimate = resource_estimate::estimate(config);
     const std::string text = render(estimate, oneGpu(kPlentiful));
-    EXPECT_TRUE(says(text, "Time steps: at most " + std::to_string(estimate.steps) + " (numerics.delta_t 0.1235 divided by numerics.time_step_size 0.0001235)")) << text;
+    EXPECT_TRUE(says(text, "Time steps: at most " + std::to_string(estimate.steps) + " (numerics.total_time 0.1235 divided by numerics.time_step_size 0.0001235)")) << text;
 }
 
 TEST(ResourceEstimateTest, TheReportSaysWhetherTheGpuHasRoomAtTheBoundaries) {
@@ -727,8 +705,6 @@
 
 TEST(ResourceEstimateTest, EverySettingTheReportNamesIsARealSetting) {
     SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
-    config.enforceMaxIterations = true;
-    config.maxIterations = 20;
     for (const Precision precision : {Precision::Double, Precision::Single}) {
         config.precision = precision;
         const Estimate estimate = resource_estimate::estimate(config);
@@ -736,19 +712,12 @@
         expectSettingNamesToExist(render(estimate, oneGpu(kPlentiful)));
         expectSettingNamesToExist(render(estimate, machineWith(0, {}, std::nullopt, std::nullopt)));
     }
-    config.enforceMaxIterations = false;
-    expectSettingNamesToExist(render(resource_estimate::estimate(config), oneGpu(kPlentiful)));
 }
 
-TEST(ResourceEstimateTest, TheReportSaysWhereTheStepLimitCameFrom) {
-    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
-    std::string text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
+TEST(ResourceEstimateTest, TheReportSaysThatAnEarlyStopMeansFewerStepsAndHowToFindOutHowLongTheyTake) {
+    const SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
+    const std::string text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
     EXPECT_TRUE(says(text, "fewer if every residual falls below numerics.stop_early_when_largest_residual_is_below first")) << text;
-    config.enforceMaxIterations = true;
-    config.maxIterations = 20;
-    text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
-    EXPECT_TRUE(says(text, "Time steps: at most 20")) << text;
-    EXPECT_TRUE(says(text, "the limit that numerics.maximum_number_of_time_steps sets")) << text;
     EXPECT_TRUE(says(text, "set program.what_to_do_with_this_file to \"measure_speed\" in the file and run it again")) << "it says how to find out how long they take";
 }
 
@@ -803,13 +772,12 @@
     EXPECT_TRUE(says(text, "Stepping: 51.2 ms a step in double precision, the mean of 10 steps")) << text;
 }
 
-TEST(SpeedReportTest, ARunThatEndsAtTheStepLimitSaysSo) {
+TEST(SpeedReportTest, TheRunLineMultipliesTheTimeOfAStepByTheNumberOfStepsAndSaysAnEarlyStopTakesFewer) {
     SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
-    config.enforceMaxIterations = true;
-    config.maxIterations = 200;
+    config.runDuration = 199.5 * config.timeStep;
     const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
     EXPECT_TRUE(says(text, "The run: at most 200 steps, so about 10.2 s of stepping")) << text;
-    EXPECT_TRUE(says(text, "That is the limit that numerics.maximum_number_of_time_steps sets")) << text;
+    EXPECT_TRUE(says(text, "It takes fewer steps if every residual falls below numerics.stop_early_when_largest_residual_is_below first")) << text;
 }
 
 TEST(SpeedReportTest, LongRunsAreWrittenInTheUnitAPersonThinksIn) {
@@ -836,13 +804,9 @@
 TEST(SpeedReportTest, NoLineIsWiderThanAHundredColumnsAndEverySettingNamedIsReal) {
     SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
     config.runConservationChecks = true;
-    config.enforceMaxIterations = true;
-    config.maxIterations = 200;
     const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
     expectLinesToFit(text);
     expectSettingNamesToExist(text);
-    config.enforceMaxIterations = false;
-    expectSettingNamesToExist(renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config));
 }
 
 /// The plan of the command times at least three steps and at most twenty, and goes on past three while the timed steps have taken less than ten seconds.
diff -ruN work14/Tests/cfdSolver/test_resource_estimate_runs.cu work15/Tests/cfdSolver/test_resource_estimate_runs.cu
--- work14/Tests/cfdSolver/test_resource_estimate_runs.cu	2026-12-10 11:37:54.483654759 -0500
+++ work15/Tests/cfdSolver/test_resource_estimate_runs.cu	2026-12-10 12:54:06.090875242 -0500
@@ -131,7 +131,7 @@
            std::to_string(options.intervalsZ) + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "apply_tanh_clustering_towards_walls": false },
-  "numerics": { "delta_t": 5.5e-4, "floating_point_precision": ")" + options.precision + R"(", "print_every_n_steps": 2)" + options.numericsEntries + R"( },
+  "numerics": { "total_time": 5.5e-4, "floating_point_precision": ")" + options.precision + R"(", "print_every_n_steps": 2)" + options.numericsEntries + R"( },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
@@ -411,21 +411,6 @@
     expectEstimateToMatchFiles(estimate, folder, true);
 }
 
-TEST_F(ResourceEstimateRunTest, ARunThatEndsAtTheStepLimitTakesTheStepsTheEstimateSays) {
-    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
-    const TemporaryFolder folders;
-    const std::string folder = folders.inside("step_limit").string();
-    RunOptions options = everythingOn("double");
-    options.numericsEntries = R"(, "stop_early_when_largest_residual_is_below": 0, "stop_run_when_maximum_number_of_time_steps_is_reached": true, "maximum_number_of_time_steps": 4)";
-    const SimulationConfig config = configOf(folder, options);
-    runQuietly(config);
-    const Estimate estimate = resource_estimate::estimate(config);
-    EXPECT_EQ(estimate.steps, 4);
-    EXPECT_TRUE(estimate.stopsAtStepLimit);
-    EXPECT_EQ(linesOf(folder + "/Serie.dat"), 4u);
-    expectEstimateToMatchFiles(estimate, folder, false);
-}
-
 namespace {
 
 /// @return What the GPU `device` has free, in bytes.
diff -ruN work14/Tests/cfdSolver/test_single_precision.cu work15/Tests/cfdSolver/test_single_precision.cu
--- work14/Tests/cfdSolver/test_single_precision.cu	2026-12-10 11:37:59.846087057 -0500
+++ work15/Tests/cfdSolver/test_single_precision.cu	2026-12-10 12:52:50.203715529 -0500
@@ -286,7 +286,7 @@
     std::string precision;       ///< `single` or `double`.
     int cells;                   ///< Intervals along each axis.
     double clusteringStrength;   ///< The strength of the tanh clustering of the mesh.
-    double timeToAdvance;        ///< numerics.delta_t; a number of time steps of 1e-4 and a half, so that the number of steps is not a matter of rounding.
+    double timeToAdvance;        ///< numerics.total_time; a number of time steps of 1e-4 and a half, so that the number of steps is not a matter of rounding.
     std::string restartFile;     ///< The restart file to resume from, or empty for a fresh start.
 };
 
@@ -299,7 +299,7 @@
   "grid_length": { "x": )" + cells + R"(, "y": )" + cells + R"(, "z": )" + cells + R"( },
   "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
   "mesh": { "tanh_clustering_strength_for_all_axes": )" + std::to_string(settings.clusteringStrength) + R"( },
-  "numerics": { "delta_t": )" + std::to_string(settings.timeToAdvance) + R"(, "stop_early_when_largest_residual_is_below": 0,
+  "numerics": { "total_time": )" + std::to_string(settings.timeToAdvance) + R"(, "stop_early_when_largest_residual_is_below": 0,
                 "floating_point_precision": ")" + settings.precision + R"(" },
   "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
   "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" + restart + R"(,
diff -ruN work14/docs/cfdSolver/README_Alex_CFD_ENGINE.md work15/docs/cfdSolver/README_Alex_CFD_ENGINE.md
--- work14/docs/cfdSolver/README_Alex_CFD_ENGINE.md	2026-12-10 11:27:31.106436954 -0500
+++ work15/docs/cfdSolver/README_Alex_CFD_ENGINE.md	2026-12-10 12:57:10.006255537 -0500
@@ -46,9 +46,8 @@
 - `"measure_speed"` says how long the run will take. It builds the run as a run would, takes 3 steps to warm up, times from 3 to 20 steps
   (it stops once 10 seconds have been spent), multiplies the mean time of a step by the number of steps the file asks for, and adds the
   time of setting up. The steps are taken in the run's precision, and the report says which. Writing the files, printing and the
-  conservation checks are not in the time, and the report says so. The number of steps is `numerics.delta_t` divided by
-  `numerics.time_step_size`, give or take a step; with `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` on, it is at most
-  `numerics.maximum_number_of_time_steps`. A run can end sooner if `numerics.stop_early_when_largest_residual_is_below` is set.
+  conservation checks are not in the time, and the report says so. The number of steps is `numerics.total_time` divided by
+  `numerics.time_step_size`, give or take a step. A run can end sooner if `numerics.stop_early_when_largest_residual_is_below` is set.
 - `"find_largest_grid"` says the largest grid that the free memory of the GPUs holds, as a number of elements and as a grid.
 
 ### While it runs
@@ -150,9 +149,9 @@
 | `Hartmann` | `physics.hartmann` |
 | `Nx`, `Ny`, `Nz` | `grid_length.x`, `grid_length.y`, `grid_length.z` |
 | `EpsCnv` | `numerics.stop_early_when_largest_residual_is_below` |
-| `ItMax` | `numerics.maximum_number_of_time_steps`. The run ends after this many steps if `numerics.stop_run_when_maximum_number_of_time_steps_is_reached` is on; if it is off, the number does nothing. |
+| `ItMax` | Nothing. The original reads it and never uses it: the number of steps is `numerics.total_time` divided by `numerics.time_step_size`, and a run ends sooner only if the residuals are small. |
 | `Htime` | `numerics.time_step_size`, the length of one time step |
-| `Time` | `numerics.delta_t`, how much simulated time the whole run covers, which is not the length of one step |
+| `Time` | `numerics.total_time`, how much simulated time the whole run covers, which is not the length of one step |
 | `Iprint` | `numerics.print_every_n_steps` and `restart.write_checkpoint_every_this_many_time_steps`. The original uses the one number for both jobs; here they are two settings. |
 | `Iprint`, when negative | `restart.resume_from_this_restart_file`. A path resumes the run from that file. Null starts a fresh run, which is what a positive `Iprint` does. |
 | `Icheck` | `diagnostics.print_conservation_checks_to_terminal`. The switch is on where `Icheck` is 0, the other way round. |
@@ -370,9 +369,9 @@
 - Default: `0.0001`
 - Fortran: Htime, Conv.dat
 
-A smaller step is more accurate and needs more steps: a run takes delta_t divided by this many. The time scheme is second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.
+A smaller step is more accurate and needs more steps: a run takes total_time divided by this many. The time scheme is second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.
 
-#### `numerics.delta_t`
+#### `numerics.total_time`
 
 **How much simulated time the whole run covers: not the length of one step (that is time_step_size).**
 
@@ -380,7 +379,7 @@
 - Default: none, required
 - Fortran: Time, Conv.dat (the original adds the starting clock Tstart to it in Solution_time_Q2D.f90)
 
-It is an interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is zero or comes from a restart file. Time averages divide by this interval. The run stops earlier if the test of stop_early_when_largest_residual_is_below is met.
+It is an interval, as Time is in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is zero or comes from a restart file, so on a restart it is the time the run adds to the file's clock, not the clock it ends at. The number of steps follows from it: this divided by time_step_size, give or take a step. Time averages divide by this interval. The run stops earlier if the test of stop_early_when_largest_residual_is_below is met.
 
 #### `numerics.stop_early_when_largest_residual_is_below`
 
@@ -403,26 +402,6 @@
 
 The original's source has this variant in a comment beside the active test: `max(RDP, RNSx, RNSy, RNSz, RTmpr)`. RDP measures how much the pressure correction changed. With this on, the stop test uses all five residuals, which is stricter and ends steady-state runs later. Off reproduces the original.
 
-#### `numerics.maximum_number_of_time_steps`
-
-**The run ends after this many time steps, if stop_run_when_maximum_number_of_time_steps_is_reached is on.**
-
-- Type: whole number, at least 1
-- Default: `9000`
-- Fortran: ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)
-
-Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. The original reads and prints it and never compares anything with it, so here too it does nothing until that switch is on.
-
-#### `numerics.stop_run_when_maximum_number_of_time_steps_is_reached`
-
-**End the run after maximum_number_of_time_steps steps, if no other stopping rule has ended it first.**
-
-- Type: true or false
-- Default: `false`
-- Fortran: None. ItMax of the original does nothing.
-
-The original has no step limit: a run ends when the simulated time has been advanced or the residuals are small. Turn this on to add a limit, as a safeguard against a run that is set up to last far longer than intended. A run that ends this way has not reached its simulated time or steady state; the final report says so.
-
 #### `numerics.print_every_n_steps`
 
 **How often a progress report goes to the terminal and to Conv.out.**
@@ -1066,7 +1045,7 @@
 
 A resumed run continues from the flow stored in the file: the temperature and the three velocity components at the current and the previous time step, the pressure, and the clock. Two kinds of file can be named: this program's own checkpoint (checkpoint.cfdc, which the run writes into its output folder), and the original Fortran solver's Conv.ddd, which this program reads directly, so a run that the Fortran solver began can be carried on here. Which kind the file is, and whether its numbers are double or single precision, is worked out from the file itself; restart_file_format can name the kind to make the program check.
 
-The file's grid must be this run's grid, unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. The clock the run starts from is the file's clock, so the run's end time is that clock plus numerics.delta_t. Relative paths are relative to the folder the program is started from; the file may have any name.
+The file's grid must be this run's grid, unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. The clock the run starts from is the file's clock, so the run's end time is that clock plus numerics.total_time. Relative paths are relative to the folder the program is started from; the file may have any name.
 
 In the original this is done by giving Iprint a negative value in Conv.dat, which makes it read the file Conv.ddd from its own folder. If the file holds only the first five of Conv.ddd's ten records (the flow without its previous time level and clock), the previous level is taken to be the current one and the clock to be 0, which is what the original's Init is written to do.
 
@@ -1109,7 +1088,7 @@
 - Default: `false`
 - Fortran: The commented `Tstart = 0.d0` after the restart reads in init_3D.f90
 
-The original has a line `Tstart = 0.d0` after it reads Conv.ddd, commented out, which would restart the clock. Left as it is, the run continues from the clock stored in the file. With this switch on the clock starts at 0 whatever the file holds, and the run ends numerics.delta_t later. The clock appears in Serie.dat and History.dat (whose time column then starts at 0), in the progress reports, and in the phase of the Fourier modes. It does not change the flow. The setting is not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs: interpolation restarts the clock by itself.
+The original has a line `Tstart = 0.d0` after it reads Conv.ddd, commented out, which would restart the clock. Left as it is, the run continues from the clock stored in the file. With this switch on the clock starts at 0 whatever the file holds, and the run ends numerics.total_time later. The clock appears in Serie.dat and History.dat (whose time column then starts at 0), in the progress reports, and in the phase of the Fourier modes. It does not change the flow. The setting is not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs: interpolation restarts the clock by itself.
 
 #### `restart.write_checkpoint_every_this_many_time_steps`
 
diff -ruN work14/src/cfdSolver/CfdSimulation.cu work15/src/cfdSolver/CfdSimulation.cu
--- work14/src/cfdSolver/CfdSimulation.cu	2026-12-10 09:38:49.159887704 -0500
+++ work15/src/cfdSolver/CfdSimulation.cu	2026-12-10 12:53:30.285891339 -0500
@@ -123,12 +123,12 @@
     const double endTime = elapsedTime_ + config_.runDuration;
     stepNumberAtStart_ = std::llround(elapsedTime_ / config_.timeStep);
     const auto started = std::chrono::steady_clock::now();
-    std::optional<StopReason> reason;
-    while (!reason) reason = stopReason(step(log, files, endTime), endTime);
+    bool over = false;
+    while (!over) over = runIsOver(step(log, files, endTime), endTime);
     const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
     log.console(" Time integration lasted %.3f   seconds\n", seconds);
     if (config_.writeCpuTime) log.appendCpuSeconds(seconds);
-    finishRun(log, files, *reason);
+    finishRun(log, files);
 }
 
 /// Says in Conv.out that the run is in single precision, since nothing else in it shows that, and warns of a stop threshold that 32-bit numbers cannot be expected to reach.
@@ -195,13 +195,10 @@
     return measurement;
 }
 
-/// The original's order: convergence first, then the end time. Its ItMax stops nothing; the step limit is this program's own, off unless the configuration turns it on. A step that measured no residuals cannot have converged.
+/// Whether the run ends after the step that has just been taken: when the residuals are small or the end time is reached, as in the original, whose ItMax stops nothing. A step that measured no residuals cannot have converged.
 template<typename Real>
-std::optional<typename CfdSimulation<Real>::StopReason> CfdSimulation<Real>::stopReason(const std::optional<Residuals<Real>>& residuals, double endTime) const {
-    if (residuals && converged(*residuals)) return StopReason::Converged;
-    if (!(elapsedTime_ < endTime)) return StopReason::EndTimeReached;
-    if (config_.enforceMaxIterations && iteration_ >= config_.maxIterations) return StopReason::StepLimit;
-    return std::nullopt;
+bool CfdSimulation<Real>::runIsOver(const std::optional<Residuals<Real>>& residuals, double endTime) const {
+    return (residuals && converged(*residuals)) || !(elapsedTime_ < endTime);
 }
 
 /// Whether the largest residual is below the threshold. A NaN is below nothing, so a broken run never counts as converged.
@@ -213,9 +210,7 @@
 
 /// The checkpoint is the instantaneous final state, written before the averages replace the flow; the average along y then describes the averaged flow.
 template<typename Real>
-void CfdSimulation<Real>::finishRun(const RunLog& log, const FieldFiles<Real>& files, StopReason reason) {
-    if (reason == StopReason::StepLimit)
-        log.report("\n  Stopped after %d steps, the limit set by maximum_number_of_time_steps, before the end time or a steady state.\n", iteration_);
+void CfdSimulation<Real>::finishRun(const RunLog& log, const FieldFiles<Real>& files) {
     writeCheckpoint(log);
     if (config_.writeFieldSnapshots) files.writeSnapshots(fields_);
     if (timeAverage_) timeAverage_->finalize(files);
diff -ruN work14/src/cfdSolver/CfdSimulation.h work15/src/cfdSolver/CfdSimulation.h
--- work14/src/cfdSolver/CfdSimulation.h	2026-12-10 09:38:40.118703193 -0500
+++ work15/src/cfdSolver/CfdSimulation.h	2026-12-10 12:53:30.285260469 -0500
@@ -52,7 +52,7 @@
     void initialize();
 
     /**
-     * @brief Steps until convergence, the end time or, if the configuration enforces one, the step limit, then writes the final reports and files.
+     * @brief Steps until convergence or the end time, then writes the final reports and files.
      * @throws std::runtime_error if an output file cannot be written.
      */
     void run();
@@ -74,15 +74,12 @@
     int stepsTaken() const { return iteration_; }
 
 private:
-    /// @brief Why a run ended.
-    enum class StopReason { Converged, EndTimeReached, StepLimit };
-
     std::optional<Residuals<Real>> advanceFlow(bool makeConservationCheck);
     void rehearseStep();
     std::optional<Residuals<Real>> step(RunLog& log, const FieldFiles<Real>& files, double endTime);
-    std::optional<StopReason> stopReason(const std::optional<Residuals<Real>>& residuals, double endTime) const;
+    bool runIsOver(const std::optional<Residuals<Real>>& residuals, double endTime) const;
     bool converged(const Residuals<Real>& residuals) const;
-    void finishRun(const RunLog& log, const FieldFiles<Real>& files, StopReason reason);
+    void finishRun(const RunLog& log, const FieldFiles<Real>& files);
     void startFresh();
     void noteInitialFieldsFile(const initial_fields_file::Contents<Real>& file);
     void recordSerie(RunLog& log);
diff -ruN work14/src/cfdSolver/ResourceEstimate.cpp work15/src/cfdSolver/ResourceEstimate.cpp
--- work14/src/cfdSolver/ResourceEstimate.cpp	2026-12-10 11:01:00.508099429 -0500
+++ work15/src/cfdSolver/ResourceEstimate.cpp	2026-12-10 12:53:40.319890889 -0500
@@ -308,9 +308,7 @@
     result.precision = config.precision;
     result.runDuration = config.runDuration;
     result.timeStep = config.timeStep;
-    long long steps = stepsOfARun(config.runDuration, config.timeStep);
-    result.stopsAtStepLimit = config.enforceMaxIterations && config.maxIterations < steps;
-    if (result.stopsAtStepLimit) steps = config.maxIterations;
+    const long long steps = stepsOfARun(config.runDuration, config.timeStep);
     result.steps = steps;
     result.sharing = config.fieldSharing;
     result.gpus = gpuUses(config, bytesPerNumber);
@@ -359,11 +357,9 @@
 /// @return The sentence that says how many steps there are and where the number comes from.
 std::string stepsSentence(const Estimate& estimate) {
     std::ostringstream text;
-    text << "Time steps: at most " << estimate.steps << " (numerics.delta_t " << shortNumber(estimate.runDuration) << " divided by numerics.time_step_size "
-         << shortNumber(estimate.timeStep) << ")";
-    if (estimate.stopsAtStepLimit) text << ", the limit that numerics.maximum_number_of_time_steps sets";
-    else text << ", fewer if every residual falls below numerics.stop_early_when_largest_residual_is_below first";
-    text << ". How long they take depends on the GPU and the grid, which the settings do not say.\n\nTo time a few steps on this computer, set program.what_to_do_with_this_file to \"measure_speed\" in the file and run it again.";
+    text << "Time steps: at most " << estimate.steps << " (numerics.total_time " << shortNumber(estimate.runDuration) << " divided by numerics.time_step_size "
+         << shortNumber(estimate.timeStep) << "), fewer if every residual falls below numerics.stop_early_when_largest_residual_is_below first. "
+         << "How long they take depends on the GPU and the grid, which the settings do not say.\n\nTo time a few steps on this computer, set program.what_to_do_with_this_file to \"measure_speed\" in the file and run it again.";
     return text.str();
 }
 
diff -ruN work14/src/cfdSolver/ResourceEstimate.h work15/src/cfdSolver/ResourceEstimate.h
--- work14/src/cfdSolver/ResourceEstimate.h	2026-12-09 21:04:19.554642595 -0500
+++ work15/src/cfdSolver/ResourceEstimate.h	2026-12-10 12:53:30.286391849 -0500
@@ -68,10 +68,9 @@
 struct Estimate {
     XYZ<int> intervals = XYZ<int>(0, 0, 0); ///< The grid intervals (Nx, Ny, Nz).
     Precision precision = Precision::Double; ///< The number type of the run.
-    double runDuration = 0;              ///< Simulated time the run adds, numerics.delta_t.
+    double runDuration = 0;              ///< Simulated time the run adds, numerics.total_time.
     double timeStep = 0;                 ///< numerics.time_step_size.
     long long steps = 0;                 ///< The most time steps the run takes, counted as the run counts them from a clock at zero.
-    bool stopsAtStepLimit = false;       ///< Whether the number of steps is the limit that numerics.maximum_number_of_time_steps sets.
     FieldSharing sharing = FieldSharing::Automatic; ///< gpu.how_gpus_share_fields.
     std::vector<GpuUse> gpus;            ///< Every GPU that holds a field, by index.
     uint64_t hostBytes = 0;              ///< The most computer memory the run holds at one moment, which is when a checkpoint is written.
diff -ruN work14/src/cfdSolver/SimulationConfig.h work15/src/cfdSolver/SimulationConfig.h
--- work14/src/cfdSolver/SimulationConfig.h	2026-12-10 11:42:07.637421771 -0500
+++ work15/src/cfdSolver/SimulationConfig.h	2026-12-10 12:59:49.886560732 -0500
@@ -99,11 +99,10 @@
     /// ConvMain_3D_Q2D.f90 line 76, commented out in the original: DGr = DGr / Hartmann.
     bool divideGravitationalScaleByHartmann = false;
 
+    /// ItMax of the original's Conv.dat has no member: the original reads it and never uses it, so a run ends at the end time or when the residuals are small.
     double epsConvergence = 1e-6; ///< EpsCnv: the run stops once every residual is below it.
-    int maxIterations = 9000;     ///< ItMax, 9000 in the original's Conv.dat. The original reads it and never uses it.
-    bool enforceMaxIterations = false; ///< Whether maxIterations ends the run. Off, as in the original, which has no step limit; on is this program's addition.
     double timeStep = 1e-4;       ///< Htime.
-    double runDuration = 0.1;     ///< Simulated time this run adds.
+    double runDuration = 0.1;     ///< Time: the simulated time this run adds, numerics.total_time.
     int printEvery = 1000;        ///< Iterations between progress reports; Iprint's magnitude.
     Precision precision = Precision::Double; ///< The number type of the run. The original has only double precision.
 
diff -ruN work14/src/cfdSolver/SimulationConfigSchema.cpp work15/src/cfdSolver/SimulationConfigSchema.cpp
--- work14/src/cfdSolver/SimulationConfigSchema.cpp	2026-12-10 11:22:46.166984227 -0500
+++ work15/src/cfdSolver/SimulationConfigSchema.cpp	2026-12-10 12:53:13.749633495 -0500
@@ -486,15 +486,17 @@
     // ------------------------------------------------------------ numerics
     add(Entry("numerics", "time_step_size").above(0)
             .summary("The length of one time step.")
-            .details("A smaller step is more accurate and needs more steps: a run takes delta_t divided by this many. The time scheme is "
+            .details("A smaller step is more accurate and needs more steps: a run takes total_time divided by this many. The time scheme is "
                      "second-order backward (BDF2), whose fixed coefficient 1.5 is the original's Ckor and cannot be changed.")
             .fortran("Htime, Conv.dat")
             .bind([](auto& c) -> auto& { return c.timeStep; }));
-    add(Entry("numerics", "delta_t").required(0.1).atLeast(0)
+    add(Entry("numerics", "total_time").required(0.1).atLeast(0)
             .summary("How much simulated time the whole run covers: not the length of one step (that is time_step_size).")
-            .details("It is an interval, as in the original: a run that starts at clock time t0 stops at t0 + this value, whether t0 is "
-                     "zero or comes from a restart file. Time averages divide by this interval. The run stops earlier if the "
-                     "test of stop_early_when_largest_residual_is_below is met.")
+            .details("It is an interval, as Time is in the original: a run that starts at clock time t0 stops at t0 + this value, whether "
+                     "t0 is zero or comes from a restart file, so on a restart it is the time the run adds to the file's clock, not the "
+                     "clock it ends at. The number of steps follows from it: this divided by time_step_size, give or take a step. "
+                     "Time averages divide by this interval. The run stops earlier if the test of "
+                     "stop_early_when_largest_residual_is_below is met.")
             .fortran("Time, Conv.dat (the original adds the starting clock Tstart to it in Solution_time_Q2D.f90)")
             .bind([](auto& c) -> auto& { return c.runDuration; }));
     add(Entry("numerics", "stop_early_when_largest_residual_is_below").atLeast(0)
@@ -515,20 +517,6 @@
                      "which is stricter and ends steady-state runs later. Off reproduces the original.")
             .fortran("The comment at the end of line 107 of Solution_time_Q2D.f90")
             .bind([](auto& c) -> auto& { return c.includePressureCorrectionInConvergence; }));
-    add(Entry("numerics", "maximum_number_of_time_steps").atLeast(1)
-            .summary("The run ends after this many time steps, if stop_run_when_maximum_number_of_time_steps_is_reached is on.")
-            .details("Whether this number is used at all is decided by stop_run_when_maximum_number_of_time_steps_is_reached. "
-                     "The original reads and prints it and never compares anything with it, so here too it does nothing until that switch "
-                     "is on.")
-            .fortran("ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)")
-            .bind([](auto& c) -> auto& { return c.maxIterations; }));
-    add(Entry("numerics", "stop_run_when_maximum_number_of_time_steps_is_reached")
-            .summary("End the run after maximum_number_of_time_steps steps, if no other stopping rule has ended it first.")
-            .details("The original has no step limit: a run ends when the simulated time has been advanced or the residuals are small. "
-                     "Turn this on to add a limit, as a safeguard against a run that is set up to last far longer than intended. A run that "
-                     "ends this way has not reached its simulated time or steady state; the final report says so.")
-            .fortran("None. ItMax of the original does nothing.")
-            .bind([](auto& c) -> auto& { return c.enforceMaxIterations; }));
     add(Entry("numerics", "print_every_n_steps").atLeast(1)
             .summary("How often a progress report goes to the terminal and to Conv.out.")
             .details("A report gives the step number, the time step, the clock, the end time and the five residuals RNSx, RNSy, RNSz, "
@@ -914,7 +902,7 @@
                      "is, and whether its numbers are double or single precision, is worked out from the file itself; restart_file_format "
                      "can name the kind to make the program check.\n\n"
                      "The file's grid must be this run's grid, unless interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on. The clock the run starts "
-                     "from is the file's clock, so the run's end time is that clock plus numerics.delta_t. "
+                     "from is the file's clock, so the run's end time is that clock plus numerics.total_time. "
                      "Relative paths are relative to the folder the program is started from; the file may have any name.\n\n"
                      "In the original this is done by giving Iprint a negative value in Conv.dat, which makes it read the file Conv.ddd from "
                      "its own folder. If the file holds only the first five of Conv.ddd's ten records (the flow without its previous time "
@@ -965,7 +953,7 @@
             .summary("Start the clock at 0 even though the restart file holds a later time.")
             .details("The original has a line `Tstart = 0.d0` after it reads Conv.ddd, commented out, which would restart the clock. Left "
                      "as it is, the run continues from the clock stored in the file. With this switch on the clock starts at 0 whatever "
-                     "the file holds, and the run ends numerics.delta_t later. The clock appears in "
+                     "the file holds, and the run ends numerics.total_time later. The clock appears in "
                      "Serie.dat and History.dat (whose time column then starts at 0), in the progress "
                      "reports, and in the phase of the Fourier modes. It does not change the flow. The setting is "
                      "not needed with interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs: interpolation restarts the clock by itself.")
diff -ruN work14/src/cfdSolver/SpeedMeasurement.cpp work15/src/cfdSolver/SpeedMeasurement.cpp
--- work14/src/cfdSolver/SpeedMeasurement.cpp	2026-11-26 11:25:38.000000000 -0500
+++ work15/src/cfdSolver/SpeedMeasurement.cpp	2026-12-10 12:53:30.287432542 -0500
@@ -63,8 +63,7 @@
     std::ostringstream run;
     run << "The run: at most " << estimate.steps << " steps, so about " << humanDuration(stepping) << " of stepping and " << humanDuration(measurement.setupSeconds)
         << " of setting up, " << humanDuration(stepping + measurement.setupSeconds) << " in all.";
-    if (estimate.stopsAtStepLimit) run << " That is the limit that numerics.maximum_number_of_time_steps sets; the run may end sooner if every residual falls below numerics.stop_early_when_largest_residual_is_below.";
-    else run << " It takes fewer steps if every residual falls below numerics.stop_early_when_largest_residual_is_below first.";
+    run << " It takes fewer steps if every residual falls below numerics.stop_early_when_largest_residual_is_below first.";
 
     const std::string indent = "  ";
     std::ostringstream out;
diff -ruN work14/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json work15/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json
--- work14/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json	2026-12-10 11:27:31.110436954 -0500
+++ work15/src/cfdSolver/exampleConfigs/default_config_one_gpu_machine.json	2026-12-10 12:57:10.014255537 -0500
@@ -98,7 +98,7 @@
     // Fortran: Time, Conv.dat (the original adds the starting clock Tstart to it in
     // Solution_time_Q2D.f90)
     // Allowed: number, at least 0.
-    "delta_t": 0.1,
+    "total_time": 0.1,
 
     // End the run once the flow has stopped changing: when every residual is below this value.
     // Fortran: EpsCnv, Conv.dat
@@ -109,17 +109,6 @@
     // Fortran: The comment at the end of line 107 of Solution_time_Q2D.f90
     "include_pressure_correction_residual_in_stop_test": false,
 
-    // The run ends after this many time steps, if
-    // stop_run_when_maximum_number_of_time_steps_is_reached is on.
-    // Fortran: ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)
-    // Allowed: whole number, at least 1.
-    "maximum_number_of_time_steps": 9000,
-
-    // End the run after maximum_number_of_time_steps steps, if no other stopping rule has ended it
-    // first.
-    // Fortran: None. ItMax of the original does nothing.
-    "stop_run_when_maximum_number_of_time_steps_is_reached": false,
-
     // How often a progress report goes to the terminal and to Conv.out.
     // Fortran: Iprint, Conv.dat (its magnitude)
     // Allowed: whole number, at least 1.
diff -ruN work14/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json work15/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json
--- work14/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json	2026-12-10 11:27:31.110436954 -0500
+++ work15/src/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json	2026-12-10 12:57:10.014255537 -0500
@@ -100,7 +100,7 @@
     // Fortran: Time, Conv.dat (the original adds the starting clock Tstart to it in
     // Solution_time_Q2D.f90)
     // Allowed: number, at least 0.
-    "delta_t": 0.1,
+    "total_time": 0.1,
 
     // End the run once the flow has stopped changing: when every residual is below this value.
     // Fortran: EpsCnv, Conv.dat
@@ -111,17 +111,6 @@
     // Fortran: The comment at the end of line 107 of Solution_time_Q2D.f90
     "include_pressure_correction_residual_in_stop_test": false,
 
-    // The run ends after this many time steps, if
-    // stop_run_when_maximum_number_of_time_steps_is_reached is on.
-    // Fortran: ItMax, Conv.dat (read, never used; 9000 in the Conv.dat the original ships with)
-    // Allowed: whole number, at least 1.
-    "maximum_number_of_time_steps": 9000,
-
-    // End the run after maximum_number_of_time_steps steps, if no other stopping rule has ended it
-    // first.
-    // Fortran: None. ItMax of the original does nothing.
-    "stop_run_when_maximum_number_of_time_steps_is_reached": false,
-
     // How often a progress report goes to the terminal and to Conv.out.
     // Fortran: Iprint, Conv.dat (its magnitude)
     // Allowed: whole number, at least 1.
__END_OF_PATCH__

echo "Checking that the files are as they were when this was made..."
if ! patch -p1 --fuzz=0 --dry-run < "$work/change.patch" > "$work/dry.txt" 2>&1; then
    cat "$work/dry.txt" >&2
    echo "Nothing was changed: a file of src/cfdSolver, Tests/cfdSolver or docs/cfdSolver is not as it was when this was made." >&2
    exit 1
fi
patch -p1 --fuzz=0 --no-backup-if-mismatch < "$work/change.patch" > /dev/null
echo "Done: $(grep -c '^+++ ' "$work/change.patch") files changed, added or deleted."
echo "Build and test it with the commands you were given."
