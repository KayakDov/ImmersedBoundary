/**
 * @file Sweep.h
 * @ingroup cfd_solver
 * @brief The constants of the physics that a file gives as a range, and the points that the loops over them make.
 */

#ifndef CFDSOLVER_SWEEP_H
#define CFDSOLVER_SWEEP_H

#include <cstddef>
#include <string>
#include <vector>

#include "ValueRange.h"

/**
 * @brief The constants that a file gives as a range, each looped over, and the points that the loops make together.
 *
 * Each constant that is a range is a loop, and the loops are nested: the first constant is the outermost loop, which changes the slowest, and the last is the innermost, which
 * changes at every point. A file that gives physics.grashof as `range(1, 10, 2)` and physics.hartmann as `range(100, 400, 100)` makes 5 x 3 = 15 points: grashof 1 with hartmann
 * 100, 200, 300; then grashof 3 with hartmann 100, 200, 300; and so on to grashof 9. The loader adds the constants in the order of the settings table, so a file's constants are
 * looped in the order that the documentation lists them. A file with no range has one point.
 */
class Sweep {
public:
    /// @brief One constant that is looped over.
    struct Axis {
        std::string setting; ///< The dotted name of the setting, such as "physics.grashof".
        ValueRange range;    ///< The values that it takes, one at each step of its loop.

        /// @return The setting, and how many values it takes and which: "physics.grashof (3 values: 1e+07, 2e+07, 3e+07)".
        std::string describe() const;
    };

    /**
     * @brief Loops over `setting` from now on: in the place where it already is, if it has a range, and after the others otherwise.
     * @param setting The dotted name of the setting.
     * @param range The values that it takes.
     */
    void set(const std::string& setting, const ValueRange& range);

    /// @brief Stops looping over `setting`, if it has a range.
    void clear(const std::string& setting);

    /// @return The range of `setting`, or nullptr if it is not looped over.
    const ValueRange* find(const std::string& setting) const;

    /// @return The constants that are looped over, the outermost loop first.
    const std::vector<Axis>& axes() const { return axes_; }

    /// @return How many points the loops make together: the product of the numbers of their values, 1 for no loop; the most that a size can say if there are more.
    size_t points() const;

    /**
     * @param point Which point, counting from 0.
     * @return The value that each constant takes at the point, in the order of axes(): the last constant changes at every point, and the first when the last has taken all its values.
     * @throws std::out_of_range If `point` is not below points().
     */
    std::vector<double> valuesAt(size_t point) const;

    /// @return What the constants are at the point, such as "physics.grashof = 3, physics.hartmann = 200"; empty for no loop.
    std::string describePoint(size_t point) const;

    /// @return The constants that are looped over, each with its values, as a sentence part: "physics.grashof (3 values: 1, 3, 5) and physics.hartmann (2 values: 100, 200)"; empty for no loop.
    std::string describeAxes() const;

private:
    std::vector<Axis> axes_; ///< The constants that are looped over, the outermost loop first.
};

#endif //CFDSOLVER_SWEEP_H
