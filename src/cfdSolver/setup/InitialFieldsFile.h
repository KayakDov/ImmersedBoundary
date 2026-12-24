/**
 * @file InitialFieldsFile.h
 * @ingroup cfd_solver
 * @brief Reads the fields a fresh run starts from out of a text file, in place of the constants of init_3D.f90.
 *
 * The file has one section for each field it sets. A section begins with a word that names the field, and the field's values
 * follow, one for each cell inside the walls, separated by spaces, tabs, commas or line ends. The first value is the cell
 * next to the origin and x runs fastest, then y, then z: the order of the original's arrays, whose first index runs fastest.
 * A `#` begins a comment that runs to the end of the line, and a number may be written with a Fortran exponent, as 1.0D-06.
 * The sections come in any order, each at most once, and a field that the file leaves out keeps the constant of the
 * configuration.
 *
 * The cells are the ones this program stores: the temperature deviation and the pressure sit at the centres of
 * (Nx+1) x (Ny+1) x (Nz+1) cells, and a velocity component has one value fewer along its own axis, since it sits on the
 * faces between the cells. The wall layers of the original's arrays are not in the file.
 *
 * @code
 * # a grid of 2 x 1 x 1 intervals: 3 x 2 x 2 = 12 values for the temperature deviation
 * temperature_deviation
 *   0.001 0.002 0.003     # y = 1, z = 1
 *   0.004 0.005 0.006     # y = 2, z = 1
 *   0.007 0.008 0.009     # y = 1, z = 2
 *   0.010 0.011 0.012     # y = 2, z = 2
 * x_velocity              # 2 x 2 x 2 = 8 values
 *   0 0   0 0   0 0   0 0
 * @endcode
 */

#ifndef CFDSOLVER_INITIALFIELDSFILE_H
#define CFDSOLVER_INITIALFIELDSFILE_H

#include <optional>
#include <string>
#include <vector>

#include "../fields/HostField.h"
#include "../fields/StaggeredGrid.h"

namespace initial_fields_file {

/// @brief The fields a file can set.
enum class Field { TemperatureDeviation, VelocityX, VelocityY, VelocityZ, Pressure };

/// @brief How a file names one field.
struct FieldName {
    Field field;                      ///< The field.
    std::string name;                 ///< The name the documentation uses.
    std::vector<std::string> aliases; ///< The other names a file may use: the original's variable among them.
};

/// @return Every field a file can set, with its names, in the order the documentation lists them.
const std::vector<FieldName>& fieldNames();

/// @return The name that the documentation gives `field`, which a section of a file may begin with.
const std::string& nameOf(Field field);

/**
 * @param field A field.
 * @param grid The run's grid.
 * @return The cell counts the field has on the grid: one more than the intervals along every axis, except for a velocity component along its own axis.
 */
XYZ<int> extentsOf(Field field, const StaggeredGrid& grid);

/**
 * @brief The fields a file set, each in the cells the run stores.
 * @tparam Real Floating-point type of the run.
 */
template<typename Real>
struct Contents {
    std::optional<HostField<Real>> temperature; ///< The temperature's deviation from the conduction profile; absent if the file does not set it.
    XYZ<std::optional<HostField<Real>>> velocity{std::nullopt, std::nullopt, std::nullopt}; ///< The velocity components along x, y and z; each absent if the file does not set it.
    std::optional<HostField<Real>> pressure;    ///< The pressure; absent if the file does not set it.

    /// @return The field's values, or an empty optional if the file does not set it.
    std::optional<HostField<Real>>& of(Field field) { return pick(*this, field); }

    /// @return The field's values, or an empty optional if the file does not set it.
    const std::optional<HostField<Real>>& of(Field field) const { return pick(*this, field); }

    /// @return The names of the fields the file set, as the documentation names them, in the order of fieldNames().
    std::vector<std::string> namesOfFieldsSet() const {
        std::vector<std::string> names;
        for (const FieldName& known : fieldNames())
            if (of(known.field)) names.push_back(known.name);
        return names;
    }

private:
    /// @return The member of `self` that holds the values of `field`.
    template<typename Self>
    static auto& pick(Self& self, Field field) {
        switch (field) {
            case Field::TemperatureDeviation: return self.temperature;
            case Field::VelocityX: return self.velocity.x;
            case Field::VelocityY: return self.velocity.y;
            case Field::VelocityZ: return self.velocity.z;
            case Field::Pressure: break;
        }
        return self.pressure;
    }
};

/**
 * @brief Reads every field a file sets.
 * @tparam Real Floating-point type of the run; numbers are written in the file as decimal text and rounded to it.
 * @param path The file.
 * @param grid The run's grid, which fixes how many values each field must have.
 * @return The fields the file set.
 * @throws std::runtime_error naming the file and the line if it cannot be opened, holds a word that is not a field's name or
 *         a number, a number that is not finite, a field twice, a field with too few or too many values, or no field at all.
 */
template<typename Real>
Contents<Real> read(const std::string& path, const StaggeredGrid& grid);

/**
 * @brief Checks a file as read() does, without keeping what it holds.
 * @tparam Real Floating-point type of the run, whose range a number must fit.
 * @param path The file.
 * @param grid The run's grid.
 * @throws std::runtime_error with the message that read() would give.
 */
template<typename Real>
void check(const std::string& path, const StaggeredGrid& grid);

/**
 * @brief Reads one field out of a file that is meant for it.
 *
 * The file may be of two kinds. One holds the field's values alone, with no field name in it: x runs fastest, then y, then z, as in a section.
 * The other has sections, which begin with the names of fields as read() describes, and the field's section is the one that is taken.
 * Whatever else the file holds must be right as well, as it must for read().
 *
 * @tparam Real Floating-point type of the run; numbers are written in the file as decimal text and rounded to it.
 * @param path The file.
 * @param field The field that is wanted.
 * @param grid The run's grid, which fixes how many values the field must have.
 * @return The field's values in the cells the run stores.
 * @throws std::runtime_error naming the file and the line as read() does, and also if the file holds no values for the field, or has sections but none for it.
 */
template<typename Real>
HostField<Real> readField(const std::string& path, Field field, const StaggeredGrid& grid);

/**
 * @brief Checks a file as readField() does, without keeping what it holds.
 * @tparam Real Floating-point type of the run, whose range a number must fit.
 * @param path The file.
 * @param field The field that is wanted.
 * @param grid The run's grid.
 * @throws std::runtime_error with the message that readField() would give.
 */
template<typename Real>
void checkField(const std::string& path, Field field, const StaggeredGrid& grid);

/**
 * @param path A file with sections, such as read() takes.
 * @return The fields that have a section in the file, in the order of fieldNames(). The rest of the file is not looked at.
 * @throws std::runtime_error if the file cannot be opened, or has no section.
 */
std::vector<Field> fieldsWithASectionIn(const std::string& path);

} // namespace initial_fields_file

#endif //CFDSOLVER_INITIALFIELDSFILE_H
