/**
 * @file Sweep.cpp
 * @ingroup cfd_solver
 * @brief Implementation of Sweep.h.
 */

#include "Sweep.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "PlainText.h"

namespace {

constexpr size_t kValuesShown = 6; ///< The most values of a constant that a description writes out.

/// @return The text that says how many values there are: "1 value" or "3 values".
std::string countOfValues(size_t count) { return std::to_string(count) + (count == 1 ? " value" : " values"); }

/// @return The value that `axis` has at the point `point` counts to among the points of the loops from it inwards, counting from 0; `point` is left as the point of the loops outside it.
double takeValueOf(const Sweep::Axis& axis, size_t& point) {
    const double value = axis.range.at(point % axis.range.size());
    point /= axis.range.size();
    return value;
}

} // namespace

std::string Sweep::Axis::describe() const { return setting + " (" + countOfValues(range.size()) + ": " + range.valuesText(kValuesShown) + ")"; }

void Sweep::set(const std::string& setting, const ValueRange& range) {
    const auto same = std::find_if(axes_.begin(), axes_.end(), [&](const Axis& axis) { return axis.setting == setting; });
    if (same != axes_.end()) same->range = range;
    else axes_.push_back({setting, range});
}

void Sweep::clear(const std::string& setting) {
    axes_.erase(std::remove_if(axes_.begin(), axes_.end(), [&](const Axis& axis) { return axis.setting == setting; }), axes_.end());
}

const ValueRange* Sweep::find(const std::string& setting) const {
    for (const Axis& axis : axes_)
        if (axis.setting == setting) return &axis.range;
    return nullptr;
}

size_t Sweep::points() const {
    size_t total = 1;
    for (const Axis& axis : axes_) total = total > std::numeric_limits<size_t>::max() / axis.range.size() ? std::numeric_limits<size_t>::max() : total * axis.range.size();
    return total;
}

std::vector<double> Sweep::valuesAt(size_t point) const {
    if (point >= points()) throw std::out_of_range("point " + std::to_string(point + 1) + " of a sweep of " + std::to_string(points()));
    std::vector<double> values(axes_.size());
    for (size_t axis = axes_.size(); axis-- > 0;) values[axis] = takeValueOf(axes_[axis], point);
    return values;
}

std::string Sweep::describePoint(size_t point) const {
    if (axes_.empty()) return "";
    const std::vector<double> values = valuesAt(point);
    std::vector<std::string> parts;
    for (size_t axis = 0; axis < axes_.size(); ++axis) parts.push_back(axes_[axis].setting + " = " + plain_text::numberText(values[axis]));
    return plain_text::commaSeparated(parts);
}

std::string Sweep::describeAxes() const {
    std::vector<std::string> parts;
    for (const Axis& axis : axes_) parts.push_back(axis.describe());
    return plain_text::listedWithAnd(parts);
}
