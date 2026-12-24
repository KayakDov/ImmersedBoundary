/**
 * @file ReplacingWrite.h
 * @ingroup cfd_solver
 * @brief Writes a file so that an interruption never destroys the file it replaces.
 */

#ifndef CFDSOLVER_REPLACINGWRITE_H
#define CFDSOLVER_REPLACINGWRITE_H

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace replacing_write {

/// @brief Removes the file at `path` if it is there; says nothing if it cannot.
inline void removeQuietly(const std::string& path) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/**
 * @brief Writes the stream with `write` and closes it; if `write` throws, closes the stream, removes the partial file and lets the exception go on.
 * @tparam Writer A callable taking `std::ofstream&`.
 * @param out The stream of the partial file.
 * @param partial The partial file.
 * @param write Writes the file's bytes to `out`.
 */
template<typename Writer>
void writeAndClose(std::ofstream& out, const std::string& partial, Writer write) {
    try {
        write(out);
        out.close();
    } catch (...) {
        out.close();
        removeQuietly(partial);
        throw;
    }
}

/// @brief Removes the partial file and throws if the stream failed, which a full disk makes it do.
inline void requireNoFailure(const std::ofstream& out, const std::string& partial) {
    if (!out.fail()) return;
    removeQuietly(partial);
    throw std::runtime_error("writing " + partial + " failed partway through; the disk may be full");
}

/**
 * @brief Writes the partial file, whole, and closes it.
 * @tparam Writer A callable taking `std::ofstream&`.
 * @param partial The partial file.
 * @param write Writes the file's bytes to the stream it is given.
 */
template<typename Writer>
void writePartialFile(const std::string& partial, Writer write) {
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("could not open " + partial + " for writing");
    writeAndClose(out, partial, write);
    requireNoFailure(out, partial);
}

/// @brief Renames the complete partial file over `path`; if it cannot, removes the partial file and throws.
inline void moveOver(const std::string& partial, const std::string& path) {
    std::error_code problem;
    std::filesystem::rename(partial, path, problem);
    if (!problem) return;
    removeQuietly(partial);
    throw std::runtime_error("could not move " + partial + " to " + path + ": " + problem.message());
}

} // namespace replacing_write

/**
 * @ingroup cfd_solver
 * @brief Writes `path` by writing a neighbouring file, `path` plus ".partial", and renaming it over `path` once it is complete.
 *
 * A checkpoint is overwritten again and again during a long run. Written in place, a power cut or a
 * full disk partway through would leave a damaged file where the last good one was. Written this
 * way, the last good file stays until the new one is whole.
 * @tparam Writer A callable taking `std::ofstream&`.
 * @param path The file to create or replace.
 * @param write Writes the file's bytes to the stream it is given.
 * @throws std::runtime_error if the partial file cannot be opened, `write` throws, the stream fails, or the rename fails.
 */
template<typename Writer>
void writeReplacing(const std::string& path, Writer write) {
    const std::string partial = path + ".partial";
    replacing_write::writePartialFile(partial, write);
    replacing_write::moveOver(partial, path);
}

#endif //CFDSOLVER_REPLACINGWRITE_H
