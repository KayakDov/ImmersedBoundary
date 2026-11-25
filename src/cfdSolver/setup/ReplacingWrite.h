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
    {
        std::ofstream out(partial, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("could not open " + partial + " for writing");
        try {
            write(out);
            out.close();
        } catch (...) {
            out.close();
            std::error_code ignored;
            std::filesystem::remove(partial, ignored);
            throw;
        }
        if (out.fail()) {
            std::error_code ignored;
            std::filesystem::remove(partial, ignored);
            throw std::runtime_error("writing " + partial + " failed partway through; the disk may be full");
        }
    }
    std::error_code problem;
    std::filesystem::rename(partial, path, problem);
    if (problem) {
        std::error_code ignored;
        std::filesystem::remove(partial, ignored);
        throw std::runtime_error("could not move " + partial + " to " + path + ": " + problem.message());
    }
}

#endif //CFDSOLVER_REPLACINGWRITE_H
