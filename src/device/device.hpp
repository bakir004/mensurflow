// The internal part of the device package, used by the rest of the library. The public part is
// include/mensurflow/device.hpp.
#pragma once

#include <mensurflow/device.hpp>

#include <initializer_list>

namespace mensurflow {

// How many devices of one kind this machine and build have. Detected once, on first use.
int device_count(DeviceKind kind);

// Loading a shared library at run time (dlopen / LoadLibrary). The detectors use these, so the library
// needs no GPU SDK to link and still runs on machines without the driver. Returns null if none of the
// names can be opened. Libraries are never closed: drivers stay loaded until the process exits.
void* open_library(std::initializer_list<const char*> names);
void* find_symbol(void* library, const char* name); // null if missing

} // namespace mensurflow
