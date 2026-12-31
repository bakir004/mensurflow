# Embeds a kernel file of src/backends/kernels/ as a C++ raw string literal, for the backends that compile
# their kernels at run time (Metal, CUDA). `#include "path"` lines naming a file under SRC are replaced by
# that file (the elementwise table), since those compilers see only the string.
# Run in script mode:
#   cmake -DINPUT=<kernel.h> -DSRC=<src dir> -DOUTPUT=<name.inc> -P embed_kernel.cmake

file(READ "${INPUT}" content)
string(REGEX MATCHALL "#include \"[^\"]+\"" includes "${content}")
foreach(line IN LISTS includes)
    string(REGEX REPLACE "#include \"([^\"]+)\"" "\\1" path "${line}")
    if(EXISTS "${SRC}/${path}")
        file(READ "${SRC}/${path}" inlined)
        string(REPLACE "${line}" "${inlined}" content "${content}")
    endif()
endforeach()
set(content "R\"mf_kernel(${content})mf_kernel\"\n")

# Rewrite only on change, so dependents are not rebuilt for nothing.
set(old "")
if(EXISTS "${OUTPUT}")
    file(READ "${OUTPUT}" old)
endif()
if(NOT old STREQUAL content)
    file(WRITE "${OUTPUT}" "${content}")
endif()
