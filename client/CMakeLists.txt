# One executable per example program (client/<name>.cpp -> <bin>/client/<name>). A program is listed
# here once every library function it calls exists; the rest are specifications until then.
set(client_programs
    attention
    control
    linear_regression
    mlp_forward
    mlp_train
    train_bench
    power_iteration
    bench
    blas_bench
    autotune
    blas_errors
    data_movement
    gpu_runtime
    schedule_bench
    devices)

foreach(name IN LISTS client_programs)
    # Prefixed target names, so an example cannot clash with a library target of the same name.
    add_executable(client_${name} ${name}.cpp)
    set_target_properties(client_${name} PROPERTIES OUTPUT_NAME ${name})
    target_include_directories(client_${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/common)
    target_link_libraries(client_${name} PRIVATE mensurflow)
endforeach()
