// The public API of mensurflow: include this one header. The folders mirror each other: an op declared in
// include/mensurflow/<group>/<op>.hpp has its controller in src/ops/<group>/<op>.cpp and its kernels in
// src/backends/<backend>/<group>/<op>.*. client/README.md lists the whole API the client programs use.
#pragma once

#include <mensurflow/tensor.hpp>
#include <mensurflow/device.hpp>
#include <mensurflow/tuning.hpp>
#include <mensurflow/blas/dot.hpp>
#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/blas/level1.hpp>
#include <mensurflow/blas/level2.hpp>
#include <mensurflow/blas/matmul.hpp>
#include <mensurflow/elementwise.hpp>
#include <mensurflow/conv.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/linalg.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/optim.hpp>
#include <mensurflow/random.hpp>
#include <mensurflow/reduction.hpp>
#include <mensurflow/sort.hpp>
#include <mensurflow/nn.hpp>
#include <mensurflow/autograd.hpp>
