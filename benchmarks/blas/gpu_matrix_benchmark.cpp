// Synchronized public API latency. Inputs resident; allocation, dispatch and one-element
// readback included. No claim that wall time is the GPU kernel duration.
#include "mensurflow/mensurflow.hpp"
#include "backends/cpu/threads.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace mensurflow;
namespace {
Tensor input(Shape shape, Device device) {
    std::vector<float> v(static_cast<std::size_t>(numel(shape)));
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = float(int(i % 17) - 8) / 32;
    return Tensor::from_vector(v, shape, device);
}
void wait(const Tensor& x) {
    float value;
    x.view({x.numel()}).slice(0,0,1).copy_to_host(&value);
}
}
int main() {
    std::cout << "device,threads,op,batch,m,n,k,round,median_ms,min_ms,max_ms,gflops,samples_ms\n";
    for (auto device : list_devices()) {
        if (device.type == DeviceType::Metal) continue;
        const auto execution = device.type == DeviceType::CPU ? Execution::CPU : Execution::GPU;
        for (int threads : (device.type == DeviceType::CPU ? std::vector<int>{1,12,24} : std::vector<int>{24})) {
            cpu::set_max_threads(threads);
            for (const auto& size : {Shape{1,64,64,64}, Shape{1,256,256,256},
                                     Shape{1,1024,1024,1024}, Shape{16,65,67,17}}) {
                const auto batch=size[0], m=size[1], n=size[2], k=size[3];
                for (int op=0; op<3; ++op) {
                    if (op != 2 && batch != 1) continue;
                    const auto a=input(op==2 ? Shape{batch,m,k} : Shape{m,k}, device);
                    const auto b=input(op==2 ? Shape{batch,k,n} : Shape{k,n}, device);
                    const auto c=input(op==2 ? Shape{batch,m,n} : Shape{m,n}, device);
                    const auto call = [&] {
                        if (op==0) return matmul(a,b,execution);
                        if (op==1) return gemm(a,b,0.75f,&c,-0.5f,false,false,execution);
                        return gemm_strided_batched(a,b,0.75f,&c,-0.5f,false,false,execution);
                    };
                    for (int round=0; round<3; ++round) {
                        for (int warm=0; warm<3; ++warm) wait(call());
                        std::vector<double> samples;
                        for (int i=0; i<9; ++i) {
                            const auto start=std::chrono::steady_clock::now();
                            const auto result=call(); wait(result);
                            samples.push_back(std::chrono::duration<double,std::milli>(
                                std::chrono::steady_clock::now()-start).count());
                        }
                        auto sorted=samples; std::sort(sorted.begin(),sorted.end());
                        std::cout << to_string(device) << ',' << threads << ','
                            << (op==0 ? "matmul" : op==1 ? "gemm" : "gemm_strided_batched")
                            << ',' << batch << ',' << m << ',' << n << ',' << k << ',' << round
                            << std::setprecision(8) << ',' << sorted[4] << ',' << sorted.front()
                            << ',' << sorted.back() << ',' << 2.0*batch*m*n*k/sorted[4]/1e6 << ',';
                        for (double ms : samples) std::cout << ms << ';';
                        std::cout << '\n';
                    }
                }
            }
        }
    }
}
