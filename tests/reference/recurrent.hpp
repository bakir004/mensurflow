#pragma once
#include <cmath>
#include <vector>

namespace reference {
inline double logistic(double x) { return 1 / (1 + std::exp(-x)); }

struct CellResult {
    std::vector<double> hidden, cell;
};

inline CellResult recurrent(int gates, int batch, int inputs, int hidden,
                            const std::vector<float>& x, const std::vector<float>& h,
                            const std::vector<float>& c, const std::vector<float>& wi,
                            const std::vector<float>& wh, const std::vector<float>& bi,
                            const std::vector<float>& bh) {
    CellResult out{std::vector<double>(batch * hidden), std::vector<double>(batch * hidden)};
    for (int b = 0; b < batch; ++b) {
        std::vector<double> gi(gates * hidden), gh(gates * hidden);
        for (int j = 0; j < gates * hidden; ++j) {
            gi[j] = bi.empty() ? 0 : bi[j];
            gh[j] = bh.empty() ? 0 : bh[j];
            for (int k = 0; k < inputs; ++k)
                gi[j] += double(x[b * inputs + k]) * wi[j * inputs + k];
            for (int k = 0; k < hidden; ++k)
                gh[j] += double(h[b * hidden + k]) * wh[j * hidden + k];
        }
        for (int j = 0; j < hidden; ++j) {
            const int p = b * hidden + j;
            if (gates == 1)
                out.hidden[p] = std::tanh(gi[j] + gh[j]);
            if (gates == 4) {
                const double i = logistic(gi[j] + gh[j]);
                const double f = logistic(gi[hidden + j] + gh[hidden + j]);
                const double n = std::tanh(gi[2 * hidden + j] + gh[2 * hidden + j]);
                const double o = logistic(gi[3 * hidden + j] + gh[3 * hidden + j]);
                out.cell[p] = f * c[p] + i * n;
                out.hidden[p] = o * std::tanh(out.cell[p]);
            }
            if (gates == 3) {
                const double r = logistic(gi[j] + gh[j]);
                const double z = logistic(gi[hidden + j] + gh[hidden + j]);
                const double n = std::tanh(gi[2 * hidden + j] + r * gh[2 * hidden + j]);
                out.hidden[p] = (1 - z) * n + z * h[p];
            }
        }
    }
    return out;
}
} // namespace reference
