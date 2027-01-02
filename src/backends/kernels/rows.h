// Ops over each row of a contiguous x ([rows, n], row r at x_off + r·n) in one kernel: OP 0 softmax, 1
// log_softmax, 2 layer norm (group and instance norm too), 3 RMS norm, 4 variance and 5 standard deviation of
// each row into out[r] (eps is then the scale 1 / (n - correction)). With causal, softmax sees element j of
// row r only if j <= r % causal_l + causal_shift (attention's causal mask: a query sees the keys up to its
// own); the others read as -inf. Softmax subtracts the row's max, or 0 where it is not finite, as finite_max
// does on the CPU. The norms then apply w[c] and b[c] if has_w and has_b, c = (r % w_groups) · w_per +
// j / w_inner for element j (layer norm: j; group norm: the channel). f32.
//
// With step > 1 the rows run across memory instead (softmax along an axis that is not the last): element
// j of row r is at x_off + (r / step)·n·step + r % step + j·step.
//
// A row is read from memory once: its team of threads keeps it in registers (MF_ROW_CACHE values each) for
// the statistics passes and the write, and only the part of a long row beyond that is read again (softmax
// finds the max and the sum of exponentials in one sweep, rescaling the sum when the max grows). A row of at
// most MF_SG_SIZE · MF_ROW_CACHE elements has one subgroup as its team, several rows per workgroup, and is
// folded by shuffles alone; a longer one has the whole workgroup, folded through shared memory. Rows across
// memory are taken MF_ACROSS at a time, one per lane: thread LID works on row LID % MF_ACROSS, so a warp
// reads MF_ACROSS neighbouring elements at once, and the LID / MF_ACROSS slices of a row fold through shared
// memory.
#if MF_PART == 1

struct RowsParams {
    u32 rows, n, x_off, has_w, has_b, w_off, b_off, w_groups, w_per, w_inner;
    f32 eps;
    u32 causal, causal_l;
    int causal_shift;
    u32 step;
};

#define MF_ROW_CACHE 16
#define MF_ACROSS 32u

#elif MF_PART == 2
MF_IN(0, f32, x_)
MF_IN(1, f32, w_)
MF_IN(2, f32, b_)
MF_OUT(3, f32, out_)
MF_PARAMS(RowsParams)

#elif MF_PART == 3
MF_SHARED(f32, folded, 1024)

#elif MF_PART == 4
const int op = OP;
const bool across = p.step > 1u;
const bool by_subgroup = !across && p.n <= MF_SG_SIZE * u32(MF_ROW_CACHE);
const u32 team = across ? BLOCK / MF_ACROSS : by_subgroup ? MF_SG_WIDTH : BLOCK;
const u32 me = across ? LID / MF_ACROSS : by_subgroup ? MF_LANE : LID;
const u32 teams = across ? MF_ACROSS : by_subgroup ? MF_SUBGROUPS : 1u;
const u32 my_team = across ? LID % MF_ACROSS : by_subgroup ? MF_SG_ID : 0u;
const u32 step = across ? p.step : 1u;
const u32 cached = min(p.n, team * u32(MF_ROW_CACHE)); // the row's elements held in registers

// The team's fold of `mine` with combine, in every thread's `result`.
#define MF_TEAM_FOLD(result, mine, combine)                                       \
    {                                                                             \
        f32 mf_mine = mine;                                                       \
        if (by_subgroup) {                                                        \
            MF_SUBGROUP_ALL(f32, mf_mine, combine)                                \
            result = mf_mine;                                                     \
        } else if (across) {                                                      \
            folded[LID] = mf_mine;                                                \
            BARRIER;                                                              \
            if (me == 0u) {                                                       \
                for (u32 mf_s = 1u; mf_s < team; ++mf_s) {                        \
                    mf_mine = combine(mf_mine, folded[LID + mf_s * MF_ACROSS]);   \
                }                                                                 \
                folded[LID] = mf_mine;                                            \
            }                                                                     \
            BARRIER;                                                              \
            result = folded[my_team];                                             \
            BARRIER;                                                              \
        } else {                                                                  \
            MF_WORKGROUP_FOLD(f32, result, mf_mine, combine, folded)              \
        }                                                                         \
    }
// `expression` of every element v of the row (j its index) folded with combine from `identity`: the cached
// elements from registers, the rest from memory.
#define MF_ROW_FOLD(result, identity, expression, combine)                              \
    {                                                                                   \
        f32 mf_acc = identity;                                                          \
        for (u32 c = 0u; c < u32(MF_ROW_CACHE); ++c) {                                  \
            const u32 j = me + c * team;                                                \
            if (j < cached) {                                                           \
                const f32 v = row[c];                                                   \
                mf_acc = combine(mf_acc, (expression));                                 \
            }                                                                           \
        }                                                                               \
        for (u32 j = cached + me; j < p.n; j += team) {                                 \
            const f32 v = int(j) <= limit ? x_[base + j * step] : -INFINITY;            \
            mf_acc = combine(mf_acc, (expression));                                     \
        }                                                                               \
        MF_TEAM_FOLD(result, mf_acc, combine)                                           \
    }

// One value v into a running max m and sum s of exp(value - m): a larger v rescales the sum to it. -inf adds
// nothing (and cannot make exp(-inf - -inf)).
#define MF_ONLINE_SOFTMAX(m, s, value)                  \
    {                                                   \
        const f32 mf_v = value;                         \
        if (mf_v > m) {                                 \
            s = s * mf_exp(m - mf_v) + 1.0f;            \
            m = mf_v;                                   \
        } else if (mf_v != -INFINITY) {                 \
            s = s + mf_exp(mf_v - m);                   \
        }                                               \
    }

// Element j of a normalized row, v its value, with the weight and bias of its channel.
#define MF_NORM_WRITE(j, v)                                         \
    {                                                               \
        const u32 channel = (r % p.w_groups) * p.w_per + (j) / p.w_inner; \
        f32 y = ((v) - mean) * scale;                               \
        if (p.has_w != 0u) {                                        \
            y = y * w_[p.w_off + channel];                          \
        }                                                           \
        if (p.has_b != 0u) {                                        \
            y = y + b_[p.b_off + channel];                          \
        }                                                           \
        out_[out_base + (j) * step] = y;                            \
    }

for (u32 first = WG * teams; first < p.rows; first += GROUPS * teams) {
    // Every thread of the workgroup runs the same iterations (the folds' barriers need it); a subgroup past
    // the last row computes on nothing and writes nothing.
    const u32 r = first + my_team;
    const bool live = r < p.rows;
    const u32 line = live ? r : 0u;
    const u32 out_base = (line / step) * p.n * step + line % step, base = p.x_off + out_base;
    const int limit = p.causal != 0u ? int(r % p.causal_l) + p.causal_shift : int(p.n);
    f32 row[MF_ROW_CACHE];
    for (u32 c = 0u; c < u32(MF_ROW_CACHE); ++c) {
        const u32 j = me + c * team;
        row[c] = j < cached && live ? (int(j) <= limit ? x_[base + j * step] : -INFINITY) : 0.0f;
    }
    if (op >= 4) {
        f32 total;
        MF_ROW_FOLD(total, 0.0f, v, MF_ADD)
        const f32 mean = total / f32(p.n);
        f32 squares;
        MF_ROW_FOLD(squares, 0.0f, (v - mean) * (v - mean), MF_ADD)
        if (live && me == 0u) {
            out_[r] = op == 4 ? squares * p.eps : sqrt(squares * p.eps);
        }
    } else if (op <= 1) {
        // This thread's max and sum of exp(v - max), in one sweep, then the row's: the max folded, each
        // thread's sum rescaled to it and folded. A max that is not finite counts as 0, as on the CPU.
        f32 m_mine = -INFINITY, s_mine = 0.0f;
        for (u32 c = 0u; c < u32(MF_ROW_CACHE); ++c) {
            if (me + c * team < cached) {
                MF_ONLINE_SOFTMAX(m_mine, s_mine, row[c])
            }
        }
        for (u32 j = cached + me; j < p.n; j += team) {
            MF_ONLINE_SOFTMAX(m_mine, s_mine, int(j) <= limit ? x_[base + j * step] : -INFINITY)
        }
        f32 m;
        MF_TEAM_FOLD(m, m_mine, MF_MAX)
        m = isinf(m) || isnan(m) ? 0.0f : m;
        f32 s;
        MF_TEAM_FOLD(s, s_mine == 0.0f ? 0.0f : s_mine * mf_exp(m_mine - m), MF_ADD)
        const f32 log_s = mf_log(s);
        // A masked element (causal) is written as its exact result, not computed from -inf.
        for (u32 c = 0u; c < u32(MF_ROW_CACHE); ++c) {
            const u32 j = me + c * team;
            if (live && j < cached) {
                const f32 v = row[c] - m;
                out_[out_base + j * step] = int(j) > limit ? (op == 0 ? 0.0f : -INFINITY) : op == 0 ? mf_exp(v) / s : v - log_s;
            }
        }
        for (u32 j = cached + me; live && j < p.n; j += team) {
            const f32 v = int(j) <= limit ? x_[base + j * step] - m : 0.0f;
            out_[out_base + j * step] = int(j) > limit ? (op == 0 ? 0.0f : -INFINITY) : op == 0 ? mf_exp(v) / s : v - log_s;
        }
    } else {
        f32 mean = 0.0f;
        if (op == 2) {
            f32 total;
            MF_ROW_FOLD(total, 0.0f, v, MF_ADD)
            mean = total / f32(p.n);
        }
        f32 squares;
        MF_ROW_FOLD(squares, 0.0f, (v - mean) * (v - mean), MF_ADD)
        const f32 scale = 1.0f / sqrt(squares / f32(p.n) + p.eps);
        for (u32 c = 0u; c < u32(MF_ROW_CACHE); ++c) {
            const u32 j = me + c * team;
            if (live && j < cached) {
                MF_NORM_WRITE(j, row[c])
            }
        }
        for (u32 j = cached + me; live && j < p.n; j += team) {
            MF_NORM_WRITE(j, x_[base + j * step])
        }
    }
}
#undef MF_ONLINE_SOFTMAX
#undef MF_TEAM_FOLD
#undef MF_ROW_FOLD
#undef MF_NORM_WRITE
#endif
