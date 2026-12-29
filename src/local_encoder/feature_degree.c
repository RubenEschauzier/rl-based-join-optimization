/* The number of edges with feature f[i] at node u[i], by two binary searches in the node's sorted predicates.
 * PTR and KEY are the types of the graph's pointer and predicate arrays, set when compiling (see graph.py). */
#include <stdint.h>

static int64_t lower_bound(const KEY *keys, int64_t lo, int64_t hi, int64_t target) {
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (keys[mid] < target) lo = mid + 1; else hi = mid;
    }
    return lo;
}

void feature_degree(int64_t n, const int64_t *u, const int64_t *f, int64_t n_predicates,
                    const PTR *out_ptr, const KEY *out_p, const PTR *in_ptr, const KEY *in_p, int64_t *degree) {
    for (int64_t i = 0; i < n; i++) {
        int incoming = f[i] >= n_predicates;
        int64_t p = incoming ? f[i] - n_predicates : f[i];
        const PTR *ptr = incoming ? in_ptr : out_ptr;
        const KEY *keys = incoming ? in_p : out_p;
        int64_t end = ptr[u[i] + 1], first = lower_bound(keys, ptr[u[i]], end, p);
        degree[i] = lower_bound(keys, first, end, p + 1) - first;
    }
}
