/* Hierarchical characteristic sets (the procedure of src/quotient_encoder/hierarchical_cs.py) on flat arrays.
 *
 * A set is identified by the wrapping sum of its features' 64-bit hashes, so "set minus feature x" is hash - h[x].
 * Two chained hash tables find the live sets one feature away: sets by their own hash, and one entry per
 * (set, feature) by the hash without that feature. */
#include <stdint.h>
#include <stdlib.h>

typedef struct { int64_t count; int32_t node; } item;

static int less(item a, item b) { return a.count < b.count || (a.count == b.count && a.node < b.node); }

static void sift_down(item *heap, int64_t n, int64_t i) {
    item x = heap[i];
    for (int64_t c; (c = 2 * i + 1) < n; i = c) {
        if (c + 1 < n && less(heap[c + 1], heap[c])) c++;
        if (!less(heap[c], x)) break;
        heap[i] = heap[c];
    }
    heap[i] = x;
}

static uint64_t mix(uint64_t x) { x ^= x >> 32; x *= 0xd6e8feb86659fd93ULL; return x ^ (x >> 32); }

typedef struct {
    const int64_t *ptr; const uint64_t *h; int32_t *feat, *size; uint64_t *hash;
    int32_t *set_head, *set_next, *minus_head, *next, *prev, *owner; uint64_t set_mask, minus_mask;
} state;

static uint64_t minus_slot(state *s, int64_t e) {
    return mix(s->hash[s->owner[e]] - s->h[s->feat[e]]) & s->minus_mask;
}

static void link_node(state *s, int32_t a) {
    uint64_t b = mix(s->hash[a]) & s->set_mask;
    s->set_next[a] = s->set_head[b]; s->set_head[b] = a;
    for (int64_t e = s->ptr[a]; e < s->ptr[a] + s->size[a]; e++) {
        uint64_t m = minus_slot(s, e);
        s->prev[e] = -1; s->next[e] = s->minus_head[m];
        if (s->next[e] >= 0) s->prev[s->next[e]] = (int32_t)e;
        s->minus_head[m] = (int32_t)e;
    }
}

static void unlink_node(state *s, int32_t a) {
    int32_t *at = &s->set_head[mix(s->hash[a]) & s->set_mask];
    while (*at != a) at = &s->set_next[*at];
    *at = s->set_next[a];
    for (int64_t e = s->ptr[a]; e < s->ptr[a] + s->size[a]; e++) {
        if (s->prev[e] >= 0) s->next[s->prev[e]] = s->next[e];
        else s->minus_head[minus_slot(s, e)] = s->next[e];
        if (s->next[e] >= 0) s->prev[s->next[e]] = s->prev[e];
    }
}

static int64_t table_size(int64_t n) { int64_t m = 1024; while (m < n) m *= 2; return m; }

static int32_t root(int32_t *parent, int32_t i) {
    while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
    return i;
}

/* budgets descend; roots[k * n + c] is the node of set c once at most budgets[k] (node, bucket) blocks are left, and
 * blocks[k] their number. count, bucket_mask and feat are overwritten. Returns the number of budgets reached, or -1
 * without memory. */
int64_t merge_sets(int64_t n, const int64_t *ptr, int32_t *feat, const uint64_t *h, const int64_t *frequency,
                   int64_t *count, uint32_t *bucket_mask, int64_t n_budgets, const int64_t *budgets,
                   int32_t *roots, int64_t *blocks, int64_t *steps) {
    int64_t entries = ptr[n], n_sets = table_size(n), n_minus = table_size(entries), size = n, pairs = 0, done = 0;
    state s = {ptr, h, feat};
    s.set_mask = n_sets - 1; s.minus_mask = n_minus - 1;
    s.size = malloc(n * 4 + 4); s.hash = malloc(n * 8 + 8);
    s.set_head = malloc(n_sets * 4); s.set_next = malloc(n * 4 + 4); s.minus_head = malloc(n_minus * 4);
    s.next = malloc(entries * 4 + 4); s.prev = malloc(entries * 4 + 4); s.owner = malloc(entries * 4 + 4);
    int32_t *parent = malloc(n * 4 + 4);
    item *heap = malloc((n + 1) * sizeof(item));
    if (!s.size || !s.hash || !s.set_head || !s.set_next || !s.minus_head || !s.next || !s.prev || !s.owner ||
        !parent || !heap) { done = -1; goto end; }
    for (int64_t i = 0; i < n_sets; i++) s.set_head[i] = -1;
    for (int64_t i = 0; i < n_minus; i++) s.minus_head[i] = -1;
    for (int32_t a = 0; a < n; a++) {
        s.size[a] = (int32_t)(ptr[a + 1] - ptr[a]); s.hash[a] = 0; parent[a] = a;
        for (int64_t e = ptr[a]; e < ptr[a + 1]; e++) { s.hash[a] += h[feat[e]]; s.owner[e] = a; }
        pairs += __builtin_popcount(bucket_mask[a]);
        heap[a] = (item){count[a], a};
    }
    for (int32_t a = 0; a < n; a++) link_node(&s, a);
    for (int64_t i = n / 2; i-- > 0;) sift_down(heap, n, i);

    while (1) {
        while (done < n_budgets && pairs <= budgets[done]) {
            for (int64_t c = 0; c < n; c++) roots[done * n + c] = root(parent, (int32_t)c);
            blocks[done++] = pairs;
        }
        if (done == n_budgets || size == 0) break;
        item top = heap[0];
        int32_t a = top.node, best = -1;
        if (parent[a] != a || top.count != count[a]) {              /* merged, or grown since it was pushed */
            heap[0] = heap[--size]; if (size) sift_down(heap, size, 0);
            continue;
        }
        (*steps)++;
        #define CANDIDATE(j) if (best < 0 || count[j] > count[best] || (count[j] == count[best] && j < best)) best = j
        for (int64_t e = ptr[a]; e < ptr[a] + s.size[a]; e++) {     /* a without one feature */
            uint64_t key = s.hash[a] - h[feat[e]];
            for (int32_t j = s.set_head[mix(key) & s.set_mask]; j >= 0; j = s.set_next[j])
                if (s.hash[j] == key && s.size[j] == s.size[a] - 1) { CANDIDATE(j); }
        }
        for (int32_t e = s.minus_head[mix(s.hash[a]) & s.minus_mask]; e >= 0; e = s.next[e]) {   /* one more */
            int32_t j = s.owner[e];
            if (s.hash[j] - h[feat[e]] == s.hash[a] && s.size[j] == s.size[a] + 1) { CANDIDATE(j); }
        }
        if (best >= 0) {
            pairs -= __builtin_popcount(bucket_mask[a] & bucket_mask[best]);
            bucket_mask[best] |= bucket_mask[a];
            count[best] += count[a];
            unlink_node(&s, a);
            parent[a] = best;
            heap[0] = (item){count[best], best};
        } else if (s.size[a]) {                                     /* no neighbour: drop the rarest feature */
            int64_t rare = ptr[a], last = ptr[a] + s.size[a] - 1;
            for (int64_t e = ptr[a]; e <= last; e++)
                if (frequency[feat[e]] < frequency[feat[rare]] ||
                    (frequency[feat[e]] == frequency[feat[rare]] && feat[e] < feat[rare])) rare = e;
            unlink_node(&s, a);
            int32_t x = feat[rare]; feat[rare] = feat[last]; feat[last] = x;
            s.hash[a] -= h[x]; s.size[a]--;
            link_node(&s, a);
        } else heap[0] = heap[--size];                              /* the empty set, with nothing to merge into */
        if (size) sift_down(heap, size, 0);
    }
end:
    free(s.size); free(s.hash); free(s.set_head); free(s.set_next); free(s.minus_head); free(s.next); free(s.prev);
    free(s.owner); free(parent); free(heap);
    return done;
}
