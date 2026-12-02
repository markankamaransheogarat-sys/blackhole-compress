/*
 * BlackHole Quant Predictive & Context-Mixing Kernel (bh_cmix.c)
 *
 * Implements:
 *   1. PAQ-style 11-Model Bit-Level Context-Mixing Adaptive Arithmetic Coder:
 *      - Order-0, Order-1, Order-2, Order-3, Order-4, Order-6
 *      - Word-Hash, Sparse/Columnar, Stride-2 (16-bit), Byte-Class (N-gram)
 *      - 4 MB Sliding-Window Exact Match Model
 *      - Context-indexed Logistic Neural Mixer + SSE + 32-bit Arithmetic Coder
 *   2. PRANK: O(1) Online Multi-Order Predictive Rank Transform + Bijective RLE0
 *   3. O(n log n) Prefix-Doubling Suffix Array BWT + O(n) LF-mapping Inverse BWT
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TAB_BITS_18 (1u << 18)
#define TAB_BITS_19 (1u << 19)
#define TAB_BITS_20 (1u << 20)
#define MATCH_TAB_SIZE (1u << 20)
#define MATCH_WINDOW (1u << 22)
#define N_MODELS 11

#define AC_HALF 0x80000000ULL
#define AC_QUARTER 0x40000000ULL
#define AC_THREE_Q 0xC0000000ULL
#define AC_MASK32 0xFFFFFFFFULL

static int32_t g_stretch[4096];
static uint16_t g_squash[4096];
static int g_tables_ready = 0;

static void init_tables(void) {
    if (g_tables_ready) {
        return;
    }
    for (int i = 0; i < 4096; i++) {
        double p = ((double)i + 0.5) / 4096.0;
        double val = 256.0 * log(p / (1.0 - p));
        int32_t iv = (int32_t)llround(val);
        if (iv < -2047) iv = -2047;
        if (iv > 2047) iv = 2047;
        g_stretch[i] = iv;
    }
    for (int i = 0; i < 4096; i++) {
        double d = (double)(i - 2048) / 256.0;
        double sig = 4096.0 / (1.0 + exp(-d));
        int32_t ip = (int32_t)llround(sig);
        if (ip < 1) ip = 1;
        if (ip > 4095) ip = 4095;
        g_squash[i] = (uint16_t)ip;
    }
    g_tables_ready = 1;
}

void bh_init(void) {
    init_tables();
}

static inline uint32_t hash32(uint32_t a, uint32_t b) {
    uint32_t h = a * 2654435761u ^ b * 2246822519u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return h;
}

static inline uint32_t hash_bytes(const uint8_t *hist, int n, uint32_t c0) {
    uint32_t h = 2166136261u ^ c0;
    for (int i = 0; i < n; i++) {
        h ^= hist[i];
        h *= 16777619u;
    }
    h ^= h >> 16;
    return h;
}

static inline uint8_t byte_class(uint8_t b) {
    if (b >= 'a' && b <= 'z') return 2;
    if (b >= 'A' && b <= 'Z') return 3;
    if (b >= '0' && b <= '9') return 4;
    if (b == ' ' || b == '\n' || b == '\r' || b == '\t') return 1;
    if (b >= 33 && b <= 126) return 5;
    if (b >= 128) return 6;
    return 0;
}

static inline uint16_t state_prob(uint16_t s) {
    uint16_t p = s >> 4;
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    return p;
}

static inline void state_update(uint16_t *s, int bit) {
    uint16_t st = *s;
    uint16_t p = st >> 4;
    uint16_t cnt = st & 0x0Fu;
    uint16_t rate = (uint16_t)(2u + (cnt >> 2));
    if (bit) {
        p = (uint16_t)(p + ((4096u - p) >> rate));
        if (p > 4095u) p = 4095u;
    } else {
        p = (uint16_t)(p - (p >> rate));
        if (p < 1u) p = 1u;
    }
    if (cnt < 15u) cnt++;
    *s = (uint16_t)((p << 4) | cnt);
}

typedef struct {
    uint16_t t0[256];
    uint16_t *t1;
    uint16_t *t2;
    uint16_t *t3;
    uint16_t *t4;
    uint16_t *t6;
    uint16_t *tw;
    uint16_t *ts;
    uint16_t *ts2;
    uint16_t *tc;
    uint16_t *sse;
    uint32_t *match_tab;
    int32_t weights[2048][N_MODELS];
} CmixModel;

static CmixModel *cmix_model_create(void) {
    init_tables();
    CmixModel *m = (CmixModel *)calloc(1, sizeof(CmixModel));
    if (!m) return NULL;

    m->t1 = (uint16_t *)malloc(65536u * sizeof(uint16_t));
    m->t2 = (uint16_t *)malloc(TAB_BITS_19 * sizeof(uint16_t));
    m->t3 = (uint16_t *)malloc(TAB_BITS_20 * sizeof(uint16_t));
    m->t4 = (uint16_t *)malloc(TAB_BITS_20 * sizeof(uint16_t));
    m->t6 = (uint16_t *)malloc(TAB_BITS_20 * sizeof(uint16_t));
    m->tw = (uint16_t *)malloc(TAB_BITS_19 * sizeof(uint16_t));
    m->ts = (uint16_t *)malloc(TAB_BITS_18 * sizeof(uint16_t));
    m->ts2 = (uint16_t *)malloc(TAB_BITS_18 * sizeof(uint16_t));
    m->tc = (uint16_t *)malloc(TAB_BITS_18 * sizeof(uint16_t));
    m->sse = (uint16_t *)malloc(8192u * sizeof(uint16_t));
    m->match_tab = (uint32_t *)calloc(MATCH_TAB_SIZE, sizeof(uint32_t));

    if (!m->t1 || !m->t2 || !m->t3 || !m->t4 || !m->t6 ||
        !m->tw || !m->ts || !m->ts2 || !m->tc || !m->sse || !m->match_tab) {
        free(m->t1); free(m->t2); free(m->t3); free(m->t4);
        free(m->t6); free(m->tw); free(m->ts); free(m->ts2);
        free(m->tc); free(m->sse); free(m->match_tab);
        free(m);
        return NULL;
    }

    for (size_t i = 0; i < 256; i++) m->t0[i] = 0x8000u;
    for (size_t i = 0; i < 65536u; i++) m->t1[i] = 0x8000u;
    for (size_t i = 0; i < TAB_BITS_19; i++) { m->t2[i] = 0x8000u; m->tw[i] = 0x8000u; }
    for (size_t i = 0; i < TAB_BITS_20; i++) { m->t3[i] = 0x8000u; m->t4[i] = 0x8000u; m->t6[i] = 0x8000u; }
    for (size_t i = 0; i < TAB_BITS_18; i++) {
        m->ts[i] = 0x8000u;
        m->ts2[i] = 0x8000u;
        m->tc[i] = 0x8000u;
    }

    for (size_t c = 0; c < 256; c++) {
        for (size_t q = 0; q < 32; q++) {
            uint16_t p_init = (uint16_t)(q * 128u + 64u);
            if (p_init < 1u) p_init = 1u;
            if (p_init > 4095u) p_init = 4095u;
            m->sse[(c << 5) | q] = (uint16_t)((p_init << 4) | 4u);
        }
    }

    static const int32_t init_w[N_MODELS] = {112, 176, 240, 304, 304, 272, 240, 176, 176, 128, 384};
    for (size_t c = 0; c < 2048; c++) {
        for (int k = 0; k < N_MODELS; k++) {
            m->weights[c][k] = init_w[k];
        }
    }
    return m;
}

static void cmix_model_destroy(CmixModel *m) {
    if (!m) return;
    free(m->t1);
    free(m->t2);
    free(m->t3);
    free(m->t4);
    free(m->t6);
    free(m->tw);
    free(m->ts);
    free(m->ts2);
    free(m->tc);
    free(m->sse);
    free(m->match_tab);
    free(m);
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    uint8_t cur_byte;
    int bit_pos;
    uint64_t low;
    uint64_t high;
    uint64_t underflow;
    int oom;
} BitEncoder;

static int enc_ensure(BitEncoder *e, size_t extra) {
    if (e->oom) return -1;
    if (e->len + extra <= e->cap) return 0;
    size_t new_cap = e->cap ? e->cap * 2 : 4096;
    while (new_cap < e->len + extra) new_cap *= 2;
    uint8_t *nb = (uint8_t *)realloc(e->buf, new_cap);
    if (!nb) {
        e->oom = 1;
        return -1;
    }
    e->buf = nb;
    e->cap = new_cap;
    return 0;
}

static void enc_emit_bit(BitEncoder *e, int bit) {
    if (e->oom) return;
    e->cur_byte = (uint8_t)((e->cur_byte << 1) | (bit & 1));
    e->bit_pos++;
    if (e->bit_pos == 8) {
        if (enc_ensure(e, 1) != 0) return;
        e->buf[e->len++] = e->cur_byte;
        e->cur_byte = 0;
        e->bit_pos = 0;
    }
}

static void enc_emit_with_follow(BitEncoder *e, int bit) {
    enc_emit_bit(e, bit);
    while (e->underflow > 0) {
        enc_emit_bit(e, bit ^ 1);
        e->underflow--;
    }
}

static void enc_encode_bit(BitEncoder *e, uint16_t prob, int bit) {
    uint64_t range = e->high - e->low + 1ULL;
    uint64_t mid = e->low + ((range * (uint64_t)(4096u - prob)) >> 12);
    if (bit == 0) {
        e->high = mid - 1ULL;
    } else {
        e->low = mid;
    }
    for (;;) {
        if (e->high < AC_HALF) {
            enc_emit_with_follow(e, 0);
            e->low = (e->low << 1) & AC_MASK32;
            e->high = ((e->high << 1) | 1ULL) & AC_MASK32;
        } else if (e->low >= AC_HALF) {
            enc_emit_with_follow(e, 1);
            e->low = ((e->low - AC_HALF) << 1) & AC_MASK32;
            e->high = (((e->high - AC_HALF) << 1) | 1ULL) & AC_MASK32;
        } else if (e->low >= AC_QUARTER && e->high < AC_THREE_Q) {
            e->underflow++;
            e->low = ((e->low - AC_QUARTER) << 1) & AC_MASK32;
            e->high = (((e->high - AC_QUARTER) << 1) | 1ULL) & AC_MASK32;
        } else {
            break;
        }
    }
}

static void enc_flush(BitEncoder *e) {
    e->underflow++;
    if (e->low < AC_QUARTER) {
        enc_emit_with_follow(e, 0);
    } else {
        enc_emit_with_follow(e, 1);
    }
    if (e->bit_pos > 0) {
        while (e->bit_pos > 0) {
            enc_emit_bit(e, 0);
        }
    }
}

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t byte_pos;
    int bit_pos;
    uint8_t cur_byte;
    uint64_t low;
    uint64_t high;
    uint64_t code;
} BitDecoder;

static int dec_next_bit(BitDecoder *d) {
    if (d->bit_pos == 0) {
        if (d->byte_pos < d->len) {
            d->cur_byte = d->buf[d->byte_pos++];
        } else {
            d->cur_byte = 0;
        }
        d->bit_pos = 8;
    }
    d->bit_pos--;
    return (d->cur_byte >> d->bit_pos) & 1;
}

static void dec_init(BitDecoder *d, const uint8_t *buf, size_t len) {
    d->buf = buf;
    d->len = len;
    d->byte_pos = 0;
    d->bit_pos = 0;
    d->cur_byte = 0;
    d->low = 0;
    d->high = AC_MASK32;
    d->code = 0;
    for (int i = 0; i < 32; i++) {
        d->code = ((d->code << 1) | (uint64_t)dec_next_bit(d)) & AC_MASK32;
    }
}

static int dec_decode_bit(BitDecoder *d, uint16_t prob) {
    uint64_t range = d->high - d->low + 1ULL;
    uint64_t mid = d->low + ((range * (uint64_t)(4096u - prob)) >> 12);
    int bit;
    if (d->code < mid) {
        bit = 0;
        d->high = mid - 1ULL;
    } else {
        bit = 1;
        d->low = mid;
    }
    for (;;) {
        if (d->high < AC_HALF) {
            d->low = (d->low << 1) & AC_MASK32;
            d->high = ((d->high << 1) | 1ULL) & AC_MASK32;
            d->code = ((d->code << 1) | (uint64_t)dec_next_bit(d)) & AC_MASK32;
        } else if (d->low >= AC_HALF) {
            d->low = ((d->low - AC_HALF) << 1) & AC_MASK32;
            d->high = (((d->high - AC_HALF) << 1) | 1ULL) & AC_MASK32;
            d->code = (((d->code - AC_HALF) << 1) | (uint64_t)dec_next_bit(d)) & AC_MASK32;
        } else if (d->low >= AC_QUARTER && d->high < AC_THREE_Q) {
            d->low = ((d->low - AC_QUARTER) << 1) & AC_MASK32;
            d->high = (((d->high - AC_QUARTER) << 1) | 1ULL) & AC_MASK32;
            d->code = (((d->code - AC_QUARTER) << 1) | (uint64_t)dec_next_bit(d)) & AC_MASK32;
        } else {
            break;
        }
    }
    return bit;
}

static inline int is_word_byte(uint8_t b) {
    return ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') ||
            (b >= '0' && b <= '9') || b == '_');
}

int bh_cmix_compress(const uint8_t *in, size_t in_len, uint8_t **out, size_t *out_len) {
    if (!out || !out_len) return -1;
    *out = NULL;
    *out_len = 0;
    if (in_len > 0x7FFFFFFFu) return -1;
    if (in_len == 0) {
        *out = (uint8_t *)malloc(1);
        if (!*out) return -1;
        *out_len = 0;
        return 0;
    }
    if (!in) return -1;

    CmixModel *m = cmix_model_create();
    if (!m) return -1;

    BitEncoder enc;
    memset(&enc, 0, sizeof(enc));
    enc.cap = (in_len / 2) + 4096;
    enc.buf = (uint8_t *)malloc(enc.cap);
    if (!enc.buf) {
        cmix_model_destroy(m);
        return -1;
    }
    enc.low = 0;
    enc.high = AC_MASK32;

    uint8_t hist[8] = {0};
    uint32_t word_hash = 0;
    uint32_t col_pos = 0;
    int match_active = 0;
    size_t match_ptr = 0;
    uint32_t match_len = 0;

    for (size_t pos = 0; pos < in_len; pos++) {
        if (pos >= 4) {
            uint32_t h4 = hash_bytes(hist, 4, 0) & (MATCH_TAB_SIZE - 1u);
            uint32_t prev = m->match_tab[h4];
            m->match_tab[h4] = (uint32_t)(pos + 1u);
            if (!match_active && prev != 0) {
                size_t mp = (size_t)(prev - 1u);
                if (mp >= 4 && pos > mp && (pos - mp) < MATCH_WINDOW) {
                    if (in[mp - 1] == hist[0] && in[mp - 2] == hist[1] &&
                        in[mp - 3] == hist[2] && in[mp - 4] == hist[3]) {
                        match_active = 1;
                        match_ptr = mp;
                        match_len = 4;
                    }
                }
            }
        }

        uint8_t byte_val = in[pos];
        uint32_t c0 = 1;
        uint32_t h2_base = hash_bytes(hist, 2, 0);
        uint32_t h3_base = hash_bytes(hist, 3, 0);
        uint32_t h4_base = hash_bytes(hist, 4, 0);
        uint32_t h6_base = hash_bytes(hist, 6, 0);
        uint32_t s2_base = ((uint32_t)hist[1] << 8) | hist[3];
        uint32_t cls_base = ((uint32_t)byte_class(hist[0])) |
                            ((uint32_t)byte_class(hist[1]) << 3) |
                            ((uint32_t)byte_class(hist[2]) << 6) |
                            ((uint32_t)byte_class(hist[3]) << 9);

        for (int b = 7; b >= 0; b--) {
            int bit = (byte_val >> b) & 1;

            uint32_t i0 = c0;
            uint32_t i1 = ((uint32_t)hist[0] << 8) | c0;
            uint32_t i2 = hash32(h2_base, c0) & (TAB_BITS_19 - 1u);
            uint32_t i3 = hash32(h3_base, c0) & (TAB_BITS_20 - 1u);
            uint32_t i4 = hash32(h4_base, c0) & (TAB_BITS_20 - 1u);
            uint32_t i6 = hash32(h6_base, c0) & (TAB_BITS_20 - 1u);
            uint32_t iw = hash32(word_hash, c0) & (TAB_BITS_19 - 1u);
            uint32_t is = hash32(((uint32_t)hist[1] << 8) | (col_pos & 0x3Fu), c0) & (TAB_BITS_18 - 1u);
            uint32_t is2 = hash32(s2_base, c0) & (TAB_BITS_18 - 1u);
            uint32_t ic = hash32(cls_base, c0) & (TAB_BITS_18 - 1u);

            uint16_t p[N_MODELS];
            p[0] = state_prob(m->t0[i0]);
            p[1] = state_prob(m->t1[i1]);
            p[2] = state_prob(m->t2[i2]);
            p[3] = state_prob(m->t3[i3]);
            p[4] = state_prob(m->t4[i4]);
            p[5] = state_prob(m->t6[i6]);
            p[6] = state_prob(m->tw[iw]);
            p[7] = state_prob(m->ts[is]);
            p[8] = state_prob(m->ts2[is2]);
            p[9] = state_prob(m->tc[ic]);

            int m_pred = 0;
            if (match_active) {
                m_pred = (in[match_ptr] >> b) & 1;
                int32_t boost = 400 + (int32_t)match_len * 180;
                if (boost > 1950) boost = 1950;
                int32_t pm = m_pred ? (2048 + boost) : (2048 - boost);
                p[10] = (uint16_t)pm;
            } else {
                p[10] = 2048;
            }

            uint32_t ctx_mix = (((uint32_t)hist[0] & 0xE0u) << 3) | c0;
            int64_t sum = 0;
            for (int k = 0; k < N_MODELS; k++) {
                sum += (int64_t)m->weights[ctx_mix][k] * (int64_t)g_stretch[p[k]];
            }
            int32_t logit = (int32_t)(sum >> 11);
            if (logit < -2048) logit = -2048;
            if (logit > 2047) logit = 2047;
            uint16_t p_mix = g_squash[logit + 2048];

            uint32_t sse_idx = (c0 << 5) | (p_mix >> 7);
            uint16_t p_sse = state_prob(m->sse[sse_idx]);
            uint16_t p_final = (uint16_t)((p_mix + 3u * p_sse) >> 2);
            if (p_final < 1u) p_final = 1u;
            if (p_final > 4095u) p_final = 4095u;

            enc_encode_bit(&enc, p_final, bit);
            if (enc.oom) {
                free(enc.buf);
                cmix_model_destroy(m);
                return -1;
            }

            state_update(&m->t0[i0], bit);
            state_update(&m->t1[i1], bit);
            state_update(&m->t2[i2], bit);
            state_update(&m->t3[i3], bit);
            state_update(&m->t4[i4], bit);
            state_update(&m->t6[i6], bit);
            state_update(&m->tw[iw], bit);
            state_update(&m->ts[is], bit);
            state_update(&m->ts2[is2], bit);
            state_update(&m->tc[ic], bit);
            state_update(&m->sse[sse_idx], bit);

            int32_t err = (bit ? 4096 : 0) - (int32_t)p_mix;
            for (int k = 0; k < N_MODELS; k++) {
                int32_t w = m->weights[ctx_mix][k] + (int32_t)(((int64_t)err * (int64_t)g_stretch[p[k]]) >> 16);
                if (w < -32768) w = -32768;
                if (w > 32768) w = 32768;
                m->weights[ctx_mix][k] = w;
            }

            if (match_active && bit != m_pred) {
                match_active = 0;
                match_len = 0;
            }
            c0 = (c0 << 1) | (uint32_t)bit;
        }

        if (match_active) {
            match_ptr++;
            if (match_len < 64) match_len++;
            if (match_ptr >= pos) match_active = 0;
        }

        for (int i = 7; i > 0; i--) hist[i] = hist[i - 1];
        hist[0] = byte_val;

        if (is_word_byte(byte_val)) {
            word_hash = word_hash * 1315423911u + byte_val;
        } else {
            word_hash = 0;
        }
        if (byte_val == '\n') col_pos = 0;
        else col_pos++;
    }

    enc_flush(&enc);
    if (enc.oom) {
        free(enc.buf);
        cmix_model_destroy(m);
        return -1;
    }

    cmix_model_destroy(m);
    *out = enc.buf;
    *out_len = enc.len;
    return 0;
}

int bh_cmix_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len) {
    if (out_len > 0x7FFFFFFFu) return -1;
    if (out_len == 0) return 0;
    if (!in || !out) return -1;

    CmixModel *m = cmix_model_create();
    if (!m) return -1;

    BitDecoder dec;
    dec_init(&dec, in, in_len);

    uint8_t hist[8] = {0};
    uint32_t word_hash = 0;
    uint32_t col_pos = 0;
    int match_active = 0;
    size_t match_ptr = 0;
    uint32_t match_len = 0;

    for (size_t pos = 0; pos < out_len; pos++) {
        if (pos >= 4) {
            uint32_t h4 = hash_bytes(hist, 4, 0) & (MATCH_TAB_SIZE - 1u);
            uint32_t prev = m->match_tab[h4];
            m->match_tab[h4] = (uint32_t)(pos + 1u);
            if (!match_active && prev != 0) {
                size_t mp = (size_t)(prev - 1u);
                if (mp >= 4 && pos > mp && (pos - mp) < MATCH_WINDOW) {
                    if (out[mp - 1] == hist[0] && out[mp - 2] == hist[1] &&
                        out[mp - 3] == hist[2] && out[mp - 4] == hist[3]) {
                        match_active = 1;
                        match_ptr = mp;
                        match_len = 4;
                    }
                }
            }
        }

        uint32_t c0 = 1;
        uint32_t h2_base = hash_bytes(hist, 2, 0);
        uint32_t h3_base = hash_bytes(hist, 3, 0);
        uint32_t h4_base = hash_bytes(hist, 4, 0);
        uint32_t h6_base = hash_bytes(hist, 6, 0);
        uint32_t s2_base = ((uint32_t)hist[1] << 8) | hist[3];
        uint32_t cls_base = ((uint32_t)byte_class(hist[0])) |
                            ((uint32_t)byte_class(hist[1]) << 3) |
                            ((uint32_t)byte_class(hist[2]) << 6) |
                            ((uint32_t)byte_class(hist[3]) << 9);

        for (int b = 7; b >= 0; b--) {
            uint32_t i0 = c0;
            uint32_t i1 = ((uint32_t)hist[0] << 8) | c0;
            uint32_t i2 = hash32(h2_base, c0) & (TAB_BITS_19 - 1u);
            uint32_t i3 = hash32(h3_base, c0) & (TAB_BITS_20 - 1u);
            uint32_t i4 = hash32(h4_base, c0) & (TAB_BITS_20 - 1u);
            uint32_t i6 = hash32(h6_base, c0) & (TAB_BITS_20 - 1u);
            uint32_t iw = hash32(word_hash, c0) & (TAB_BITS_19 - 1u);
            uint32_t is = hash32(((uint32_t)hist[1] << 8) | (col_pos & 0x3Fu), c0) & (TAB_BITS_18 - 1u);
            uint32_t is2 = hash32(s2_base, c0) & (TAB_BITS_18 - 1u);
            uint32_t ic = hash32(cls_base, c0) & (TAB_BITS_18 - 1u);

            uint16_t p[N_MODELS];
            p[0] = state_prob(m->t0[i0]);
            p[1] = state_prob(m->t1[i1]);
            p[2] = state_prob(m->t2[i2]);
            p[3] = state_prob(m->t3[i3]);
            p[4] = state_prob(m->t4[i4]);
            p[5] = state_prob(m->t6[i6]);
            p[6] = state_prob(m->tw[iw]);
            p[7] = state_prob(m->ts[is]);
            p[8] = state_prob(m->ts2[is2]);
            p[9] = state_prob(m->tc[ic]);

            int m_pred = 0;
            if (match_active) {
                m_pred = (out[match_ptr] >> b) & 1;
                int32_t boost = 400 + (int32_t)match_len * 180;
                if (boost > 1950) boost = 1950;
                int32_t pm = m_pred ? (2048 + boost) : (2048 - boost);
                p[10] = (uint16_t)pm;
            } else {
                p[10] = 2048;
            }

            uint32_t ctx_mix = (((uint32_t)hist[0] & 0xE0u) << 3) | c0;
            int64_t sum = 0;
            for (int k = 0; k < N_MODELS; k++) {
                sum += (int64_t)m->weights[ctx_mix][k] * (int64_t)g_stretch[p[k]];
            }
            int32_t logit = (int32_t)(sum >> 11);
            if (logit < -2048) logit = -2048;
            if (logit > 2047) logit = 2047;
            uint16_t p_mix = g_squash[logit + 2048];

            uint32_t sse_idx = (c0 << 5) | (p_mix >> 7);
            uint16_t p_sse = state_prob(m->sse[sse_idx]);
            uint16_t p_final = (uint16_t)((p_mix + 3u * p_sse) >> 2);
            if (p_final < 1u) p_final = 1u;
            if (p_final > 4095u) p_final = 4095u;

            int bit = dec_decode_bit(&dec, p_final);

            state_update(&m->t0[i0], bit);
            state_update(&m->t1[i1], bit);
            state_update(&m->t2[i2], bit);
            state_update(&m->t3[i3], bit);
            state_update(&m->t4[i4], bit);
            state_update(&m->t6[i6], bit);
            state_update(&m->tw[iw], bit);
            state_update(&m->ts[is], bit);
            state_update(&m->ts2[is2], bit);
            state_update(&m->tc[ic], bit);
            state_update(&m->sse[sse_idx], bit);

            int32_t err = (bit ? 4096 : 0) - (int32_t)p_mix;
            for (int k = 0; k < N_MODELS; k++) {
                int32_t w = m->weights[ctx_mix][k] + (int32_t)(((int64_t)err * (int64_t)g_stretch[p[k]]) >> 16);
                if (w < -32768) w = -32768;
                if (w > 32768) w = 32768;
                m->weights[ctx_mix][k] = w;
            }

            if (match_active && bit != m_pred) {
                match_active = 0;
                match_len = 0;
            }
            c0 = (c0 << 1) | (uint32_t)bit;
        }

        uint8_t byte_val = (uint8_t)(c0 & 0xFFu);
        out[pos] = byte_val;

        if (match_active) {
            match_ptr++;
            if (match_len < 64) match_len++;
            if (match_ptr >= pos) match_active = 0;
        }

        for (int i = 7; i > 0; i--) hist[i] = hist[i - 1];
        hist[0] = byte_val;

        if (is_word_byte(byte_val)) {
            word_hash = word_hash * 1315423911u + byte_val;
        } else {
            word_hash = 0;
        }
        if (byte_val == '\n') col_pos = 0;
        else col_pos++;
    }

    cmix_model_destroy(m);
    return 0;
}

void bh_free(void *ptr) {
    free(ptr);
}

/* ---------------------------------------------------------------------------
 * PRANK: O(1) Online Multi-Order Predictive Rank Transform + Bijective RLE0
 * --------------------------------------------------------------------------- */

static inline void slot_update(uint32_t *slot, uint8_t val) {
    uint32_t st = *slot;
    uint32_t mask = st >> 16;
    if (mask == 0u) {
        *slot = 0x010000u | (uint32_t)val;
    } else {
        uint8_t p1 = (uint8_t)(st & 0xFFu);
        if (p1 != val) {
            *slot = 0x030000u | ((uint32_t)p1 << 8) | (uint32_t)val;
        }
    }
}

static inline int collect_preds(
    const uint32_t *c1, const uint32_t *c2, const uint32_t *c3,
    const uint32_t *c4, const uint32_t *cw,
    const uint8_t *hist, uint32_t word_hash,
    uint8_t *cands, uint8_t *seen
) {
    uint32_t i1 = hist[0];
    uint32_t i2 = ((uint32_t)hist[1] << 8) | hist[0];
    uint32_t i3 = hash_bytes(hist, 3, 0) & (TAB_BITS_18 - 1u);
    uint32_t i4 = hash_bytes(hist, 4, 0) & (TAB_BITS_19 - 1u);
    uint32_t iw = hash32(word_hash, 0) & (TAB_BITS_18 - 1u);

    uint32_t slots[5] = {c4[i4], c3[i3], cw[iw], c2[i2], c1[i1]};
    int k = 0;

    // Pass 1: primary predictions (p1)
    for (int s = 0; s < 5; s++) {
        uint32_t st = slots[s];
        if (st >> 16) {
            uint8_t p1 = (uint8_t)(st & 0xFFu);
            if (!seen[p1]) {
                seen[p1] = 1;
                cands[k++] = p1;
            }
        }
    }
    // Pass 2: secondary predictions (p2)
    for (int s = 0; s < 5; s++) {
        uint32_t st = slots[s];
        if ((st >> 16) >= 3u) {
            uint8_t p2 = (uint8_t)((st >> 8) & 0xFFu);
            if (!seen[p2]) {
                seen[p2] = 1;
                cands[k++] = p2;
            }
        }
    }
    return k;
}

static inline void prank_emit_u32(uint8_t *out, size_t *pos, uint32_t val) {
    out[(*pos)++] = (uint8_t)(val & 0xFFu);
    out[(*pos)++] = (uint8_t)((val >> 8) & 0xFFu);
    out[(*pos)++] = (uint8_t)((val >> 16) & 0xFFu);
    out[(*pos)++] = (uint8_t)((val >> 24) & 0xFFu);
}

int bh_prank_forward(
    const uint8_t *in, size_t in_len,
    uint8_t **out, size_t *out_len,
    uint32_t *top1_hits_out, uint32_t *top3_hits_out
) {
    if (!out || !out_len) return -1;
    *out = NULL;
    *out_len = 0;
    if (in_len > 0x7FFFFFFFu) return -1;

    uint32_t *c1 = (uint32_t *)calloc(256u, sizeof(uint32_t));
    uint32_t *c2 = (uint32_t *)calloc(65536u, sizeof(uint32_t));
    uint32_t *c3 = (uint32_t *)calloc(TAB_BITS_18, sizeof(uint32_t));
    uint32_t *c4 = (uint32_t *)calloc(TAB_BITS_19, sizeof(uint32_t));
    uint32_t *cw = (uint32_t *)calloc(TAB_BITS_18, sizeof(uint32_t));
    if (!c1 || !c2 || !c3 || !c4 || !cw) {
        free(c1); free(c2); free(c3); free(c4); free(cw);
        return -1;
    }

    // Header: 4B orig_len + 4B top1_hits + 4B top3_hits + RLE0 rank stream
    size_t max_out = 12 + in_len * 2 + 16;
    uint8_t *buf = (uint8_t *)malloc(max_out);
    if (!buf) {
        free(c1); free(c2); free(c3); free(c4); free(cw);
        return -1;
    }

    uint8_t mtf[256];
    for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
    uint8_t hist[4] = {0};
    uint32_t word_hash = 0;
    uint32_t top1_hits = 0;
    uint32_t top3_hits = 0;
    size_t out_pos = 12;
    size_t zero_run = 0;

    for (size_t pos = 0; pos < in_len; pos++) {
        uint8_t actual = in[pos];
        uint8_t cands[10];
        uint8_t seen[256] = {0};
        int k = collect_preds(c1, c2, c3, c4, cw, hist, word_hash, cands, seen);

        int rank = -1;
        for (int j = 0; j < k; j++) {
            if (cands[j] == actual) {
                rank = j;
                break;
            }
        }
        if (rank < 0) {
            int r = k;
            for (int m = 0; m < 256; m++) {
                uint8_t sym = mtf[m];
                if (sym == actual) {
                    rank = r;
                    break;
                }
                if (!seen[sym]) r++;
            }
        }

        if (rank == 0) top1_hits++;
        if (rank < 3) top3_hits++;

        if (rank == 0) {
            zero_run++;
        } else {
            while (zero_run > 0) {
                zero_run--;
                buf[out_pos++] = (uint8_t)(zero_run & 1u);
                zero_run >>= 1;
            }
            if (rank < 254) {
                buf[out_pos++] = (uint8_t)(rank + 1);
            } else {
                buf[out_pos++] = 255u;
                buf[out_pos++] = (uint8_t)(rank - 254);
            }
        }

        // Update context tables & MTF
        uint32_t i1 = hist[0];
        uint32_t i2 = ((uint32_t)hist[1] << 8) | hist[0];
        uint32_t i3 = hash_bytes(hist, 3, 0) & (TAB_BITS_18 - 1u);
        uint32_t i4 = hash_bytes(hist, 4, 0) & (TAB_BITS_19 - 1u);
        uint32_t iw = hash32(word_hash, 0) & (TAB_BITS_18 - 1u);
        slot_update(&c1[i1], actual);
        slot_update(&c2[i2], actual);
        slot_update(&c3[i3], actual);
        slot_update(&c4[i4], actual);
        slot_update(&cw[iw], actual);

        int idx = 0;
        while (mtf[idx] != actual) idx++;
        if (idx > 0) {
            memmove(&mtf[1], &mtf[0], (size_t)idx);
            mtf[0] = actual;
        }

        hist[3] = hist[2]; hist[2] = hist[1]; hist[1] = hist[0]; hist[0] = actual;
        word_hash = is_word_byte(actual) ? (word_hash * 1315423911u + actual) : 0u;
    }

    while (zero_run > 0) {
        zero_run--;
        buf[out_pos++] = (uint8_t)(zero_run & 1u);
        zero_run >>= 1;
    }

    size_t hdr_pos = 0;
    prank_emit_u32(buf, &hdr_pos, (uint32_t)in_len);
    prank_emit_u32(buf, &hdr_pos, top1_hits);
    prank_emit_u32(buf, &hdr_pos, top3_hits);
    if (top1_hits_out) *top1_hits_out = top1_hits;
    if (top3_hits_out) *top3_hits_out = top3_hits;

    free(c1); free(c2); free(c3); free(c4); free(cw);
    *out = buf;
    *out_len = out_pos;
    return 0;
}

int bh_prank_inverse(const uint8_t *in, size_t in_len, uint8_t **out, size_t *out_len) {
    if (!in || !out || !out_len || in_len < 12) return -1;
    uint32_t orig_len = (uint32_t)in[0] | ((uint32_t)in[1] << 8) |
                        ((uint32_t)in[2] << 16) | ((uint32_t)in[3] << 24);
    *out = NULL;
    *out_len = 0;

    uint8_t *res = (uint8_t *)malloc(orig_len ? orig_len : 1u);
    if (!res) return -1;
    if (orig_len == 0) {
        *out = res;
        *out_len = 0;
        return 0;
    }

    uint32_t *c1 = (uint32_t *)calloc(256u, sizeof(uint32_t));
    uint32_t *c2 = (uint32_t *)calloc(65536u, sizeof(uint32_t));
    uint32_t *c3 = (uint32_t *)calloc(TAB_BITS_18, sizeof(uint32_t));
    uint32_t *c4 = (uint32_t *)calloc(TAB_BITS_19, sizeof(uint32_t));
    uint32_t *cw = (uint32_t *)calloc(TAB_BITS_18, sizeof(uint32_t));
    if (!c1 || !c2 || !c3 || !c4 || !cw) {
        free(res); free(c1); free(c2); free(c3); free(c4); free(cw);
        return -1;
    }

    uint8_t mtf[256];
    for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
    uint8_t hist[4] = {0};
    uint32_t word_hash = 0;

    size_t in_pos = 12;
    size_t out_pos = 0;
    size_t pending_zeros = 0;

    while (out_pos < orig_len) {
        int rank;
        if (pending_zeros > 0) {
            pending_zeros--;
            rank = 0;
        } else {
            if (in_pos >= in_len) {
                free(res); free(c1); free(c2); free(c3); free(c4); free(cw);
                return -1;
            }
            uint8_t b = in[in_pos++];
            if (b <= 1u) {
                size_t run = (size_t)(b + 1u);
                size_t weight = 2u;
                while (in_pos < in_len && in[in_pos] <= 1u) {
                    run += (size_t)(in[in_pos++] + 1u) * weight;
                    weight <<= 1;
                }
                pending_zeros = run - 1u;
                rank = 0;
            } else if (b < 255u) {
                rank = (int)b - 1;
            } else {
                if (in_pos >= in_len) {
                    free(res); free(c1); free(c2); free(c3); free(c4); free(cw);
                    return -1;
                }
                rank = 254 + (int)in[in_pos++];
                if (rank > 255) {
                    free(res); free(c1); free(c2); free(c3); free(c4); free(cw);
                    return -1;
                }
            }
        }

        uint8_t cands[10];
        uint8_t seen[256] = {0};
        int k = collect_preds(c1, c2, c3, c4, cw, hist, word_hash, cands, seen);

        uint8_t actual = 0;
        if (rank < k) {
            actual = cands[rank];
        } else {
            int r = k;
            int found = 0;
            for (int m = 0; m < 256; m++) {
                uint8_t sym = mtf[m];
                if (!seen[sym]) {
                    if (r == rank) {
                        actual = sym;
                        found = 1;
                        break;
                    }
                    r++;
                }
            }
            if (!found) {
                free(res); free(c1); free(c2); free(c3); free(c4); free(cw);
                return -1;
            }
        }

        res[out_pos++] = actual;

        uint32_t i1 = hist[0];
        uint32_t i2 = ((uint32_t)hist[1] << 8) | hist[0];
        uint32_t i3 = hash_bytes(hist, 3, 0) & (TAB_BITS_18 - 1u);
        uint32_t i4 = hash_bytes(hist, 4, 0) & (TAB_BITS_19 - 1u);
        uint32_t iw = hash32(word_hash, 0) & (TAB_BITS_18 - 1u);
        slot_update(&c1[i1], actual);
        slot_update(&c2[i2], actual);
        slot_update(&c3[i3], actual);
        slot_update(&c4[i4], actual);
        slot_update(&cw[iw], actual);

        int idx = 0;
        while (mtf[idx] != actual) idx++;
        if (idx > 0) {
            memmove(&mtf[1], &mtf[0], (size_t)idx);
            mtf[0] = actual;
        }

        hist[3] = hist[2]; hist[2] = hist[1]; hist[1] = hist[0]; hist[0] = actual;
        word_hash = is_word_byte(actual) ? (word_hash * 1315423911u + actual) : 0u;
    }

    free(c1); free(c2); free(c3); free(c4); free(cw);
    *out = res;
    *out_len = orig_len;
    return 0;
}

int bh_bwt_forward(const uint8_t *in, size_t len, uint8_t *out, uint32_t *primary_idx) {
    if (!primary_idx) return -1;
    if (len == 0) {
        *primary_idx = 0;
        return 0;
    }
    if (!in || !out) return -1;
    if (len == 1) {
        out[0] = in[0];
        *primary_idx = 0;
        return 0;
    }

    size_t n = len;
    size_t alphabet = (n > 256) ? n : 256;
    uint32_t *sa = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *rk = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *cnt = (uint32_t *)calloc(alphabet, sizeof(uint32_t));
    if (!sa || !rk || !tmp || !cnt) {
        free(sa); free(rk); free(tmp); free(cnt);
        return -1;
    }

    for (size_t i = 0; i < n; i++) {
        rk[i] = in[i];
        cnt[rk[i]]++;
    }
    for (size_t i = 1; i < 256; i++) cnt[i] += cnt[i - 1];
    for (size_t i = n; i > 0; i--) {
        uint32_t idx = (uint32_t)(i - 1);
        sa[--cnt[rk[idx]]] = idx;
    }

    tmp[sa[0]] = 0;
    size_t classes = 1;
    for (size_t i = 1; i < n; i++) {
        if (rk[sa[i]] != rk[sa[i - 1]]) classes++;
        tmp[sa[i]] = (uint32_t)(classes - 1);
    }
    memcpy(rk, tmp, n * sizeof(uint32_t));

    for (size_t k = 1; k < n && classes < n; k <<= 1) {
        for (size_t i = 0; i < n; i++) {
            uint32_t p = sa[i];
            tmp[i] = (p >= k) ? (uint32_t)(p - k) : (uint32_t)(p + n - k);
        }
        memset(cnt, 0, classes * sizeof(uint32_t));
        for (size_t i = 0; i < n; i++) cnt[rk[tmp[i]]]++;
        for (size_t i = 1; i < classes; i++) cnt[i] += cnt[i - 1];
        for (size_t i = n; i > 0; i--) {
            uint32_t idx = tmp[i - 1];
            sa[--cnt[rk[idx]]] = idx;
        }
        tmp[sa[0]] = 0;
        classes = 1;
        for (size_t i = 1; i < n; i++) {
            uint32_t cur1 = rk[sa[i]], prev1 = rk[sa[i - 1]];
            uint32_t cur2 = rk[(sa[i] + k) % n], prev2 = rk[(sa[i - 1] + k) % n];
            if (cur1 != prev1 || cur2 != prev2) classes++;
            tmp[sa[i]] = (uint32_t)(classes - 1);
        }
        memcpy(rk, tmp, n * sizeof(uint32_t));
    }

    uint32_t prim = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t p = sa[i];
        if (p == 0) {
            prim = (uint32_t)i;
            out[i] = in[n - 1];
        } else {
            out[i] = in[p - 1];
        }
    }
    *primary_idx = prim;

    free(sa); free(rk); free(tmp); free(cnt);
    return 0;
}

int bh_bwt_inverse(const uint8_t *in, size_t len, uint32_t primary_idx, uint8_t *out) {
    if (len == 0) return 0;
    if (!in || !out || primary_idx >= len) return -1;
    if (len == 1) {
        out[0] = in[0];
        return 0;
    }

    uint32_t count[256] = {0};
    for (size_t i = 0; i < len; i++) count[in[i]]++;

    uint32_t start[256];
    uint32_t sum = 0;
    for (size_t c = 0; c < 256; c++) {
        start[c] = sum;
        sum += count[c];
    }

    uint32_t *lf = (uint32_t *)malloc(len * sizeof(uint32_t));
    if (!lf) return -1;

    for (size_t i = 0; i < len; i++) {
        lf[start[in[i]]++] = (uint32_t)i;
    }

    uint32_t p = primary_idx;
    for (size_t i = 0; i < len; i++) {
        p = lf[p];
        out[i] = in[p];
    }

    free(lf);
    return 0;
}
