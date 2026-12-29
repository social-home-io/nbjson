// SPDX-License-Identifier: MPL-2.0
// Output buffer and scalar formatting for nbjson.dumps.
#pragma once

#include <bit>
#include <cmath>
#include <limits>

#include "common.hpp"
#include "zmij.h"

// 16-byte string scanning: NEON on aarch64, SSE2 (the x86-64 baseline) on
// x86; everything else, or a build with ND_NO_SIMD, uses the portable
// 8-byte path.
#if defined(ND_NO_SIMD)
#elif (defined(__aarch64__) && !defined(__AARCH64EB__)) || defined(_M_ARM64)
#include <arm_neon.h>
#define ND_SIMD_NEON 1
#elif defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define ND_SIMD_SSE2 1
#endif

namespace nbjson {

enum class SerError {
    None = 0,
    AllocationFailed,
    OutputTooLarge,
    DatetimeLibraryUnsupported,
    DefaultRecursionLimit,
    Integer53Bits,
    Integer64Bits,
    InvalidStr,
    InvalidFragment,
    KeyMustBeStr,
    RecursionLimit,
    TimeHasTzinfo,
    DictIntegerKey64Bit,
    DictKeyInvalidType,
    NumpyMalformed,
    NumpyNotCContiguous,
    NumpyNotNativeEndian,
    NumpyUnsupportedDatatype,
    NumpyUnsupportedDatetimeUnit,  // message in Serializer::err_msg
    UnsupportedType,               // message in Serializer::err_msg
    UuidInvalid,
};

// Writes JSON into a small inline buffer first and, once that is full, into
// a PyBytes object that grows geometrically and is shrunk to fit on
// finish(). A small document costs one exact-size allocation, a large one
// no final copy. Every write is preceded by a reserve() of its worst-case
// size; reserve() checks for size overflow (meteorjson: "check output size
// arithmetic").
class BytesWriter {
  public:
    static constexpr size_t kInline = 1024;
    static constexpr size_t kInitial =
        4096 - offsetof(PyBytesObject, ob_sval) - 1;
    static constexpr size_t kMaxCapacity =
        static_cast<size_t>(PY_SSIZE_T_MAX) - 1;

    BytesWriter() = default;
    BytesWriter(const BytesWriter &) = delete;
    BytesWriter &operator=(const BytesWriter &) = delete;
    ~BytesWriter() { Py_XDECREF(bytes_); }

    // Caller-owned result; the writer gives up the buffer.
    PyObject *finish(bool append_newline, SerError &err) {
        if (append_newline) {
            if (!reserve(1, err)) return nullptr;
            put(char('\n'));
        }
        Py_ssize_t n = static_cast<Py_ssize_t>(len());
        PyObject *out;
        if (bytes_ == nullptr) {
            out = PyBytes_FromStringAndSize(inline_, n);
            if (out == nullptr) err = SerError::AllocationFailed;
        } else {
            out = bytes_;
            bytes_ = nullptr;
            if (_PyBytes_Resize(&out, n) != 0) {
                err = SerError::AllocationFailed;
                out = nullptr;
            }
        }
        start_ = cur_ = end_ = nullptr;
        return out;
    }

    // Guarantees room for n bytes (and at least one more) at cur().
    ND_INLINE bool reserve(size_t n, SerError &err) {
        if (ND_LIKELY(n < static_cast<size_t>(end_ - cur_))) return true;
        return grow(n, err);
    }

    ND_INLINE char *cur() { return cur_; }
    ND_INLINE void advance(size_t n) { cur_ += n; }
    ND_INLINE void put(char c) { *cur_++ = c; }
    ND_INLINE void put(const char *s, size_t n) {
        std::memcpy(cur_, s, n);
        cur_ += n;
    }
    ND_INLINE void put_fill(char c, size_t n) {
        std::memset(cur_, c, n);
        cur_ += n;
    }
    size_t len() const { return static_cast<size_t>(cur_ - start_); }

  private:
    ND_NOINLINE bool grow(size_t n, SerError &err) {
        size_t used = len();
        if (n >= kMaxCapacity - used) {
            err = SerError::OutputTooLarge;
            return false;
        }
        size_t need = used + n;
        size_t cap = static_cast<size_t>(end_ - start_);
        if (cap < kInitial) cap = kInitial;
        while (need >= cap) {
            cap = (cap > kMaxCapacity / 2) ? kMaxCapacity : cap * 2;
        }
        if (bytes_ == nullptr) {
            // Leaving the inline buffer.
            bytes_ = PyBytes_FromStringAndSize(nullptr,
                                               static_cast<Py_ssize_t>(cap));
            if (bytes_ != nullptr) {
                // The first `used` bytes were written, if any.
                // NOLINTNEXTLINE(clang-analyzer-unix.cstring.UninitializedRead)
                std::memcpy(PyBytes_AS_STRING(bytes_), inline_, used);
            }
        } else if (_PyBytes_Resize(&bytes_, static_cast<Py_ssize_t>(cap)) !=
                   0) {
            bytes_ = nullptr;
        }
        if (bytes_ == nullptr) {
            start_ = cur_ = end_ = nullptr;
            err = SerError::AllocationFailed;
            return false;
        }
        start_ = PyBytes_AS_STRING(bytes_);
        cur_ = start_ + used;
        end_ = start_ + cap;
        return true;
    }

    PyObject *bytes_ = nullptr;  // null while writing to inline_
    char *start_ = inline_;
    char *cur_ = inline_;            // next byte to write
    char *end_ = inline_ + kInline;  // start + capacity
    char inline_[kInline];
};

// A write position kept in a local variable. Byte stores through a
// BytesWriter may alias the writer's own cursor, so it is reloaded after
// each one; code that emits many small pieces in a row (a datetime) writes
// through a Cursor and advances the writer once. The room must already be
// reserved.
struct Cursor {
    char *p;
    ND_INLINE char *cur() { return p; }
    ND_INLINE void advance(size_t n) { p += n; }
    ND_INLINE void put(char c) { *p++ = c; }
    ND_INLINE void put(const char *s, size_t n) {
        std::memcpy(p, s, n);
        p += n;
    }
};

// Small stack buffer used for dict keys (OPT_NON_STR_KEYS) and messages.
struct FixedBuf {
    char data[96];
    size_t len = 0;
    ND_INLINE char *cur() { return data + len; }
    ND_INLINE void advance(size_t n) { len += n; }
    ND_INLINE void put(char c) { data[len++] = c; }
    ND_INLINE void put(const char *s, size_t n) {
        std::memcpy(data + len, s, n);
        len += n;
    }
};

// ---------------------------------------------------------------- integers

inline constexpr char kDigits2[201] =
    "00010203040506070809101112131415161718192021222324252627282930313233343536"
    "37383940414243444546474849505152535455565758596061626364656667686970717273"
    "7475767778798081828384858687888990919293949596979899";

inline constexpr uint64_t kPow10[20] = {
    1ULL,
    10ULL,
    100ULL,
    1000ULL,
    10000ULL,
    100000ULL,
    1000000ULL,
    10000000ULL,
    100000000ULL,
    1000000000ULL,
    10000000000ULL,
    100000000000ULL,
    1000000000000ULL,
    10000000000000ULL,
    100000000000000ULL,
    1000000000000000ULL,
    10000000000000000ULL,
    100000000000000000ULL,
    1000000000000000000ULL,
    10000000000000000000ULL,
};

// Number of decimal digits of v (1 for 0).
ND_INLINE size_t count_digits(uint64_t v) {
    // 1233 / 4096 approximates log10(2); t is the digit count or one less.
    size_t t = (static_cast<size_t>(std::bit_width(v | 1)) * 1233) >> 12;
    return t + ((v | 1) >= kPow10[t]);
}

// Writes v to p, returns the number of bytes (max 20).
ND_INLINE size_t write_u64(char *p, uint64_t v) {
    size_t n = count_digits(v);
    char *q = p + n;
    // Four digits per division keeps the dependent chain short.
    while (v >= 10000) {
        uint32_t r = static_cast<uint32_t>(v % 10000);
        v /= 10000;
        q -= 4;
        std::memcpy(q, kDigits2 + (r / 100) * 2, 2);
        std::memcpy(q + 2, kDigits2 + (r % 100) * 2, 2);
    }
    if (v >= 100) {
        uint32_t r = static_cast<uint32_t>(v % 100);
        v /= 100;
        std::memcpy(q - 2, kDigits2 + r * 2, 2);
    }
    if (v >= 10) {
        std::memcpy(p, kDigits2 + v * 2, 2);
    } else {
        *p = static_cast<char>('0' + v);
    }
    return n;
}

ND_INLINE size_t write_i64(char *p, int64_t v) {
    if (v < 0) {
        *p = '-';
        return 1 + write_u64(p + 1, 0 - static_cast<uint64_t>(v));
    }
    return write_u64(p, static_cast<uint64_t>(v));
}

// Two digits, zero padded. A value of 100 or more (possible in a datetime
// rebuilt from raw pickle state) is written in full, like orjson does,
// instead of indexing past the digit table.
template <class W>
ND_INLINE void put_2digit(W &w, unsigned v) {
    if (ND_LIKELY(v < 100)) {
        w.put(kDigits2 + v * 2, 2);
    } else {
        w.advance(write_u64(w.cur(), v));
    }
}

template <class W>
ND_INLINE void put_3digit(W &w, unsigned v) {
    w.put(static_cast<char>('0' + v / 100));
    put_2digit(w, v % 100);
}

// ------------------------------------------------------------------ floats

// Shortest round-trip representation, formatted like orjson (zmij): plain
// decimal for exponents -5..=15 (f32: -6..=12), otherwise "d.ddde[+-]x".
// Writes at most 32 bytes. Non-finite values are the caller's business
// (they become null). This is the general formatter; write_finite_float()
// below handles the common magnitudes without the intermediate digit
// buffer.
template <class T>
ND_NOINLINE size_t write_finite_float_slow(char *out, T value) {
    // Shortest correctly rounded decimal: value = sig * 10^exp.
    zmij::dec_fp<> dec = zmij::to_decimal(value);
    uint64_t sig = dec.sig;
    int exp = dec.exp;
    char *p = out;
    if (dec.negative) *p++ = '-';
    if (sig == 0) {
        std::memcpy(p, "0.0", 3);
        return static_cast<size_t>(p + 3 - out);
    }
    while (sig % 10 == 0) {
        sig /= 10;
        ++exp;
    }
    char digits[24];
    size_t nd = write_u64(digits, sig);
    int sci = exp + static_cast<int>(nd) - 1;  // scientific exponent

    // orjson's ranges for plain notation: f64 -5..=15, f32 -6..=12.
    constexpr int fixed_min = sizeof(T) == sizeof(double) ? -5 : -6;
    constexpr int fixed_max = sizeof(T) == sizeof(double) ? 15 : 12;
    if (sci > fixed_max || sci < fixed_min) {
        *p++ = digits[0];
        if (nd > 1) {
            *p++ = '.';
            std::memcpy(p, digits + 1, nd - 1);
            p += nd - 1;
        }
        *p++ = 'e';
        *p++ = sci < 0 ? '-' : '+';
        p += write_u64(p, static_cast<uint64_t>(sci < 0 ? -sci : sci));
    } else if (sci >= 0) {
        size_t int_digits = static_cast<size_t>(sci) + 1;
        if (nd <= int_digits) {
            std::memcpy(p, digits, nd);
            p += nd;
            std::memset(p, '0', int_digits - nd);
            p += int_digits - nd;
            *p++ = '.';
            *p++ = '0';
        } else {
            std::memcpy(p, digits, int_digits);
            p += int_digits;
            *p++ = '.';
            std::memcpy(p, digits + int_digits, nd - int_digits);
            p += nd - int_digits;
        }
    } else {
        *p++ = '0';
        *p++ = '.';
        size_t zeros = static_cast<size_t>(-sci - 1);
        std::memset(p, '0', zeros);
        p += zeros;
        std::memcpy(p, digits, nd);
        p += nd;
    }
    return static_cast<size_t>(p - out);
}

// Upper bound of what write_finite_float() may touch in the output buffer.
inline constexpr size_t kFloatMaxBytes = zmij::double_buffer_size + 2;

// Largest magnitude (exclusive) for which zmij::write prints plain decimal
// notation; below it and from 1e-4 up, zmij's text is orjson's text, except
// that whole numbers lack the trailing ".0".
template <class T>
inline constexpr T kFloatFixedLimit = T(0);
template <>
inline constexpr double kFloatFixedLimit<double> = 1e16;
template <>
inline constexpr float kFloatFixedLimit<float> = 1e7f;

// Needs kFloatMaxBytes of room at `out`; returns the number of bytes written.
template <class T>
ND_INLINE size_t write_finite_float(char *out, T value) {
    T mag = value < 0 ? -value : value;
    if (ND_LIKELY(mag >= T(1e-4) && mag < kFloatFixedLimit<T>)) {
        // zmij formats straight into the output buffer.
        char *end = zmij::write(out, zmij::double_buffer_size, value);
        // mag < 1e16 fits an int64, so the round trip is well defined.
        if (static_cast<T>(static_cast<int64_t>(mag)) == mag) {
            std::memcpy(end, ".0", 2);
            end += 2;
        }
        return static_cast<size_t>(end - out);
    }
    return write_finite_float_slow(out, value);
}

template <class W, class T>
ND_INLINE void put_float(W &w, T value) {
    if (ND_UNLIKELY(!std::isfinite(value))) {
        w.put("null", 4);
    } else {
        w.advance(write_finite_float(w.cur(), value));
    }
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal half: normalise
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400) == 0);
            mant &= 0x3ff;
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) |
                   (mant << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ----------------------------------------------------------------- strings

// Escape table: for bytes < 0x20, '"' and '\\'. Entry is the escape text.
struct EscapeEntry {
    char text[6];
    uint8_t len;
};

inline constexpr EscapeEntry make_escape(unsigned c) {
    EscapeEntry e{};
    const char hex[] = "0123456789abcdef";
    switch (c) {
        case '\b': e = {{'\\', 'b'}, 2}; break;
        case '\t': e = {{'\\', 't'}, 2}; break;
        case '\n': e = {{'\\', 'n'}, 2}; break;
        case '\f': e = {{'\\', 'f'}, 2}; break;
        case '\r': e = {{'\\', 'r'}, 2}; break;
        case '"': e = {{'\\', '"'}, 2}; break;
        case '\\': e = {{'\\', '\\'}, 2}; break;
        default:
            e = {{'\\', 'u', '0', '0', hex[(c >> 4) & 0xf], hex[c & 0xf]}, 6};
    }
    return e;
}

struct EscapeTable {
    EscapeEntry e[93];
    constexpr EscapeTable() : e{} {
        for (unsigned i = 0; i < 93; ++i) e[i] = make_escape(i);
    }
};
inline constexpr EscapeTable kEscapes{};

ND_INLINE bool needs_escape(unsigned char c) {
    return c < 0x20 || c == '"' || c == '\\';
}

// True when any of the 8 bytes is < 0x20, '"' or '\\'.
ND_INLINE bool word_needs_escape(uint64_t v) {
    constexpr uint64_t ones = 0x0101010101010101ULL;
    constexpr uint64_t high = 0x8080808080808080ULL;
    uint64_t lt20 = (v - ones * 0x20) & ~v;
    uint64_t q = v ^ (ones * 0x22);
    uint64_t eq_quote = (q - ones) & ~q;
    uint64_t b = v ^ (ones * 0x5c);
    uint64_t eq_bs = (b - ones) & ~b;
    return ((lt20 | eq_quote | eq_bs) & high) != 0;
}

ND_INLINE unsigned ctz64(uint64_t v) {
    return static_cast<unsigned>(std::countr_zero(v));
}

// Appends "<escaped s>" (with quotes). Caller must have reserved
// n * 6 + 2 bytes at dst.
//
// Blocks are copied to dst before they are inspected; that is covered by
// the reservation because a block of k source bytes is only stored while at
// least k source bytes remain, and each of those has 6 output bytes.
ND_INLINE void put_escaped(char *&out, const char *s, size_t n) {
    char *dst = out;
    *dst++ = '"';
    const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
    const unsigned char *end = p + n;
#if defined(ND_SIMD_NEON)
    const uint8x16_t space = vdupq_n_u8(0x20);
    const uint8x16_t quote = vdupq_n_u8('"');
    const uint8x16_t bslash = vdupq_n_u8('\\');
    while (end - p >= 16) {
        uint8x16_t v = vld1q_u8(p);
        vst1q_u8(reinterpret_cast<unsigned char *>(dst), v);
        uint8x16_t m =
            vorrq_u8(vcltq_u8(v, space),
                     vorrq_u8(vceqq_u8(v, quote), vceqq_u8(v, bslash)));
        // 4 mask bits per byte, in memory order.
        uint64_t bits = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(m), 4)), 0);
        if (ND_LIKELY(bits == 0)) {
            p += 16;
            dst += 16;
            continue;
        }
        unsigned idx = ctz64(bits) >> 2;
        p += idx;
        dst += idx;
        const EscapeEntry &e = kEscapes.e[*p++];
        std::memcpy(dst, e.text, 6);
        dst += e.len;
    }
#elif defined(ND_SIMD_SSE2)
    const __m128i lowmax = _mm_set1_epi8(0x1f);
    const __m128i quote = _mm_set1_epi8('"');
    const __m128i bslash = _mm_set1_epi8('\\');
    while (end - p >= 16) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), v);
        // unsigned v <= 0x1f  <=>  min(v, 0x1f) == v
        __m128i m = _mm_or_si128(
            _mm_cmpeq_epi8(_mm_min_epu8(v, lowmax), v),
            _mm_or_si128(_mm_cmpeq_epi8(v, quote), _mm_cmpeq_epi8(v, bslash)));
        unsigned bits = static_cast<unsigned>(_mm_movemask_epi8(m));
        if (ND_LIKELY(bits == 0)) {
            p += 16;
            dst += 16;
            continue;
        }
        unsigned idx = static_cast<unsigned>(std::countr_zero(bits));
        p += idx;
        dst += idx;
        const EscapeEntry &e = kEscapes.e[*p++];
        std::memcpy(dst, e.text, 6);
        dst += e.len;
    }
#else
    while (end - p >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        if (word_needs_escape(v)) {
            // Copy up to and including the first byte that needs it.
            unsigned char c;
            while (!needs_escape(c = *p++)) *dst++ = static_cast<char>(c);
            const EscapeEntry &e = kEscapes.e[c];
            std::memcpy(dst, e.text, 6);
            dst += e.len;
            continue;
        }
        std::memcpy(dst, &v, 8);
        dst += 8;
        p += 8;
    }
#endif
    // Tail (the whole string when it is short): two overlapping words
    // cover 4..16 bytes when nothing needs escaping.
    size_t r = static_cast<size_t>(end - p);
    if (r >= 8) {
        uint64_t a, b;
        std::memcpy(&a, p, 8);
        std::memcpy(&b, end - 8, 8);
        if (ND_LIKELY(!word_needs_escape(a) && !word_needs_escape(b))) {
            std::memcpy(dst, &a, 8);
            std::memcpy(dst + r - 8, &b, 8);
            dst += r;
            p = end;
        }
    } else if (r >= 4) {
        uint32_t a, b;
        std::memcpy(&a, p, 4);
        std::memcpy(&b, end - 4, 4);
        if (ND_LIKELY(
                !word_needs_escape((static_cast<uint64_t>(b) << 32) | a))) {
            std::memcpy(dst, &a, 4);
            std::memcpy(dst + r - 4, &b, 4);
            dst += r;
            p = end;
        }
    }
    while (p < end) {
        unsigned char c = *p++;
        if (ND_LIKELY(!needs_escape(c))) {
            *dst++ = static_cast<char>(c);
        } else {
            const EscapeEntry &e = kEscapes.e[c];
            std::memcpy(dst, e.text, 6);
            dst += e.len;
        }
    }
    *dst++ = '"';
    out = dst;
}

// Writes the quoted, escaped string. On success at least `extra - 2` bytes
// stay reserved after it, so a caller can cover what it writes next.
template <class W>
ND_INLINE bool write_escaped(W &w, const char *s, size_t n, SerError &err,
                             size_t extra = 16) {
    if (ND_UNLIKELY(n > (BytesWriter::kMaxCapacity - extra) / 6)) {
        err = SerError::OutputTooLarge;
        return false;
    }
    if (!w.reserve(n * 6 + extra, err)) return false;
    char *dst = w.cur();
    char *start = dst;
    put_escaped(dst, s, n);
    w.advance(static_cast<size_t>(dst - start));
    return true;
}

}  // namespace nbjson
