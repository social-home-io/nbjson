// SPDX-License-Identifier: MPL-2.0
// Output buffer and scalar formatting for ndjson.dumps.
#pragma once

#include <charconv>
#include <cmath>
#include <limits>

#include "common.hpp"
#include "zmij.h"

namespace ndjson {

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

// Writes JSON into a PyBytes object that grows geometrically and is shrunk
// to fit on finish(), so the result needs no copy. Every write is preceded by
// a reserve() of its worst-case size; reserve() checks for size overflow
// (meteorjson: "check output size arithmetic").
class BytesWriter {
  public:
    static constexpr size_t kInitial =
        4096 - offsetof(PyBytesObject, ob_sval) - 1;
    static constexpr size_t kMaxCapacity =
        static_cast<size_t>(PY_SSIZE_T_MAX) - 1;

    BytesWriter() = default;
    BytesWriter(const BytesWriter &) = delete;
    BytesWriter &operator=(const BytesWriter &) = delete;
    ~BytesWriter() { Py_XDECREF(bytes_); }

    bool init() {
        bytes_ = PyBytes_FromStringAndSize(nullptr,
                                           static_cast<Py_ssize_t>(kInitial));
        if (bytes_ == nullptr) return false;
        cap_ = kInitial;
        len_ = 0;
        return true;
    }

    // Caller-owned result; the writer gives up the buffer.
    PyObject *finish(bool append_newline, SerError &err) {
        if (append_newline) {
            if (!reserve(1, err)) return nullptr;
            put(char('\n'));
        }
        PyObject *out = bytes_;
        bytes_ = nullptr;
        if (_PyBytes_Resize(&out, static_cast<Py_ssize_t>(len_)) != 0) {
            err = SerError::AllocationFailed;
            return nullptr;
        }
        return out;
    }

    ND_INLINE bool reserve(size_t n, SerError &err) {
        if (ND_LIKELY(n < cap_ - len_)) return true;
        return grow(n, err);
    }

    ND_INLINE char *cur() {
        return PyBytes_AS_STRING(bytes_) + len_;
    }
    ND_INLINE void advance(size_t n) { len_ += n; }
    ND_INLINE void put(char c) { PyBytes_AS_STRING(bytes_)[len_++] = c; }
    ND_INLINE void put(const char *s, size_t n) {
        std::memcpy(cur(), s, n);
        len_ += n;
    }
    ND_INLINE void put_fill(char c, size_t n) {
        std::memset(cur(), c, n);
        len_ += n;
    }
    size_t len() const { return len_; }

  private:
    ND_NOINLINE bool grow(size_t n, SerError &err) {
        if (n >= kMaxCapacity - len_) {
            err = SerError::OutputTooLarge;
            return false;
        }
        size_t need = len_ + n;
        size_t cap = cap_;
        while (need >= cap) {
            cap = (cap > kMaxCapacity / 2) ? kMaxCapacity : cap * 2;
        }
        if (_PyBytes_Resize(&bytes_, static_cast<Py_ssize_t>(cap)) != 0) {
            bytes_ = nullptr;
            err = SerError::AllocationFailed;
            return false;
        }
        cap_ = cap;
        return true;
    }

    PyObject *bytes_ = nullptr;
    size_t cap_ = 0;
    size_t len_ = 0;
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

// Writes v to p, returns the number of bytes (max 20).
ND_INLINE size_t write_u64(char *p, uint64_t v) {
    char tmp[20];
    char *end = tmp + 20;
    char *q = end;
    while (v >= 100) {
        uint64_t r = v % 100;
        v /= 100;
        q -= 2;
        std::memcpy(q, kDigits2 + r * 2, 2);
    }
    if (v >= 10) {
        q -= 2;
        std::memcpy(q, kDigits2 + v * 2, 2);
    } else {
        *--q = static_cast<char>('0' + v);
    }
    size_t n = static_cast<size_t>(end - q);
    std::memcpy(p, q, n);
    return n;
}

ND_INLINE size_t write_i64(char *p, int64_t v) {
    if (v < 0) {
        *p = '-';
        return 1 + write_u64(p + 1, 0 - static_cast<uint64_t>(v));
    }
    return write_u64(p, static_cast<uint64_t>(v));
}

template <class W>
ND_INLINE void put_2digit(W &w, unsigned v) {
    w.put(kDigits2 + v * 2, 2);
}

template <class W>
ND_INLINE void put_3digit(W &w, unsigned v) {
    w.put(static_cast<char>('0' + v / 100));
    put_2digit(w, v % 100);
}

// ------------------------------------------------------------------ floats

// Shortest round-trip representation, formatted like orjson (zmij): plain
// decimal for exponents in [-5, 16), otherwise "d.ddde[+-]x". Writes at most
// 32 bytes. Non-finite values are the caller's business (they become null).
template <class T>
ND_INLINE size_t write_finite_float(char *out, T value) {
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

    if (sci >= 16 || sci < -5) {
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

// Appends "<escaped s>" (with quotes). Caller must have reserved
// n * 6 + 2 bytes.
ND_INLINE void put_escaped(char *&dst, const char *s, size_t n) {
    *dst++ = '"';
    const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
    const unsigned char *end = p + n;
    while (p < end) {
        while (end - p >= 8) {
            uint64_t v;
            std::memcpy(&v, p, 8);
            if (word_needs_escape(v)) break;
            std::memcpy(dst, p, 8);
            dst += 8;
            p += 8;
        }
        if (p >= end) break;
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
}

template <class W>
ND_INLINE bool write_escaped(W &w, const char *s, size_t n, SerError &err) {
    if (ND_UNLIKELY(n > (BytesWriter::kMaxCapacity - 16) / 6)) {
        err = SerError::OutputTooLarge;
        return false;
    }
    if (!w.reserve(n * 6 + 16, err)) return false;
    char *dst = w.cur();
    char *start = dst;
    put_escaped(dst, s, n);
    w.advance(static_cast<size_t>(dst - start));
    return true;
}

}  // namespace ndjson
