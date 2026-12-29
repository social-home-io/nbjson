// SPDX-License-Identifier: MPL-2.0
// numpy support for nbjson.dumps — port of orjson/meteorjson serialize/numpy.
// numpy is never linked: arrays are read through the array interface
// (__array_struct__) and scalars through their fixed C layout.
#include "numpy.hpp"

#include <string>

namespace nbjson::numpy {

namespace {

struct Types {
    bool loaded = false;
    bool available = false;
    PyTypeObject *array = nullptr;
    PyTypeObject *float64 = nullptr;
    PyTypeObject *float32 = nullptr;
    PyTypeObject *float16 = nullptr;
    PyTypeObject *int64 = nullptr;
    PyTypeObject *int32 = nullptr;
    PyTypeObject *int16 = nullptr;
    PyTypeObject *int8 = nullptr;
    PyTypeObject *uint64 = nullptr;
    PyTypeObject *uint32 = nullptr;
    PyTypeObject *uint16 = nullptr;
    PyTypeObject *uint8 = nullptr;
    PyTypeObject *bool_ = nullptr;
    PyTypeObject *datetime64 = nullptr;
};

Types T;

PyTypeObject *lookup(PyObject *mod, const char *name) {
    PyObject *o = PyObject_GetAttrString(mod, name);
    if (o == nullptr) {
        PyErr_Clear();
        return nullptr;
    }
    // A monkeypatched or fake numpy module could expose a non-type under this
    // name; never treat it as a type. (The scalar readers additionally bounds-
    // check the instance layout before reading the value past PyObject_HEAD.)
    if (!PyType_Check(o)) {
        Py_DECREF(o);
        return nullptr;
    }
    // Kept for the life of the process, like orjson's NUMPY_TYPES.
    return reinterpret_cast<PyTypeObject *>(o);
}

const Types &types() {
    if (!T.loaded) {
        T.loaded = true;
        PyObject *mod = PyImport_ImportModule("numpy");
        if (mod == nullptr) {
            PyErr_Clear();
            return T;
        }
        T.array = lookup(mod, "ndarray");
        T.float16 = lookup(mod, "half");
        T.float32 = lookup(mod, "float32");
        T.float64 = lookup(mod, "float64");
        T.int8 = lookup(mod, "int8");
        T.int16 = lookup(mod, "int16");
        T.int32 = lookup(mod, "int32");
        T.int64 = lookup(mod, "int64");
        T.uint8 = lookup(mod, "uint8");
        T.uint16 = lookup(mod, "uint16");
        T.uint32 = lookup(mod, "uint32");
        T.uint64 = lookup(mod, "uint64");
        T.bool_ = lookup(mod, "bool_");
        T.datetime64 = lookup(mod, "datetime64");
        Py_DECREF(mod);
        T.available = true;
    }
    return T;
}

// numpy's PyArrayInterface (array interface protocol, version 2).
struct ArrayInterface {
    int two;
    int nd;
    char typekind;
    int itemsize;
    int flags;
    Py_intptr_t *shape;
    Py_intptr_t *strides;
    void *data;
    PyObject *descr;
};

constexpr int NPY_ARRAY_C_CONTIGUOUS = 0x1;
constexpr int NPY_ARRAY_NOTSWAPPED = 0x200;

template <class V>
struct Scalar {
    PyObject_HEAD V value;
};

// ------------------------------------------------------------ datetime64

enum class Unit {
    NaT,
    Years,
    Months,
    Weeks,
    Days,
    Hours,
    Minutes,
    Seconds,
    Milliseconds,
    Microseconds,
    Nanoseconds,
    Picoseconds,
    Femtoseconds,
    Attoseconds,
    Generic,
};

const char *unit_name(Unit u) {
    switch (u) {
        case Unit::NaT: return "NaT";
        case Unit::Years: return "years";
        case Unit::Months: return "months";
        case Unit::Weeks: return "weeks";
        case Unit::Days: return "days";
        case Unit::Hours: return "hours";
        case Unit::Minutes: return "minutes";
        case Unit::Seconds: return "seconds";
        case Unit::Milliseconds: return "milliseconds";
        case Unit::Microseconds: return "microseconds";
        case Unit::Nanoseconds: return "nanoseconds";
        case Unit::Picoseconds: return "picoseconds";
        case Unit::Femtoseconds: return "femtoseconds";
        case Unit::Attoseconds: return "attoseconds";
        case Unit::Generic: return "generic";
    }
    return "generic";
}

// Reads the unit from obj.dtype.descr[0][1], e.g. "<M8[ns]". The array
// interface's descr is not populated for datetime64 (numpy#5350).
// A multiplier such as "<M8[2D]" maps to Generic and is rejected
// (meteorjson fix: unsupported units must raise, not abort).
Unit unit_of(PyObject *op) {
    Unit unit = Unit::NaT;
    PyObject *dtype = PyObject_GetAttr(op, G.str_dtype);
    PyObject *descr = dtype ? PyObject_GetAttr(dtype, G.str_descr) : nullptr;
    if (descr != nullptr && PyList_Check(descr) && PyList_GET_SIZE(descr) > 0) {
        PyObject *el0 = PyList_GET_ITEM(descr, 0);
        if (PyTuple_Check(el0) && PyTuple_GET_SIZE(el0) > 1) {
            PyObject *s = PyTuple_GET_ITEM(el0, 1);
            Py_ssize_t n;
            const char *p = PyUnicode_CheckExact(s) ? str_utf8(s, &n) : nullptr;
            if (p != nullptr && n >= 5) {
                std::string u(p + 4, static_cast<size_t>(n - 5));
                if (u == "Y")
                    unit = Unit::Years;
                else if (u == "M")
                    unit = Unit::Months;
                else if (u == "W")
                    unit = Unit::Weeks;
                else if (u == "D")
                    unit = Unit::Days;
                else if (u == "h")
                    unit = Unit::Hours;
                else if (u == "m")
                    unit = Unit::Minutes;
                else if (u == "s")
                    unit = Unit::Seconds;
                else if (u == "ms")
                    unit = Unit::Milliseconds;
                else if (u == "us")
                    unit = Unit::Microseconds;
                else if (u == "ns")
                    unit = Unit::Nanoseconds;
                else if (u == "ps")
                    unit = Unit::Picoseconds;
                else if (u == "fs")
                    unit = Unit::Femtoseconds;
                else if (u == "as")
                    unit = Unit::Attoseconds;
                else
                    unit = Unit::Generic;
            }
        }
    }
    Py_XDECREF(descr);
    Py_XDECREF(dtype);
    PyErr_Clear();
    return unit;
}

struct Civil {
    int64_t year;
    unsigned month, day, hour, minute, second, nanosecond;
};

inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

inline int64_t floor_mod(int64_t a, int64_t b) {
    // Do the whole `a - floor_div(a, b) * b` in unsigned: for a datetime64
    // NaT value (INT64_MIN) both the product and the subtraction overflow a
    // signed int64 (UB). Unsigned arithmetic wraps with defined behaviour to
    // the same two's-complement bit pattern, so the result is unchanged for
    // every in-range value.
    uint64_t prod =
        static_cast<uint64_t>(floor_div(a, b)) * static_cast<uint64_t>(b);
    return static_cast<int64_t>(static_cast<uint64_t>(a) - prod);
}

// Howard Hinnant's civil_from_days.
void civil_from_days(int64_t z, int64_t &y, unsigned &m, unsigned &d) {
    z += 719468;
    const int64_t era = floor_div(z, 146097);
    const int64_t doe = z - era * 146097;
    const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = yoe + era * 400;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int64_t mp = (5 * doy + 2) / 153;
    d = static_cast<unsigned>(doy - (153 * mp + 2) / 5 + 1);
    m = static_cast<unsigned>(mp < 10 ? mp + 3 : mp - 9);
    if (m <= 2) ++y;
}

// a * b into *out, true on signed overflow. MSVC has no __builtin.
ND_INLINE bool mul_ovf(int64_t a, int64_t b, int64_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_mul_overflow(a, b, out);
#else
    // b is a small positive constant here, but keep it general.
    if (b != 0) {
        if (a > INT64_MAX / b || a < INT64_MIN / b) return true;
    }
    *out = a * b;
    return false;
#endif
}

enum class DtErr { Ok, Unsupported, Unrepresentable };

DtErr to_civil(Unit unit, int64_t val, Civil &c) {
    c = Civil{1970, 1, 1, 0, 0, 0, 0};
    int64_t secs = 0;
    int64_t nanos = 0;
    switch (unit) {
        case Unit::Years: {
            if (val > 9999 - 1970 || val < -1970) return DtErr::Unrepresentable;
            c.year = val + 1970;
            return DtErr::Ok;
        }
        case Unit::Months: {
            int64_t year = floor_div(val, 12) + 1970;
            if (year < 0 || year > 9999) return DtErr::Unrepresentable;
            c.year = year;
            c.month = static_cast<unsigned>(floor_mod(val, 12) + 1);
            return DtErr::Ok;
        }
        case Unit::Weeks:
            if (mul_ovf(val, int64_t{7 * 86400}, &secs)) {
                return DtErr::Unrepresentable;
            }
            break;
        case Unit::Days:
            if (mul_ovf(val, int64_t{86400}, &secs)) {
                return DtErr::Unrepresentable;
            }
            break;
        case Unit::Hours:
            if (mul_ovf(val, int64_t{3600}, &secs)) {
                return DtErr::Unrepresentable;
            }
            break;
        case Unit::Minutes:
            if (mul_ovf(val, int64_t{60}, &secs)) {
                return DtErr::Unrepresentable;
            }
            break;
        case Unit::Seconds: secs = val; break;
        case Unit::Milliseconds:
            secs = floor_div(val, 1000);
            nanos = floor_mod(val, 1000) * 1000000;
            break;
        case Unit::Microseconds:
            secs = floor_div(val, 1000000);
            nanos = floor_mod(val, 1000000) * 1000;
            break;
        case Unit::Nanoseconds:
            secs = floor_div(val, 1000000000);
            nanos = floor_mod(val, 1000000000);
            break;
        default: return DtErr::Unsupported;
    }
    int64_t days = floor_div(secs, 86400);
    int64_t sod = floor_mod(secs, 86400);
    civil_from_days(days, c.year, c.month, c.day);
    if (c.year < 0 || c.year > 9999) return DtErr::Unrepresentable;
    c.hour = static_cast<unsigned>(sod / 3600);
    c.minute = static_cast<unsigned>((sod % 3600) / 60);
    c.second = static_cast<unsigned>(sod % 60);
    c.nanosecond = static_cast<unsigned>(nanos);
    return DtErr::Ok;
}

// Needs 48 bytes reserved.
void write_civil(BytesWriter &w, const Civil &c, Opt opts) {
    w.put('"');
    int64_t year = c.year;
    if (year < 1000) {
        w.put('0');
        if (year < 100) w.put('0');
        if (year < 10) w.put('0');
    }
    w.advance(write_u64(w.cur(), static_cast<uint64_t>(year)));
    w.put('-');
    put_2digit(w, c.month);
    w.put('-');
    put_2digit(w, c.day);
    w.put('T');
    put_2digit(w, c.hour);
    w.put(':');
    put_2digit(w, c.minute);
    w.put(':');
    put_2digit(w, c.second);
    if (!(opts & opt::OMIT_MICROSECONDS)) {
        unsigned us = c.nanosecond / 1000;
        if (us != 0) {
            w.put('.');
            put_3digit(w, us / 1000);
            put_3digit(w, us % 1000);
        }
    }
    if (opts & opt::NAIVE_UTC) {
        if (opts & opt::UTC_Z) {
            w.put('Z');
        } else {
            w.put("+00:00", 6);
        }
    }
    w.put('"');
}

Status datetime_error(DtErr e, Unit unit, int64_t val, PyObject *&err_msg) {
    Py_XDECREF(err_msg);
    if (e == DtErr::Unsupported) {
        err_msg = PyUnicode_FromFormat("unsupported numpy.datetime64 unit: %s",
                                       unit_name(unit));
    } else {
        err_msg =
            PyUnicode_FromFormat("unrepresentable numpy.datetime64: %lld %s",
                                 static_cast<long long>(val), unit_name(unit));
    }
    return Status::DatetimeError;
}

// ----------------------------------------------------------------- arrays

enum class Kind {
    Bool,
    Datetime64,
    F16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64
};

bool find_kind(const ArrayInterface *a, Kind &k) {
    switch (a->typekind) {
        case 'b':
            if (a->itemsize == 1) {
                k = Kind::Bool;
                return true;
            }
            return false;
        case 'M':
            if (a->itemsize == 8) {
                k = Kind::Datetime64;
                return true;
            }
            return false;
        case 'f':
            switch (a->itemsize) {
                case 2: k = Kind::F16; return true;
                case 4: k = Kind::F32; return true;
                case 8: k = Kind::F64; return true;
            }
            return false;
        case 'i':
            switch (a->itemsize) {
                case 1: k = Kind::I8; return true;
                case 2: k = Kind::I16; return true;
                case 4: k = Kind::I32; return true;
                case 8: k = Kind::I64; return true;
            }
            return false;
        case 'u':
            switch (a->itemsize) {
                case 1: k = Kind::U8; return true;
                case 2: k = Kind::U16; return true;
                case 4: k = Kind::U32; return true;
                case 8: k = Kind::U64; return true;
            }
            return false;
    }
    return false;
}

template <class V>
V load(const char *p) {
    V v;
    std::memcpy(&v, p, sizeof(V));
    return v;
}

struct ArrayWriter {
    BytesWriter &w;
    const ArrayInterface *a;
    Kind kind;
    Unit unit;
    Opt opts;
    bool pretty;
    PyObject *&err_msg;
    SerError &err;

    // Separator before an element; reserves room for the element itself
    // (meteorjson: every value reserves its own output).
    bool sep(bool first, size_t indent) {
        if (!w.reserve(indent + 96, err)) return false;
        if (pretty) {
            if (!first) w.put(',');
            w.put('\n');
            w.put_fill(' ', indent);
        } else if (!first) {
            w.put(',');
        }
        return true;
    }

    bool close(size_t indent) {
        if (!w.reserve(indent + 16, err)) return false;
        if (pretty) {
            w.put('\n');
            w.put_fill(' ', indent);
        }
        w.put(']');
        return true;
    }

    size_t item_max_len() const {
        switch (kind) {
            case Kind::Bool: return 5;
            case Kind::F64:
            case Kind::F32:
            case Kind::F16: return kFloatMaxBytes;
            case Kind::Datetime64: return 48;
            default: return 21;
        }
    }

    Status item(const char *p) {
        switch (kind) {
            case Kind::Bool:
                if (*p)
                    w.put("true", 4);
                else
                    w.put("false", 5);
                break;
            case Kind::F64: put_float(w, load<double>(p)); break;
            case Kind::F32: put_float(w, load<float>(p)); break;
            case Kind::F16: put_float(w, f16_to_f32(load<uint16_t>(p))); break;
            case Kind::I8:
                w.advance(write_i64(w.cur(), load<int8_t>(p)));
                break;
            case Kind::I16:
                w.advance(write_i64(w.cur(), load<int16_t>(p)));
                break;
            case Kind::I32:
                w.advance(write_i64(w.cur(), load<int32_t>(p)));
                break;
            case Kind::I64:
                w.advance(write_i64(w.cur(), load<int64_t>(p)));
                break;
            case Kind::U8:
                w.advance(write_u64(w.cur(), load<uint8_t>(p)));
                break;
            case Kind::U16:
                w.advance(write_u64(w.cur(), load<uint16_t>(p)));
                break;
            case Kind::U32:
                w.advance(write_u64(w.cur(), load<uint32_t>(p)));
                break;
            case Kind::U64:
                w.advance(write_u64(w.cur(), load<uint64_t>(p)));
                break;
            case Kind::Datetime64: {
                int64_t v = load<int64_t>(p);
                Civil c;
                DtErr e = to_civil(unit, v, c);
                if (e != DtErr::Ok) return datetime_error(e, unit, v, err_msg);
                write_civil(w, c, opts);
                break;
            }
        }
        return Status::Ok;
    }

    Status write(int dim, const char *base, size_t indent) {
        if (!w.reserve(indent + 64, err)) return Status::WriterError;
        Py_intptr_t n = a->shape[dim];
        if (n == 0) {
            w.put("[]", 2);
            return Status::Ok;
        }
        w.put('[');
        size_t inner = pretty ? indent + 2 : indent;
        bool leaf = dim == a->nd - 1;
        if (leaf) {
            // One reservation for the whole row, sized for the widest
            // possible item (meteorjson: reserve before writing).
            size_t per = inner + item_max_len() + 2;
            if (static_cast<size_t>(n) >
                (BytesWriter::kMaxCapacity - 64) / per) {
                err = SerError::OutputTooLarge;
                return Status::WriterError;
            }
            if (!w.reserve(static_cast<size_t>(n) * per + 64, err)) {
                return Status::WriterError;
            }
            for (Py_intptr_t i = 0; i < n; ++i) {
                if (pretty) {
                    if (i != 0) w.put(',');
                    w.put('\n');
                    w.put_fill(' ', inner);
                } else if (i != 0) {
                    w.put(',');
                }
                Status st = item(base + i * a->itemsize);
                if (st != Status::Ok) return st;
            }
            if (!close(indent)) return Status::WriterError;
            return Status::Ok;
        }
        for (Py_intptr_t i = 0; i < n; ++i) {
            if (!sep(i == 0, inner)) return Status::WriterError;
            if (leaf) {
                Status st = item(base + i * a->itemsize);
                if (st != Status::Ok) return st;
            } else {
                Status st = write(dim + 1, base + i * a->strides[dim], inner);
                if (st != Status::Ok) return st;
            }
        }
        if (!close(indent)) return Status::WriterError;
        return Status::Ok;
    }
};

}  // namespace

bool is_scalar(PyTypeObject *tp) {
    const Types &t = types();
    if (!t.available) return false;
    return tp == t.float64 || tp == t.float32 || tp == t.float16 ||
           tp == t.int64 || tp == t.int16 || tp == t.int32 || tp == t.int8 ||
           tp == t.uint64 || tp == t.uint32 || tp == t.uint8 ||
           tp == t.uint16 || tp == t.bool_ || tp == t.datetime64;
}

bool is_array(PyTypeObject *tp) {
    const Types &t = types();
    return t.available && tp == t.array;
}

Status write_scalar(BytesWriter &w, PyObject *op, Opt opts,
                    PyObject *&err_msg) {
    const Types &t = types();
    PyTypeObject *tp = Py_TYPE(op);
    // A fake numpy could register a scalar type whose instances are smaller
    // than the value we read past PyObject_HEAD; refuse to read out of bounds.
    auto fits = [tp](size_t need) {
        // Py_TYPE is never null.
        // NOLINTNEXTLINE(clang-analyzer-core.NullDereference)
        return tp->tp_basicsize >= static_cast<Py_ssize_t>(need);
    };
#define ND_SCALAR_FITS(V) \
    if (!fits(sizeof(Scalar<V>))) return Status::Malformed
    if (tp == t.float64) {
        ND_SCALAR_FITS(double);
        put_float(w, reinterpret_cast<Scalar<double> *>(op)->value);
    } else if (tp == t.float32) {
        ND_SCALAR_FITS(float);
        put_float(w, reinterpret_cast<Scalar<float> *>(op)->value);
    } else if (tp == t.float16) {
        ND_SCALAR_FITS(uint16_t);
        put_float(w,
                  f16_to_f32(reinterpret_cast<Scalar<uint16_t> *>(op)->value));
    } else if (tp == t.int64) {
        ND_SCALAR_FITS(int64_t);
        w.advance(
            write_i64(w.cur(), reinterpret_cast<Scalar<int64_t> *>(op)->value));
    } else if (tp == t.int32) {
        ND_SCALAR_FITS(int32_t);
        w.advance(
            write_i64(w.cur(), reinterpret_cast<Scalar<int32_t> *>(op)->value));
    } else if (tp == t.int16) {
        ND_SCALAR_FITS(int16_t);
        w.advance(
            write_i64(w.cur(), reinterpret_cast<Scalar<int16_t> *>(op)->value));
    } else if (tp == t.int8) {
        ND_SCALAR_FITS(int8_t);
        w.advance(
            write_i64(w.cur(), reinterpret_cast<Scalar<int8_t> *>(op)->value));
    } else if (tp == t.uint64) {
        ND_SCALAR_FITS(uint64_t);
        w.advance(write_u64(w.cur(),
                            reinterpret_cast<Scalar<uint64_t> *>(op)->value));
    } else if (tp == t.uint32) {
        ND_SCALAR_FITS(uint32_t);
        w.advance(write_u64(w.cur(),
                            reinterpret_cast<Scalar<uint32_t> *>(op)->value));
    } else if (tp == t.uint16) {
        ND_SCALAR_FITS(uint16_t);
        w.advance(write_u64(w.cur(),
                            reinterpret_cast<Scalar<uint16_t> *>(op)->value));
    } else if (tp == t.uint8) {
        ND_SCALAR_FITS(uint8_t);
        w.advance(
            write_u64(w.cur(), reinterpret_cast<Scalar<uint8_t> *>(op)->value));
    } else if (tp == t.bool_) {
        ND_SCALAR_FITS(uint8_t);
        if (reinterpret_cast<Scalar<uint8_t> *>(op)->value) {
            w.put("true", 4);
        } else {
            w.put("false", 5);
        }
    } else if (tp == t.datetime64) {
        ND_SCALAR_FITS(int64_t);
        Unit unit = unit_of(op);
        int64_t v = reinterpret_cast<Scalar<int64_t> *>(op)->value;
        Civil c;
        DtErr e = to_civil(unit, v, c);
        if (e != DtErr::Ok) return datetime_error(e, unit, v, err_msg);
        write_civil(w, c, opts);
    }
#undef ND_SCALAR_FITS
    return Status::Ok;
}

Status write_array(BytesWriter &w, PyObject *op, Opt opts,
                   const ArrayFormat &fmt, PyObject *&err_msg, SerError &err) {
    PyObject *capsule = PyObject_GetAttr(op, G.str_array_struct);
    if (capsule == nullptr || !PyCapsule_CheckExact(capsule)) {
        Py_XDECREF(capsule);
        PyErr_Clear();
        return Status::Malformed;
    }
    // The interface belongs to the capsule: keep the capsule alive while we
    // read it and never release the interface itself (meteorjson fix).
    auto *a = static_cast<ArrayInterface *>(
        PyCapsule_GetPointer(capsule, PyCapsule_GetName(capsule)));
    Status st = Status::Ok;
    Kind kind{};
    if (a == nullptr) {
        PyErr_Clear();
        st = Status::Malformed;
    } else if (a->two != 2) {
        st = Status::Malformed;
    } else if ((a->flags & NPY_ARRAY_C_CONTIGUOUS) != NPY_ARRAY_C_CONTIGUOUS) {
        st = Status::NotContiguous;
    } else if ((a->flags & NPY_ARRAY_NOTSWAPPED) != NPY_ARRAY_NOTSWAPPED) {
        st = Status::NotNativeEndian;
    } else if (a->nd <= 0 || !find_kind(a, kind)) {
        st = Status::UnsupportedDatatype;
    } else {
        Unit unit = kind == Kind::Datetime64 ? unit_of(op) : Unit::NaT;
        ArrayWriter aw{w, a, kind, unit, opts, fmt.pretty, err_msg, err};
        st = aw.write(0, static_cast<const char *>(a->data), fmt.indent);
    }
    Py_DECREF(capsule);
    return st;
}

}  // namespace nbjson::numpy
