// SPDX-License-Identifier: MPL-2.0
// nbjson.dumps — port of orjson/meteorjson serialize/.
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

#include "common.hpp"
#include <datetime.h>
#include "numpy.hpp"
#include "writer.hpp"

namespace nbjson {

namespace {

ND_INLINE int nd_hasattr(PyObject *o, PyObject *name) {
#if PY_VERSION_HEX >= 0x030D0000
    return PyObject_HasAttrWithError(o, name);
#else
    return PyObject_HasAttr(o, name);
#endif
}

constexpr int64_t STRICT_INT_MAX = 9007199254740991LL;
constexpr int64_t STRICT_INT_MIN = -9007199254740991LL;

enum class ObType {
    Str,
    Int,
    Bool,
    None,
    Float,
    List,
    Dict,
    Datetime,
    Date,
    Time,
    Tuple,
    Uuid,
    Dataclass,
    NumpyScalar,
    NumpyArray,
    Enum,
    StrSubclass,
    Fragment,
    Unknown,
};

ND_INLINE bool obtype_likely(PyTypeObject *tp, ObType &out) {
    if (tp == &PyUnicode_Type) {
        out = ObType::Str;
    } else if (tp == &PyLong_Type) {
        out = ObType::Int;
    } else if (tp == &PyBool_Type) {
        out = ObType::Bool;
    } else if (tp == Py_TYPE(Py_None)) {
        out = ObType::None;
    } else if (tp == &PyFloat_Type) {
        out = ObType::Float;
    } else if (tp == &PyList_Type) {
        out = ObType::List;
    } else if (tp == &PyDict_Type) {
        out = ObType::Dict;
    } else if (tp == G.datetime_type) {
        out = ObType::Datetime;
#if PY_VERSION_HEX >= 0x030F0000
    } else if (tp == G.frozendict_type) {
        out = ObType::Dict;
#endif
    } else {
        return false;
    }
    return true;
}

ND_NOINLINE ObType obtype_unlikely(PyTypeObject *tp, Opt opts) {
    if (tp == G.uuid_type) return ObType::Uuid;
    if (tp == &PyTuple_Type) return ObType::Tuple;
    if (tp == G.date_type) return ObType::Date;
    if (tp == G.time_type) return ObType::Time;
    if (tp == G.fragment_type) return ObType::Fragment;

    if (!(opts & opt::PASSTHROUGH_SUBCLASS)) {
        unsigned long flags = PyType_GetFlags(tp);
        constexpr unsigned long mask =
            Py_TPFLAGS_UNICODE_SUBCLASS | Py_TPFLAGS_LONG_SUBCLASS |
            Py_TPFLAGS_LIST_SUBCLASS | Py_TPFLAGS_DICT_SUBCLASS;
        switch (flags & mask) {
            case Py_TPFLAGS_UNICODE_SUBCLASS: return ObType::StrSubclass;
            case Py_TPFLAGS_LONG_SUBCLASS: return ObType::Int;
            case Py_TPFLAGS_LIST_SUBCLASS: return ObType::List;
            case Py_TPFLAGS_DICT_SUBCLASS: return ObType::Dict;
            default: break;
        }
    }

    if (Py_TYPE(reinterpret_cast<PyObject *>(tp)) == G.enum_type) {
        return ObType::Enum;
    }

    if (!(opts & opt::PASSTHROUGH_DATACLASS) &&
        type_dict_contains(tp, G.str_dataclass_fields)) {
        return ObType::Dataclass;
    }

    if (opts & opt::SERIALIZE_NUMPY) {
        if (numpy::is_scalar(tp)) return ObType::NumpyScalar;
        if (numpy::is_array(tp)) return ObType::NumpyArray;
    }
    return ObType::Unknown;
}

ObType obtype(PyObject *op, Opt opts) {
    ObType t;
    if (obtype_likely(Py_TYPE(op), t)) return t;
    return obtype_unlikely(Py_TYPE(op), opts);
}

// ------------------------------------------------------------ datetime

struct Offset {
    int days = 0;
    int seconds = 0;
};

// Calls tzinfo.utcoffset & co. the way orjson does. Returns false when the
// timezone library is not supported or the call fails.
bool datetime_offset(PyObject *dt, Offset &off) {
    if (!reinterpret_cast<_PyDateTime_BaseTZInfo *>(dt)->hastzinfo) {
        return true;
    }
    PyObject *tzinfo = PyDateTime_DATE_GET_TZINFO(dt);
    // Keep both alive across Python callbacks (meteorjson lifetime fix).
    Py_INCREF(dt);
    Py_INCREF(tzinfo);
    PyObject *delta = nullptr;
    // nd_hasattr returns -1 when a tzinfo __getattr__ raises something other
    // than AttributeError. The `rc == 0 &&` guards stop probing once that
    // happens so we never call back into Python with a pending exception; the
    // delta == nullptr path below then clears it and reports the timezone as
    // unsupported, exactly as for a tzinfo we do not recognise.
    int rc = 0;
    if (Py_TYPE(tzinfo) == G.tzinfo_type) {
        delta = PyObject_CallMethodOneArg(tzinfo, G.str_utcoffset, dt);
    } else if ((rc = nd_hasattr(tzinfo, G.str_convert)) == 1) {
        // pendulum
        delta = PyObject_CallMethodNoArgs(dt, G.str_utcoffset);
    } else if (rc == 0 && (rc = nd_hasattr(tzinfo, G.str_normalize)) == 1) {
        // pytz
        PyObject *norm =
            PyObject_CallMethodOneArg(tzinfo, G.str_normalize, dt);
        if (norm != nullptr) {
            delta = PyObject_CallMethodNoArgs(norm, G.str_utcoffset);
            Py_DECREF(norm);
        }
    } else if (rc == 0 && (rc = nd_hasattr(tzinfo, G.str_dst)) == 1) {
        // dateutil, arrow, zoneinfo, datetime.timezone
        delta = PyObject_CallMethodOneArg(tzinfo, G.str_utcoffset, dt);
    }
    Py_DECREF(tzinfo);
    Py_DECREF(dt);
    if (delta == nullptr || !PyDelta_Check(delta)) {
        Py_XDECREF(delta);
        PyErr_Clear();
        return false;
    }
    off.days = PyDateTime_DELTA_GET_DAYS(delta);
    off.seconds = PyDateTime_DELTA_GET_SECONDS(delta);
    Py_DECREF(delta);
    return true;
}

// At least four digits, zero padded.
template <class W>
ND_INLINE void write_year(W &w, int year) {
    if (ND_LIKELY(year >= 1000 && year <= 9999)) {
        put_2digit(w, static_cast<unsigned>(year) / 100);
        put_2digit(w, static_cast<unsigned>(year) % 100);
        return;
    }
    if (year < 1000) {
        w.put('0');
        if (year < 100) w.put('0');
        if (year < 10) w.put('0');
    }
    w.advance(write_u64(w.cur(), static_cast<uint64_t>(year)));
}

template <class W>
ND_INLINE void write_micro(W &w, unsigned us) {
    w.put('.');
    if (ND_LIKELY(us <= 999999)) {
        put_2digit(w, us / 10000);
        put_2digit(w, us / 100 % 100);
        put_2digit(w, us % 100);
    } else {
        // only from raw pickle state; written in full, like orjson does
        w.advance(write_u64(w.cur(), us));
    }
}

// The three writers below take the output position and return the new
// one (nullptr on failure). The position lives in a local Cursor, so it
// stays in a register across the many small writes.

// Needs 48 bytes at `out`.
char *write_datetime(char *out, PyObject *dt, Opt opts) {
    Cursor w{out};
    write_year(w, PyDateTime_GET_YEAR(dt));
    w.put('-');
    put_2digit(w, PyDateTime_GET_MONTH(dt));
    w.put('-');
    put_2digit(w, PyDateTime_GET_DAY(dt));
    w.put('T');
    put_2digit(w, PyDateTime_DATE_GET_HOUR(dt));
    w.put(':');
    put_2digit(w, PyDateTime_DATE_GET_MINUTE(dt));
    w.put(':');
    put_2digit(w, PyDateTime_DATE_GET_SECOND(dt));
    if (!(opts & opt::OMIT_MICROSECONDS)) {
        unsigned us = PyDateTime_DATE_GET_MICROSECOND(dt);
        if (us != 0) write_micro(w, us);
    }
    bool has_tz = reinterpret_cast<_PyDateTime_BaseTZInfo *>(dt)->hastzinfo;
    if (has_tz || (opts & opt::NAIVE_UTC)) {
        Offset off;
        if (!datetime_offset(dt, off)) return nullptr;
        int sec = off.seconds;
        if (sec == 0) {
            if (opts & opt::UTC_Z) {
                w.put('Z');
            } else {
                w.put("+00:00", 6);
            }
        } else {
            if (off.days == -1) {
                w.put('-');
                sec = 86400 - sec;
            } else {
                w.put('+');
            }
            // Round before splitting, so that 59 minutes and 30 seconds carry
            // into the hour. RFC 3339 has no hour 24, so 23:59 is the largest
            // offset.
            int minute = (sec + 30) / 60;
            if (minute > 23 * 60 + 59) minute = 23 * 60 + 59;
            put_2digit(w, static_cast<unsigned>(minute / 60));
            w.put(':');
            put_2digit(w, static_cast<unsigned>(minute % 60));
        }
    }
    return w.p;
}

// Needs 16 bytes at `out`.
char *write_date(char *out, PyObject *d) {
    Cursor w{out};
    write_year(w, PyDateTime_GET_YEAR(d));
    w.put('-');
    put_2digit(w, PyDateTime_GET_MONTH(d));
    w.put('-');
    put_2digit(w, PyDateTime_GET_DAY(d));
    return w.p;
}

// Needs 24 bytes at `out`.
char *write_time(char *out, PyObject *t, Opt opts) {
    if (reinterpret_cast<_PyDateTime_BaseTZInfo *>(t)->hastzinfo) {
        return nullptr;
    }
    Cursor w{out};
    put_2digit(w, PyDateTime_TIME_GET_HOUR(t));
    w.put(':');
    put_2digit(w, PyDateTime_TIME_GET_MINUTE(t));
    w.put(':');
    put_2digit(w, PyDateTime_TIME_GET_SECOND(t));
    if (!(opts & opt::OMIT_MICROSECONDS)) {
        unsigned us = PyDateTime_TIME_GET_MICROSECOND(t);
        if (us != 0) write_micro(w, us);
    }
    return w.p;
}

// ----------------------------------------------------------------- uuid

// Writes the 36-char hyphenated form. Needs 36 bytes reserved.
template <class W>
bool write_uuid(W &w, PyObject *uuid) {
    PyObject *val = PyObject_GetAttr(uuid, G.str_int);
    if (val == nullptr) return false;
    unsigned char b[16];
    bool ok = PyLong_Check(val);
    if (ok) {
#if PY_VERSION_HEX >= 0x030D0000
        Py_ssize_t n = PyLong_AsNativeBytes(
            val, b, 16,
            Py_ASNATIVEBYTES_BIG_ENDIAN | Py_ASNATIVEBYTES_UNSIGNED_BUFFER |
                Py_ASNATIVEBYTES_REJECT_NEGATIVE);
        ok = n >= 0 && n <= 16;
#else
        ok = _PyLong_AsByteArray(reinterpret_cast<PyLongObject *>(val), b, 16,
                                 0, 0) == 0;
#endif
    }
    Py_DECREF(val);
    if (!ok) return false;
    static const char hex[] = "0123456789abcdef";
    char *p = w.cur();
    int bi = 0;
    for (int g = 0; g < 5; ++g) {
        static const int lens[5] = {4, 2, 2, 2, 6};
        for (int i = 0; i < lens[g]; ++i, ++bi) {
            *p++ = hex[b[bi] >> 4];
            *p++ = hex[b[bi] & 0xf];
        }
        if (g < 4) *p++ = '-';
    }
    w.advance(36);
    return true;
}

// -------------------------------------------------------- serializer

PyObject *unserializable_msg(PyObject *op) {
    return PyUnicode_FromFormat("Type is not JSON serializable: %s",
                                Py_TYPE(op)->tp_name);
}

struct KeyItem {
    std::string_view key;
    PyObject *value;
};

// Holds a strong reference for its lifetime, so Python code run during
// serialization (a default= callback, a __dict__ / value / utcoffset
// property, __getattribute__) cannot free an object the serializer is
// still walking through a borrowed pointer.
struct Keepalive {
    PyObject *p;
    explicit Keepalive(PyObject *op) : p(op) { Py_INCREF(op); }
    ~Keepalive() { Py_DECREF(p); }
    Keepalive(const Keepalive &) = delete;
    Keepalive &operator=(const Keepalive &) = delete;
};

void sort_items(std::vector<KeyItem> &items) {
    std::sort(items.begin(), items.end(),
              [](const KeyItem &a, const KeyItem &b) { return a.key < b.key; });
}

template <bool Pretty>
class Serializer {
  public:
    Serializer(Opt opts, PyObject *default_fn)
        : opts_(opts), default_(default_fn) {}

    BytesWriter w;
    SerError err = SerError::None;
    PyObject *err_msg = nullptr;  // owned; for UnsupportedType & numpy unit

    ~Serializer() { Py_XDECREF(err_msg); }

    // Room every value may use without reserving again: the longest scalar
    // (a float touches kFloatMaxBytes, a UUID is 38 bytes) fits with slack.
    static constexpr size_t kValueReserve = 64;

    bool serialize(PyObject *op) {
        if (!w.reserve(kValueReserve, err)) return false;
        return value(op);
    }

    bool fail(SerError e) {
        err = e;
        return false;
    }

    bool fail_msg(SerError e, PyObject *msg) {
        err = e;
        Py_XDECREF(err_msg);
        err_msg = msg;
        return false;
    }

  private:
    Opt opts_;
    PyObject *default_;
    unsigned recursion_ = 0;
    unsigned default_calls_ = 0;
    size_t indent_ = 0;

    // Writes one value. The caller has reserved kValueReserve bytes;
    // strings and containers reserve what they need beyond that.
    ND_INLINE bool value(PyObject *op) {
        PyTypeObject *tp = Py_TYPE(op);
        if (tp == &PyUnicode_Type) return write_str(op);
        if (tp == &PyLong_Type) return write_int(op);
        if (tp == &PyBool_Type) {
            if (op == Py_True) {
                w.put("true", 4);
            } else {
                w.put("false", 5);
            }
            return true;
        }
        if (op == Py_None) {
            w.put("null", 4);
            return true;
        }
        if (tp == &PyFloat_Type) {
            put_float(w, PyFloat_AS_DOUBLE(op));
            return true;
        }
        if (tp == &PyList_Type) {
            // At the depth limit write_list reports the error.
            if (PyList_GET_SIZE(op) == 0 && recursion_ != 254) {
                w.put("[]", 2);
                return true;
            }
            return write_list(op);
        }
        if (tp == &PyDict_Type) {
            // At the depth limit write_dict reports the error.
            if (PyDict_GET_SIZE(op) == 0 && recursion_ != 254) {
                w.put("{}", 2);
                return true;
            }
            return write_dict(op);
        }
        return value_other(op);
    }

    ND_NOINLINE bool value_other(PyObject *op) {
        ObType t;
        if (obtype_likely(Py_TYPE(op), t)) {
            // datetime and, from 3.15, frozendict
            if (t == ObType::Datetime) return write_datetime_value(op);
            if (t == ObType::Dict) return write_dict(op);
        }
        return serialize_unlikely(op);
    }

    // ---- formatting primitives
    ND_INLINE bool open(char c, size_t count) {
        if constexpr (Pretty) {
            indent_ += 2;
            if (count > (BytesWriter::kMaxCapacity / (indent_ + 16))) {
                return fail(SerError::OutputTooLarge);
            }
            if (!w.reserve(count * (indent_ + 16) + 64, err)) return false;
        } else {
            if (count > BytesWriter::kMaxCapacity / 8) {
                return fail(SerError::OutputTooLarge);
            }
            if (!w.reserve(count * 8 + 64, err)) return false;
        }
        w.put(c);
        return true;
    }
    ND_INLINE bool close(char c, bool any = true) {
        if constexpr (Pretty) {
            indent_ -= 2;
            if (!w.reserve(indent_ + 16, err)) return false;
            if (any) {
                w.put('\n');
                w.put_fill(' ', indent_);
            }
        } else {
            if (!w.reserve(16, err)) return false;
        }
        w.put(c);
        return true;
    }
    // Before every array element; first == true for the first one. Also
    // reserves the element's kValueReserve.
    ND_INLINE bool item_sep_value(bool first) {
        if constexpr (Pretty) {
            if (!w.reserve(indent_ + 16 + kValueReserve, err)) return false;
            if (!first) w.put(',');
            w.put('\n');
            w.put_fill(' ', indent_);
        } else {
            if (!w.reserve(16 + kValueReserve, err)) return false;
            if (!first) w.put(',');
        }
        return true;
    }
    // Before every object member; first == true for the first one.
    ND_INLINE bool item_sep(bool first) {
        if constexpr (Pretty) {
            if (!w.reserve(indent_ + 16, err)) return false;
            if (!first) w.put(',');
            w.put('\n');
            w.put_fill(' ', indent_);
        } else {
            if (!first) {
                if (!w.reserve(16, err)) return false;
                w.put(',');
            }
        }
        return true;
    }
    // Writes `"key":` and leaves kValueReserve bytes reserved for the value.
    ND_INLINE bool write_key(const char *s, size_t n) {
        if (!write_escaped(w, s, n, err, 16 + kValueReserve)) return false;
        if constexpr (Pretty) {
            w.put(": ", 2);
        } else {
            w.put(':');
        }
        return true;
    }

    // ---- scalars
    ND_INLINE bool write_str(PyObject *op) {
        Py_ssize_t n;
        const char *s = str_utf8(op, &n);
        if (ND_UNLIKELY(s == nullptr)) return fail(SerError::InvalidStr);
        return write_escaped(w, s, static_cast<size_t>(n), err);
    }

    ND_INLINE bool write_int(PyObject *op) {
#if PY_VERSION_HEX >= 0x030C0000
        if (ND_LIKELY(PyLong_CheckExact(op) &&
                      PyUnstable_Long_IsCompact(
                          reinterpret_cast<PyLongObject *>(op)))) {
            int64_t v = PyUnstable_Long_CompactValue(
                reinterpret_cast<PyLongObject *>(op));
            if (ND_UNLIKELY((opts_ & opt::STRICT_INTEGER) &&
                            (v > STRICT_INT_MAX || v < STRICT_INT_MIN))) {
                return fail(SerError::Integer53Bits);
            }
            w.advance(write_i64(w.cur(), v));
            return true;
        }
#endif
        return write_int_slow(op);
    }

    ND_NOINLINE bool write_int_slow(PyObject *op) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(op, &overflow);
        if (overflow == 0) {
            if (v == -1 && PyErr_Occurred()) {
                PyErr_Clear();
                return fail(SerError::Integer64Bits);
            }
            if ((opts_ & opt::STRICT_INTEGER) &&
                (v > STRICT_INT_MAX || v < STRICT_INT_MIN)) {
                return fail(SerError::Integer53Bits);
            }
            w.advance(write_i64(w.cur(), v));
            return true;
        }
        if (overflow < 0) return fail(SerError::Integer64Bits);
        unsigned long long u = PyLong_AsUnsignedLongLong(op);
        if (u == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
            PyErr_Clear();
            return fail(SerError::Integer64Bits);
        }
        if (opts_ & opt::STRICT_INTEGER) return fail(SerError::Integer53Bits);
        w.advance(write_u64(w.cur(), u));
        return true;
    }

    bool write_datetime_value(PyObject *op) {
        if (opts_ & opt::PASSTHROUGH_DATETIME) return write_unknown(op);
        char *p = w.cur();
        *p++ = '"';
        p = write_datetime(p, op, opts_);
        if (p == nullptr) return fail(SerError::DatetimeLibraryUnsupported);
        *p++ = '"';
        w.advance(static_cast<size_t>(p - w.cur()));
        return true;
    }

    // ---- containers
    template <class GetSize, class GetItem>
    ND_INLINE bool write_array(PyObject *op, GetSize size, GetItem get) {
        if (ND_UNLIKELY(recursion_ == 254)) {
            return fail(SerError::RecursionLimit);
        }
        Py_ssize_t n = size(op);
        if (n == 0) {
            w.put("[]", 2);
            return true;
        }
        recursion_++;
        // Keep the container alive for the whole loop: a default() callback
        // can drop the outer reference to it (e.g. outer.clear()), and then
        // get(op, i) would read freed memory.
        Keepalive guard(op);
        if (!open('[', static_cast<size_t>(n))) return false;
        // Bound the walk by the length snapshot `n` so a callback that *grows*
        // the container (e.g. default() appending on every call) cannot loop
        // unboundedly — orjson snapshots the length too. Re-read the current
        // size as well so a callback that *shrinks* the container never makes
        // get(op, i) read a freed slot.
        for (Py_ssize_t i = 0; i < n && i < size(op); ++i) {
            if (!item_sep_value(i == 0)) return false;
            if (!value(get(op, i))) return false;
        }
        if (!close(']')) return false;
        recursion_--;
        return true;
    }

    ND_NOINLINE bool write_list(PyObject *op) {
        return write_array(
            op, [](PyObject *o) { return PyList_GET_SIZE(o); },
            [](PyObject *o, Py_ssize_t i) { return PyList_GET_ITEM(o, i); });
    }

    bool write_tuple(PyObject *op) {
        return write_array(
            op, [](PyObject *o) { return PyTuple_GET_SIZE(o); },
            [](PyObject *o, Py_ssize_t i) { return PyTuple_GET_ITEM(o, i); });
    }

    ND_NOINLINE bool write_dict(PyObject *op) {
        if (ND_UNLIKELY(recursion_ == 254)) {
            return fail(SerError::RecursionLimit);
        }
        if (PyDict_GET_SIZE(op) == 0) {
            w.put("{}", 2);
            return true;
        }
        recursion_++;
        bool ok;
        if (ND_LIKELY(!(opts_ & (opt::SORT_KEYS | opt::NON_STR_KEYS)))) {
            ok = write_dict_generic(op);
        } else if (opts_ & opt::NON_STR_KEYS) {
            ok = write_dict_nonstr(op);
        } else {
            ok = write_dict_sorted(op);
        }
        if (ok) recursion_--;
        return ok;
    }

    bool write_dict_generic(PyObject *op) {
        // Keep the dict alive across value() callbacks that may clear it.
        Keepalive guard(op);
        if (!open('{', static_cast<size_t>(PyDict_GET_SIZE(op)))) return false;
        Py_ssize_t pos = 0;
        PyObject *key, *value_obj;
        bool first = true;
        while (PyDict_Next(op, &pos, &key, &value_obj)) {
            if (!item_sep(first)) return false;
            first = false;
            if (ND_UNLIKELY(!PyUnicode_CheckExact(key))) {
                return fail(SerError::KeyMustBeStr);
            }
            Py_ssize_t n;
            const char *s = str_utf8(key, &n);
            if (ND_UNLIKELY(s == nullptr)) return fail(SerError::InvalidStr);
            if (!write_key(s, static_cast<size_t>(n))) return false;
            if (!value(value_obj)) return false;
        }
        return close('}');
    }

    bool write_items(const std::vector<KeyItem> &items) {
        if (!open('{', items.size())) return false;
        bool first = true;
        for (const KeyItem &it : items) {
            if (!item_sep(first)) return false;
            first = false;
            if (!write_key(it.key.data(), it.key.size())) return false;
            if (!value(it.value)) return false;
        }
        return close('}');
    }

    // Decrefs every reference it holds when it goes out of scope. Used to
    // own the keys and values collected from a dict so that a callback run
    // from write_items() (which calls value()) cannot free them by clearing
    // the dict while we still read their bytes / serialize them.
    struct Held {
        std::vector<PyObject *> refs;
        ~Held() {
            for (PyObject *p : refs) Py_DECREF(p);
        }
        void keep(PyObject *p) {
            Py_INCREF(p);
            refs.push_back(p);
        }
    };

    bool write_dict_sorted(PyObject *op) {
        std::vector<KeyItem> items;
        items.reserve(static_cast<size_t>(PyDict_GET_SIZE(op)));
        Held held;
        held.refs.reserve(static_cast<size_t>(PyDict_GET_SIZE(op)) * 2);
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(op, &pos, &key, &value)) {
            if (!PyUnicode_CheckExact(key)) {
                return fail(SerError::KeyMustBeStr);
            }
            Py_ssize_t n;
            const char *s = str_utf8(key, &n);
            if (s == nullptr) return fail(SerError::InvalidStr);
            // Own the key string (its bytes back the string_view) and the
            // value, so neither is freed if write_items' value() clears op.
            held.keep(key);
            held.keep(value);
            items.push_back({std::string_view(s, static_cast<size_t>(n)),
                             value});
        }
        sort_items(items);
        return write_items(items);
    }

    bool write_dict_nonstr(PyObject *op) {
        Opt kopts = opts_ & opt::NOT_PASSTHROUGH;
        std::vector<std::string> owned;
        owned.reserve(static_cast<size_t>(PyDict_GET_SIZE(op)));
        std::vector<KeyItem> items;
        items.reserve(static_cast<size_t>(PyDict_GET_SIZE(op)));
        Held held;
        held.refs.reserve(static_cast<size_t>(PyDict_GET_SIZE(op)) * 2);
        // Keep the dict object alive for the whole collection loop: an enum /
        // datetime / uuid key's getter (run from key_to_string) can drop the
        // last outer reference to op, after which the next PyDict_Next() would
        // read freed memory.
        Keepalive guard(op);
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(op, &pos, &key, &value)) {
            // Own the key and the value before key_to_string may run Python:
            // an enum or datetime key's getter can clear op, freeing both the
            // current key and the values already collected as borrowed ptrs.
            held.keep(key);
            held.keep(value);
            owned.emplace_back();
            if (!key_to_string(key, kopts, owned.back())) return false;
            items.push_back({std::string_view(), value});
        }
        for (size_t i = 0; i < items.size(); ++i) {
            items[i].key = owned[i];
        }
        if (kopts & opt::SORT_KEYS) sort_items(items);
        return write_items(items);
    }

    bool key_to_string(PyObject *key, Opt kopts, std::string &out) {
        FixedBuf b;
        switch (obtype(key, kopts)) {
            case ObType::None: out = "null"; return true;
            case ObType::Bool: out = key == Py_True ? "true" : "false"; return true;
            case ObType::Int: {
                int overflow = 0;
                long long v = PyLong_AsLongLongAndOverflow(key, &overflow);
                if (overflow == 0 && !(v == -1 && PyErr_Occurred())) {
                    b.advance(write_i64(b.cur(), v));
                } else {
                    PyErr_Clear();
                    unsigned long long u = PyLong_AsUnsignedLongLong(key);
                    if (u == static_cast<unsigned long long>(-1) &&
                        PyErr_Occurred()) {
                        PyErr_Clear();
                        return fail(SerError::DictIntegerKey64Bit);
                    }
                    b.advance(write_u64(b.cur(), u));
                }
                break;
            }
            case ObType::Float:
                put_float(b, PyFloat_AS_DOUBLE(key));
                break;
            case ObType::Datetime: {
                char *end = write_datetime(b.cur(), key, kopts);
                if (end == nullptr) {
                    return fail(SerError::DatetimeLibraryUnsupported);
                }
                b.advance(static_cast<size_t>(end - b.cur()));
                break;
            }
            case ObType::Date:
                b.advance(
                    static_cast<size_t>(write_date(b.cur(), key) - b.cur()));
                break;
            case ObType::Time: {
                char *end = write_time(b.cur(), key, kopts);
                if (end == nullptr) return fail(SerError::TimeHasTzinfo);
                b.advance(static_cast<size_t>(end - b.cur()));
                break;
            }
            case ObType::Uuid:
                if (!write_uuid(b, key)) return fail(SerError::UuidInvalid);
                break;
            case ObType::Enum: {
                // An enum whose .value returns itself would recurse forever.
                if (recursion_ >= 254) return fail(SerError::RecursionLimit);
                PyObject *value = PyObject_GetAttr(key, G.str_value);
                if (value == nullptr) {
                    return fail_msg(SerError::UnsupportedType,
                                    PyUnicode_FromString(
                                        "enum value getter failed"));
                }
                recursion_++;
                bool ok = key_to_string(value, kopts, out);
                recursion_--;
                Py_DECREF(value);
                return ok;
            }
            case ObType::Str:
            case ObType::StrSubclass: {
                Py_ssize_t n;
                const char *s = str_utf8(key, &n);
                if (s == nullptr) return fail(SerError::InvalidStr);
                out.assign(s, static_cast<size_t>(n));
                return true;
            }
            default: return fail(SerError::DictKeyInvalidType);
        }
        out.assign(b.data, b.len);
        return true;
    }

    // ---- unlikely types
    ND_NOINLINE bool serialize_unlikely(PyObject *op) {
        // Classifying this element can run arbitrary Python before any write
        // handler holds it: type_dict_contains() may fire a hostile __eq__
        // (a type-dict key whose hash collides with "__dataclass_fields__"),
        // and the first OPT_SERIALIZE_NUMPY use imports numpy (import hooks +
        // a GIL switch). Either can drop the last reference to this still-
        // borrowed list/dict element and free it, after which the write
        // handler below would use freed memory. Hold it across both.
        Keepalive guard(op);
        switch (obtype_unlikely(Py_TYPE(op), opts_)) {
            case ObType::List: return write_list(op);
            case ObType::Dict: return write_dict(op);
            case ObType::Int: return write_int_slow(op);
            case ObType::Tuple: return write_tuple(op);
            case ObType::Uuid:
                w.put('"');
                if (!write_uuid(w, op)) return fail(SerError::UuidInvalid);
                w.put('"');
                return true;
            case ObType::Date: {
                if (opts_ & opt::PASSTHROUGH_DATETIME) return write_unknown(op);
                char *p = w.cur();
                *p++ = '"';
                p = write_date(p, op);
                *p++ = '"';
                w.advance(static_cast<size_t>(p - w.cur()));
                return true;
            }
            case ObType::Time: {
                if (opts_ & opt::PASSTHROUGH_DATETIME) return write_unknown(op);
                char *p = w.cur();
                *p++ = '"';
                p = write_time(p, op, opts_);
                if (p == nullptr) return fail(SerError::TimeHasTzinfo);
                *p++ = '"';
                w.advance(static_cast<size_t>(p - w.cur()));
                return true;
            }
            case ObType::StrSubclass: return write_str(op);
            case ObType::Fragment: return write_fragment(op);
            case ObType::Dataclass: return write_dataclass(op);
            case ObType::Enum: return write_enum(op);
            case ObType::NumpyScalar: return write_numpy_scalar(op);
            case ObType::NumpyArray: return write_numpy_array(op);
            case ObType::Unknown: return write_unknown(op);
            default: return write_unknown(op);  // unreachable
        }
    }

    bool write_fragment(PyObject *op) {
        PyObject *contents = fragment_contents(op);
        const char *s;
        Py_ssize_t n;
        if (PyBytes_CheckExact(contents)) {
            s = PyBytes_AS_STRING(contents);
            n = PyBytes_GET_SIZE(contents);
        } else if (PyUnicode_CheckExact(contents)) {
            s = str_utf8(contents, &n);
            if (s == nullptr) return fail(SerError::InvalidStr);
        } else {
            return fail(SerError::InvalidFragment);
        }
        if (static_cast<size_t>(n) >= BytesWriter::kMaxCapacity - 64) {
            return fail(SerError::OutputTooLarge);
        }
        if (!w.reserve(static_cast<size_t>(n) + 64, err)) return false;
        w.put(s, static_cast<size_t>(n));
        return true;
    }

    bool write_enum(PyObject *op) {
        // An enum whose .value returns itself (or cycles) would recurse
        // forever and exhaust the stack.
        if (recursion_ >= 254) return fail(SerError::RecursionLimit);
        PyObject *value = PyObject_GetAttr(op, G.str_value);
        if (value == nullptr) {
            return fail_msg(SerError::UnsupportedType,
                            PyUnicode_FromString("enum value getter failed"));
        }
        recursion_++;
        bool ok = serialize(value);
        recursion_--;
        Py_DECREF(value);
        return ok;
    }

    bool write_dataclass(PyObject *op) {
        recursion_++;
        if (recursion_ == 255) return fail(SerError::RecursionLimit);
        // A __dict__ property can drop the outer reference to op (freeing it)
        // before we finish reading it; hold op for the whole method.
        Keepalive guard(op);
        PyObject *dict = PyObject_GetAttr(op, G.str_dict);
        bool ok;
        if (dict == nullptr) {
            PyErr_Clear();
            ok = write_dataclass_fields(op);
        } else if (!PyDict_Check(dict) ||
                   type_dict_contains(Py_TYPE(op), G.str_slots)) {
            ok = write_dataclass_fields(op);
            Py_DECREF(dict);
        } else {
            ok = write_dataclass_dict(dict);
            Py_DECREF(dict);
        }
        if (ok) recursion_--;
        return ok;
    }

    bool write_dataclass_dict(PyObject *dict) {
        if (PyDict_GET_SIZE(dict) == 0) {
            w.put("{}", 2);
            return true;
        }
        if (!open('{', static_cast<size_t>(PyDict_GET_SIZE(dict)))) {
            return false;
        }
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        bool first = true;
        while (PyDict_Next(dict, &pos, &key, &value)) {
            if (!PyUnicode_CheckExact(key)) return fail(SerError::KeyMustBeStr);
            Py_ssize_t n;
            const char *s = str_utf8(key, &n);
            if (s == nullptr) return fail(SerError::InvalidStr);
            if (n > 0 && s[0] == '_') continue;
            if (!item_sep(first)) return false;
            first = false;
            if (!write_key(s, static_cast<size_t>(n))) return false;
            Py_INCREF(value);
            bool ok = this->value(value);
            Py_DECREF(value);
            if (!ok) return false;
        }
        return close('}', !first);
    }

    bool write_dataclass_fields(PyObject *op) {
        PyObject *fields = PyObject_GetAttr(op, G.str_dataclass_fields);
        if (fields == nullptr || !PyDict_Check(fields)) {
            Py_XDECREF(fields);
            return fail_msg(SerError::UnsupportedType,
                            unserializable_msg(op));
        }
        bool ok = write_dataclass_fields_inner(op, fields);
        Py_DECREF(fields);
        return ok;
    }

    bool write_dataclass_fields_inner(PyObject *op, PyObject *fields) {
        if (PyDict_GET_SIZE(fields) == 0) {
            w.put("{}", 2);
            return true;
        }
        // __getattribute__ (below) can clear the class's __dataclass_fields__
        // or drop the last reference to op mid-iteration; hold both, and the
        // current attr, so their bytes stay valid while we use them.
        Keepalive guard_op(op);
        Keepalive guard_fields(fields);
        if (!open('{', static_cast<size_t>(PyDict_GET_SIZE(fields)))) {
            return false;
        }
        Py_ssize_t pos = 0;
        PyObject *attr, *field;
        bool first = true;
        while (PyDict_Next(fields, &pos, &attr, &field)) {
            // field.__getattribute__ (the GetAttr below) and ftype's __del__
            // (the DECREF below) run Python that can clear `fields`, freeing
            // this borrowed key/value pair while we still read them (`s` ends
            // up pointing into attr's storage). Own both before any of it runs.
            Keepalive guard_attr(attr);
            Keepalive guard_field(field);
            PyObject *ftype = PyObject_GetAttr(field, G.str_field_type);
            if (ftype == nullptr) {
                PyErr_Clear();
                continue;
            }
            bool is_field = ftype == G.field_type;
            Py_DECREF(ftype);
            if (!is_field) continue;
            if (!PyUnicode_Check(attr)) return fail(SerError::KeyMustBeStr);
            Py_ssize_t n;
            const char *s = str_utf8(attr, &n);
            if (s == nullptr) return fail(SerError::InvalidStr);
            if (n > 0 && s[0] == '_') continue;
            if (!item_sep(first)) return false;
            first = false;
            PyObject *value = PyObject_GetAttr(op, attr);
            if (value == nullptr) {
                return fail_msg(SerError::UnsupportedType,
                                PyUnicode_FromString(
                                    "dataclass field getter failed"));
            }
            bool ok = write_key(s, static_cast<size_t>(n)) &&
                      this->value(value);
            Py_DECREF(value);
            if (!ok) return false;
        }
        return close('}', !first);
    }

    ND_NOINLINE bool write_unknown(PyObject *op) {
        if (default_ == nullptr) {
            return fail_msg(SerError::UnsupportedType, unserializable_msg(op));
        }
        if (default_calls_ == 255) {
            return fail(SerError::DefaultRecursionLimit);
        }
        default_calls_++;
        // The callback may drop the outer reference to op; hold it so the
        // error path (unserializable_msg reads Py_TYPE(op)) stays valid.
        Keepalive guard(op);
        PyObject *res = PyObject_CallOneArg(default_, op);
        if (res == nullptr) {
            return fail_msg(SerError::UnsupportedType, unserializable_msg(op));
        }
        bool ok = serialize(res);
        Py_DECREF(res);
        if (ok) default_calls_--;
        return ok;
    }

    bool write_numpy_scalar(PyObject *op) {
        numpy::Status st = numpy::write_scalar(w, op, opts_, err_msg);
        return numpy_status(st, op);
    }

    bool write_numpy_array(PyObject *op) {
        numpy::ArrayFormat fmt;
        fmt.pretty = Pretty;
        fmt.indent = indent_;
        numpy::Status st = numpy::write_array(w, op, opts_, fmt, err_msg, err);
        if ((st == numpy::Status::NotContiguous ||
             st == numpy::Status::UnsupportedDatatype) &&
            default_ != nullptr) {
            return write_unknown(op);
        }
        return numpy_status(st, op);
    }

    bool numpy_status(numpy::Status st, PyObject *) {
        switch (st) {
            case numpy::Status::Ok: return true;
            case numpy::Status::WriterError: return false;  // err already set
            case numpy::Status::Malformed: return fail(SerError::NumpyMalformed);
            case numpy::Status::NotContiguous:
                return fail(SerError::NumpyNotCContiguous);
            case numpy::Status::NotNativeEndian:
                return fail(SerError::NumpyNotNativeEndian);
            case numpy::Status::UnsupportedDatatype:
                return fail(SerError::NumpyUnsupportedDatatype);
            case numpy::Status::DatetimeError:
                return fail(SerError::NumpyUnsupportedDatetimeUnit);
        }
        return false;
    }
};

const char *error_text(SerError e) {
    switch (e) {
        case SerError::AllocationFailed: return "JSON output allocation failed";
        case SerError::OutputTooLarge: return "JSON output is too large";
        case SerError::DatetimeLibraryUnsupported:
            return "datetime's timezone library is not supported: use "
                   "datetime.timezone.utc, pendulum, pytz, or dateutil";
        case SerError::DefaultRecursionLimit:
            return "default serializer exceeds recursion limit";
        case SerError::Integer53Bits: return "Integer exceeds 53-bit range";
        case SerError::Integer64Bits: return "Integer exceeds 64-bit range";
        case SerError::InvalidStr:
            return "str is not valid UTF-8: surrogates not allowed";
        case SerError::InvalidFragment:
            return "nbjson.Fragment's content is not of type bytes or str";
        case SerError::KeyMustBeStr: return "Dict key must be str";
        case SerError::RecursionLimit: return "Recursion limit reached";
        case SerError::TimeHasTzinfo:
            return "datetime.time must not have tzinfo set";
        case SerError::DictIntegerKey64Bit:
            return "Dict integer key must be within 64-bit range";
        case SerError::DictKeyInvalidType:
            return "Dict key must a type serializable with OPT_NON_STR_KEYS";
        case SerError::NumpyMalformed: return "numpy array is malformed";
        case SerError::NumpyNotCContiguous:
            return "numpy array is not C contiguous; use ndarray.tolist() in "
                   "default";
        case SerError::NumpyNotNativeEndian:
            return "numpy array is not native-endianness";
        case SerError::NumpyUnsupportedDatatype:
            return "unsupported datatype in numpy array";
        case SerError::UuidInvalid: return "UUID int attribute is invalid";
        default: return "unknown error";
    }
}

bool may_have_cause(SerError e) {
    return e == SerError::UnsupportedType || e == SerError::AllocationFailed ||
           e == SerError::UuidInvalid;
}

ND_COLD PyObject *raise_dumps(SerError e, PyObject *msg_obj) {
    PyObject *cause = nullptr;
    if (may_have_cause(e)) {
        cause = PyErr_GetRaisedException();
    } else {
        PyErr_Clear();
    }
    PyObject *msg = msg_obj;
    if (msg != nullptr) {
        Py_INCREF(msg);
    } else {
        msg = PyUnicode_FromString(error_text(e));
    }
    if (msg == nullptr) {
        Py_XDECREF(cause);
        return nullptr;
    }
    PyErr_SetObject(G.JSONEncodeError, msg);
    Py_DECREF(msg);
    if (cause != nullptr) {
        PyObject *exc = PyErr_GetRaisedException();
        PyException_SetCause(exc, cause);  // steals cause
        PyErr_SetRaisedException(exc);
    }
    return nullptr;
}

ND_COLD PyObject *raise_args(const char *msg) {
    PyErr_SetString(G.JSONEncodeError, msg);
    return nullptr;
}

template <bool Pretty>
PyObject *run_inner(PyObject *obj, PyObject *default_fn, Opt opts) {
    Serializer<Pretty> s(opts, default_fn);
    if (!s.serialize(obj)) return raise_dumps(s.err, s.err_msg);
    PyObject *out = s.w.finish((opts & opt::APPEND_NEWLINE) != 0, s.err);
    if (out == nullptr) return raise_dumps(s.err, nullptr);
    return out;
}

template <bool Pretty>
PyObject *run(PyObject *obj, PyObject *default_fn, Opt opts) {
    // The serializer uses std::vector / std::string for sorted and non-str
    // keys. dumps is a plain C function, so a std::bad_alloc must not unwind
    // into CPython: turn it into JSONEncodeError with a MemoryError cause,
    // like the writer's own allocation failures.
    try {
        return run_inner<Pretty>(obj, default_fn, opts);
    } catch (const std::bad_alloc &) {
        PyErr_NoMemory();
        return raise_dumps(SerError::AllocationFailed, nullptr);
    }
}

bool kw_is(PyObject *kw, PyObject *name) {
    return kw == name || PyUnicode_Compare(kw, name) == 0;
}

}  // namespace

PyObject *dumps(PyObject *, PyObject *const *args, Py_ssize_t nargsf,
                PyObject *kwnames) {
    Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    PyObject *default_fn = nullptr;
    PyObject *option = nullptr;
    if (ND_UNLIKELY(nargs == 0)) {
        return raise_args(
            "dumps() missing 1 required positional argument: 'obj'");
    }
    if (ND_UNLIKELY(nargs > 3)) {
        return raise_args("dumps() takes at most 3 positional arguments");
    }
    if (nargs >= 2) default_fn = args[1];
    if (nargs == 3) option = args[2];
    if (ND_UNLIKELY(kwnames != nullptr)) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject *kw = PyTuple_GET_ITEM(kwnames, i);
            if (kw_is(kw, G.str_option)) {
                if (nargs == 3) {
                    return raise_args(
                        "dumps() got multiple values for argument: 'option'");
                }
                option = args[nargs + i];
            } else if (kw_is(kw, G.str_default)) {
                if (nargs >= 2) {
                    return raise_args(
                        "dumps() got multiple values for argument: 'default'");
                }
                default_fn = args[nargs + i];
            } else {
                return raise_args("dumps() got an unexpected keyword argument");
            }
        }
    }
    Opt opts = 0;
    if (option != nullptr && option != Py_None) {
        if (!PyLong_CheckExact(option)) return raise_args("Invalid opts");
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(option, &overflow);
        if (overflow != 0 || v < 0 || v > static_cast<long long>(opt::MAX_OPT)) {
            PyErr_Clear();
            return raise_args("Invalid opts");
        }
        opts = static_cast<Opt>(v);
    }
    if (opts & opt::INDENT_2) return run<true>(args[0], default_fn, opts);
    return run<false>(args[0], default_fn, opts);
}

}  // namespace nbjson

namespace nbjson {

Globals G;

namespace {

PyObject *intern(const char *s) { return PyUnicode_InternFromString(s); }

PyTypeObject *type_from(const char *module, const char *name) {
    PyObject *mod = PyImport_ImportModule(module);
    if (mod == nullptr) return nullptr;
    PyObject *o = PyObject_GetAttrString(mod, name);
    Py_DECREF(mod);
    return reinterpret_cast<PyTypeObject *>(o);
}

}  // namespace

// Called once from module init. The datetime C-API pointer is per
// translation unit, which is why this lives next to its users.
bool init_globals() {
    // Init-once guard: G holds process-global borrowed/owned references.
    // A second run (module re-import after a sys.modules purge, or a
    // legacy shared-GIL subinterpreter re-running module init) would
    // overwrite every G.* slot without releasing the old reference and
    // could store objects from the wrong interpreter. Run the body once.
    static bool initialized = false;
    if (initialized) return true;

    PyDateTime_IMPORT;
    if (PyDateTimeAPI == nullptr) return false;
    G.datetime_type = PyDateTimeAPI->DateTimeType;
    G.date_type = PyDateTimeAPI->DateType;
    G.time_type = PyDateTimeAPI->TimeType;
    G.tzinfo_type = PyDateTimeAPI->TZInfoType;
#if PY_VERSION_HEX >= 0x030F0000
    {
        PyObject *d = PyDict_New();
        PyObject *fd = d ? PyFrozenDict_New(d) : nullptr;
        if (fd) G.frozendict_type = Py_TYPE(fd);
        Py_XDECREF(fd);
        Py_XDECREF(d);
        if (G.frozendict_type == nullptr) return false;
    }
#endif
    G.uuid_type = type_from("uuid", "UUID");
    G.enum_type = type_from("enum", "EnumMeta");
    {
        PyObject *mod = PyImport_ImportModule("dataclasses");
        if (mod == nullptr) return false;
        G.field_type = PyObject_GetAttrString(mod, "_FIELD");
        Py_DECREF(mod);
    }
    if (!G.uuid_type || !G.enum_type || !G.field_type) return false;

    G.str_int = intern("int");
    G.str_utcoffset = intern("utcoffset");
    G.str_normalize = intern("normalize");
    G.str_convert = intern("convert");
    G.str_dst = intern("dst");
    G.str_dict = intern("__dict__");
    G.str_dataclass_fields = intern("__dataclass_fields__");
    G.str_slots = intern("__slots__");
    G.str_field_type = intern("_field_type");
    G.str_array_struct = intern("__array_struct__");
    G.str_dtype = intern("dtype");
    G.str_descr = intern("descr");
    G.str_value = intern("value");
    G.str_default = intern("default");
    G.str_option = intern("option");

    G.JSONEncodeError = Py_NewRef(PyExc_TypeError);
    PyTypeObject *base = type_from("json", "JSONDecodeError");
    if (base == nullptr) return false;
    G.JSONDecodeError = PyErr_NewException(
        "nbjson.JSONDecodeError", reinterpret_cast<PyObject *>(base), nullptr);
    Py_DECREF(base);
    G.fragment_type = create_fragment_type();
    if (G.JSONDecodeError == nullptr || G.fragment_type == nullptr ||
        PyErr_Occurred()) {
        return false;
    }
    initialized = true;
    return true;
}

}  // namespace nbjson
