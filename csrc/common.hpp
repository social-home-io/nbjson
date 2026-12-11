// SPDX-License-Identifier: MPL-2.0
// ndjson — a C++ port of orjson / meteorjson.
// Behaviour follows orjson (Copyright ijl) and the meteorjson fork
// (Trail of Bits); see NOTICE.
#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>


#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define ND_LIKELY(x) __builtin_expect(!!(x), 1)
#define ND_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define ND_INLINE inline __attribute__((always_inline))
#define ND_NOINLINE __attribute__((noinline))
#define ND_COLD __attribute__((cold, noinline))
#else
#define ND_LIKELY(x) (x)
#define ND_UNLIKELY(x) (x)
#define ND_INLINE __forceinline
#define ND_NOINLINE __declspec(noinline)
#define ND_COLD __declspec(noinline)
#endif

namespace ndjson {

using Opt = uint32_t;

namespace opt {
constexpr Opt INDENT_2 = 1;
constexpr Opt NAIVE_UTC = 1 << 1;
constexpr Opt NON_STR_KEYS = 1 << 2;
constexpr Opt OMIT_MICROSECONDS = 1 << 3;
constexpr Opt SERIALIZE_NUMPY = 1 << 4;
constexpr Opt SORT_KEYS = 1 << 5;
constexpr Opt STRICT_INTEGER = 1 << 6;
constexpr Opt UTC_Z = 1 << 7;
constexpr Opt PASSTHROUGH_SUBCLASS = 1 << 8;
constexpr Opt PASSTHROUGH_DATETIME = 1 << 9;
constexpr Opt APPEND_NEWLINE = 1 << 10;
constexpr Opt PASSTHROUGH_DATACLASS = 1 << 11;
// deprecated, kept for API compatibility
constexpr Opt SERIALIZE_DATACLASS = 0;
constexpr Opt SERIALIZE_UUID = 0;

constexpr Opt NOT_PASSTHROUGH =
    ~(PASSTHROUGH_DATETIME | PASSTHROUGH_DATACLASS | PASSTHROUGH_SUBCLASS);
constexpr Opt MAX_OPT = APPEND_NEWLINE | INDENT_2 | NAIVE_UTC | NON_STR_KEYS |
                        OMIT_MICROSECONDS | PASSTHROUGH_DATETIME |
                        PASSTHROUGH_DATACLASS | PASSTHROUGH_SUBCLASS |
                        SERIALIZE_DATACLASS | SERIALIZE_NUMPY | SERIALIZE_UUID |
                        SORT_KEYS | STRICT_INTEGER | UTC_Z;
}  // namespace opt

// Type objects and interned strings resolved once at import.
struct Globals {
    PyTypeObject *datetime_type = nullptr;
    PyTypeObject *date_type = nullptr;
    PyTypeObject *time_type = nullptr;
    PyTypeObject *tzinfo_type = nullptr;
    PyTypeObject *uuid_type = nullptr;
    PyTypeObject *enum_type = nullptr;
    PyTypeObject *fragment_type = nullptr;
#if PY_VERSION_HEX >= 0x030F0000
    PyTypeObject *frozendict_type = nullptr;
#endif
    PyObject *field_type = nullptr;  // dataclasses._FIELD sentinel

    PyObject *str_int = nullptr;
    PyObject *str_utcoffset = nullptr;
    PyObject *str_normalize = nullptr;
    PyObject *str_convert = nullptr;
    PyObject *str_dst = nullptr;
    PyObject *str_dict = nullptr;
    PyObject *str_dataclass_fields = nullptr;
    PyObject *str_slots = nullptr;
    PyObject *str_field_type = nullptr;
    PyObject *str_array_struct = nullptr;
    PyObject *str_dtype = nullptr;
    PyObject *str_descr = nullptr;
    PyObject *str_value = nullptr;
    PyObject *str_default = nullptr;
    PyObject *str_option = nullptr;

    PyObject *JSONEncodeError = nullptr;  // TypeError itself
    PyObject *JSONDecodeError = nullptr;
};

extern Globals G;

bool init_globals();
PyTypeObject *create_fragment_type();
PyObject *fragment_contents(PyObject *fragment);

PyObject *dumps(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                PyObject *kwnames);
PyObject *loads(PyObject *self, PyObject *obj);

// Returns the UTF-8 view of an exact or subclassed str, or nullptr with the
// pending error cleared when the str holds surrogates.
ND_INLINE const char *str_utf8(PyObject *op, Py_ssize_t *len) {
    if (ND_LIKELY(PyUnicode_IS_COMPACT_ASCII(op))) {
        *len = PyUnicode_GET_LENGTH(op);
        return static_cast<const char *>(PyUnicode_DATA(op));
    }
    const char *p = PyUnicode_AsUTF8AndSize(op, len);
    if (ND_UNLIKELY(p == nullptr)) {
        PyErr_Clear();
    }
    return p;
}

ND_INLINE bool type_dict_contains(PyTypeObject *tp, PyObject *key) {
#if PY_VERSION_HEX >= 0x030C0000
    PyObject *d = PyType_GetDict(tp);
    if (d == nullptr) {
        PyErr_Clear();
        return false;
    }
    int r = PyDict_Contains(d, key);
    Py_DECREF(d);
#else
    int r = PyDict_Contains(tp->tp_dict, key);
#endif
    if (r < 0) {
        PyErr_Clear();
        return false;
    }
    return r == 1;
}

}  // namespace ndjson
