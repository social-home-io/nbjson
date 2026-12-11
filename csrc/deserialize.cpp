// SPDX-License-Identifier: MPL-2.0
// ndjson.loads — parses with upstream yyjson, then builds Python objects
// iteratively (meteorjson: deeply nested input must not overflow the stack).
#include <vector>

#include "common.hpp"
#include "yyjson.h"

namespace ndjson {

namespace {

// ----------------------------------------------------------- key cache

// Direct-mapped cache of dict keys (<= 64 bytes). Entries compare the full
// key bytes, so colliding hashes never alias two different keys
// (meteorjson: "preserve distinct object keys with colliding hashes").
struct KeyEntry {
    PyObject *str = nullptr;
    uint64_t hash = 0;
    uint32_t len = 0;
    char bytes[64];
};

constexpr size_t kKeyCacheSize = 2048;
KeyEntry g_keys[kKeyCacheSize];

ND_INLINE uint64_t hash_bytes(const char *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (n * 0xff51afd7ed558ccdULL);
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        h = (h ^ v) * 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 31;
        p += 8;
        n -= 8;
    }
    if (n > 0) {
        uint64_t v = 0;
        std::memcpy(&v, p, n);
        h = (h ^ v) * 0x94d049bb133111ebULL;
        h ^= h >> 29;
    }
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 32;
    return h;
}

ND_INLINE bool is_ascii(const char *p, size_t n) {
    size_t i = 0;
    uint64_t acc = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        acc |= v;
    }
    for (; i < n; ++i) acc |= static_cast<unsigned char>(p[i]);
    return (acc & 0x8080808080808080ULL) == 0;
}

ND_INLINE PyObject *make_str(const char *p, size_t n) {
    if (n == 0) return PyUnicode_New(0, 0);
    if (is_ascii(p, n)) {
        PyObject *s = PyUnicode_New(static_cast<Py_ssize_t>(n), 127);
        if (s == nullptr) return nullptr;
        std::memcpy(PyUnicode_DATA(s), p, n);
        return s;
    }
    return PyUnicode_DecodeUTF8(p, static_cast<Py_ssize_t>(n), "strict");
}

ND_INLINE PyObject *make_hashed_str(const char *p, size_t n) {
    PyObject *s = make_str(p, n);
    if (s != nullptr && PyObject_Hash(s) == -1) {
        Py_DECREF(s);
        return nullptr;
    }
    return s;
}

ND_INLINE PyObject *get_key(const char *p, size_t n) {
#ifdef Py_GIL_DISABLED
    return make_hashed_str(p, n);
#else
    if (ND_UNLIKELY(n > 64)) return make_hashed_str(p, n);
    uint64_t h = hash_bytes(p, n);
    KeyEntry &e = g_keys[h & (kKeyCacheSize - 1)];
    if (e.str != nullptr && e.hash == h && e.len == n &&
        std::memcmp(e.bytes, p, n) == 0) {
        Py_INCREF(e.str);
        return e.str;
    }
    PyObject *s = make_hashed_str(p, n);
    if (s == nullptr) return nullptr;
    Py_XDECREF(e.str);
    Py_INCREF(s);
    e.str = s;
    e.hash = h;
    e.len = static_cast<uint32_t>(n);
    std::memcpy(e.bytes, p, n);
    return s;
#endif
}

// ----------------------------------------------------------- tape walk

ND_INLINE PyObject *scalar(yyjson_val *v) {
    switch (yyjson_get_tag(v)) {
        case YYJSON_TYPE_STR | YYJSON_SUBTYPE_NONE:
        case YYJSON_TYPE_STR | YYJSON_SUBTYPE_NOESC:
            return make_str(unsafe_yyjson_get_str(v), unsafe_yyjson_get_len(v));
        case YYJSON_TYPE_NUM | YYJSON_SUBTYPE_UINT:
            return PyLong_FromUnsignedLongLong(unsafe_yyjson_get_uint(v));
        case YYJSON_TYPE_NUM | YYJSON_SUBTYPE_SINT:
            return PyLong_FromLongLong(unsafe_yyjson_get_sint(v));
        case YYJSON_TYPE_NUM | YYJSON_SUBTYPE_REAL:
            return PyFloat_FromDouble(unsafe_yyjson_get_real(v));
        case YYJSON_TYPE_NULL | YYJSON_SUBTYPE_NONE:
            return Py_NewRef(Py_None);
        case YYJSON_TYPE_BOOL | YYJSON_SUBTYPE_TRUE:
            return Py_NewRef(Py_True);
        case YYJSON_TYPE_BOOL | YYJSON_SUBTYPE_FALSE:
            return Py_NewRef(Py_False);
        default:
            PyErr_SetString(PyExc_SystemError, "unexpected yyjson value");
            return nullptr;
    }
}

ND_INLINE bool is_container(yyjson_val *v) {
    return unsafe_yyjson_is_ctn(v);
}

ND_INLINE yyjson_val *next_of(yyjson_val *v) {
    return is_container(v) ? reinterpret_cast<yyjson_val *>(reinterpret_cast<uint8_t *>(v) + v->uni.ofs) : v + 1;
}

struct Frame {
    PyObject *obj;      // borrowed: owned by its parent (or the root)
    yyjson_val *next;   // next child (array) or next key (object)
    size_t index;
    size_t len;
    bool is_obj;
};

// Builds a fresh container for v (empty), returns new ref.
ND_INLINE PyObject *new_container(yyjson_val *v) {
    size_t len = unsafe_yyjson_get_len(v);
    if (unsafe_yyjson_is_arr(v)) {
        return PyList_New(static_cast<Py_ssize_t>(len));
    }
    return PyDict_New();
}

PyObject *build(yyjson_val *root) {
    if (!is_container(root)) return scalar(root);
    PyObject *top = new_container(root);
    if (top == nullptr) return nullptr;
    std::vector<Frame> stack;
    stack.reserve(32);
    stack.push_back({top, unsafe_yyjson_get_first(root), 0,
                     unsafe_yyjson_get_len(root), unsafe_yyjson_is_obj(root)});
    while (!stack.empty()) {
        Frame &f = stack.back();
        if (f.index == f.len) {
            stack.pop_back();
            continue;
        }
        yyjson_val *val;
        PyObject *key = nullptr;
        if (f.is_obj) {
            yyjson_val *k = f.next;
            val = k + 1;
            key = get_key(unsafe_yyjson_get_str(k), unsafe_yyjson_get_len(k));
            if (key == nullptr) goto fail;
        } else {
            val = f.next;
        }
        f.next = next_of(val);
        {
            PyObject *pyval;
            bool push = false;
            if (is_container(val)) {
                pyval = new_container(val);
                push = pyval != nullptr && unsafe_yyjson_get_len(val) > 0;
            } else {
                pyval = scalar(val);
            }
            if (pyval == nullptr) {
                Py_XDECREF(key);
                goto fail;
            }
            if (f.is_obj) {
                int rc = PyDict_SetItem(f.obj, key, pyval);
                Py_DECREF(key);
                Py_DECREF(pyval);  // dict holds it now
                if (rc != 0) goto fail;
            } else {
                PyList_SET_ITEM(f.obj, static_cast<Py_ssize_t>(f.index), pyval);
            }
            f.index++;
            if (push) {
                // `f` may dangle after push_back; take values first.
                stack.push_back({pyval, unsafe_yyjson_get_first(val), 0,
                                 unsafe_yyjson_get_len(val),
                                 unsafe_yyjson_is_obj(val)});
            }
        }
    }
    return top;
fail:
    // Lists may hold NULL slots past `index`; list_dealloc tolerates that.
    Py_DECREF(top);
    return nullptr;
}

// --------------------------------------------------------------- errors

ND_COLD PyObject *raise_loads(const char *msg, PyObject *doc, Py_ssize_t pos) {
    PyObject *m = PyUnicode_FromString(msg);
    PyObject *p = PyLong_FromSsize_t(pos);
    if (doc == nullptr) doc = PyUnicode_New(0, 0);
    else Py_INCREF(doc);
    if (m && p && doc) {
        PyObject *args = PyTuple_Pack(3, m, doc, p);
        if (args != nullptr) {
            PyErr_SetObject(G.JSONDecodeError, args);
            Py_DECREF(args);
        }
    }
    Py_XDECREF(m);
    Py_XDECREF(p);
    Py_XDECREF(doc);
    return nullptr;
}

constexpr const char *INVALID_STR =
    "str is not valid UTF-8: surrogates not allowed";

bool utf8_valid(const char *s, size_t n) {
    const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
    size_t i = 0;
    while (i < n) {
        unsigned char c = p[i];
        if (c < 0x80) {
            ++i;
            continue;
        }
        size_t need;
        uint32_t cp;
        if ((c & 0xE0) == 0xC0) {
            need = 1;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            need = 2;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            need = 3;
            cp = c & 0x07;
        } else {
            return false;
        }
        if (need > n - i - 1) return false;
        for (size_t k = 1; k <= need; ++k) {
            if ((p[i + k] & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (p[i + k] & 0x3F);
        }
        if ((need == 1 && cp < 0x80) || (need == 2 && cp < 0x800) ||
            (need == 3 && (cp < 0x10000 || cp > 0x10FFFF)) ||
            (cp >= 0xD800 && cp <= 0xDFFF)) {
            return false;
        }
        i += need + 1;
    }
    return true;
}

// Number of code points in the first `pos` bytes of valid-prefix UTF-8.
Py_ssize_t char_pos(const char *data, size_t pos) {
    Py_ssize_t n = 0;
    for (size_t i = 0; i < pos; ++i) {
        if ((static_cast<unsigned char>(data[i]) & 0xC0) != 0x80) ++n;
    }
    return n;
}

}  // namespace

PyObject *loads(PyObject *, PyObject *obj) {
    const char *data;
    Py_ssize_t len;
    Py_buffer view{};
    bool have_view = false;
    PyTypeObject *tp = Py_TYPE(obj);
    if (tp == &PyBytes_Type) {
        data = PyBytes_AS_STRING(obj);
        len = PyBytes_GET_SIZE(obj);
    } else if (tp == &PyUnicode_Type) {
        data = str_utf8(obj, &len);
        if (data == nullptr) return raise_loads(INVALID_STR, nullptr, 0);
    } else if (tp == &PyByteArray_Type) {
        data = PyByteArray_AS_STRING(obj);
        len = PyByteArray_GET_SIZE(obj);
    } else if (tp == &PyMemoryView_Type) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS) != 0) {
            PyErr_Clear();
            return raise_loads(
                "Input must be bytes, bytearray, memoryview, or str", nullptr,
                0);
        }
        have_view = true;
        data = static_cast<const char *>(view.buf);
        len = view.len;
    } else {
        return raise_loads("Input must be bytes, bytearray, memoryview, or str",
                           nullptr, 0);
    }

    PyObject *result = nullptr;
    if (len == 0) {
        result = raise_loads("Input is a zero-length, empty document", nullptr,
                             0);
    } else if (len == 2 && data[0] == '[' && data[1] == ']') {
        result = PyList_New(0);
    } else if (len == 2 && data[0] == '{' && data[1] == '}') {
        result = PyDict_New();
    } else if (len == 2 && data[0] == '"' && data[1] == '"') {
        result = PyUnicode_New(0, 0);
    } else {
        // yyjson needs about json_size / 2 * 16 * 1.5 + padding bytes of
        // value storage; one pooled allocation per call, like orjson.
        size_t n = static_cast<size_t>(len);
        size_t cap = ((n / 2) * 24 + 256 + 4095) & ~static_cast<size_t>(4095);
        void *pool = PyMem_Malloc(cap);
        if (pool == nullptr) {
            PyErr_NoMemory();
        } else {
            yyjson_alc alc;
            yyjson_alc_pool_init(&alc, pool, cap);
            yyjson_read_err rerr;
            yyjson_doc *doc = yyjson_read_opts(const_cast<char *>(data), n,
                                               YYJSON_READ_NOFLAG, &alc, &rerr);
            if (doc == nullptr) {
                if (rerr.code == YYJSON_READ_ERROR_MEMORY_ALLOCATION) {
                    result = raise_loads(
                        "Not enough memory to allocate buffer for parsing",
                        nullptr, 0);
                } else if (tp != &PyUnicode_Type && !utf8_valid(data, n)) {
                    // orjson validates bytes up front and reports this;
                    // checking only on failure keeps the fast path one pass
                    // (yyjson validates strings while parsing).
                    result = raise_loads(INVALID_STR, nullptr, 0);
                } else {
                    PyObject *docstr = PyUnicode_DecodeUTF8(
                        data, static_cast<Py_ssize_t>(n), "replace");
                    if (docstr != nullptr) {
                        result = raise_loads(rerr.msg, docstr,
                                             char_pos(data, rerr.pos));
                        Py_DECREF(docstr);
                    }
                }
            } else {
                result = build(yyjson_doc_get_root(doc));
            }
            PyMem_Free(pool);
        }
    }
    if (have_view) PyBuffer_Release(&view);
    return result;
}

}  // namespace ndjson
