// SPDX-License-Identifier: MPL-2.0
// nbjson.loads — parses with upstream yyjson, then builds Python objects
// iteratively (meteorjson: deeply nested input must not overflow the stack).
#include <new>
#include <vector>

#include "common.hpp"
#include "yyjson.h"

namespace nbjson {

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

ND_INLINE uint64_t load64(const char *p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

ND_INLINE uint32_t load32(const char *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// Picks the cache slot; a weak hash only costs cache misses, never a wrong
// key, because a hit compares the key bytes. Tails are read with
// overlapping fixed-size loads instead of a variable-length copy.
ND_INLINE uint64_t hash_bytes(const char *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (n * 0xff51afd7ed558ccdULL);
    if (n >= 8) {
        for (size_t i = 0; i + 8 < n; i += 8) {
            h = (h ^ load64(p + i)) * 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 31;
        }
        h = (h ^ load64(p + n - 8)) * 0x94d049bb133111ebULL;
    } else if (n >= 4) {
        uint64_t v = (static_cast<uint64_t>(load32(p)) << 32) |
                     load32(p + n - 4);
        h = (h ^ v) * 0x94d049bb133111ebULL;
    } else if (n > 0) {
        uint64_t v = (static_cast<uint64_t>(static_cast<unsigned char>(p[0]))
                      << 16) |
                     (static_cast<uint64_t>(
                          static_cast<unsigned char>(p[n >> 1]))
                      << 8) |
                     static_cast<unsigned char>(p[n - 1]);
        h = (h ^ v) * 0x94d049bb133111ebULL;
    }
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 32;
    return h;
}

// memcmp(a, b, n) == 0 for the short keys of the cache, without the call.
ND_INLINE bool bytes_equal(const char *a, const char *b, size_t n) {
    if (n >= 8) {
        for (size_t i = 0; i + 8 < n; i += 8) {
            if (load64(a + i) != load64(b + i)) return false;
        }
        return load64(a + n - 8) == load64(b + n - 8);
    }
    if (n >= 4) {
        return load32(a) == load32(b) &&
               load32(a + n - 4) == load32(b + n - 4);
    }
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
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

// Decodes UTF-8 into `chars` code units of type Unit (the str's storage).
// Both bounds are checked on every step, so not even malformed input could
// write past `chars` units or read past `end`. Returns false unless the
// input was used up exactly.
template <class Unit>
ND_INLINE bool decode_utf8(const unsigned char *p, const unsigned char *end,
                           Unit *out, size_t chars) {
    size_t i = 0;
    while (i < chars && p < end) {
        unsigned char c = *p;
        if (c < 0x80) {
            // ASCII run, eight at a time while it lasts.
            while (chars - i >= 8 && static_cast<size_t>(end - p) >= 8) {
                uint64_t v;
                std::memcpy(&v, p, 8);
                if (v & 0x8080808080808080ULL) break;
                for (size_t k = 0; k < 8; ++k) out[i + k] = p[k];
                i += 8;
                p += 8;
            }
            if (i < chars && p < end && *p < 0x80) out[i++] = *p++;
            continue;
        }
        if ((c & 0xF0) == 0xE0) {
            // Run of three-byte characters (most of the BMP past Latin).
            do {
                if (ND_UNLIKELY(static_cast<size_t>(end - p) < 3)) {
                    return false;
                }
                out[i++] = static_cast<Unit>(
                    (static_cast<Py_UCS4>(p[0] & 0x0F) << 12) |
                    (static_cast<Py_UCS4>(p[1] & 0x3F) << 6) | (p[2] & 0x3F));
                p += 3;
            } while (i < chars && p < end && (*p & 0xF0) == 0xE0);
            continue;
        }
        size_t len = c < 0xE0 ? 2 : 4;
        if (ND_UNLIKELY(static_cast<size_t>(end - p) < len)) return false;
        Py_UCS4 cp;
        if (len == 2) {
            cp = (static_cast<Py_UCS4>(c & 0x1F) << 6) | (p[1] & 0x3F);
        } else {
            cp = (static_cast<Py_UCS4>(c & 0x07) << 18) |
                 (static_cast<Py_UCS4>(p[1] & 0x3F) << 12) |
                 (static_cast<Py_UCS4>(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        }
        p += len;
        out[i++] = static_cast<Unit>(cp);
    }
    return i == chars && p == end;
}

// Builds a str from valid, non-ASCII UTF-8 (yyjson has validated it) in two
// passes: size it, then decode straight into the str's own storage.
// PyUnicode_DecodeUTF8 would decode into a scratch buffer and copy.
ND_NOINLINE PyObject *make_str_non_ascii(const char *s, size_t n) {
    const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
    const unsigned char *end = p + n;
    size_t continuation = 0;
    unsigned char top = 0;
    for (size_t i = 0; i < n; ++i) {
        continuation += (p[i] & 0xC0) == 0x80;
        top = p[i] > top ? p[i] : top;
    }
    size_t chars = n - continuation;
    // Lead bytes up to 0xC3 encode U+0080..U+00FF, up to 0xEF the rest of
    // the BMP, 0xF0 and above the astral planes.
    Py_UCS4 maxchar = top > 0xEF ? 0x10FFFF : top > 0xC3 ? 0xFFFF : 0xFF;
    PyObject *str = PyUnicode_New(static_cast<Py_ssize_t>(chars), maxchar);
    if (str == nullptr) return nullptr;
    bool ok;
    switch (PyUnicode_KIND(str)) {
        case PyUnicode_1BYTE_KIND:
            ok = decode_utf8(p, end, PyUnicode_1BYTE_DATA(str), chars);
            break;
        case PyUnicode_2BYTE_KIND:
            ok = decode_utf8(p, end, PyUnicode_2BYTE_DATA(str), chars);
            break;
        default:
            ok = decode_utf8(p, end, PyUnicode_4BYTE_DATA(str), chars);
            break;
    }
    if (ND_UNLIKELY(!ok)) {
        // Not reachable for valid UTF-8; let CPython decide.
        Py_DECREF(str);
        return PyUnicode_DecodeUTF8(s, static_cast<Py_ssize_t>(n), "strict");
    }
    return str;
}

ND_INLINE PyObject *make_str(const char *p, size_t n) {
    if (n == 0) return PyUnicode_New(0, 0);
    if (ND_LIKELY(is_ascii(p, n))) {
        PyObject *s = PyUnicode_New(static_cast<Py_ssize_t>(n), 127);
        if (s == nullptr) return nullptr;
        std::memcpy(PyUnicode_DATA(s), p, n);
        return s;
    }
    return make_str_non_ascii(p, n);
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
        bytes_equal(e.bytes, p, n)) {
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

// A container whose remaining children are built later.
struct Frame {
    PyObject *obj;      // borrowed: owned by its parent (or the root)
    yyjson_val *next;   // next child (array) or next key (object)
    size_t index;
    size_t len;
    bool is_obj;
};

// Parents of the container being filled. Shallow documents never leave
// the inline part, so they cost no allocation.
class FrameStack {
  public:
    ND_INLINE bool push(const Frame &f) {
        if (ND_LIKELY(n_ < kInline)) {
            inline_[n_++] = f;
            return true;
        }
        return push_heap(f);
    }
    ND_INLINE bool empty() const { return n_ == 0; }
    ND_INLINE Frame pop() {
        --n_;
        if (ND_LIKELY(n_ < kInline)) return inline_[n_];
        Frame f = heap_.back();
        heap_.pop_back();
        return f;
    }

  private:
    static constexpr size_t kInline = 32;
    ND_NOINLINE bool push_heap(const Frame &f) {
        try {
            heap_.push_back(f);
        } catch (const std::bad_alloc &) {
            PyErr_NoMemory();
            return false;
        }
        ++n_;
        return true;
    }
    size_t n_ = 0;
    Frame inline_[kInline];
    std::vector<Frame> heap_;
};

// Builds a fresh container for v (empty), returns new ref.
ND_INLINE PyObject *new_container(yyjson_val *v) {
    size_t len = unsafe_yyjson_get_len(v);
    if (unsafe_yyjson_is_arr(v)) {
        return PyList_New(static_cast<Py_ssize_t>(len));
    }
#if PY_VERSION_HEX < 0x030F0000
    // Sized up front, the dict is not rebuilt while it fills. Up to five
    // items fit a new dict as it is. (CPython 3.12-3.14 declare this
    // function in their headers; later versions use the public call until
    // checked.)
    if (len > 5) return _PyDict_NewPresized(static_cast<Py_ssize_t>(len));
#endif
    return PyDict_New();
}

PyObject *build(yyjson_val *root) {
    if (!is_container(root)) return scalar(root);
    PyObject *top = new_container(root);
    if (top == nullptr) return nullptr;
    FrameStack stack;
    // The container being filled is described by these locals (kept out of
    // a struct so they stay in registers); its parents wait on the stack.
    // One loop per container kind keeps the per-item work small.
    PyObject *obj = top;                           // borrowed, see Frame
    yyjson_val *next = unsafe_yyjson_get_first(root);
    size_t index = 0;
    size_t len = unsafe_yyjson_get_len(root);
    bool is_obj = unsafe_yyjson_is_obj(root);
    for (;;) {
        yyjson_val *child = nullptr;  // non-empty container to descend into
        PyObject *pychild = nullptr;
        if (is_obj) {
            while (index < len) {
                yyjson_val *k = next;
                yyjson_val *val = k + 1;
                PyObject *key =
                    get_key(unsafe_yyjson_get_str(k), unsafe_yyjson_get_len(k));
                if (ND_UNLIKELY(key == nullptr)) goto fail;
                index++;
                PyObject *pyval;
                if (is_container(val)) {
                    next = next_of(val);
                    pyval = new_container(val);
                    if (unsafe_yyjson_get_len(val) > 0) child = val;
                } else {
                    next = val + 1;
                    pyval = scalar(val);
                }
                if (ND_UNLIKELY(pyval == nullptr)) {
                    Py_DECREF(key);
                    goto fail;
                }
                int rc = PyDict_SetItem(obj, key, pyval);
                Py_DECREF(key);
                Py_DECREF(pyval);  // the dict holds it now
                if (ND_UNLIKELY(rc != 0)) goto fail;
                if (child != nullptr) {
                    pychild = pyval;
                    break;
                }
            }
        } else {
            while (index < len) {
                yyjson_val *val = next;
                PyObject *pyval;
                if (is_container(val)) {
                    next = next_of(val);
                    pyval = new_container(val);
                    if (unsafe_yyjson_get_len(val) > 0) child = val;
                } else {
                    next = val + 1;
                    pyval = scalar(val);
                }
                if (ND_UNLIKELY(pyval == nullptr)) goto fail;
                PyList_SET_ITEM(obj, static_cast<Py_ssize_t>(index), pyval);
                index++;
                if (child != nullptr) {
                    pychild = pyval;
                    break;
                }
            }
        }
        if (child != nullptr) {
            if (ND_UNLIKELY(!stack.push({obj, next, index, len, is_obj}))) {
                goto fail;
            }
            obj = pychild;
            next = unsafe_yyjson_get_first(child);
            index = 0;
            len = unsafe_yyjson_get_len(child);
            is_obj = unsafe_yyjson_is_obj(child);
            continue;
        }
        if (stack.empty()) break;
        Frame f = stack.pop();
        obj = f.obj;
        next = f.next;
        index = f.index;
        len = f.len;
        is_obj = f.is_obj;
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

constexpr size_t kStackPool = 8192;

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

static PyObject *loads_inner(PyObject *obj) {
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
        // Small documents parse in a buffer on the stack.
        alignas(16) char stack_pool[kStackPool];
        void *heap_pool = nullptr;
        void *pool = stack_pool;
        if (cap > kStackPool) pool = heap_pool = PyMem_Malloc(cap);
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
            PyMem_Free(heap_pool);
        }
    }
    if (have_view) PyBuffer_Release(&view);
    return result;
}

PyObject *loads(PyObject *, PyObject *obj) {
    // The iterative builder uses a std::vector frame stack for documents
    // nested beyond its inline capacity. loads is a plain C function, so a
    // std::bad_alloc must not unwind into CPython; surface MemoryError.
    try {
        return loads_inner(obj);
    } catch (const std::bad_alloc &) {
        return PyErr_NoMemory();
    }
}

}  // namespace nbjson
