// SPDX-License-Identifier: MPL-2.0
// nbjson.Fragment: pre-serialized JSON inserted verbatim by dumps().
#include <structmember.h>

#include "common.hpp"

namespace nbjson {

namespace {

struct Fragment {
    PyObject_HEAD PyObject *contents;
};

PyObject *fragment_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    if (PyTuple_GET_SIZE(args) != 1 ||
        (kwds != nullptr && PyDict_GET_SIZE(kwds) != 0)) {
        PyErr_SetString(
            PyExc_TypeError,
            "nbjson.Fragment() takes exactly 1 positional argument");
        return nullptr;
    }
    auto *self = reinterpret_cast<Fragment *>(type->tp_alloc(type, 0));
    if (self == nullptr) return nullptr;
    self->contents = Py_NewRef(PyTuple_GET_ITEM(args, 0));
    return reinterpret_cast<PyObject *>(self);
}

void fragment_dealloc(PyObject *op) {
    PyTypeObject *tp = Py_TYPE(op);
    Py_XDECREF(reinterpret_cast<Fragment *>(op)->contents);
    tp->tp_free(op);
    Py_DECREF(tp);
}

PyMemberDef fragment_members[] = {
    {"contents", Py_T_OBJECT_EX, offsetof(Fragment, contents), Py_READONLY,
     nullptr},
    {nullptr, 0, 0, 0, nullptr},
};

PyType_Slot fragment_slots[] = {
    {Py_tp_new, reinterpret_cast<void *>(fragment_new)},
    {Py_tp_dealloc, reinterpret_cast<void *>(fragment_dealloc)},
    {Py_tp_members, fragment_members},
    {0, nullptr},
};

PyType_Spec fragment_spec = {
    "nbjson.Fragment",
    sizeof(Fragment),
    0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    fragment_slots,
};

}  // namespace

PyTypeObject *create_fragment_type() {
    return reinterpret_cast<PyTypeObject *>(PyType_FromSpec(&fragment_spec));
}

PyObject *fragment_contents(PyObject *fragment) {
    return reinterpret_cast<Fragment *>(fragment)->contents;
}

}  // namespace nbjson
