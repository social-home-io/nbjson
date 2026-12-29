// SPDX-License-Identifier: MPL-2.0
// nanobind module definition for nbjson._nbjson.
//
// nanobind owns the module and build plumbing. dumps/loads are registered
// as plain METH_FASTCALL / METH_O functions so a call costs exactly what it
// costs for orjson: no argument conversion layer on the hot path.
#include <nanobind/nanobind.h>

#include "common.hpp"

#ifndef NBJSON_VERSION
#define NBJSON_VERSION "0.0.0"
#endif

namespace nb = nanobind;

namespace {

PyMethodDef nbjson_methods[] = {
    {"dumps",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(nbjson::dumps)),
     METH_FASTCALL | METH_KEYWORDS,
     "dumps(obj, /, default=None, option=None)\n--\n\n"
     "Serialize Python objects to JSON."},
    {"loads", reinterpret_cast<PyCFunction>(nbjson::loads), METH_O,
     "loads(obj, /)\n--\n\nDeserialize JSON to Python objects."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

// NOLINTNEXTLINE(performance-unnecessary-value-param): the macro declares m
NB_MODULE(_nbjson, m) {
    if (!nbjson::init_globals()) throw nb::python_error();
    if (PyModule_AddFunctions(m.ptr(), nbjson_methods) != 0) {
        throw nb::python_error();
    }
    // Present the functions as members of the public package.
    nb::object pkg = nb::str("nbjson");
    for (const char *name : {"dumps", "loads"}) {
        nb::setattr(m.attr(name), "__module__", pkg);
    }
    m.attr("__version__") = NBJSON_VERSION;
    m.attr("Fragment") =
        nb::handle(reinterpret_cast<PyObject *>(nbjson::G.fragment_type));
    m.attr("JSONDecodeError") = nb::handle(nbjson::G.JSONDecodeError);
    m.attr("JSONEncodeError") = nb::handle(nbjson::G.JSONEncodeError);

    using namespace nbjson::opt;
    m.attr("OPT_APPEND_NEWLINE") = APPEND_NEWLINE;
    m.attr("OPT_INDENT_2") = INDENT_2;
    m.attr("OPT_NAIVE_UTC") = NAIVE_UTC;
    m.attr("OPT_NON_STR_KEYS") = NON_STR_KEYS;
    m.attr("OPT_OMIT_MICROSECONDS") = OMIT_MICROSECONDS;
    m.attr("OPT_PASSTHROUGH_DATACLASS") = PASSTHROUGH_DATACLASS;
    m.attr("OPT_PASSTHROUGH_DATETIME") = PASSTHROUGH_DATETIME;
    m.attr("OPT_PASSTHROUGH_SUBCLASS") = PASSTHROUGH_SUBCLASS;
    m.attr("OPT_SERIALIZE_DATACLASS") = SERIALIZE_DATACLASS;
    m.attr("OPT_SERIALIZE_NUMPY") = SERIALIZE_NUMPY;
    m.attr("OPT_SERIALIZE_UUID") = SERIALIZE_UUID;
    m.attr("OPT_SORT_KEYS") = SORT_KEYS;
    m.attr("OPT_STRICT_INTEGER") = STRICT_INTEGER;
    m.attr("OPT_UTC_Z") = UTC_Z;
}
