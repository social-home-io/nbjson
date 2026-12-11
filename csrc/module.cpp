// SPDX-License-Identifier: MPL-2.0
// nanobind module definition for ndjson._ndjson.
//
// nanobind owns the module and build plumbing. dumps/loads are registered
// as plain METH_FASTCALL / METH_O functions so a call costs exactly what it
// costs for orjson: no argument conversion layer on the hot path.
#include <nanobind/nanobind.h>

#include "common.hpp"

#ifndef NDJSON_VERSION
#define NDJSON_VERSION "0.0.0"
#endif

namespace nb = nanobind;

namespace {

PyMethodDef ndjson_methods[] = {
    {"dumps", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(ndjson::dumps)),
     METH_FASTCALL | METH_KEYWORDS,
     "dumps(obj, /, default=None, option=None)\n--\n\n"
     "Serialize Python objects to JSON."},
    {"loads", reinterpret_cast<PyCFunction>(ndjson::loads), METH_O,
     "loads(obj, /)\n--\n\nDeserialize JSON to Python objects."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

NB_MODULE(_ndjson, m) {
    if (!ndjson::init_globals()) throw nb::python_error();
    if (PyModule_AddFunctions(m.ptr(), ndjson_methods) != 0) {
        throw nb::python_error();
    }
    // Present the functions as members of the public package.
    nb::object pkg = nb::str("ndjson");
    for (const char *name : {"dumps", "loads"}) {
        nb::setattr(m.attr(name), "__module__", pkg);
    }
    m.attr("__version__") = NDJSON_VERSION;
    m.attr("Fragment") = nb::handle(
        reinterpret_cast<PyObject *>(ndjson::G.fragment_type));
    m.attr("JSONDecodeError") = nb::handle(ndjson::G.JSONDecodeError);
    m.attr("JSONEncodeError") = nb::handle(ndjson::G.JSONEncodeError);

    using namespace ndjson::opt;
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
