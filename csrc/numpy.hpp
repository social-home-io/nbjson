// SPDX-License-Identifier: MPL-2.0
// numpy support for ndjson.dumps (OPT_SERIALIZE_NUMPY).
#pragma once

#include "common.hpp"
#include "writer.hpp"

namespace ndjson::numpy {

enum class Status {
    Ok,
    WriterError,  // the writer's SerError is set
    Malformed,
    NotContiguous,
    NotNativeEndian,
    UnsupportedDatatype,
    DatetimeError,  // message in err_msg
};

struct ArrayFormat {
    bool pretty = false;
    size_t indent = 0;  // current indent of the enclosing container
};

bool is_scalar(PyTypeObject *tp);
bool is_array(PyTypeObject *tp);

Status write_scalar(BytesWriter &w, PyObject *op, Opt opts,
                    PyObject *&err_msg);
Status write_array(BytesWriter &w, PyObject *op, Opt opts,
                   const ArrayFormat &fmt, PyObject *&err_msg, SerError &err);

}  // namespace ndjson::numpy
