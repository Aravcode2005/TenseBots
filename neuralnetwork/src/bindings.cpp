// Python module: import tensebots; tensebots.tokenizer(32, 16).itokenizer("...")
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "inference.h"
namespace py = pybind11;

PYBIND11_MODULE(tensebots,x){
   py::class_<IX>(x,"tokenizer")
        .def(py::init<int,int>())
        .def("itokenizer",&IX::itokenizer);
}
