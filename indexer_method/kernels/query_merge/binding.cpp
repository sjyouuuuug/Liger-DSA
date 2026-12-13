#include <torch/extension.h>
void merge(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor);
void pack(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("merge",&merge);m.def("pack",&pack);}
