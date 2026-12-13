#include <torch/extension.h>
void grid_encode_float(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("float",&grid_encode_float);}
