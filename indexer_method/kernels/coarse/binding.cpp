#include <torch/extension.h>
void scan(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t,bool,bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("scan",&scan);}
