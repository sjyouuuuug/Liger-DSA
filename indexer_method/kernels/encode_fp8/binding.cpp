#include <torch/extension.h>
void grid_encode_fused(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("encode",&grid_encode_fused);}
