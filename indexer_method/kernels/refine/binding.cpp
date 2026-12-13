#include <torch/extension.h>
at::Tensor bind_maps(at::Tensor,at::Tensor,at::Tensor,at::Tensor,int);
void launch_maps(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,int);
std::vector<int64_t> resources(int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("bind",&bind_maps);m.def("launch",&launch_maps);m.def("resources",&resources);}
