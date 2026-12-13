#include <torch/extension.h>
at::Tensor bind(at::Tensor,at::Tensor,at::Tensor);
void launch(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,bool);
std::vector<int64_t> resources(bool);
void select_suffix(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("bind",&bind);m.def("launch",&launch);m.def("resources",&resources);m.def("select",&select_suffix);}
