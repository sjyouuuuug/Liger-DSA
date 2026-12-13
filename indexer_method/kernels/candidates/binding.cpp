#include <torch/extension.h>
void select_candidates(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
void gather_candidates(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select_candidates", &select_candidates);
  m.def("gather_candidates", &gather_candidates);
}
