#include <torch/extension.h>
#include <optional>

void fast_topk_interface(const at::Tensor&, at::Tensor&, const at::Tensor&, std::optional<at::Tensor>);
void fast_topk_transform_interface(const at::Tensor&, const at::Tensor&, at::Tensor&,
                                 const at::Tensor&, const at::Tensor&, std::optional<at::Tensor>);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select", &fast_topk_interface);
  m.def("transform", &fast_topk_transform_interface);
}
