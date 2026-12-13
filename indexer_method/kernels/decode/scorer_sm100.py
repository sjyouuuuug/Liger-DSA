"""SM100 fused FP8 score/histogram adapter for the shared DecodeSelector.

Use the same per-SM schedule for score production, histogram generation and
collection. This release has one decode path; no environment switch is needed.
"""
import torch
from .sm100.ops import NativeScorer


class Scorer:
    def __init__(self, q, cache, weights, lengths, pages, schedule):
        self.mode = 'native_fused'
        self.q = q.view(torch.float8_e4m3fn).view(1, 1, 64, 128)
        self.cache = cache.view(-1, 64, 1, 132)
        self.weights, self.lengths, self.pages = weights, lengths, pages
        self.native_schedule = self.schedule = schedule
        self.width = pages.shape[1] * 64
        self.shards = torch.cuda.get_device_properties(q.device).multi_processor_count
        self.hist = torch.empty((1, self.shards, 2048), device=q.device, dtype=torch.int32)
        self.fused = NativeScorer(self.q, cache, weights, lengths, pages, schedule,
                                  self.hist, self.width, self.shards)

    def score(self):
        return self.fused()
