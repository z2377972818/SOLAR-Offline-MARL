import json
import os
import random

import numpy as np
import torch


def setup(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Use --device cpu for local tests")
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.cuda.set_stream(torch.cuda.Stream())


def log(path, **values):
    line = json.dumps(values, allow_nan=False)
    with path.open("a") as file:
        file.write(line + "\n")
    print(line, flush=True)


def save(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Steps:
    """Capture one complete optimization step after real warmup steps."""

    def __init__(self, fn, graphs):
        self.fn, self.capture, self.calls = fn, graphs, 0
        self.graph = None

    def __call__(self):
        self.calls += 1
        if self.calls <= 6 or not self.capture:
            return self.fn()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.values = self.fn()
        self.graph.replay()
        return self.values
