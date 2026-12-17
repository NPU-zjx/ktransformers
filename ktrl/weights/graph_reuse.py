"""Guard in-place updates to native CUDA graph weights without retaining tensors."""


def _signature(runner):
    graph = getattr(runner, "graph_runner", None)
    if not getattr(graph, "graphs", None):
        raise RuntimeError("CUDA graph reuse requires captured decode graphs")
    graphs = {key: id(obj) for key, obj in graph.graphs.items()}
    tensors = {}
    for kind, items in (("weight", runner.model.named_parameters()), ("buffer", runner.model.named_buffers())):
        for name, tensor in items:
            tensors[kind, name] = (tensor.data_ptr(), tensor.device, tensor.dtype, tuple(tensor.shape),
                                   tuple(tensor.stride()))
    if not tensors:
        raise RuntimeError("No tensors to check for CUDA graph reuse")
    return id(graph), graphs, tensors


class GraphGuard:
    """Snapshot before the first forward, compare across sleep/wake and weight loading."""

    def __init__(self):
        self.baseline = None

    def observe(self, runner):
        if self.baseline is None and getattr(runner, "graph_runner", None) is not None:
            self.baseline = _signature(runner)

    def verify(self, runner):
        if self.baseline is None:
            raise RuntimeError("No pre-publication CUDA graph baseline")
        identity, graphs, tensors = _signature(runner)
        previous, old_graphs, old_tensors = self.baseline
        if identity != previous or graphs != old_graphs:
            raise RuntimeError("Decode graph changed during publication")
        if tensors != old_tensors:
            changed = [key for key in tensors.keys() | old_tensors.keys()
                       if tensors.get(key) != old_tensors.get(key)]
            raise RuntimeError(f"Graph tensor address or layout changed: {changed[:3]}")
        return len(tensors)
