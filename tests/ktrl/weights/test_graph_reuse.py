import unittest
from types import SimpleNamespace

import torch

from ktrl.weights.receiver.graph_reuse import GraphGuard


class GraphReuseTest(unittest.TestCase):
    def test_reuses_in_place_only(self):
        guard = GraphGuard()
        model = torch.nn.Linear(4, 2)
        model.register_buffer("scale", torch.ones(1))
        runner = SimpleNamespace(model=model, graph_runner=SimpleNamespace(graphs={1: object()}))
        with self.assertRaisesRegex(RuntimeError, "baseline"):
            guard.verify(runner)
        guard.observe(runner)
        with torch.no_grad():
            model.weight.add_(1)
        self.assertEqual(guard.verify(runner), 3)
        model.weight = torch.nn.Parameter(model.weight.clone())
        guard.observe(runner)
        with self.assertRaisesRegex(RuntimeError, "weight"):
            guard.verify(runner)

    def test_changed_capture_fails(self):
        guard = GraphGuard()
        runner = SimpleNamespace(model=torch.nn.Linear(2, 2), graph_runner=SimpleNamespace(graphs={1: object()}))
        guard.observe(runner)
        runner.graph_runner.graphs[1] = object()
        with self.assertRaisesRegex(RuntimeError, "graph changed"):
            guard.verify(runner)

    def test_rejects_changed_buffer_layout(self):
        model = torch.nn.Linear(2, 2)
        model.register_buffer("scale", torch.ones(2, 2))
        runner = SimpleNamespace(model=model, graph_runner=SimpleNamespace(graphs={1: object()}))
        guard = GraphGuard()
        guard.observe(runner)
        ptr = model.scale.data_ptr()
        model.scale = model.scale.t()
        self.assertEqual(model.scale.data_ptr(), ptr)
        with self.assertRaisesRegex(RuntimeError, "scale"):
            guard.verify(runner)

    def test_empty_graph_cannot_be_used(self):
        model = torch.nn.Linear(2, 2)
        runner = SimpleNamespace(model=model, graph_runner=SimpleNamespace(graphs={}))
        guard = GraphGuard()
        with self.assertRaisesRegex(RuntimeError, "captured"):
            guard.observe(runner)
        with self.assertRaisesRegex(RuntimeError, "baseline"):
            guard.verify(runner)
