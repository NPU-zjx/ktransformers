"""Actor lifecycle: discard disposable CUDA grads and optionally park GPU shards.

CPU KT experts are never copied. Storage aliases and Parameter/optimizer identity
are retained across parking, including FSDP2's cached sharded storage views.
"""
import time
import torch


def local_tensor(tensor):
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


def release_cuda_gradients(optimizer):
    released = 0
    seen = set()
    for group in optimizer.param_groups:
        for parameter in group['params']:
            if parameter.device.type != 'cuda' or parameter.grad is None:
                continue
            grad = local_tensor(parameter.grad)
            storage = grad.untyped_storage()
            key = storage._cdata
            if key not in seen:
                released += storage.nbytes(); seen.add(key)
            parameter.grad = None
    return released


def release_unused_router_weights(model):
    """KT routes with gate(); _original_router supplies only routing metadata.

    Remove only the proven duplicate alias, preserving correction-bias buffers
    and all routing attributes. Do this before FSDP replaces gate.weight.
    """
    count = capacity = 0
    for module in model.modules():
        if not type(module).__module__.startswith('kt_kernel.sft.layer'):
            continue
        original = getattr(module, '_original_router', None)
        gate = getattr(module, getattr(module, '_router_attr', 'gate'), None)
        if original is None or gate is None:
            continue
        weight = getattr(original, 'weight', None)
        if weight is not None and weight is getattr(gate, 'weight', None):
            capacity += weight.numel() * weight.element_size()
            original.register_parameter('weight', None)
            count += 1
    return dict(duplicate_router_parameters_removed=count, bytes=capacity)


class GPUStateParking:
    """Copy only existing CUDA parameter/state storages, never CPU experts.

    Parking is allowed only after export/checks at a synchronized idle boundary.
    No model/optimizer operation may run until restore() has completed. The
    device tensors, DTensors, shapes, strides, and optimizer keys are unchanged.

    With defer_optimizer, restore() returns the parameters only. Optimizer state
    stays on CPU through the backward passes, until restore_optimizer().
    """
    def __init__(self, slab_bytes=0, defer_optimizer=False):
        if type(slab_bytes) is not int or slab_bytes < 0:
            raise ValueError('slab_bytes must be a nonnegative integer')
        self.slab_bytes = slab_bytes
        self.buffers = {}
        self.parked = []
        self.slabs = []
        self._slab_layout = None
        # Separate buffers, because the two groups are restored at different times.
        self.optimizer_parking = GPUStateParking(slab_bytes) if defer_optimizer else None

    def _prepare_slabs(self, specifications):
        layout = tuple(specifications)
        if layout == self._slab_layout:
            return
        if self.parked:
            raise RuntimeError('Cannot rebuild pinned slabs while state is parked')
        # Previous CPU copies are idle; release them before allocating a new layout.
        self.buffers.clear()
        self.slabs.clear()
        self._slab_layout = None
        total = sum(size for _, size in layout)
        for offset in range(0, total, self.slab_bytes):
            self.slabs.append(torch.empty(min(self.slab_bytes, total-offset),
                                         dtype=torch.uint8, pin_memory=True))
        offset = 0
        for key, size in layout:
            chunks = []
            consumed = 0
            while consumed < size:
                slab_id, within = divmod(offset, self.slab_bytes)
                length = min(size-consumed, self.slabs[slab_id].numel()-within)
                chunks.append((consumed, self.slabs[slab_id].narrow(0, within, length)))
                consumed += length
                offset += length
            self.buffers[key] = chunks
        self._slab_layout = layout

    def _copy(self, device, cpu, *, to_cpu):
        chunks = cpu if self.slab_bytes else [(0, cpu)]
        for offset, buffer in chunks:
            view = device.narrow(0, offset, buffer.numel())
            if to_cpu:
                buffer.copy_(view, non_blocking=True)
            else:
                view.copy_(buffer, non_blocking=True)

    @staticmethod
    def _optimizer_tensors(optimizer):
        return [v for state in optimizer.state.values() for v in state.values()
                if isinstance(v, torch.Tensor)]

    def park(self, model, optimizer):
        deferred = self.optimizer_parking
        if self.parked or (deferred is not None and deferred.parked):
            raise RuntimeError('Actor state is already parked')
        parameters = list(model.parameters())
        if deferred is None:
            return self._park(parameters + self._optimizer_tensors(optimizer))
        result = self._park(parameters)
        state = deferred._park(self._optimizer_tensors(optimizer))
        for key in ('bytes', 'storages', 'slabs', 'copy_seconds', 'seconds'):
            result[key] += state[key]
        return dict(result, optimizer_bytes=state['bytes'])

    def park_optimizer(self, optimizer):
        """Move deferred optimizer state to CPU before backward. None if nothing moved."""
        deferred = self.optimizer_parking
        if deferred is None or deferred.parked:
            return None
        tensors = [t for t in self._optimizer_tensors(optimizer) if t.device.type == 'cuda']
        return deferred._park(tensors) if tensors else None

    def restore_optimizer(self):
        """Return deferred optimizer state to CUDA before anything reads it."""
        deferred = self.optimizer_parking
        return deferred.restore() if deferred is not None and deferred.parked else None

    @torch.no_grad()
    def _park(self, tensors):
        begin = time.perf_counter()
        if self.slab_bytes:
            specifications = {}
            for tensor in tensors:
                if tensor.device.type == 'cuda':
                    storage = local_tensor(tensor).untyped_storage()
                    if storage.nbytes():
                        specifications[storage._cdata] = storage.nbytes()
            self._prepare_slabs(specifications.items())
        seen = set(); entries = []
        for tensor in tensors:
            if tensor.device.type != 'cuda':
                continue
            local = local_tensor(tensor); storage = local.untyped_storage()
            key = storage._cdata; size = storage.nbytes()
            if not size or key in seen:
                continue
            seen.add(key)
            byte_view = torch.empty(0, dtype=torch.uint8, device=local.device).set_(storage, 0, (size,), (1,))
            buffer = self.buffers.get(key)
            if not self.slab_bytes and (buffer is None or buffer.numel() != size):
                buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                self.buffers[key] = buffer
            entries.append((storage, byte_view, buffer, size))
        torch.cuda.synchronize()
        copy_begin = time.perf_counter()
        for _, device, cpu, _ in entries:
            self._copy(device, cpu, to_cpu=True)
        torch.cuda.synchronize()
        copy_seconds = time.perf_counter() - copy_begin
        for storage, _, _, _ in entries:
            storage.resize_(0)
        self.parked = entries
        clear_cublas = getattr(torch._C, '_cuda_clearCublasWorkspaces', None)
        if callable(clear_cublas):
            clear_cublas()
        torch.cuda.empty_cache()
        return dict(bytes=sum(e[3] for e in entries), storages=len(entries),
                    slab_bytes=self.slab_bytes, slabs=len(self.slabs),
                    cpu_expert_transfer_bytes=0, copy_seconds=copy_seconds,
                    seconds=time.perf_counter()-begin)

    @torch.no_grad()
    def restore(self):
        if not self.parked:
            raise RuntimeError('No parked Actor state to restore')
        begin = time.perf_counter()
        for storage, _, _, size in self.parked:
            storage.resize_(size)
        copy_begin = time.perf_counter()
        for _, device, cpu, _ in self.parked:
            self._copy(device, cpu, to_cpu=False)
        torch.cuda.synchronize()
        result = dict(bytes=sum(e[3] for e in self.parked), storages=len(self.parked),
                      cpu_expert_transfer_bytes=0, copy_seconds=time.perf_counter()-copy_begin,
                      seconds=time.perf_counter()-begin)
        self.parked = []
        return result
