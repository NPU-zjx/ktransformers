"""One-owner, one-slot BF16 expert publication; no persistent checkpoint substitution."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import socket
import struct
import threading
import time
import uuid

import torch

PROTOCOL = 'ktrl-bf16-projection-stream-v1'
NAMES = ('gate', 'up', 'down')


def digest(tensor):
    if tensor.device.type != 'cpu' or not tensor.is_contiguous():
        raise ValueError('Publication tensors must be contiguous CPU tensors')
    return hashlib.sha256(memoryview(tensor.detach().view(torch.uint8).numpy())).hexdigest()


def send(stream, value):
    stream.write(json.dumps(value, separators=(',', ':')).encode() + b'\n')
    stream.flush()


def receive(stream):
    line = stream.readline(1024 * 1024 + 1)
    if not line or len(line) > 1024 * 1024:
        raise RuntimeError('Closed or oversized projection control message')
    result = json.loads(line)
    if not isinstance(result, dict):
        raise ValueError('Projection control message must be a mapping')
    return result


class ProjectionServer:
    def __init__(self, wrappers, version, output):
        self.version, self.output = version, Path(output)
        self.nonce = uuid.uuid4().hex
        self.socket_path = '/tmp/ktrl-' + self.nonce + '.sock'
        self.slot_path = '/dev/shm/ktrl-' + self.nonce
        self.parameters, layers = {}, {}
        self.records = []
        for wrapper in sorted(wrappers, key=lambda w: int(w.layer_idx)):
            backend = getattr(wrapper, 'wrapper', wrapper)
            if getattr(backend, '_bf16_compute_retired', False):
                raise RuntimeError('Cannot export projection stream while BF16 compute copy is retired')
            layer = str(wrapper.layer_idx)
            shapes, checksums = {}, {}
            for projection, name in enumerate(NAMES):
                parameter = getattr(backend, name + '_proj_buf')
                if getattr(parameter, '_ktrl_bf16_compute_retired', False) or parameter.numel() == 0:
                    raise RuntimeError('Cannot export retired or zero-storage BF16 expert parameter')
                if parameter.dtype != torch.bfloat16 or parameter.ndim != 3:
                    raise ValueError('Projection stream requires full BF16 expert parameters')
                key = (layer, projection)
                self.parameters[key] = parameter
                size = parameter.numel() * parameter.element_size()
                self.records.append(dict(layer=layer, projection=projection, bytes=size))
                shapes[name + '_proj'] = list(parameter.shape)
                checksums[name] = digest(parameter)
            layers[layer] = dict(shapes=shapes, projection_sha256=checksums)
        self.slot_bytes = max(row['bytes'] for row in self.records)
        if self.slot_bytes > 384 * 2**20:
            raise ValueError('Projection exceeds the frozen 384 MiB transfer slot')
        self.index = dict(transport=PROTOCOL, version=version, nonce=self.nonce,
                          socket=self.socket_path, slot=self.slot_path, slot_bytes=self.slot_bytes,
                          dtype='BF16', layers=layers, transfer_budget_bytes=2**30)
        self.done, self.error = threading.Event(), None
        self.cancelled = False
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._active_connection = None
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.listener.bind(self.socket_path)
            os.chmod(self.socket_path, 0o600)
            self.listener.listen(1)
            self.listener.settimeout(0.5)
            fd = os.open(self.slot_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                os.ftruncate(fd, self.slot_bytes)
            finally:
                os.close(fd)
        except BaseException:
            try: self.listener.close()
            except OSError: pass
            for path in (self.socket_path, self.slot_path):
                try: os.unlink(path)
                except FileNotFoundError: pass
            self.parameters.clear()
            raise
        self.thread = threading.Thread(target=self._serve, name='ktrl-projection-owner', daemon=True)
        self.thread.start()

    def _accept_with_cancel(self, timeout=1800.0):
        deadline = time.monotonic() + timeout
        while True:
            if self._cancel_event.is_set():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Timed out waiting for projection stream consumer')
            self.listener.settimeout(min(0.5, remaining))
            try:
                connection, _ = self.listener.accept()
                return connection
            except socket.timeout:
                continue
            except OSError:
                if self._cancel_event.is_set():
                    return None
                raise

    def _serve(self):
        try:
            connection = self._accept_with_cancel(timeout=1800.0)
            if connection is None:
                self.cancelled = True
                return
            with self._lock:
                if self._cancel_event.is_set():
                    try: connection.close()
                    except OSError: pass
                    self.cancelled = True
                    return
                self._active_connection = connection
            with connection:
                connection.settimeout(1800)
                _, uid, _ = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                if uid != os.getuid():
                    raise PermissionError('Projection consumer UID mismatch')
                with connection.makefile('rwb') as stream, open(self.slot_path, 'r+b', buffering=0) as file:
                    with mmap.mmap(file.fileno(), self.slot_bytes, access=mmap.ACCESS_WRITE) as mapping:
                        target = torch.frombuffer(mapping, dtype=torch.bfloat16)
                        try:
                            hello = receive(stream)
                            if hello != dict(op='hello', version=self.version, nonce=self.nonce):
                                raise RuntimeError('Projection version/nonce mismatch')
                            send(stream, dict(op='hello', version=self.version))
                            for sequence, row in enumerate(self.records):
                                if self._cancel_event.is_set():
                                    self.cancelled = True
                                    return
                                request = receive(stream)
                                expected = dict(op='get', sequence=sequence, **row)
                                if request != expected:
                                    raise RuntimeError(f'Projection request order/shape mismatch: {request}')
                                parameter = self.parameters[(row['layer'], row['projection'])]
                                target[:parameter.numel()].copy_(parameter.detach().reshape(-1))
                                send(stream, dict(op='ready', sequence=sequence, bytes=row['bytes']))
                                if receive(stream) != dict(op='ack', sequence=sequence):
                                    raise RuntimeError('Projection consumer did not acknowledge this slot generation')
                            if receive(stream) != dict(op='commit', version=self.version):
                                raise RuntimeError('Incomplete projection version commit')
                            send(stream, dict(op='committed', version=self.version))
                        finally:
                            del target
        except BaseException as exc:
            if self._cancel_event.is_set():
                self.cancelled = True
            else:
                self.error = repr(exc)
                try:
                    (self.output/'projection-stream-failed.json').write_text(json.dumps(dict(error=self.error)))
                except OSError:
                    pass
        finally:
            with self._lock:
                self._active_connection = None
            try: self.listener.close()
            except OSError: pass
            for path in (self.socket_path, self.slot_path):
                try: os.unlink(path)
                except FileNotFoundError: pass
            self.parameters.clear()
            self.done.set()

    def cancel(self, timeout=10.0):
        """Idempotently abort serving, unblock sockets, join thread, release parameter refs, and unlink own nonce files."""
        self._cancel_event.set()
        with self._lock:
            conn = self._active_connection
        if conn is not None:
            try: conn.shutdown(socket.SHUT_RDWR)
            except OSError: pass
            try: conn.close()
            except OSError: pass
        try: self.listener.close()
        except OSError: pass
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                raise RuntimeError('ProjectionServer thread did not terminate within cancel timeout')
        for path in (self.socket_path, self.slot_path):
            try: os.unlink(path)
            except FileNotFoundError: pass
        self.parameters.clear()
        self.done.set()

    def close(self, timeout=10.0):
        """Idempotently ensure thread exited, resources unlinked, and parameter references dropped."""
        if not self.done.is_set():
            self.cancel(timeout=timeout)
            return
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                raise RuntimeError('ProjectionServer thread did not terminate within close timeout')
        try: self.listener.close()
        except OSError: pass
        for path in (self.socket_path, self.slot_path):
            try: os.unlink(path)
            except FileNotFoundError: pass
        self.parameters.clear()

    def wait(self, timeout=1800):
        try:
            if not self.done.wait(timeout):
                self.cancel(timeout=10.0)
                raise TimeoutError('Projection publication consumer did not finish')
            if threading.current_thread() is not self.thread:
                self.thread.join(timeout=10.0)
                if self.thread.is_alive():
                    raise RuntimeError('ProjectionServer thread did not join cleanly')
            if self.cancelled:
                raise RuntimeError('Projection publication was cancelled')
            if self.error:
                raise RuntimeError(self.error)
        finally:
            self.close(timeout=10.0)


class ProjectionReceiver:
    def __init__(self, index):
        self.index = index
        nonce = index['nonce']
        if (index['transport'] != PROTOCOL or len(nonce) != 32
                or any(c not in '0123456789abcdef' for c in nonce)
                or index['socket'] != '/tmp/ktrl-' + nonce + '.sock'
                or index['slot'] != '/dev/shm/ktrl-' + nonce
                or not 0 < index['slot_bytes'] <= 384 * 2**20):
            raise ValueError('Invalid projection stream descriptor')
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(1800)
        self.connection.connect(index['socket'])
        self.stream = self.connection.makefile('rwb')
        send(self.stream, dict(op='hello', version=index['version'], nonce=nonce))
        if receive(self.stream) != dict(op='hello', version=index['version']):
            raise RuntimeError('Projection producer version mismatch')
        self.fd = os.open(index['slot'], os.O_RDONLY | os.O_NOFOLLOW)
        stat = os.fstat(self.fd)
        if stat.st_uid != os.getuid() or stat.st_size != index['slot_bytes']:
            raise ValueError('Projection shared slot owner or capacity mismatch')
        self.mapping = mmap.mmap(self.fd, stat.st_size, access=mmap.ACCESS_READ)
        self.sequence, self.pending = 0, False

    def get(self, layer, projection):
        if self.pending:
            raise RuntimeError('Previous projection still owns the transfer ticket')
        name = NAMES[projection]
        metadata = self.index['layers'][str(layer)]
        shape = metadata['shapes'][name + '_proj']
        size = 2
        for dim in shape: size *= dim
        send(self.stream, dict(op='get', sequence=self.sequence, layer=str(layer),
                               projection=projection, bytes=size))
        if receive(self.stream) != dict(op='ready', sequence=self.sequence, bytes=size):
            raise RuntimeError('Projection slot generation mismatch')
        tensor = torch.frombuffer(self.mapping, dtype=torch.bfloat16, count=size//2).view(shape)
        if digest(tensor) != metadata['projection_sha256'][name]:
            raise RuntimeError('Projection content SHA256 mismatch')
        self.pending = True
        return tensor

    def ack(self):
        if not self.pending:
            raise RuntimeError('No projection ticket is in flight')
        send(self.stream, dict(op='ack', sequence=self.sequence))
        self.sequence += 1
        self.pending = False

    def finish(self):
        if self.pending or self.sequence != 3 * len(self.index['layers']):
            raise RuntimeError('Cannot commit an incomplete projection version')
        send(self.stream, dict(op='commit', version=self.index['version']))
        if receive(self.stream) != dict(op='committed', version=self.index['version']):
            raise RuntimeError('Projection producer rejected commit')
        self.close()

    def close(self):
        self.stream.close()
        self.connection.close()
        self.mapping.close()
        os.close(self.fd)


_SERVERS = {}


def export_projection_index(wrappers, checkpoint, version):
    checkpoint = Path(checkpoint)
    checkpoint.mkdir(parents=True, exist_ok=True)
    key = str(checkpoint.resolve())
    if key in _SERVERS:
        raise RuntimeError('Projection version already has an owner')
    server = ProjectionServer(wrappers, version, checkpoint)
    _SERVERS[key] = server
    target = checkpoint/'kt_full_experts.index.json'
    temporary = target.with_suffix('.tmp')
    created_temporary = False
    try:
        with temporary.open('x') as stream:
            created_temporary = True
            json.dump(server.index, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        if created_temporary:
            try:
                temporary.unlink()
            except OSError:
                pass
        if _SERVERS.get(key) is server:
            _SERVERS.pop(key, None)
        server.cancel(timeout=10.0)
        raise
    return server.index


def wait_projection_export(checkpoint, timeout=1800):
    key = str(Path(checkpoint).resolve())
    server = _SERVERS.pop(key, None)
    if server is not None:
        server.wait(timeout=timeout)


def cancel_projection_export(checkpoint, timeout=10.0):
    if checkpoint is None:
        return False
    key = str(Path(checkpoint).resolve())
    server = _SERVERS.pop(key, None)
    if server is None:
        return False
    server.cancel(timeout=timeout)
    return True


def get_projection_server_nonce(checkpoint):
    if checkpoint is None:
        return None
    key = str(Path(checkpoint).resolve())
    server = _SERVERS.get(key)
    return server.nonce if server is not None else None


def load_native_projection_layer(wrapper, mapping, receiver, output):
    """Borrow each shared projection, pack it, then acknowledge its storage ticket."""
    import kt_kernel
    import torch.nn.functional as F
    index = receiver.index
    layer = str(wrapper.layer_idx)
    metadata = index['layers'][layer]
    if (wrapper.method != 'BF16' or wrapper.moe is not None
            or bool(wrapper.gpu_experts_mask.any())
            or not torch.equal(mapping.reshape(-1),torch.arange(mapping.numel(),dtype=mapping.dtype))):
        raise ValueError('Stream publication requires a retired CPU-only BF16 owner and identity placement')
    ext = kt_kernel.kt_kernel_ext
    config = ext.moe.MOEConfig(wrapper.num_experts,wrapper.num_experts_per_tok,
                               wrapper.hidden_size,wrapper.moe_intermediate_size,
                               wrapper.gpu_experts_mask.data_ptr())
    config.layer_idx = wrapper.layer_idx
    config.pool = wrapper.cpu_infer.backend_
    config.max_len = wrapper.chunked_prefill_size
    wrapper._stream_mapping = mapping
    config.physical_to_logical_map = mapping.data_ptr()
    native = ext.moe.AMXBF16_MOE(config)
    topk = wrapper.num_experts_per_tok
    selected = torch.linspace(0,wrapper.num_experts-1,topk,dtype=torch.float64).long()
    probes = {}
    for projection,name in enumerate(NAMES):
        tensor = receiver.get(layer,projection)
        expected = ([wrapper.num_experts,wrapper.hidden_size,wrapper.moe_intermediate_size]
                    if name=='down' else [wrapper.num_experts,wrapper.moe_intermediate_size,wrapper.hidden_size])
        if list(tensor.shape) != expected:
            raise ValueError('Projection shape differs from the destination native config')
        native.stream_bf16_projection(projection,tensor.data_ptr(),tensor.numel()*2)
        # Bounded selected-expert copies allow the same per-layer numerical proof
        # as the disk publisher without retaining the whole raw layer.
        probes[name] = tensor[selected]
        if layer=='0' and name=='gate':
            position=min(294948,tensor.numel()-1)
            sample=dict(layer=0,expert=0,flat_index=position,value=tensor.reshape(-1)[position].item(),
                        device='cpu',source=index['slot'],path='versioned shared projection -> native pack')
            (Path(output)/'cpu-source-sample.json').write_text(json.dumps(sample))
        del tensor
        receiver.ack()
    native.commit_bf16_stream()
    wrapper.moe = native
    ids=selected.reshape(1,-1).contiguous()
    routes=torch.full((1,topk),1/topk,dtype=torch.float32)
    x=(torch.sin(torch.arange(wrapper.hidden_size,dtype=torch.float32))*.01).bfloat16().reshape(1,-1)
    length=torch.tensor([1],dtype=torch.int32)
    actual=torch.zeros_like(x)
    native.forward(length.data_ptr(),topk,ids.data_ptr(),routes.data_ptr(),x.data_ptr(),actual.data_ptr(),False)
    reference=torch.zeros(1,wrapper.hidden_size,dtype=torch.float32)
    samples=[]
    for i,expert in enumerate(selected.tolist()):
        gate,up,down=(probes[name][i] for name in NAMES)
        value=F.linear(F.silu(F.linear(x,gate))*F.linear(x,up),down)
        reference.add_(value.float(),alpha=1/topk)
        for name in NAMES:
            flat=probes[name][i].reshape(-1)
            for position in (0,flat.numel()//2,flat.numel()-1):
                samples.append(dict(expert=expert,projection=name,index=position,value=flat[position].item()))
    relative=((actual.float()-reference).norm()/reference.norm().clamp_min(1e-12)).item()
    if not torch.isfinite(actual).all() or relative>.06:
        raise RuntimeError(f'Streamed packed layer {layer} numerical proof failed: {relative}')
    proof=dict(layer=int(layer),selected_experts=selected.tolist(),source_samples=samples,
               projection_sha256=metadata['projection_sha256'],packed_native_forward_relative_l2=relative,
               max_absolute_error=(actual.float()-reference).abs().max().item(),
               inputs_and_weights_device='cpu',gpu_staging_bytes=0,transport=PROTOCOL)
    (Path(output)/f'cpu-verified-v{index["version"]}-layer{layer}.json').write_text(json.dumps(proof))
    return proof
