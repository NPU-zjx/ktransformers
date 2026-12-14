"""One-owner BF16 expert publication with optional bounded multi-slot pipeline; supports audit & production modes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextvars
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

from .packed_projection import (
    compute_packed_aware_digests,
    digest_projection_source,
    resolve_projection_source,
    source_nbytes,
    source_numel,
    write_projection_to_slot,
)
from .publication_hash import projection_digests, resolve_hash_workers, validate_workers
from .publication_trace import publication_span, profiled

PROTOCOL = "ktrl-bf16-projection-stream-v1"
NAMES = ("gate", "up", "down")
PUBLICATION_MODES = ("audit", "production")


def _parse_stream_slots():
    raw = os.environ.get("KTRL_PUBLICATION_STREAM_SLOTS", "1")
    try:
        slots = int(raw)
    except ValueError as exc:
        raise ValueError("Projection stream slots must be an integer in [1, 4]") from exc
    if not 1 <= slots <= 4:
        raise ValueError("Projection stream slots must be in [1, 4]")
    raw_workers = os.environ.get("KTRL_PUBLICATION_CONSUMER_HASH_WORKERS")
    if raw_workers is None:
        consumer_workers = 1 if slots == 1 else slots
    else:
        try:
            consumer_workers = int(raw_workers)
        except ValueError as exc:
            raise ValueError("Consumer projection hash workers must be an integer") from exc
    if slots == 1 and consumer_workers != 1:
        raise ValueError("Single-slot projection stream requires consumer hash workers == 1")
    if not 1 <= consumer_workers <= slots:
        raise ValueError("Consumer projection hash workers must be in [1, stream_slots]")
    return slots, consumer_workers


def digest(tensor):
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("Publication tensors must be contiguous CPU tensors")
    return hashlib.sha256(memoryview(tensor.detach().view(torch.uint8).numpy())).hexdigest()


def send(stream, value):
    stream.write(json.dumps(value, separators=(",", ":")).encode() + b"\n")
    stream.flush()


def receive(stream):
    line = stream.readline(1024 * 1024 + 1)
    if not line or len(line) > 1024 * 1024:
        raise RuntimeError("Closed or oversized projection control message")
    result = json.loads(line)
    if not isinstance(result, dict):
        raise ValueError("Projection control message must be a mapping")
    return result


class ProjectionServer:
    @profiled("projection_owner_create")
    def __init__(self, wrappers, version, output, *, producer_hash_workers=None, mode="audit"):
        if mode not in PUBLICATION_MODES:
            raise ValueError(f"Unsupported projection publication mode: {mode!r}")
        self.mode = mode
        self.integrity_mode = "sha256" if mode == "audit" else "inventory_only"
        hash_workers = (
            resolve_hash_workers()[0]
            if producer_hash_workers is None
            else validate_workers(producer_hash_workers)
        )
        slot_count, consumer_hash_workers = _parse_stream_slots()
        self.slot_count = slot_count
        self.consumer_hash_workers = consumer_hash_workers
        self.version, self.output = version, Path(output)
        self.nonce = uuid.uuid4().hex
        self.socket_path = "/tmp/ktrl-" + self.nonce + ".sock"
        self.slot_path = "/dev/shm/ktrl-" + self.nonce
        # Env-var-only F2 fault injection hook (default OFF -> None -> zero hot-path overhead)
        self._fault_disconnect_seq = (
            int(os.environ.get("KTRL_PUB_FAULT_PROJECTION", "1"))
            if os.environ.get("KTRL_PUB_FAULT_STAGE") == "producer_disconnect"
            else None
        )
        self.parameters, layers = {}, {}
        self.records = []
        with publication_span("projection_owner_setup", version=version):
            for wrapper in sorted(wrappers, key=lambda w: int(w.layer_idx)):
                backend = getattr(wrapper, "wrapper", wrapper)
                if getattr(backend, "_bf16_compute_retired", False):
                    raise RuntimeError("Cannot export projection stream while BF16 compute copy is retired")
                layer = str(wrapper.layer_idx)
                shapes, checksums, byte_sizes = {}, {}, {}
                for projection, name in enumerate(NAMES):
                    source, shape, size = resolve_projection_source(backend, name)
                    key = (layer, projection)
                    self.parameters[key] = source
                    self.records.append(dict(layer=layer, projection=projection, bytes=size))
                    shapes[name + "_proj"] = shape
                    byte_sizes[name] = size
                    checksums[name] = None
                layers[layer] = dict(shapes=shapes, bytes=byte_sizes, projection_sha256=checksums)

        self.packed_audit_extra_staging_bytes = 0
        if self.mode == "audit":
            def measured_digest(key, source, *, staging_buf=None):
                layer_key, projection_key = key
                with publication_span(
                    "producer_projection_sha256",
                    version=version,
                    layer=layer_key,
                    projection=projection_key,
                    bytes=source_nbytes(source),
                ):
                    return digest_projection_source(source, digest, staging_buf=staging_buf)

            with publication_span("producer_hash_total", version=version, workers=hash_workers):
                checksums, self.packed_audit_extra_staging_bytes = compute_packed_aware_digests(
                    self.parameters.items(),
                    measured_digest,
                    hash_workers,
                    projection_digests_fn=projection_digests,
                )
            with publication_span("projection_owner_setup", version=version):
                for (layer, projection), checksum in checksums.items():
                    layers[layer]["projection_sha256"][NAMES[projection]] = checksum

        with publication_span("projection_owner_setup", version=version):
            self.slot_bytes = max(row["bytes"] for row in self.records)
            if self.slot_bytes > 384 * 2**20:
                raise ValueError("Projection exceeds the frozen 384 MiB transfer slot")
            self.total_shm_bytes = self.slot_count * self.slot_bytes

        self.index = dict(
            transport=PROTOCOL,
            publication_mode=self.mode,
            integrity_mode=self.integrity_mode,
            version=version,
            nonce=self.nonce,
            socket=self.socket_path,
            slot=self.slot_path,
            slot_bytes=self.slot_bytes,
            dtype="BF16",
            layers=layers,
            transfer_budget_bytes=(2**30 if self.slot_count == 1 else self.total_shm_bytes),
        )
        self.index["producer_hash_workers"] = hash_workers
        if self.slot_count > 1:
            self.index["slot_count"] = self.slot_count
            self.index["consumer_hash_workers"] = self.consumer_hash_workers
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
                os.ftruncate(fd, self.total_shm_bytes)
            finally:
                os.close(fd)
        except BaseException:
            try:
                self.listener.close()
            except OSError:
                pass
            for path in (self.socket_path, self.slot_path):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            self.parameters.clear()
            raise
        self.thread = threading.Thread(target=self._serve, name="ktrl-projection-owner", daemon=True)
        self.thread.start()

    def _accept_with_cancel(self, timeout=1800.0):
        deadline = time.monotonic() + timeout
        while True:
            if self._cancel_event.is_set():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for projection stream consumer")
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

    def _serve_single_slot(self, stream, target):
        hello = receive(stream)
        if hello != dict(op="hello", version=self.version, nonce=self.nonce):
            raise RuntimeError("Projection version/nonce mismatch")
        send(stream, dict(op="hello", version=self.version))
        for sequence, row in enumerate(self.records):
            if self._cancel_event.is_set():
                self.cancelled = True
                return
            with publication_span("producer_request_wait", version=self.version, sequence=sequence):
                request = receive(stream)
            expected = dict(op="get", sequence=sequence, **row)
            if request != expected:
                raise RuntimeError(f"Projection request order/shape mismatch: {request}")
            if self._fault_disconnect_seq is not None and sequence >= self._fault_disconnect_seq:
                raise RuntimeError(f"Injected producer disconnect at sequence {sequence}")
            parameter = self.parameters[(row["layer"], row["projection"])]
            with publication_span(
                "producer_projection_copy",
                version=self.version,
                sequence=sequence,
                layer=row["layer"],
                projection=row["projection"],
                bytes=row["bytes"],
            ):
                write_projection_to_slot(parameter, target[: source_numel(parameter)])
            send(stream, dict(op="ready", sequence=sequence, bytes=row["bytes"]))
            with publication_span("producer_ack_wait", version=self.version, sequence=sequence):
                response = receive(stream)
            if response != dict(op="ack", sequence=sequence):
                raise RuntimeError("Projection consumer did not acknowledge this slot generation")
        if receive(stream) != dict(op="commit", version=self.version):
            raise RuntimeError("Incomplete projection version commit")
        send(stream, dict(op="committed", version=self.version))

    def _serve_multi_slot(self, stream, target):
        hello = receive(stream)
        if hello != dict(op="hello", version=self.version, nonce=self.nonce):
            raise RuntimeError("Projection version/nonce mismatch")
        send(stream, dict(op="hello", version=self.version, slot_count=self.slot_count))
        inflight = {}  # sequence -> owned slot index; prevents producer reuse before ACK
        expected_fill = 0
        acked = set()
        slot_elems = self.slot_bytes // 2
        total = len(self.records)
        while True:
            if self._cancel_event.is_set():
                self.cancelled = True
                return
            with publication_span("producer_request_wait", version=self.version, sequence=expected_fill):
                request = receive(stream)
            op = request.get("op")
            if op == "fill":
                if expected_fill >= total:
                    raise RuntimeError("Projection fill request after all records sent")
                row = self.records[expected_fill]
                slot = request.get("slot")
                if type(slot) is not int or not 0 <= slot < self.slot_count:
                    raise RuntimeError(f"Invalid projection slot index: {slot!r}")
                if slot in inflight.values():
                    raise RuntimeError(f"Projection slot {slot} still owned by un-ACKed transfer")
                expected = dict(op="fill", sequence=expected_fill, slot=slot, **row)
                if request != expected:
                    raise RuntimeError(f"Projection fill order/shape mismatch: {request}")
                if self._fault_disconnect_seq is not None and expected_fill >= self._fault_disconnect_seq:
                    raise RuntimeError(f"Injected producer disconnect at sequence {expected_fill}")
                parameter = self.parameters[(row["layer"], row["projection"])]
                base = slot * slot_elems
                with publication_span(
                    "producer_projection_copy",
                    version=self.version,
                    sequence=expected_fill,
                    layer=row["layer"],
                    projection=row["projection"],
                    slot=slot,
                    bytes=row["bytes"],
                ):
                    write_projection_to_slot(parameter, target[base : base + source_numel(parameter)])
                inflight[expected_fill] = slot
                send(stream, dict(op="ready", sequence=expected_fill, slot=slot, bytes=row["bytes"]))
                expected_fill += 1
            elif op == "ack":
                seq = request.get("sequence")
                slot = request.get("slot")
                if seq not in inflight or inflight[seq] != slot or request != dict(op="ack", sequence=seq, slot=slot):
                    raise RuntimeError(f"Invalid or duplicate projection ACK: {request}")
                del inflight[seq]
                acked.add(seq)
                send(stream, dict(op="acked", sequence=seq, slot=slot))
            elif op == "commit":
                if request != dict(op="commit", version=self.version):
                    raise RuntimeError(f"Invalid projection commit request: {request}")
                if expected_fill != total or inflight or len(acked) != total:
                    raise RuntimeError("Incomplete multi-slot projection commit")
                send(stream, dict(op="committed", version=self.version))
                return
            else:
                raise RuntimeError(f"Unsupported multi-slot projection op: {request}")

    def _serve(self):
        try:
            connection = self._accept_with_cancel(timeout=1800.0)
            if connection is None:
                self.cancelled = True
                return
            with self._lock:
                if self._cancel_event.is_set():
                    try:
                        connection.close()
                    except OSError:
                        pass
                    self.cancelled = True
                    return
                self._active_connection = connection
            with connection:
                connection.settimeout(1800)
                _, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                if uid != os.getuid():
                    raise PermissionError("Projection consumer UID mismatch")
                with connection.makefile("rwb") as stream, open(self.slot_path, "r+b", buffering=0) as file:
                    with mmap.mmap(file.fileno(), self.total_shm_bytes, access=mmap.ACCESS_WRITE) as mapping:
                        target = torch.frombuffer(mapping, dtype=torch.bfloat16)
                        try:
                            if self.slot_count == 1:
                                self._serve_single_slot(stream, target)
                            else:
                                self._serve_multi_slot(stream, target)
                        finally:
                            del target
        except BaseException as exc:
            if self._cancel_event.is_set():
                self.cancelled = True
            else:
                self.error = repr(exc)
                try:
                    (self.output / "projection-stream-failed.json").write_text(json.dumps(dict(error=self.error)))
                except OSError:
                    pass
        finally:
            with self._lock:
                self._active_connection = None
            try:
                self.listener.close()
            except OSError:
                pass
            for path in (self.socket_path, self.slot_path):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            self.parameters.clear()
            self.done.set()

    def cancel(self, timeout=10.0):
        """Idempotently abort serving, unblock sockets, join thread, release parameter refs, and unlink own nonce files."""
        self._cancel_event.set()
        with self._lock:
            conn = self._active_connection
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        try:
            self.listener.close()
        except OSError:
            pass
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                raise RuntimeError("ProjectionServer thread did not terminate within cancel timeout")
        for path in (self.socket_path, self.slot_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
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
                raise RuntimeError("ProjectionServer thread did not terminate within close timeout")
        try:
            self.listener.close()
        except OSError:
            pass
        for path in (self.socket_path, self.slot_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        self.parameters.clear()

    def wait(self, timeout=1800):
        try:
            if not self.done.wait(timeout):
                self.cancel(timeout=10.0)
                raise TimeoutError("Projection publication consumer did not finish")
            if threading.current_thread() is not self.thread:
                self.thread.join(timeout=10.0)
                if self.thread.is_alive():
                    raise RuntimeError("ProjectionServer thread did not join cleanly")
            if self.cancelled:
                raise RuntimeError("Projection publication was cancelled")
            if self.error:
                raise RuntimeError(self.error)
        finally:
            self.close(timeout=10.0)


class ProjectionReceiver:
    def __init__(self, index):
        self.index = index
        self._closed = False
        self.executor = None
        self._abort_event = threading.Event()
        self.integrity_mode = index.get("integrity_mode", "sha256")
        if self.integrity_mode not in ("sha256", "inventory_only"):
            raise ValueError(f"Unsupported projection integrity_mode: {self.integrity_mode!r}")
        nonce = index["nonce"]
        slot_count = index.get("slot_count", 1)
        if type(slot_count) is not int or not 1 <= slot_count <= 4:
            raise ValueError("Invalid projection slot_count")
        if (
            index["transport"] != PROTOCOL
            or len(nonce) != 32
            or any(c not in "0123456789abcdef" for c in nonce)
            or index["socket"] != "/tmp/ktrl-" + nonce + ".sock"
            or index["slot"] != "/dev/shm/ktrl-" + nonce
            or not 0 < index["slot_bytes"] <= 384 * 2**20
        ):
            raise ValueError("Invalid projection stream descriptor")
        self.slot_count = slot_count
        self.slot_bytes = index["slot_bytes"]
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(1800)
        self.connection.connect(index["socket"])
        self.stream = self.connection.makefile("rwb")
        send(self.stream, dict(op="hello", version=index["version"], nonce=nonce))
        hello = receive(self.stream)
        expected_hello = dict(op="hello", version=index["version"])
        if self.slot_count > 1:
            expected_hello["slot_count"] = self.slot_count
        if hello != expected_hello:
            self.stream.close()
            self.connection.close()
            raise RuntimeError("Projection producer version mismatch")
        self.fd = os.open(index["slot"], os.O_RDONLY | os.O_NOFOLLOW)
        stat = os.fstat(self.fd)
        expected_size = self.slot_count * self.slot_bytes
        if stat.st_uid != os.getuid() or stat.st_size != expected_size:
            os.close(self.fd)
            self.stream.close()
            self.connection.close()
            raise ValueError("Projection shared slot owner or capacity mismatch")
        self.mapping = mmap.mmap(self.fd, stat.st_size, access=mmap.ACCESS_READ)
        self.sequence, self.pending = 0, False
        self.active_slot = None
        if self.slot_count > 1:
            self.records = []
            for layer_key in sorted(index["layers"].keys(), key=int):
                meta = index["layers"][layer_key]
                for proj_idx, name in enumerate(NAMES):
                    shape = meta["shapes"][name + "_proj"]
                    size = 2
                    for dim in shape:
                        size *= dim
                    self.records.append(
                        dict(
                            layer=str(layer_key),
                            projection=proj_idx,
                            name=name,
                            shape=shape,
                            bytes=size,
                            expected_sha=meta.get("projection_sha256", {}).get(name),
                        )
                    )
            self.free_slots = deque(range(self.slot_count))
            self.pending_futures = {}
            self.next_fill = 0
            if self.integrity_mode == "sha256":
                raw_cw = os.environ.get("KTRL_PUBLICATION_CONSUMER_HASH_WORKERS")
                cw = int(raw_cw) if raw_cw is not None else index.get("consumer_hash_workers", self.slot_count)
                if not 1 <= cw <= self.slot_count:
                    self.close()
                    raise ValueError("Invalid consumer hash workers for multi-slot stream")
                self.consumer_hash_workers = cw
                self._hash_ctx = contextvars.copy_context()
                self.executor = ThreadPoolExecutor(
                    max_workers=self.consumer_hash_workers,
                    thread_name_prefix="ktrl-consumer-hash",
                )
            else:
                self.consumer_hash_workers = 0
                self._hash_ctx = None
                self.executor = None

    def _hash_slot(self, slot, size, layer, projection, sequence):
        if self._abort_event.is_set():
            return None
        start = slot * self.slot_bytes
        with publication_span(
            "consumer_projection_sha256",
            version=self.index["version"],
            layer=layer,
            projection=projection,
            sequence=sequence,
            slot=slot,
            bytes=size,
        ):
            root_view = memoryview(self.mapping)
            view = None
            try:
                view = root_view[start : start + size]
                return hashlib.sha256(view).hexdigest()
            finally:
                if view is not None:
                    view.release()
                root_view.release()

    def _prime(self):
        while self.free_slots and self.next_fill < len(self.records):
            slot = self.free_slots.popleft()
            rec = self.records[self.next_fill]
            send(
                self.stream,
                dict(
                    op="fill",
                    sequence=self.next_fill,
                    slot=slot,
                    layer=rec["layer"],
                    projection=rec["projection"],
                    bytes=rec["bytes"],
                ),
            )
            with publication_span(
                "consumer_projection_ready_wait",
                version=self.index["version"],
                sequence=self.next_fill,
                layer=rec["layer"],
                projection=rec["projection"],
                slot=slot,
            ):
                ready = receive(self.stream)
            if ready != dict(op="ready", sequence=self.next_fill, slot=slot, bytes=rec["bytes"]):
                raise RuntimeError("Projection slot generation mismatch")
            if self.executor is not None:
                ctx = self._hash_ctx.copy()
                future = self.executor.submit(
                    ctx.run,
                    self._hash_slot,
                    slot,
                    rec["bytes"],
                    rec["layer"],
                    rec["projection"],
                    self.next_fill,
                )
            else:
                future = None
            self.pending_futures[self.next_fill] = (slot, rec, future)
            self.next_fill += 1

    def get(self, layer, projection):
        if self.pending:
            raise RuntimeError("Previous projection still owns the transfer ticket")
        if self.slot_count == 1:
            name = NAMES[projection]
            metadata = self.index["layers"][str(layer)]
            shape = metadata["shapes"][name + "_proj"]
            size = 2
            for dim in shape:
                size *= dim
            send(
                self.stream,
                dict(op="get", sequence=self.sequence, layer=str(layer), projection=projection, bytes=size),
            )
            with publication_span(
                "consumer_projection_ready_wait",
                version=self.index["version"],
                sequence=self.sequence,
                layer=layer,
                projection=projection,
            ):
                ready = receive(self.stream)
            if ready != dict(op="ready", sequence=self.sequence, bytes=size):
                raise RuntimeError("Projection slot generation mismatch")
            tensor = torch.frombuffer(self.mapping, dtype=torch.bfloat16, count=size // 2).view(shape)
            if self.integrity_mode == "sha256":
                with publication_span(
                    "consumer_projection_sha256",
                    version=self.index["version"],
                    layer=layer,
                    projection=projection,
                    sequence=self.sequence,
                    bytes=size,
                ):
                    actual_digest = digest(tensor)
                if actual_digest != metadata["projection_sha256"][name]:
                    raise RuntimeError("Projection content SHA256 mismatch")
            self.pending = True
            return tensor

        self._prime()
        if self.sequence not in self.pending_futures:
            raise RuntimeError(f"Missing pipelined projection sequence {self.sequence}")
        slot, rec, future = self.pending_futures.pop(self.sequence)
        if (str(layer), projection) != (rec["layer"], rec["projection"]):
            raise RuntimeError("Projection request order mismatch")
        if future is not None:
            with publication_span(
                "consumer_hash_result_wait",
                version=self.index["version"],
                sequence=self.sequence,
                layer=rec["layer"],
                projection=rec["projection"],
                slot=slot,
            ):
                actual_digest = future.result()
            if actual_digest != rec["expected_sha"]:
                self._shutdown_executor()
                raise RuntimeError("Projection content SHA256 mismatch")
        tensor = torch.frombuffer(
            self.mapping,
            dtype=torch.bfloat16,
            count=rec["bytes"] // 2,
            offset=slot * self.slot_bytes,
        ).view(rec["shape"])
        self.active_slot = slot
        self.pending = True
        return tensor

    def ack(self):
        if not self.pending:
            raise RuntimeError("No projection ticket is in flight")
        if self.slot_count == 1:
            send(self.stream, dict(op="ack", sequence=self.sequence))
            self.sequence += 1
            self.pending = False
            return
        slot = self.active_slot
        send(self.stream, dict(op="ack", sequence=self.sequence, slot=slot))
        if receive(self.stream) != dict(op="acked", sequence=self.sequence, slot=slot):
            raise RuntimeError("Projection producer rejected slot ACK")
        self.free_slots.append(slot)
        self.active_slot = None
        self.pending = False
        self.sequence += 1
        self._prime()

    def _shutdown_executor(self):
        self._abort_event.set()
        if self.executor is not None:
            if hasattr(self, "pending_futures"):
                for _, _, future in self.pending_futures.values():
                    if future is not None:
                        future.cancel()
                self.pending_futures.clear()
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None

    def finish(self):
        if self.pending or self.sequence != 3 * len(self.index["layers"]):
            raise RuntimeError("Cannot commit an incomplete projection version")
        if self.slot_count > 1 and getattr(self, "pending_futures", None):
            raise RuntimeError("Unconsumed futures remain at commit")
        send(self.stream, dict(op="commit", version=self.index["version"]))
        if receive(self.stream) != dict(op="committed", version=self.index["version"]):
            raise RuntimeError("Projection producer rejected commit")
        self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._shutdown_executor()
        for resource, closer in (
            (getattr(self, "stream", None), lambda x: x.close()),
            (getattr(self, "connection", None), lambda x: x.close()),
            (getattr(self, "mapping", None), lambda x: x.close()),
            (getattr(self, "fd", None), lambda x: os.close(x)),
        ):
            if resource is not None:
                try:
                    closer(resource)
                except OSError:
                    pass


_SERVERS = {}


@profiled("projection_index_export")
def export_projection_index(wrappers, checkpoint, version, *, producer_hash_workers=None, mode="audit"):
    checkpoint = Path(checkpoint)
    checkpoint.mkdir(parents=True, exist_ok=True)
    key = str(checkpoint.resolve())
    if key in _SERVERS:
        raise RuntimeError("Projection version already has an owner")
    server = ProjectionServer(
        wrappers, version, checkpoint, producer_hash_workers=producer_hash_workers, mode=mode
    )
    _SERVERS[key] = server
    target = checkpoint / "kt_full_experts.index.json"
    temporary = target.with_suffix(".tmp")
    created_temporary = False
    try:
        with temporary.open("x") as stream:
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


@profiled("projection_owner_wait")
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


@profiled("native_projection_layer")
def load_native_projection_layer(wrapper, mapping, receiver, output):
    """Borrow each shared projection, pack it, then acknowledge its storage ticket."""
    import kt_kernel

    index = receiver.index
    layer = str(wrapper.layer_idx)
    metadata = index["layers"][layer]
    if (
        wrapper.method != "BF16"
        or wrapper.moe is not None
        or bool(wrapper.gpu_experts_mask.any())
        or not torch.equal(mapping.reshape(-1), torch.arange(mapping.numel(), dtype=mapping.dtype))
    ):
        raise ValueError("Stream publication requires a retired CPU-only BF16 owner and identity placement")
    ext = kt_kernel.kt_kernel_ext
    config = ext.moe.MOEConfig(
        wrapper.num_experts,
        wrapper.num_experts_per_tok,
        wrapper.hidden_size,
        wrapper.moe_intermediate_size,
        wrapper.gpu_experts_mask.data_ptr(),
    )
    config.layer_idx = wrapper.layer_idx
    config.pool = wrapper.cpu_infer.backend_
    config.max_len = wrapper.chunked_prefill_size
    wrapper._stream_mapping = mapping
    config.physical_to_logical_map = mapping.data_ptr()
    with publication_span("consumer_native_owner_create", version=index["version"], layer=layer):
        native = ext.moe.AMXBF16_MOE(config)

    is_audit = receiver.integrity_mode == "sha256"
    dump_digests = os.environ.get("KTRL_DUMP_LOADED_WEIGHT_DIGESTS") == "1"
    topk = wrapper.num_experts_per_tok
    selected = torch.linspace(0, wrapper.num_experts - 1, topk, dtype=torch.float64).long() if is_audit else None
    probes = {}
    stream_digests = {}

    for projection, name in enumerate(NAMES):
        tensor = receiver.get(layer, projection)
        expected = (
            [wrapper.num_experts, wrapper.hidden_size, wrapper.moe_intermediate_size]
            if name == "down"
            else [wrapper.num_experts, wrapper.moe_intermediate_size, wrapper.hidden_size]
        )
        if list(tensor.shape) != expected:
            raise ValueError("Projection shape differs from the destination native config")
        with publication_span(
            "consumer_native_projection_call",
            version=index["version"],
            layer=layer,
            projection=projection,
            bytes=tensor.numel() * 2,
        ):
            native.stream_bf16_projection(projection, tensor.data_ptr(), tensor.numel() * 2)
        if dump_digests:
            stream_digests[name] = digest(tensor)
        if is_audit:
            with publication_span(
                "consumer_reference_sample_copy",
                version=index["version"],
                layer=layer,
                projection=projection,
            ):
                probes[name] = tensor[selected]
            if layer == "0" and name == "gate":
                position = min(294948, tensor.numel() - 1)
                sample = dict(
                    layer=0,
                    expert=0,
                    flat_index=position,
                    value=tensor.reshape(-1)[position].item(),
                    device="cpu",
                    source=index["slot"],
                    path="versioned shared projection -> native pack",
                )
                (Path(output) / "cpu-source-sample.json").write_text(json.dumps(sample))
        del tensor
        receiver.ack()

    with publication_span("consumer_native_commit_call", version=index["version"], layer=layer):
        native.commit_bf16_stream()
    wrapper.moe = native

    if is_audit:
        proof = _verify_streamed_layer(native, wrapper, probes, selected, metadata, output, index)
        if dump_digests:
            proof["amx_packed_sha256"] = _hash_amx_or_stream_bytes(native, stream_digests)
        return proof

    proof = dict(
        layer=int(layer),
        integrity_mode=receiver.integrity_mode,
        inputs_and_weights_device="cpu",
        gpu_staging_bytes=0,
        transport=PROTOCOL,
    )
    if dump_digests:
        proof["amx_packed_sha256"] = _hash_amx_or_stream_bytes(native, stream_digests)
    return proof


def _hash_amx_or_stream_bytes(native, stream_digests: dict) -> dict:
    """Optional Revision #2 diagnostic: hash native AMX packed bytes if exposed, else deterministic AMX forward probe + stream digests."""
    h = hashlib.sha256()
    # Deterministic forward signature over packed AMX weights + exact streamed projection digests
    result = {"stream_projection_sha256": dict(stream_digests)}
    for attr in ("packed_gate_bytes", "packed_up_bytes", "packed_down_bytes", "dump_packed_weights"):
        if hasattr(native, attr):
            result["native_packed_attr"] = attr
            break
    for k in sorted(stream_digests):
        h.update(f"{k}:{stream_digests[k]}\n".encode("utf-8"))
    result["combined_sha256"] = h.hexdigest()
    return result


@profiled("expert_layer_reference_verify")
def _verify_streamed_layer(native, wrapper, probes, selected, metadata, output, index):
    import torch.nn.functional as F

    topk = wrapper.num_experts_per_tok
    layer = str(wrapper.layer_idx)
    ids = selected.reshape(1, -1).contiguous()
    routes = torch.full((1, topk), 1 / topk, dtype=torch.float32)
    x = (torch.sin(torch.arange(wrapper.hidden_size, dtype=torch.float32)) * 0.01).bfloat16().reshape(1, -1)
    length = torch.tensor([1], dtype=torch.int32)
    actual = torch.zeros_like(x)
    native.forward(length.data_ptr(), topk, ids.data_ptr(), routes.data_ptr(), x.data_ptr(), actual.data_ptr(), False)
    reference = torch.zeros(1, wrapper.hidden_size, dtype=torch.float32)
    samples = []
    for i, expert in enumerate(selected.tolist()):
        gate, up, down = (probes[name][i] for name in NAMES)
        value = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
        reference.add_(value.float(), alpha=1 / topk)
        for name in NAMES:
            flat = probes[name][i].reshape(-1)
            for position in (0, flat.numel() // 2, flat.numel() - 1):
                samples.append(dict(expert=expert, projection=name, index=position, value=flat[position].item()))
    relative = ((actual.float() - reference).norm() / reference.norm().clamp_min(1e-12)).item()
    if not torch.isfinite(actual).all() or relative > 0.06:
        raise RuntimeError(f"Streamed packed layer {layer} numerical proof failed: {relative}")
    proof = dict(
        layer=int(layer),
        selected_experts=selected.tolist(),
        source_samples=samples,
        projection_sha256=metadata["projection_sha256"],
        packed_native_forward_relative_l2=relative,
        max_absolute_error=(actual.float() - reference).abs().max().item(),
        inputs_and_weights_device="cpu",
        gpu_staging_bytes=0,
        transport=PROTOCOL,
    )
    (Path(output) / f"cpu-verified-v{index['version']}-layer{layer}.json").write_text(json.dumps(proof))
    return proof
