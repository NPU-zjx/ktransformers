"""Choose localhost service ports outside Linux's automatic allocation range."""
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import secrets
import socket

def candidate_ports(ephemeral):
    low, high = ephemeral
    count = 65536 - 1024
    offset = secrets.randbelow(count)
    for index in range(count):
        port = 1024 + (offset + index) % count
        if not low <= port <= high:
            yield port

@contextmanager
def reserve_service_port(folder):
    """Keep a per-user advisory lock until the serving process has exited.

    The child binds its own socket, so this is a cooperative reservation.
    Excluding the ephemeral range prevents ordinary connect/bind(0) calls
    from claiming the selected HTTP port during model initialization.
    """
    import fcntl
    ephemeral = tuple(map(int, Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split()))
    if len(ephemeral) != 2 or not 1024 <= ephemeral[0] <= ephemeral[1] <= 65535:
        raise RuntimeError('Invalid kernel ephemeral port range')
    locks = Path('/tmp') / ('ktrl-service-ports-' + str(os.getuid()))
    locks.mkdir(mode=0o700, exist_ok=True)
    if locks.is_symlink() or locks.stat().st_uid != os.getuid() or locks.stat().st_mode & 0o077:
        raise RuntimeError('Unsafe KTRL port lock directory')
    for port in candidate_ports(ephemeral):
        fd = os.open(locks / (str(port) + '.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                with socket.socket() as probe:
                    probe.bind(('127.0.0.1', port))
            except OSError as exc:
                if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                    continue
                raise
            (Path(folder)/'port-reservation.json').write_text(json.dumps(
                dict(port=port,ephemeral_range=ephemeral,lock=str(locks/(str(port)+'.lock')),pid=os.getpid())
            ), encoding='utf-8')
            yield port
            return
        finally:
            os.close(fd)
    raise RuntimeError('No unused localhost port outside the ephemeral range')
