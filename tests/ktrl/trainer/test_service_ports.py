"""Linux socket and subprocess tests, independent of CUDA and model loading."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

MODULE=Path(__file__).resolve().parents[3]/'ktrl/trainer/service_ports.py'
spec=importlib.util.spec_from_file_location('service_ports', MODULE)
ports=importlib.util.module_from_spec(spec);spec.loader.exec_module(ports)
@unittest.skipUnless(sys.platform=='linux', 'Linux service port reservation')
class PortsTest(unittest.TestCase):
    def test_candidates(self):
        c=list(ports.candidate_ports((32768,60999)))
        self.assertEqual(len(c),65536-1024-(60999-32768+1))
        self.assertEqual(len(c),len(set(c)))
        self.assertTrue(all(1024<=p<=65535 and not 32768<=p<=60999 for p in c))
    def test_busy_socket_is_skipped(self):
        ephemeral=tuple(map(int,Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split()))
        with tempfile.TemporaryDirectory() as d, socket.socket() as busy:
            for port in ports.candidate_ports(ephemeral):
                try:busy.bind(('127.0.0.1',port));break
                except OSError:continue
            with patch.object(ports,'candidate_ports',return_value=iter([port,*[p for p in ports.candidate_ports(ephemeral) if p!=port]])):
                with ports.reserve_service_port(Path(d)) as selected:self.assertNotEqual(selected,port)
    def test_concurrent_process_lock_and_release(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            with ports.reserve_service_port(folder) as selected:
                code="""import importlib.util,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('p',sys.argv[1]);p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
p.candidate_ports=lambda _:iter([int(sys.argv[2])])
try:
 with p.reserve_service_port(Path(sys.argv[3])):raise SystemExit(9)
except RuntimeError:raise SystemExit(0)
"""
                r=subprocess.run([sys.executable,'-B','-c',code,str(MODULE),str(selected),str(folder)],timeout=8)
                self.assertEqual(r.returncode,0)
                with socket.socket() as parent:
                    parent.bind(('127.0.0.1',selected));parent.listen()
                    self.assertEqual(parent.getsockname()[1],selected)
            with patch.object(ports,'candidate_ports',return_value=iter([selected])):
                with ports.reserve_service_port(folder) as reused:self.assertEqual(reused,selected)
    def test_exception_releases_lock(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                with ports.reserve_service_port(Path(d)) as selected:raise ValueError('startup failed')
            with patch.object(ports,'candidate_ports',return_value=iter([selected])):
                with ports.reserve_service_port(Path(d)) as retry:self.assertEqual(retry,selected)
if __name__=='__main__':unittest.main()
