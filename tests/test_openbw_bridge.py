"""Tests for the OpenBW BWAPI module builder and loopback inference server."""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading

import pytest
import torch

from pluto_torch.model import Action, PolicyOutput, RecurrentState, synthetic_observation
from pluto_torch.protocol import encode_request

ROOT = Path(__file__).resolve().parents[1]
OPENBW = ROOT / 'openbw'


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_openbw_build_inventory_and_help():
    builder = _load('openbw_build', OPENBW / 'build.py')
    snap = builder.source_snapshot()
    assert snap['format'] == 'pluto-openbw-controller-source-v1'
    assert all((OPENBW / 'controller' / name).is_file() for name in builder.CORE_SOURCES)
    assert (OPENBW / 'module.cpp').is_file()
    result = subprocess.run(
        [sys.executable, '-S', str(OPENBW / 'build.py'), '--help'],
        capture_output=True, text=True, check=True,
    )
    assert '--bwapi-lib-dir' in result.stdout
    assert '--openbw-terrain-cache' in result.stdout


class _FakeState:
    def __init__(self, step: int = 0):
        self.step = step

    def detach(self):
        return _FakeState(self.step)


class _FakeModel:
    def __init__(self):
        self.calls = 0

    def initial_state(self):
        return _FakeState(0)

    def __call__(self, observation, state, forced=None, greedy=False):
        self.calls += 1
        action = forced if forced is not None else Action(kind=7, argument=0, position=-1, unit=0)
        return PolicyOutput(
            action=action,
            log_prob=torch.tensor(-1.25),
            entropy=torch.tensor(0.5),
            win=torch.tensor(0.25),
            state=_FakeState(state.step + 1),
            logits={},
        )


def _with_msk1(raw: bytes, *, n: int, flags: int, records: int = 1) -> bytes:
    # Patch header flags (offset 12) and append an MSK1 footer matching openbw/controller.
    patched = bytearray(raw)
    struct.pack_into('<I', patched, 12, flags)
    footer = bytearray(b'MSK1' + bytes([128, 128, records, 0]))
    for idx in range(records):
        footer.append(42 + idx)
        footer.extend(b'\x01' + b'\x00' * 2047)
    if flags & 4:
        footer.extend(b'\x01' + b'\x00' * (n - 1))
    if flags & 8:
        footer.extend(b'\x01' + b'\x00' * (n - 1))
    return bytes(patched) + bytes(footer)


@pytest.mark.parametrize('flags', [0, 2, 6, 14, 30])
def test_serve_connection_roundtrip(flags):
    serve = _load('openbw_serve', OPENBW / 'serve.py')
    header = {
        'label': 'v2.0 md09b_1331000',
        'frames_per_step': 6,
        'source_weight_version': 1331000,
        'model_config': {'max_units': 768},
        'bo_arms': {'format': 1, 'truncate_bit': 28, 'Z': [], 'T': [], 'P': []},
    }
    hello = serve.build_handshake(header)
    token = 'a' * 64
    model = _FakeModel()
    session = serve.PlutoSession(model, device=torch.device('cpu'), seed=0)
    trace = io.StringIO()

    s_server, s_client = socket.socketpair()
    summary_box = {}

    def run_server():
        try:
            with s_server:
                summary_box['result'] = serve.serve_connection(
                    s_server, session, hello, token=token, trace=trace,
                )
        except Exception as exc:
            summary_box['error'] = exc

    worker = threading.Thread(target=run_server)
    worker.start()
    try:
        with s_client:
            s_client.sendall(b'PTB1' + token.encode('ascii'))
            received_hello = serve.receive_exact(s_client, len(hello))
            assert received_hello == hello
            assert received_hello[:4] == b'PLO1'

            n = 4
            raw = encode_request(synthetic_observation(n))
            payload = _with_msk1(raw, n=n, flags=flags, records=2) if (flags & 2) else raw
            s_client.sendall(payload)
            reply = serve.receive_exact(s_client, 40)
            kind, arg, pos, unit, win, lp = struct.unpack('<qqqqff', reply)
            assert (kind, arg, pos, unit) == (7, 0, -1, 0)
            assert win == pytest.approx(0.25)
            assert lp == pytest.approx(-1.25)
    finally:
        worker.join(timeout=5)

    assert 'error' not in summary_box, summary_box.get('error')
    assert summary_box['result']['steps'] == 1
    assert model.calls == 1
    assert '"step": 1' in trace.getvalue()


def test_serve_connection_rejects_bad_token():
    serve = _load('openbw_serve', OPENBW / 'serve.py')
    hello = serve.build_handshake({
        'label': 'v2.0',
        'frames_per_step': 6,
        'source_weight_version': 1,
        'model_config': {'max_units': 768},
    })
    session = serve.PlutoSession(_FakeModel(), device=torch.device('cpu'), seed=0)
    s_server, s_client = socket.socketpair()
    with s_server, s_client:
        s_client.sendall(b'PTB1' + b'b' * 64)
        with pytest.raises(PermissionError):
            serve.serve_connection(s_server, session, hello, token='a' * 64)


def test_serve_native_connection_strips_msk1_and_sets_bwrl_shm():
    serve = _load('openbw_serve', OPENBW / 'serve.py')
    helper_code = (
        'import os, struct, sys\n'
        'assert os.environ.get("BWRL_SHM") == "0"\n'
        'arms = b"tr 28\\n"\n'
        'hello = struct.pack("<4sIIIq48s64sII", b"PLO1", 4, 6, 768, 1331000, b"v2.0", b"native-test", len(arms), 0)\n'
        'sys.stdout.buffer.write(hello + arms)\n'
        'sys.stdout.buffer.flush()\n'
        'while True:\n'
        '    head = sys.stdin.buffer.read(48)\n'
        '    if not head: break\n'
        '    n, w, h, flags, *_ = struct.unpack("<iiiIqqqq", head)\n'
        '    assert (w, h, flags) == (128, 128, 0)\n'
        '    body = sys.stdin.buffer.read(486 * n + 50605)\n'
        '    assert len(body) == 486 * n + 50605\n'
        '    sys.stdout.buffer.write(struct.pack("<qqqqff", 7, 0, -1, 0, 0.5, -2.0))\n'
        '    sys.stdout.buffer.flush()\n'
    )
    token = 'c' * 64
    trace = io.StringIO()
    s_server, s_client = socket.socketpair()
    summary_box = {}

    def run_server():
        try:
            with s_server:
                summary_box['result'] = serve.serve_native_connection(
                    s_server, [sys.executable, '-u', '-c', helper_code], token=token, trace=trace,
                )
        except Exception as exc:
            summary_box['error'] = exc

    worker = threading.Thread(target=run_server)
    worker.start()
    try:
        with s_client:
            s_client.sendall(b'PTB1' + token.encode('ascii'))
            fixed = serve.receive_exact(s_client, 144)
            assert fixed[:4] == b'PLO1'
            arms_len, = struct.unpack_from('<I', fixed, 136)
            arms = serve.receive_exact(s_client, arms_len)
            assert arms == b'tr 28\n'

            n = 4
            raw = encode_request(synthetic_observation(n))
            for flags in (2, 14, 30):
                s_client.sendall(_with_msk1(raw, n=n, flags=flags, records=1))
                reply = serve.receive_exact(s_client, 40)
                kind, arg, pos, unit, win, lp = struct.unpack('<qqqqff', reply)
                assert (kind, arg, pos, unit) == (7, 0, -1, 0)
                assert win == pytest.approx(0.5)
                assert lp == pytest.approx(-2.0)
    finally:
        worker.join(timeout=5)

    assert 'error' not in summary_box, summary_box.get('error')
    assert summary_box['result']['steps'] == 3
    assert '"step": 3' in trace.getvalue()
