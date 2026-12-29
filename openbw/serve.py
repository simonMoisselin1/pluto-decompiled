"""Loopback TCP inference server for the OpenBW Pluto BWAPI::AIModule.

Speaks the PTB1 + PLO1 v4 wire protocol (including the controller's MSK1
spatial/target mask footer) using the reconstructed PyTorch PlutoModel.
"""
from __future__ import annotations

import argparse
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import socket
import struct
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pluto_torch.model import Action, Observation, PlutoModel  # noqa: E402

AUTH_MAGIC = b'PTB1'
HEADER = struct.Struct('<iiiIqqqq')
RESPONSE = struct.Struct('<qqqqff')
MAX_UNITS = 768
BASE_FIXED_BYTES = 20 + 233 + 292 * 4 + 128 * 128 * 2 + 128 * 128 + 32  # 50605
VALID_FLAGS = frozenset((0, 1, 2, 6, 14, 30))


def receive_exact(stream: socket.socket, size: int, *, allow_eof: bool = False) -> bytes | None:
    result = bytearray()
    while len(result) < size:
        block = stream.recv(size - len(result))
        if not block:
            if allow_eof and not result:
                return None
            raise EOFError(f'truncated record: {len(result)}/{size}')
        result.extend(block)
    return bytes(result)


def opening_text(header: dict) -> bytes:
    table = header.get('bo_arms')
    if not table:
        return b''
    if table.get('format') != 1:
        raise ValueError('unsupported opening table format')
    lines = [f"tr {table['truncate_bit']}"]
    for race in ('Z', 'T', 'P'):
        for arm in table.get(race, ()):
            priors = [struct.unpack('<f', struct.pack('<f', p))[0] for p in arm['p_vs']]
            mask = int(arm['mask'], 0) if isinstance(arm['mask'], str) else arm['mask']
            lines.append(
                f"{race} {mask:08x} "
                + ' '.join(format(p, '.9g') for p in priors)
                + ' '
                + arm['label']
            )
    return ('\n'.join(lines) + '\n').encode('ascii')


def build_handshake(header: dict) -> bytes:
    arms = opening_text(header)
    label = header['label'].encode('ascii')
    if len(label) > 47 or header['model_config']['max_units'] != MAX_UNITS:
        raise ValueError('unsupported release metadata')
    return (
        struct.pack(
            '<4sIIIq48s64sII',
            b'PLO1',
            4,
            header['frames_per_step'],
            MAX_UNITS,
            header['source_weight_version'],
            label,
            b'PyTorch FP32 OpenBW bridge v1',
            len(arms),
            0,
        )
        + arms
    )


def decode_base_observation(header_bytes: bytes, body_bytes: bytes) -> tuple[Observation, Action | None]:
    n, width, height, flags, fk, fa, fp, fu = HEADER.unpack(header_bytes)
    if not 1 <= n <= MAX_UNITS or width != 128 or height != 128 or flags not in VALID_FLAGS:
        raise ValueError(f'invalid request header: n={n} w={width} h={height} flags={flags}')
    expected = 486 * n + BASE_FIXED_BYTES
    if len(body_bytes) != expected:
        raise ValueError(f'request body length mismatch: {len(body_bytes)} != {expected}')

    schema = (
        ('categorical', '<i8', (n, 6)),
        ('continuous', '<f4', (n, 109)),
        ('unit_mask_a', 'u1', (n,)),
        ('unit_mask_b', 'u1', (n,)),
        ('action_mask', 'u1', (20,)),
        ('arg_mask', 'u1', (233,)),
        ('globals', '<f4', (292,)),
        ('map_bits', '<u2', (128, 128)),
        ('map_static', 'u1', (128, 128)),
        ('history', '<i8', (4,)),
    )
    offset = 0
    values = {}
    for name, dtype, shape in schema:
        count = math.prod(shape)
        array = np.frombuffer(body_bytes, dtype=dtype, count=count, offset=offset).reshape(shape).copy()
        offset += array.nbytes
        if array.dtype.kind == 'f' and not np.isfinite(array).all():
            raise ValueError(f'nonfinite {name}')
        value = torch.from_numpy(array)
        if name in ('unit_mask_a', 'unit_mask_b', 'action_mask', 'arg_mask'):
            value = value.bool()
        elif name in ('map_bits', 'map_static'):
            value = value.long()
        values[name] = value

    forced = Action(fk, fa, fp, fu) if flags == 1 else None
    return Observation(**values), forced


def read_request(stream: socket.socket) -> tuple[Observation, Action | None, int] | None:
    head = receive_exact(stream, HEADER.size, allow_eof=True)
    if head is None:
        return None
    n, width, height, flags, *_ = HEADER.unpack(head)
    if not 1 <= n <= MAX_UNITS or width != 128 or height != 128 or flags not in VALID_FLAGS:
        raise ValueError(f'invalid request header: n={n} w={width} h={height} flags={flags}')

    body = receive_exact(stream, 486 * n + BASE_FIXED_BYTES)
    assert body is not None

    # Consume and validate the optional MSK1 spatial/target mask footer sent by openbw/controller.
    if flags & 2:
        ext = receive_exact(stream, 8)
        assert ext is not None
        map_w, map_h, records, reserved = ext[4], ext[5], ext[6], ext[7]
        if ext[:4] != b'MSK1' or not 1 <= map_w <= 128 or not 1 <= map_h <= 128 or records > 40 or reserved:
            raise ValueError('invalid MSK1 footer header')
        extra_bytes = 2049 * records + (n if (flags & 4) else 0) + (n if (flags & 8) else 0)
        if extra_bytes:
            receive_exact(stream, extra_bytes)

    observation, forced = decode_base_observation(head, body)
    return observation, forced, n


class PlutoSession:
    def __init__(self, model: PlutoModel, *, device: torch.device, seed: int, greedy: bool = False):
        self.model = model
        self.device = device
        self.greedy = greedy
        torch.manual_seed(seed)
        self.state = model.initial_state().detach()
        self.steps = 0

    def step(self, observation: Observation, forced: Action | None = None) -> tuple[bytes, dict]:
        with torch.inference_mode():
            result = self.model(
                observation.to(self.device),
                self.state,
                forced=forced,
                greedy=self.greedy,
            )
            win = float(result.win)
            log_prob = float(result.log_prob)
            if not math.isfinite(win) or not math.isfinite(log_prob):
                raise FloatingPointError('nonfinite Pluto response')
            action = result.action
            wire = RESPONSE.pack(action.kind, action.argument, action.position, action.unit, win, log_prob)
            self.state = result.state.detach()
            self.steps += 1
        meta = {
            'step': self.steps,
            'action': int(action.kind),
            'argument': int(action.argument),
            'position': int(action.position),
            'unit': int(action.unit),
            'win': win,
            'log_prob': log_prob,
        }
        return wire, meta


def serve_connection(
    connection: socket.socket,
    session: PlutoSession,
    hello: bytes,
    *,
    token: str,
    trace=None,
    max_steps: int = 14401,
) -> dict:
    if connection.family in (socket.AF_INET, socket.AF_INET6):
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    auth = receive_exact(connection, 68)
    assert auth is not None
    if auth[:4] != AUTH_MAGIC or not hmac.compare_digest(auth[4:], token.encode('ascii')):
        raise PermissionError('bridge authentication failed')
    connection.sendall(hello)

    started = time.monotonic()
    while True:
        item = read_request(connection)
        if item is None:
            break
        observation, forced, units = item
        if session.steps >= max_steps:
            raise RuntimeError(f'game request budget exceeded ({max_steps})')
        before = time.monotonic()
        response, meta = session.step(observation, forced=forced)
        duration = time.monotonic() - before
        connection.sendall(response)
        if trace is not None:
            meta['units'] = units
            meta['inference_seconds'] = duration
            trace.write(json.dumps(meta, allow_nan=False) + '\n')
            trace.flush()
    return {'steps': session.steps, 'elapsed_seconds': time.monotonic() - started}


def resolve_device(choice: str) -> torch.device:
    if choice != 'auto':
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='Path to released pluto_weights.bin')
    parser.add_argument('--host', default='127.0.0.1', help='Bind host (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=0, help='Bind port (0 = ephemeral free port)')
    parser.add_argument(
        '--token', default=os.environ.get('PLUTO_TORCH_TOKEN'),
        help='64-char hex auth token (default: PLUTO_TORCH_TOKEN env or random)',
    )
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda', 'mps'))
    parser.add_argument('--seed', type=int, default=0, help='Base RNG seed (incremented per game)')
    parser.add_argument('--greedy', action='store_true', help='Use greedy argmax instead of sampling')
    parser.add_argument('--once', action='store_true', help='Exit after serving one game')
    parser.add_argument('--max-steps', type=int, default=14401, help='Max decisions per game')
    parser.add_argument('--trace', type=Path, help='Optional JSONL trace output path')
    args = parser.parse_args(argv)

    token = args.token or secrets.token_hex(32)
    if len(token) != 64 or any(c not in '0123456789abcdefABCDEF' for c in token):
        parser.error('--token must be exactly 64 hex characters')

    device = resolve_device(args.device)
    print(f'[pluto-openbw] loading {args.weights} onto {device}...', file=sys.stderr, flush=True)
    model = PlutoModel.from_release(args.weights).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    hello = build_handshake(model.export_header)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        bound_host, bound_port = server.getsockname()
        print(
            f'[pluto-openbw] ready on {bound_host}:{bound_port} (model={model.label}, device={device})\n'
            f'export PLUTO_TORCH_HOST={bound_host}\n'
            f'export PLUTO_TORCH_PORT={bound_port}\n'
            f'export PLUTO_TORCH_TOKEN={token}',
            flush=True,
        )

        game_index = 0
        while True:
            conn, peer = server.accept()
            game_index += 1
            print(f'[pluto-openbw] game {game_index} connected from {peer[0]}:{peer[1]}', file=sys.stderr, flush=True)
            session = PlutoSession(model, device=device, seed=args.seed + game_index - 1, greedy=args.greedy)
            trace_handle = args.trace.open('a') if args.trace else None
            try:
                with conn:
                    summary = serve_connection(
                        conn, session, hello, token=token, trace=trace_handle, max_steps=args.max_steps,
                    )
                print(
                    f"[pluto-openbw] game {game_index} ended cleanly: "
                    f"{summary['steps']} decisions in {summary['elapsed_seconds']:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:
                print(f'[pluto-openbw] game {game_index} error: {exc}', file=sys.stderr, flush=True)
                if args.once:
                    raise
            finally:
                if trace_handle is not None:
                    trace_handle.close()
            if args.once:
                break


if __name__ == '__main__':
    main()
