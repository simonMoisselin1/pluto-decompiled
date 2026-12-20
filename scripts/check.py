"""Compare an engine's forced-action FP32 response stream with native scores."""
import csv
import math
from pathlib import Path
import struct
import sys

def check(path):
    data = Path(path).read_bytes()
    if len(data) < 144 or data[:8] != b'PLO1\x04\x00\x00\x00':
        raise ValueError('Expected a complete v4 handshake')
    start = 144 + struct.unpack_from('<I', data, 136)[0]
    with (Path(__file__).resolve().parents[1]/'fixtures/expected.csv').open() as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 37 or len(data) != start + 40 * len(rows):
        raise ValueError('Expected exactly 37 responses')
    errors = {'win': [], 'log_prob': []}
    for step, row in enumerate(rows):
        *action, win, lp = struct.unpack_from('<qqqqff', data, start + 40*step)
        if action != [int(row[k]) for k in ('kind','argument','position','unit')]:
            raise ValueError(f'Forced action mismatch at step {step}')
        for key, value in zip(errors, (win, lp)):
            if not math.isfinite(value):
                raise ValueError(f'Nonfinite {key} at step {step}')
            errors[key].append(abs(value - float(row['fp32_'+key])))
    passed = True
    for key, limit in [('win', 1e-4), ('log_prob', 1e-3)]:
        peak = max(errors[key])
        print(f'{key}: max absolute error {peak:.8g} at step {errors[key].index(peak)} (limit < {limit})')
        passed &= peak < limit
    return passed

if __name__ == '__main__':
    sys.exit(0 if check(sys.argv[1]) else 1)
