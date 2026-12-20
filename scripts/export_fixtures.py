"""Export the recorded native scores and a byte-checked synthetic request stream."""
import csv, hashlib, json, struct
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def report(name):
    return json.loads((ROOT / 'reports' / (name + '.json')).read_text())

def main():
    cases = report('coverage-fixture')
    fp, quant = [report(f'coverage-coverage-{b}.bin')['rows'] for b in ('fp32','int8')]
    rng = np.random.RandomState(16491)
    def draw(shape, limit):
        return rng.randint(0, 2**32, shape, dtype=np.uint32) % limit
    def rand(shape):
        return draw(shape, 2**24).astype('<f4') * np.float32(2**-24)
    data = bytearray()
    rows = []
    for i, (case, f, q) in enumerate(zip(cases['cases'], fp, quant, strict=True)):
        n, a = case['units'], case['action']
        assert f['action'] == q['action'] == a and f['step'] == q['step'] == i
        action = [a[k] for k in ('kind','argument','position','unit')]
        rows.append([i,len(data),n,*action,f['native_win'],f['native_log_prob'],q['native_win'],q['native_log_prob']])
        data.extend(struct.pack('<iiiIqqqq',n,128,128,1,*action))
        cat = np.stack([draw(n,m) for m in (228,3,189,20,229,108)],axis=1)
        cont = rand((n,109)) * np.float32(.1)
        cont[:,:2] = rand((n,2))
        cont[:,30] = 1
        cont[:2,:2] = .01
        masks = [np.ones(k,'u1') for k in (n,n,20,233)]
        for mask, stride in zip(masks,(3,4,3)):
            mask[::stride] = 0
            mask[0] = 1
        masks[2][0] = 0
        masks[2][a['kind']] = 1
        arrays = [cat.astype('<i8'),cont,*masks,rand(292)*np.float32(.1),
                  draw((128,128),65536).astype('<u2'),draw((128,128),256).astype('u1'),draw(4,20).astype('<i8')]
        for array in arrays:
            data.extend(array.tobytes())
    digest = hashlib.sha256(data).hexdigest()
    if digest != cases['input_sha256']:
        raise ValueError(digest)
    out = ROOT / 'fixtures'
    out.mkdir(exist_ok=True)
    (out/'requests.bin').write_bytes(data)
    with (out/'expected.csv').open('w',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow('step offset units kind argument position unit fp32_win fp32_log_prob int8_win int8_log_prob'.split())
        writer.writerows(rows)
    hello = json.loads((ROOT/'references/v2-launch-handshake.json').read_text())
    for backend in ('fp32','int8'):
        source = report(f'coverage-coverage-{backend}.bin')
        response = bytearray.fromhex(hello['handshake_hex'])
        response[72:136] = source['engine'].encode().ljust(64,b'\0')
        for row in source['rows']:
            a = row['action']
            response.extend(struct.pack('<qqqqff',a['kind'],a['argument'],a['position'],a['unit'],
                                        row['native_win'],row['native_log_prob']))
        if hashlib.sha256(response).hexdigest() != source['native_sha256']:
            raise ValueError(backend)
        (out/f'{backend}.bin').write_bytes(response)
    print(len(data),digest)

if __name__ == '__main__':
    main()
