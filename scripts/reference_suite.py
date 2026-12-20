"""Generate or compare a deterministic all-action synthetic native fixture."""
from pathlib import Path
import argparse,sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from pluto_torch.model import PlutoModel
from pluto_torch.fixtures import reference_cases
from pluto_torch.protocol import encode_request,decode_output

ROOT=Path(__file__).resolve().parents[1]
FP32_TOLERANCE={'max_log_prob_error':1e-3,'max_win_error':1e-4}


def compare(path,*,root=ROOT,cases=None,model=None,quantized_activations=False,expected_backend=None):
    """Persist measured errors, then fail a requested/native fp32 regression."""
    path=Path(path);cases=reference_cases() if cases is None else cases
    native=decode_output(path.read_bytes())
    if len(native['responses'])!=len(cases):raise RuntimeError('incomplete native responses')
    if not cases:raise ValueError('nonempty comparison fixture required')
    if model is None:model=PlutoModel.from_release(root/'artifacts/v2.0/pluto/pluto_weights.bin')
    if quantized_activations:model.activation_quantization=True
    rows=[];state=None
    with torch.no_grad():
        for step,((obs,forced),ref) in enumerate(zip(cases,native['responses'])):
            output=model(obs,state,forced=forced);state=output.state
            for name in ('kind','argument','position','unit'):
                expected=getattr(forced,name)
                if name=='kind':name='action'
                if ref[name]!=expected:raise AssertionError((step,name,ref[name],expected))
            rows.append({'step':step,'action':vars(output.action),'units':len(obs.categorical),'log_prob':float(output.log_prob),'native_log_prob':ref['log_prob'],'lp_abs_error':abs(float(output.log_prob)-ref['log_prob']),'win':float(output.win),'native_win':ref['win'],'win_abs_error':abs(float(output.win)-ref['win'])})
            if step%8==0:print(step,'lp error',rows[-1]['lp_abs_error'],'win error',rows[-1]['win_abs_error'],flush=True)
    report={'synthetic_only':True,'native_file':path.name,'native_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'engine':native['engine'],'steps':len(rows),'all_action_types':sorted({r['action']['kind'] for r in rows}),'max_log_prob_error':max(r['lp_abs_error'] for r in rows),'max_win_error':max(r['win_abs_error'] for r in rows),'manifest':model.manifest(),'rows':rows}
    is_fp32=native['engine'].startswith('pk')
    report['fp32_tolerance']=FP32_TOLERANCE.copy()
    report['fp32_numeric_agreement_passed']=bool(is_fp32 and all(report[k]<limit for k,limit in FP32_TOLERANCE.items()))
    # Int8 is deliberately a measurement of the known deployment gap, never a
    # passing fp32 test. The explicit backend option also detects the wrong engine.
    report['expected_backend']=expected_backend
    report['fp32_regression_gate_applied']=is_fp32 or expected_backend=='fp32'
    report_path=root/'reports'/('coverage-'+path.name+('-qa' if model.activation_quantization else '')+'.json')
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    print('Max logprob error:',report['max_log_prob_error'],'max win error:',report['max_win_error'])
    if expected_backend=='int8' and not native['engine'].startswith('int8'):
        raise RuntimeError('expected shipped int8 engine; comparison report retained')
    if not is_fp32 and not native['engine'].startswith('int8'):
        raise RuntimeError('unsupported native engine; comparison report retained')
    if report['fp32_regression_gate_applied'] and not report['fp32_numeric_agreement_passed']:
        raise RuntimeError('fp32 numerical agreement failed; comparison report retained')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',help='generate or native response filename inside artifacts/')
    parser.add_argument('--quantized-activations',action='store_true')
    parser.add_argument('--backend',choices=['fp32','int8'],help='require the intended native backend')
    args=parser.parse_args(argv);torch.set_num_threads(4)
    if args.operation=='generate':
        cases=reference_cases();wire=b''.join(encode_request(o,a) for o,a in cases)
        (ROOT/'artifacts/coverage-requests.bin').write_bytes(wire)
        (ROOT/'reports/coverage-fixture.json').write_text(json.dumps({'synthetic_only':True,'steps':len(cases),'input_sha256':hashlib.sha256(wire).hexdigest(),'cases':[{'units':len(o.categorical),'action':vars(a)} for o,a in cases]},indent=2))
        print('Generated',len(cases),'cases; all20 actions and varied unit counts.')
    else:compare(ROOT/'artifacts'/args.operation,quantized_activations=args.quantized_activations,expected_backend=args.backend)


if __name__=='__main__':main()
