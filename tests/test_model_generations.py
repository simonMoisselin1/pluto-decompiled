"""CoG/v2 boundaries must not invent deployment features or mix releases."""
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from pluto_torch.checkpoint import load_model, load_official_binary
from pluto_torch.model import validate_generation_header


def header(generation):
    old=generation=='cog2026-2578600'
    norms=[{'name':f'gru.{q}_norm_{a}.weight','shape':[64]} for q in ('q','k') for a in ('s','u','slow')]
    tensors=[{'name':'global_proj.0.weight','shape':[768,292 if old else 303]}]
    tensors += [{'name':f'fixture.{i}','shape':[1]} for i in range(268)]
    if not old:tensors+=norms
    return {'label':'md07x02_cog2026_2578600_int8mv' if old else 'v2.0 md09b_1331000',
        'model_config':{'gru_n_heads':8 if old else 16,'gru_d_attn':512 if old else 1024,
                        'slow_cache_size':128 if old else 256,'gru_qk_norm':not old},
        'deploy_lambda':{'features':[] if old else [0.]*11},'tensors':tensors}


@pytest.mark.parametrize('generation',['cog2026-2578600','v2.0'])
def test_generation_rejects_mixed_architecture_and_deployment(generation):
    h=header(generation);assert validate_generation_header(h,generation)==generation
    wrong=copy.deepcopy(h);wrong['model_config']['slow_cache_size']=17
    with pytest.raises(ValueError,match='architecture'):validate_generation_header(wrong,generation)
    wrong=copy.deepcopy(h);wrong['deploy_lambda']['features'].append(0.)
    with pytest.raises(ValueError,match='deployment'):validate_generation_header(wrong,generation)
    wrong=copy.deepcopy(h);wrong['tensors'][0]['shape'][1]+=1
    with pytest.raises(ValueError,match='global input'):validate_generation_header(wrong,generation)
    wrong=copy.deepcopy(h);wrong['tensors'][1]['name']='gru.q_norm_s.weight'
    with pytest.raises(ValueError):validate_generation_header(wrong,generation)
    other='v2.0' if generation=='cog2026-2578600' else 'cog2026-2578600'
    with pytest.raises(ValueError,match='generation mismatch'):validate_generation_header(h,other)


def test_binary_identity_is_checked_before_any_parsing(tmp_path):
    path=tmp_path/'not-a-model.bin';path.write_bytes(b'invalid')
    with pytest.raises(ValueError,match='SHA256 mismatch'):
        load_official_binary(path,expected_sha256='0'*64,generation='cog2026-2578600')
    with pytest.raises(ValueError,match='normalization'):
        load_official_binary(path,expected_sha256=hashlib.sha256(b'invalid').hexdigest(),generation='cog2026-2578600',rms_epsilon=1e-6)


def test_cog_checkpoint_restores_zero_features_and_rejects_padding(tmp_path,monkeypatch):
    import pluto_torch.model as module
    h=header('cog2026-2578600');h['tensors']=[{'name':'fixture','shape':[1]}]
    class Tiny:
        def __init__(self,source):
            self.deployment_features=torch.empty(0);source.array('fixture')
    monkeypatch.setattr(module,'PlutoModel',Tiny)
    manifest={'reconstruction_version':1,'model_config':h['model_config'],'base_sha256':'a'*64,
              'model_generation':'cog2026-2578600','rms_epsilon':2**-23,'layer_epsilon':1e-5,
              'deployment_features':[],'action_interface':'test'}
    payload={'format':'pluto-full-v1','manifest':manifest,'export_header':h,'state_dict':{'fixture':torch.ones(1)}}
    path=tmp_path/'tiny.pt';torch.save(payload,path)
    assert load_model(path).deployment_features.numel()==0
    manifest['deployment_features']=[0.]*11;torch.save(payload,path)
    with pytest.raises(ValueError,match='0 finite deployment'):load_model(path)
    manifest['deployment_features']=[];manifest['model_generation']='v2.0';torch.save(payload,path)
    with pytest.raises(ValueError,match='generation differs'):load_model(path)


def test_official_cog_binary_forward_when_asset_available():
    path=Path(__file__).resolve().parents[1]/'artifacts/official-reference/cog2026/pluto/pluto_weights.bin'
    if not path.exists():pytest.skip('official CoG binary is a local optional asset')
    from pluto_torch.fixtures import reference_cases
    threads=torch.get_num_threads();torch.set_num_threads(2)
    try:
        model=load_official_binary(path,expected_sha256='00b400eace6e4782202ebdcb3c30db76054aaa6a08c6a7dcb59575abc2d0a26e',generation='cog2026-2578600')
        assert len(model.state_dict())==269 and model.deployment_features.numel()==0
        state=None
        with torch.inference_mode():
            for obs,forced in reference_cases()[:13]:
                out=model(obs,state,forced=forced);state=out.state
                assert torch.isfinite(out.log_prob).all() and torch.isfinite(out.win).all()
                assert torch.isfinite(state.hidden).all() and torch.isfinite(state.cache).all()
        assert state.step==13 and list(state.cache.shape)==[4,128,1024]
    finally:torch.set_num_threads(threads)
