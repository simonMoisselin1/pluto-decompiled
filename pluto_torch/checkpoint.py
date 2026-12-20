"""Adaptation checkpoints bound to an exact official base weight digest."""
from pathlib import Path
import json
import torch


def _human_ui_manifest(manifest):
    """The optional adapter is versioned independently of original PLWB tensors."""
    from .human_ui_state import UI_INTERFACE, adapter_manifest
    if 'human_ui_adapter' not in manifest:
        if manifest.get('action_interface') == UI_INTERFACE:
            raise ValueError('human UI interface requires its adapter manifest')
        return None
    value = manifest['human_ui_adapter']
    hidden = manifest.get('model_config', {}).get('d_gru')
    if not isinstance(value, dict) or type(hidden) is not int or hidden < 1:
        raise ValueError('unsupported human UI adapter manifest')
    expected = adapter_manifest(hidden)
    if (manifest.get('action_interface') != UI_INTERFACE or
            json.dumps(value, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False)):
        raise ValueError('unsupported human UI adapter manifest or interface')
    return expected


def configure_human_ui_mode(model, mode):
    """Enable v4 only on explicit request; never discard an existing adapter."""
    declared = _human_ui_manifest(model.manifest())
    if declared is not None and mode != 'human-box-state':
        raise ValueError('adapted base requires --mode human-box-state')
    if mode == 'human-box-state' and declared is None:
        model.enable_human_ui_adapter()
        _human_ui_manifest(model.manifest())


def load_official_binary(path,*,expected_sha256,generation,rms_epsilon=2.0**-23,layer_epsilon=1e-5):
    """Load a verified release PLWB directly without a second FP32 disk artifact.

    Exact release identity and architecture are required. Floating dequantization
    is a reconstruction, not a claim of quantized original-engine output parity.
    """
    from .checkpoint_io import file_sha256
    from .weights import WeightContainer
    from .model import PlutoModel,validate_generation_header
    if (not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or
            any(c not in '0123456789abcdef' for c in expected_sha256)):
        raise ValueError('Explicit expected release SHA256 required')
    if file_sha256(path)!=expected_sha256:raise ValueError('Official binary SHA256 mismatch')
    if rms_epsilon!=2.0**-23 or layer_epsilon!=1e-5:
        raise ValueError('Unsupported release normalization profile')
    container=WeightContainer(path);validate_generation_header(container.header,generation)
    model=PlutoModel(container)
    model.rms_epsilon=rms_epsilon;model.layer_epsilon=layer_epsilon
    return model


def save_adaptation(path,model,names,*,metadata=None,optimizer=None):
    names=tuple(names)
    if not names or len(set(names))!=len(names):raise ValueError('unique parameter names required')
    payload={'format':'pluto-adaptation-v1','manifest':model.manifest(),
             'parameters':{n:model.p(n).detach().cpu().clone() for n in names},
             'metadata':metadata or {}}
    if optimizer is not None:payload['optimizer']=optimizer.state_dict()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temporary);temporary.replace(path)


def load_adaptation(path,model,*,optimizer=None):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format')!='pluto-adaptation-v1':raise ValueError('unsupported checkpoint')
    source=payload['manifest'];target=model.manifest()
    _human_ui_manifest(source);_human_ui_manifest(target)
    for field in ('base_sha256','model_config','deployment_features','rms_epsilon','layer_epsilon','reconstruction_version','action_interface','numeric_mode','human_ui_adapter'):
        if source.get(field)!=target.get(field):raise ValueError(f'checkpoint mismatch: {field}')
    # Validate all tensors before changing any model parameter.
    if not isinstance(payload.get('parameters'),dict) or not payload['parameters']:
        raise ValueError('adaptation requires nonempty parameter coverage')
    for name,t in payload['parameters'].items():
        try:current=model.p(name)
        except (AttributeError,KeyError) as error:raise ValueError(f'unknown checkpoint parameter: {name}') from error
        if not isinstance(t,torch.Tensor) or t.shape!=current.shape or t.dtype!=current.dtype or not bool(torch.isfinite(t).all()):
            raise ValueError(f'invalid checkpoint parameter: {name}')
    with torch.no_grad():
        for name,t in payload['parameters'].items():model.p(name).copy_(t)
    if optimizer is not None and 'optimizer' in payload:optimizer.load_state_dict(payload['optimizer'])
    return payload['metadata']


def save_model(path,model):
    """Standalone full checkpoint: reload without the original binary container."""
    payload={'format':'pluto-full-v1','manifest':model.manifest(),
             'export_header':model.export_header,'state_dict':model.state_dict()}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temporary);temporary.replace(path)


def load_model(path,*,generation=None):
    """Load local tensor-only checkpoint into the reconstructed architecture."""
    from .model import PlutoModel
    payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if payload.get('format')!='pluto-full-v1':raise ValueError('unsupported full model format')
    header=payload['export_header'];state=payload['state_dict'];manifest=payload['manifest']
    from .model import model_generation,validate_generation_header
    actual_generation=model_generation(header)
    if generation is not None:validate_generation_header(header,generation)
    if manifest.get('model_generation',actual_generation)!=actual_generation:
        raise ValueError('Checkpoint generation differs from weight header')
    if manifest.get('reconstruction_version')!=1:raise ValueError('unsupported reconstruction version')
    if manifest.get('model_config')!=header['model_config']:raise ValueError('checkpoint config mismatch')
    original_names=[t['name'] for t in header['tensors']]
    if len(set(original_names))!=len(original_names) or any(n.startswith('human_ui_adapter.') for n in original_names):
        raise ValueError('invalid original tensor coverage')
    adapter=_human_ui_manifest(manifest)
    expected=set(original_names) | ({'human_ui_adapter.weight'} if adapter is not None else set())
    if set(state)!=expected:raise ValueError('checkpoint tensor coverage mismatch')
    if adapter is not None:
        weight=state['human_ui_adapter.weight'];hidden=adapter['hidden_size'];h0=state.get('gru.h0')
        if (not isinstance(weight,torch.Tensor) or weight.dtype!=torch.float32 or weight.shape!=(hidden,3) or
                not bool(torch.isfinite(weight).all()) or not isinstance(h0,torch.Tensor) or h0.numel()!=hidden):
            raise ValueError('invalid human UI adapter tensor')
    class ParameterSource:
        path=None
        base_sha256=manifest['base_sha256']
        def __init__(self):
            self.header=header
            self.tensors={t['name']:t for t in header['tensors']}
        def array(self,name):
            t=state[name]
            if not isinstance(t,torch.Tensor) or t.dtype!=torch.float32 or list(t.shape)!=self.tensors[name]['shape'] or not bool(torch.isfinite(t).all()):
                raise ValueError(f'invalid tensor {name}')
            return t.numpy()
    model=PlutoModel(ParameterSource())
    model.rms_epsilon=manifest['rms_epsilon'];model.layer_epsilon=manifest['layer_epsilon']
    mode=manifest.get('numeric_mode','float-dequantized')
    if mode not in ('float-dequantized','activation-quantization-approximation'):raise ValueError('unsupported numeric mode')
    model.activation_quantization=mode=='activation-quantization-approximation'
    features=torch.as_tensor(manifest.get('deployment_features',[]),dtype=torch.float32)
    expected=model.deployment_features.numel()
    if features.shape!=(expected,) or not bool(torch.isfinite(features).all()):
        detail='eleven' if expected==11 else str(expected)
        raise ValueError(f'checkpoint requires {detail} finite deployment features')
    model.deployment_features.copy_(features)
    interface=manifest.get('action_interface')
    if not isinstance(interface,str) or not interface:raise ValueError('missing action interface')
    model.action_interface=interface
    if adapter is not None:
        model.enable_human_ui_adapter()
        if model.manifest().get('human_ui_adapter')!=adapter:
            raise ValueError('reconstructed human UI adapter differs')
        with torch.no_grad():model.p('human_ui_adapter.weight').copy_(state['human_ui_adapter.weight'])
    return model


def canonical_action_interface(interface):
    """Historical trajectory label aliases the experimental reconstruction interface."""
    return 'pluto-original-experimental-v1' if interface=='pluto-original-v2' else interface


def validate_trajectory_base(metadata, model):
    """Reject a declared base mismatch; report absence on older fixture formats."""
    source=metadata.get('model_base_sha256')
    if 'model_base_sha256' not in metadata:
        return {'model_base_verified':False,'reason':'trajectory has no model_base_sha256'}
    if not isinstance(source,str) or source!=model.base_sha256:
        raise ValueError('trajectory model_base_sha256 does not match loaded model')
    return {'model_base_verified':True,'reason':None}
