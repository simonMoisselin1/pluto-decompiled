"""Differentiable v2 reconstruction; experimental, NOT engine-parity certified.

Tensor names match the official container. Explicit state supports sequence training.
Forward structure follows pluto-re's documented older engine plus v2 header changes.
Unresolved numeric conventions are enumerated in reports/STATUS.md.
"""
from dataclasses import dataclass
import math
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from .weights import WeightContainer
from .quantization import fake_quantize_rows_u8
from .constraints import PolicyConstraints
from .devices import float64_tensor

MPS_SPATIAL_ACCUMULATION='cpu-float32-index-add-v1'

def model_generation(header):
    label=header.get('label','')
    if label=='md07x02_cog2026_2578600_int8mv':return 'cog2026-2578600'
    if label=='v2.0 md09b_1331000':return 'v2.0'
    return 'unidentified'


def validate_generation_header(header,generation):
    profiles={'cog2026-2578600':(269,292,8,512,128,False,0),
              'v2.0':(275,303,16,1024,256,True,11)}
    if generation not in profiles:raise ValueError('Unsupported explicit model generation')
    if model_generation(header)!=generation:raise ValueError('Weight header model generation mismatch')
    count,globals_,heads,attention,cache,qknorm,features=profiles[generation]
    config=header['model_config'];tensors={t['name']:t for t in header['tensors']}
    if len(tensors)!=count or len(header['tensors'])!=count:raise ValueError('Generation tensor inventory mismatch')
    expected={'gru_n_heads':heads,'gru_d_attn':attention,'slow_cache_size':cache}
    if any(config.get(k)!=v for k,v in expected.items()) or bool(config.get('gru_qk_norm',False))!=qknorm:
        raise ValueError('Generation recurrent architecture mismatch')
    norms={f'gru.{q}_norm_{axis}.weight' for q in ('q','k') for axis in ('s','u','slow')}
    if norms.intersection(tensors)!=(norms if qknorm else set()):raise ValueError('Generation GRU normalization inventory mismatch')
    if tensors.get('global_proj.0.weight',{}).get('shape')!=[768,globals_]:raise ValueError('Generation global input width mismatch')
    deployment=header.get('deploy_lambda',{}).get('features',[])
    if len(deployment)!=features:raise ValueError('Generation deployment feature count mismatch')
    return generation


@dataclass
class Observation:
    categorical: torch.Tensor  # [N,6], slot 0 reserved
    continuous: torch.Tensor   # [N,109], x/y in columns 0/1
    globals: torch.Tensor      # [292], deployment features appended internally
    map_bits: torch.Tensor     # [128,128], integer bitfields
    map_static: torch.Tensor   # [128,128], integer bitfields
    history: torch.Tensor      # [4], action IDs
    action_mask: torch.Tensor  # [20], bool
    arg_mask: torch.Tensor     # [233], bool
    unit_mask_a: torch.Tensor  # [N], bool
    unit_mask_b: torch.Tensor  # [N], bool

    def to(self, device):
        return Observation(**{k:v.to(device) for k,v in vars(self).items()})


@dataclass
class RecurrentState:
    hidden: torch.Tensor
    cache: torch.Tensor
    step: int = 0

    def detach(self):
        return RecurrentState(self.hidden.detach(), self.cache.detach(), self.step)


@dataclass
class Action:
    kind: int = 0
    argument: int = 0
    position: int = -1
    unit: int = -1  # wire index: -1 null; unit-token slot = index+1


@dataclass
class PolicyOutput:
    action: Action
    log_prob: torch.Tensor
    entropy: torch.Tensor
    win: torch.Tensor
    state: RecurrentState
    logits: dict


class PlutoModel(nn.Module):
    """Single-environment recurrent policy with original parameter names.

    Uses functional ops over an ordinary nested nn.Module parameter tree. Parameters
    are fully registered: optimizers, state_dict, .to(), and autograd work normally.
    """
    def __init__(self, container: WeightContainer):
        super().__init__()
        self.activation_quantization = False
        self.quantized_weights = {n for n,t in container.tensors.items() if t.get("dtype")=="int8"}
        self.export_header = container.header
        self.config = dict(container.header['model_config'])
        self.label = container.header['label']
        self.model_generation = model_generation(container.header)
        if container.path is None:
            self.base_sha256=container.base_sha256
        else:
            with container.path.open('rb') as f:
                self.base_sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
        # Both released engines use float32 epsilon. CoG native RMS evidence:
        # 0x140008bed mean square, 0x140008bf1 adds float at 0x14015b1a8.
        self.rms_epsilon = 2.0**-23
        self.layer_epsilon = 1e-5
        self.debug_activations = None
        self.action_interface = 'pluto-original-experimental-v1'
        for name in container.tensors:
            node = self
            *parts, leaf = name.split('.')
            for part in parts:
                if part not in node._modules:
                    node.add_module(part, nn.Module())
                node = node._modules[part]
            node.register_parameter(leaf, nn.Parameter(torch.from_numpy(container.array(name))))
        self.register_buffer('deployment_features', torch.tensor(container.header.get('deploy_lambda', {}).get('features', [])), persistent=False)
        # CoG consumes exactly the 292 observation globals; v2 adds eleven
        # deployment features. Never invent/pad features for a different model.
        if 'global_proj.0.weight' in container.tensors:
            expected=container.tensors['global_proj.0.weight']['shape'][1]-292
            if expected<0 or self.deployment_features.shape!=(expected,):
                raise ValueError('deployment feature count does not match global projection')
        self.register_buffer('argument_table', self._argument_table(), persistent=False)

    @classmethod
    def from_release(cls, path):
        return cls(WeightContainer(path))

    def trace(self,name,value):
        if self.debug_activations is not None:
            self.debug_activations[name]=value.detach().cpu().clone()
        return value

    def p(self, name):
        return self.get_parameter(name)

    def has(self, name):
        try:
            self.p(name)
            return True
        except AttributeError:
            return False

    def enable_human_ui_adapter(self):
        """Explicit opt-in; leaves original tensors and recurrent dynamics intact.

        The zero adapter is an ephemeral policy-head context, not recovered
        original weights. Its initialization consumes no sampling RNG.
        """
        from .human_ui_state import UI_INTERFACE
        if self.has('human_ui_adapter.weight'):
            if self.action_interface!=UI_INTERFACE:
                raise ValueError('UI adapter requires its versioned human interface')
            return self
        if 'human_ui_adapter' in self._modules:
            raise ValueError('reserved human UI adapter module already exists')
        reference=self.p('gru.h0')
        module=nn.Module()
        module.register_parameter('weight',nn.Parameter(reference.new_zeros((reference.numel(),3))))
        self.add_module('human_ui_adapter',module)
        self.action_interface=UI_INTERFACE
        return self

    def activation(self,x,name):
        if self.activation_quantization and name in self.quantized_weights:
            return fake_quantize_rows_u8(x,ste=torch.is_grad_enabled())
        return x

    def linear(self, x, name):
        x=self.activation(x,name+'.weight')
        return F.linear(x, self.p(name+'.weight'), self.p(name+'.bias') if self.has(name+'.bias') else None)

    def norm(self, x, name, rms=False):
        w = self.p(name+'.weight')
        if rms:
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True)+self.rms_epsilon) * w
        return F.layer_norm(x, (w.numel(),), w, self.p(name+'.bias'), self.layer_epsilon)

    def norm2d(self, x, name):
        return self.norm(x.movedim(1,-1),name).movedim(-1,1)

    def swiglu(self, x, name):
        g,v = self.linear(x,name+'.gate_up').chunk(2,-1)
        return self.linear(F.silu(g)*v,name+'.down')

    def resmlp(self, x, name):
        y=self.linear(x,name+'.in_proj')
        for i in range(3):
            y=y+self.swiglu(self.norm(y,f'{name}.norms.{i}',True),f'{name}.blocks.{i}')
        return self.linear(self.norm(y,name+'.final_norm',True),name+'.out_proj')

    def conv(self,x,name,stride=1,padding=1,transpose=False):
        w=self.p(name+'.conv.weight')
        b=self.p(name+'.conv.bias') if self.has(name+'.conv.bias') else None
        if self.activation_quantization and name+'.conv.weight' in self.quantized_weights:
            if transpose: raise NotImplementedError('quantized transposed conv')
            kh,kw=w.shape[-2:]
            patches=F.unfold(x,(kh,kw),padding=padding,stride=stride).transpose(1,2)
            patches=self.activation(patches,name+'.conv.weight')
            y=F.linear(patches,w.flatten(1),b).transpose(1,2)
            height=(x.shape[-2]+2*padding-kh)//stride+1
            width=(x.shape[-1]+2*padding-kw)//stride+1
            return y.reshape(x.shape[0],w.shape[0],height,width)
        op=F.conv_transpose2d if transpose else F.conv2d
        return op(x,w,b,stride=stride,padding=padding)

    @staticmethod
    def glu(x):
        g,v=x.chunk(2,1)
        return F.silu(g)*v

    def initial_state(self):
        c=self.config
        cache=self.p('gru.slow_enc.null_token')[:,None,:].expand(-1,c['slow_cache_size'],-1).clone()
        return RecurrentState(self.p('gru.h0').clone(),cache)

    def attend(self,q,k,v,heads,qnorm=None,knorm=None,relative_slow=False):
        width=q.shape[-1]//heads
        q=q.reshape(-1,heads,width).transpose(0,1)
        k=k.reshape(-1,heads,width).transpose(0,1)
        v=v.reshape(-1,heads,width).transpose(0,1)
        if qnorm: q=self.norm(q,qnorm,True)
        if knorm: k=self.norm(k,knorm,True)
        if relative_slow:
            # v2 relative RoPE: keys only, split-half, base=cache capacity.
            length=k.shape[1]; half=width//2
            # Metal has no FP64. These fixed constants retain CPU reference
            # precision, then move to the same device/dtype as neural activations.
            rope_device='cpu' if k.device.type=='mps' else k.device
            age=torch.arange(length-1,-1,-1,device=rope_device,dtype=torch.float64)
            freq=self.config['slow_cache_size']**(-2*torch.arange(half,device=rope_device,dtype=torch.float64)/width)
            theta=age[:,None]*freq[None]
            co,si=theta.cos().to(device=k.device,dtype=k.dtype),theta.sin().to(device=k.device,dtype=k.dtype)
            k1,k2=k.chunk(2,-1)
            k=torch.cat((k1*co-k2*si,k2*co+k1*si),-1)
        return F.scaled_dot_product_attention(q,k,v).transpose(0,1).reshape(-1,heads*width)

    def slow_tick(self,h,cache):
        p='gru.slow_enc'
        x=self.linear(self.norm(h,p+'.in_norm',True),p+'.in_proj')
        updated=[]
        for i in range(self.config['slow_n_layers']):
            s=f'{p}.layers.{i}'
            a=self.norm(x,s+'.norm_input',True)
            kv=torch.cat((self.linear(self.norm(cache[i,1:],s+'.norm_cache',True),s+'.kv_cache'), self.linear(a,s+'.kv_input')[None]),0)
            k,v=kv.chunk(2,-1)
            att=self.attend(self.linear(a,s+'.q_proj'),k,v,self.config['slow_n_heads'],relative_slow=True)[0]
            x=x+self.linear(att,s+'.out_proj')
            x=x+self.swiglu(self.norm(x,s+'.ff_norm',True),s+'.ff')
            # Native v2 stores an unweighted RMS-normalized output in each FIFO.
            stored=x*torch.rsqrt(x.square().mean()+self.rms_epsilon)
            updated.append(torch.cat((cache[i,1:],stored[None]),0))
        return torch.stack(updated)

    @staticmethod
    def scatter(values,xy,size,normalize="sqrt"):
        if values.device.type=='mps':
            # Metal's floating-point index_add uses nondeterministic atomics.
            # Coincident unit contributions can otherwise change recurrent
            # replay scores. Keep this bounded scatter/reduction explicitly on
            # CPU, preserving its autograd links to the Metal neural network.
            grid,count=PlutoModel.scatter(values.to('cpu'),xy.to('cpu'),size,normalize)
            return grid.to(values.device),count.to(values.device)
        cells=(xy*size).long().clamp(0,size-1)
        index=cells[:,1]*size+cells[:,0]
        summed=values.new_zeros(size*size,values.shape[-1]).index_add(0,index,values)
        count=values.new_zeros(size*size).index_add(0,index,values.new_ones(len(values)))
        if normalize=="sqrt": summed=summed/count.clamp_min(1).sqrt()[:,None]
        elif normalize=="mean": summed=summed/count.clamp_min(1)[:,None]
        elif normalize is not None: raise ValueError("unknown scatter normalization")
        return summed.T.reshape(1,-1,size,size),count.reshape(1,1,size,size)

    def encode(self,o):
        names=('unit_type','owner','order','last_action','train_type','research_type')
        cats=torch.cat([F.embedding(o.categorical[:,i],self.p(n+'_emb.weight')) for i,n in enumerate(names)],-1)
        cont=self.norm(self.linear(o.continuous,'continuous_proj.0'),'continuous_proj.1')
        u=self.norm(self.swiglu(torch.cat((self.norm(cats,'cat_norm'),cont),-1),'input_proj.0'),'input_proj.1')
        self.trace('act.input_proj',u)
        projected=self.trace('act.unit_spatial_proj',self.linear(u,'unit_spatial_proj'))
        grid,count=self.scatter(projected,o.continuous[:,:2],128)
        bits=((o.map_bits.long()[None] >> torch.arange(16,device=u.device)[:,None,None])&1).to(u.dtype)[None]
        static=((o.map_static.long()[None] >> torch.arange(8,device=u.device)[:,None,None])&1).to(u.dtype)[None]
        axis=torch.arange(128,device=u.device,dtype=u.dtype)/127
        yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        coords=torch.stack((xx,yy))[None]
        planes=torch.cat((bits,coords,grid,count.log1p(),static),1)
        x=F.silu(self.conv(planes,'spatial_enc.stem',2))
        # Normalized stem is a side output; residual stages consume raw SiLU.
        s64=self.norm2d(x,'spatial_enc.stem_norm')
        for i in range(3):
            p=f'spatial_enc.stages.{i}'
            z=self.glu(self.conv(self.norm2d(x,f'spatial_enc.stage_norms.{i}'),p+'.0'))
            z=self.glu(self.conv(z,p+'.1'))
            x=self.conv(z,p+'.2',2)+self.conv(x,p+'.3',2,0)
            if i==0: s32=x
        s8=self.norm2d(x,'spatial_enc.out_norm')
        self.trace('act.spatial_enc.0',s8[0].movedim(0,-1))
        self.trace('act.spatial_enc.1',s64[0].movedim(0,-1))
        self.trace('act.spatial_enc.2',s32[0].movedim(0,-1))
        xy=(o.continuous[:,:2]*32).long().clamp(0,31)
        gathered=s32[0,:,xy[:,1],xy[:,0]].T
        spatial_unit=self.norm(self.linear(gathered,'spatial_proj.0'),'spatial_proj.1')
        self.trace('act.spatial_proj',spatial_unit)
        u=u+spatial_unit
        u=torch.cat((self.p('null_unit_enc')[None],u[1:]),0)
        for i in range(self.config['n_layers']):
            p=f'encoder.layers.{i}'
            q,k,v=self.linear(self.norm(u,p+'.norm1',True),p+'.wqkv').chunk(3,-1)
            u=u+self.linear(self.attend(q,k,v,self.config['n_heads'],p+'.q_norm',p+'.k_norm'),p+'.wo')
            u=u+self.swiglu(self.norm(u,p+'.norm2',True),p+'.ff')
        self.trace('act.encoder',u)
        units=self.trace('act.encoder_norm',self.norm(u,'encoder_norm',True))
        return units,s64,s8

    def recurrent(self,o,state,units,s8):
        cfg=self.config
        cache=self.slow_tick(state.hidden,state.cache) if state.step%cfg['slow_period']==0 else state.cache
        glob=torch.cat((o.globals,self.deployment_features.to(o.globals)),0)
        g=self.norm(self.linear(glob,'global_proj.0'),'global_proj.1')
        hist=F.embedding(o.history,self.p('action_hist_emb.weight')).flatten()
        hist=self.norm(self.linear(hist,'action_hist_proj.0'),'action_hist_proj.1')
        xi=self.linear(torch.cat((g,hist)),'gru.W_i')
        hq=self.activation(state.hidden,'gru.W_hq')@self.p('gru.W_hq')
        hr,hz,hn=hq[:3*cfg['d_gru']].chunk(3)
        queries=hq[3*cfg['d_gru']:].chunk(3)
        attention=torch.zeros_like(xi)
        for q,source,suffix,proj in zip(queries,(s8[0].flatten(1).T,units,cache[-1]),('s','u','slow'),('spatial','unit','slow')):
            k,v=self.linear(source,f'gru.{proj}_kv_proj').chunk(2,-1)
            use_norm=cfg.get('gru_qk_norm',False)
            a=self.attend(q,k,v,cfg['gru_n_heads'],f'gru.q_norm_{suffix}' if use_norm else None,f'gru.k_norm_{suffix}' if use_norm else None,relative_slow=suffix=='slow')[0]
            attention=attention+self.activation(a,f'gru.w_out_{suffix}')@self.p(f'gru.w_out_{suffix}')
        xr,xz,xn=xi.chunk(3); ar,az,an=attention.chunk(3)
        r=torch.sigmoid(xr+hr+ar); z=torch.sigmoid(xz+hz+az)
        h=(1-z)*torch.tanh(xn+r*hn+an)+z*state.hidden
        self.trace('act.gru.0',h[None])
        self.trace('act.gru.2',cache.reshape(-1,cache.shape[-1]))
        return RecurrentState(h,cache,state.step+1)

    @staticmethod
    def _argument_table():
        mask=torch.zeros(20,233,dtype=torch.bool)
        mask[:,0]=True
        mask[1:5,0]=False
        ranges={1:(227,233),2:(227,233),3:(227,233),4:(227,233),10:(1,42),11:(1,42),12:(42,81),13:(81,175),14:(175,189),15:(189,203),16:(203,217),17:(217,227),18:(217,227),19:(217,227)}
        for a,(start,stop) in ranges.items(): mask[a,start:stop]=True
        return mask

    def position_logits(self,cond,units,s64,s8,o,coarse=None):
        keys=self.resmlp(s8[0].flatten(1).T,'coarse_key_proj')
        self.trace('act.coarse_key_proj',keys)
        query=self.resmlp(cond,'coarse_query_proj')
        self.trace('act.coarse_query_proj',query[None])
        logits=keys@query/math.sqrt(keys.shape[-1])
        features=self.linear(units,'uat.unit_proj')
        self.trace('act.uat.unit_feat',features)
        g8,_=self.scatter(features[1:],o.continuous[1:,:2],8,"mean")
        z=self.glu(self.conv(torch.cat((s8,g8),1),'uat.coarse_in'))
        for i in range(self.config['uat_coarse_convs']):
            z=z+self.glu(self.conv(self.norm2d(z,f'uat.coarse_norms.{i}'),f'uat.coarse_convs.{i}'))
        gamma,beta=self.linear(cond,'uat.coarse_film').chunk(2)
        z=(1+gamma.tanh()[None,:,None,None])*z+beta[None,:,None,None]
        correction=self.conv(z,'uat.coarse_out')
        self.trace('act.uat.coarse_add',correction[0].movedim(0,-1))
        logits=logits+correction.flatten()
        if coarse is None: return logits,keys
        g64,_=self.scatter(features[1:],o.continuous[1:,:2],64,"mean")
        fine_correction=self.linear(g64.movedim(1,-1),'uat.fine_in')
        self.trace('act.uat.fine_corr',fine_correction.reshape(-1,128))
        corrected=s64+fine_correction.movedim(-1,1)
        cf=self.norm(self.swiglu(torch.cat((cond,s8[0].flatten(1).T[coarse])),'coarse_cond_mlp'),'cond_norm_fine',True)
        self.trace('act.cond_norm_fine',cf[None])
        halo=self.config['fine_n_convs']+1
        padded=F.pad(corrected,(halo,halo,halo,halo))
        row,col=divmod(coarse,8)
        crop=padded[:,:,row*8:row*8+8+2*halo,col*8:col*8+8+2*halo]
        y=self.glu(self.conv(crop,'fine_conv_head.proj',padding=0))
        for i in range(self.config['fine_n_convs']):
            y=y[:,:,1:-1,1:-1]+self.glu(self.conv(self.norm2d(y,f'fine_conv_head.norms.{i}'),f'fine_conv_head.convs.{i}',padding=0))
        gamma,beta=self.linear(cf,'fine_conv_head.film').chunk(2)
        y=(1+gamma.tanh()[None,:,None,None])*y+beta[None,:,None,None]
        y=self.glu(self.conv(y,'fine_conv_head.up',2,1,True))
        self.trace('act.fine_conv_head',y[0].movedim(0,-1).reshape(256,256))
        fine_logits=self.linear(y.movedim(1,-1),'fine_out').flatten()
        self.trace('act.fine_out',fine_logits[None])
        return fine_logits

    def forward(self,o:Observation,state=None,forced:Action|None=None,greedy=False,
                constraints:PolicyConstraints|None=None):
        """Teacher forcing returns differentiable joint log probability.

        Masks describe the game interface, not human clickability. No implicit
        fallback to an illegal action when a branch mask is empty.
        """
        if state is None: state=self.initial_state()
        self.validate_observation(o)
        ui=None if constraints is None else constraints.human_state(device=o.continuous.device)
        adapted=self.has('human_ui_adapter.weight')
        if adapted:
            from .human_ui_state import UI_INTERFACE
            if self.action_interface!=UI_INTERFACE or ui is None:
                raise ValueError('UI-adapted policy requires its versioned interface and explicit state')
        elif ui is not None:
            raise ValueError('human UI state requires an explicitly enabled policy adapter')
        position_support=None if constraints is None else constraints.blocks(device=o.continuous.device)
        argument_support=None if constraints is None else constraints.arguments(device=o.continuous.device)
        units,s64,s8=self.encode(o)
        state=self.recurrent(o,state,units,s8)
        policy_hidden=state.hidden
        if adapted:
            policy_hidden=policy_hidden+F.linear(ui,self.p('human_ui_adapter.weight'))
        logits={}; terms=[]; entropies=[]
        def choose(name,x,mask,index):
            if not bool(mask.any()): raise ValueError(f'empty {name} mask')
            if not bool(torch.isfinite(x[mask]).all()): raise FloatingPointError(f'non-finite legal {name} logits')
            masked=x.masked_fill(~mask,-torch.inf)
            logp=F.log_softmax(float64_tensor(masked),dim=-1)
            probability_mask=mask.to(logp.device)
            if index is None:
                index=int(masked.argmax()) if greedy else int(torch.multinomial(logp.exp(),1))
            if index<0 or index>=len(x) or not bool(mask[index]):
                raise ValueError(f'illegal forced {name}: {index}')
            logits[name]=masked
            terms.append(logp[index]); entropies.append(-(logp[probability_mask].exp()*logp[probability_mask]).sum())
            return index
        action_logits=self.linear(policy_hidden,'action_head')
        self.trace('act.action_head',action_logits[None])
        a=choose('action',action_logits,o.action_mask,forced.kind if forced else None)
        act=Action(kind=a)
        cond=self.norm(self.swiglu(torch.cat((policy_hidden,self.p('action_cond_emb.weight')[a])),'action_cond_mlp'),'cond_norm_act',True)
        self.trace('act.cond_norm_act',cond[None])
        if a in (1,2,3,4) or 10<=a<=19:
            argument_logits=self.linear(cond,'arg_head')
            self.trace('act.arg_head',argument_logits[None])
            argument_mask=o.arg_mask & self.argument_table[a]
            if argument_support is not None:argument_mask &= argument_support[a]
            arg=choose('argument',argument_logits,argument_mask,forced.argument if forced else None)
            act.argument=arg
        if a in (1,2,3,4,5,6,7,12,15,16):
            cond=self.norm(self.swiglu(torch.cat((cond,self.p('arg_cond_emb.weight')[act.argument])),'arg_cond_mlp'),'cond_norm_arg',True)
        self.trace('act.cond_norm_arg',cond[None])
        if a in (1,2,3,4,7,16):
            keys=self.resmlp(units,'target_head.key_proj')
            query=self.resmlp(cond,'target_head.query_proj')
            self.trace('torch.target_keys',keys)
            self.trace('torch.target_query',query)
            mask=(o.unit_mask_a if a in (1,2,3,4) else o.unit_mask_b).clone(); mask[0]=True
            pointer=keys@query/math.sqrt(keys.shape[-1])
            slot=choose('unit',pointer,mask,forced.unit+1 if forced else None)
            act.unit=slot-1
        elif a in (5,6,12,15):
            if constraints is not None:
                position_support=constraints.blocks(action=a,argument=act.argument,device=o.continuous.device)
            lc,_=self.position_logits(cond,units,s64,s8,o)
            coarse_mask=torch.ones_like(lc,dtype=torch.bool)
            locality_arg=(42<=act.argument<=80 and act.argument!=62) or (189<=act.argument<=202 and act.argument not in (190,195,202))
            replace_locality=constraints is not None and a in constraints.replace_native_locality_actions
            if self.config.get('coarse_locality_mask') and locality_arg and not replace_locality:
                eligible=o.unit_mask_a & (o.continuous[:,30]>.5)
                _,counts=self.scatter(o.continuous.new_ones(int(eligible.sum()),1),o.continuous[eligible,:2],8,None)
                coarse_mask=F.max_pool2d(counts,3,1,1).flatten()>0
            if position_support is not None:
                coarse_mask &= position_support.any(-1)
            kc=choose('coarse',lc,coarse_mask,forced.position//256 if forced else None)
            lf=self.position_logits(cond,units,s64,s8,o,kc)
            fine_mask=torch.ones_like(lf,dtype=torch.bool) if position_support is None else position_support[kc]
            kf=choose('fine',lf,fine_mask,forced.position%256 if forced else None)
            act.position=kc*256+kf
        win_logits=self.resmlp(state.cache[-1,-1],'solo_win_head')
        self.trace('act.solo_win_head',win_logits[None])
        probs=win_logits.softmax(-1)
        return PolicyOutput(act,torch.stack(terms).sum(),torch.stack(entropies).sum(),probs[0]-probs[1],state,logits)

    def manifest(self):
        result={'base_label':self.label,'base_sha256':self.base_sha256,
                'model_generation':model_generation({'label':self.label}),
                'model_config':self.config,'deployment_features':self.deployment_features.detach().cpu().tolist(),
                'rms_epsilon':self.rms_epsilon,'layer_epsilon':self.layer_epsilon,
                'numeric_mode':'activation-quantization-approximation' if self.activation_quantization else 'float-dequantized',
                'reconstruction_version':1,'action_interface':self.action_interface,
                'spatial_accumulation':MPS_SPATIAL_ACCUMULATION if self.p('gru.h0').device.type=='mps' else 'native-index-add',
                'engine_parity_verified':False}
        if self.has('human_ui_adapter.weight'):
            from .human_ui_state import adapter_manifest
            result['human_ui_adapter']=adapter_manifest(self.p('gru.h0').numel())
        return result

    def validate_observation(self,o):
        n=o.categorical.shape[0]
        shapes={'categorical':(n,6),'continuous':(n,109),'globals':(292,),'map_bits':(128,128),'map_static':(128,128),'history':(4,),'action_mask':(20,),'arg_mask':(233,),'unit_mask_a':(n,),'unit_mask_b':(n,)}
        if not 1<=n<=self.config['max_units']: raise ValueError('invalid unit count')
        for k,shape in shapes.items():
            if tuple(getattr(o,k).shape)!=shape: raise ValueError(f'{k}: expected {shape}')
        for k in ('action_mask','arg_mask','unit_mask_a','unit_mask_b'):
            if getattr(o,k).dtype!=torch.bool: raise ValueError(f'{k} must be bool')
        device=self.p('gru.h0').device
        for k in shapes:
            if getattr(o,k).device!=device: raise ValueError(f'{k}: device mismatch')
        for k in ('categorical','history','map_bits','map_static'):
            if getattr(o,k).dtype not in (torch.int32,torch.int64,torch.uint8,torch.int16):
                raise ValueError(f'{k} must have integer dtype')
        for i,limit in enumerate((228,3,189,20,229,108)):
            if bool(((o.categorical[:,i]<0)|(o.categorical[:,i]>=limit)).any()):
                raise ValueError(f'categorical column {i} out of range')
        if bool(((o.history<0)|(o.history>=20)).any()): raise ValueError('history out of range')
        for k,limit in (('map_bits',65536),('map_static',256)):
            if bool(((getattr(o,k).long()<0)|(getattr(o,k).long()>=limit)).any()):
                raise ValueError(f'{k} out of range')
        for k in ('continuous','globals'):
            if getattr(o,k).dtype!=self.p('gru.h0').dtype:
                raise ValueError(f'{k}: floating dtype must match model')
        if not torch.isfinite(o.continuous).all() or not torch.isfinite(o.globals).all():
            raise ValueError('non-finite observation')


def synthetic_observation(n=4,device='cpu'):
    """Deterministic diagnostic input, NOT a real or semantically valid game state."""
    cont=torch.zeros(n,109,device=device)
    cont[:,:2]=torch.linspace(.1,.9,n,device=device)[:,None]
    return Observation(torch.zeros(n,6,dtype=torch.long,device=device),cont,torch.zeros(292,device=device),torch.zeros(128,128,dtype=torch.long,device=device),torch.zeros(128,128,dtype=torch.long,device=device),torch.zeros(4,dtype=torch.long,device=device),torch.ones(20,dtype=torch.bool,device=device),torch.ones(233,dtype=torch.bool,device=device),torch.ones(n,dtype=torch.bool,device=device),torch.ones(n,dtype=torch.bool,device=device))
