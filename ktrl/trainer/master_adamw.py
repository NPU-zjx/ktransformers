"""FP32 optimizer masters for native KT BF16 CPU buffers; GPU AdamW stays native."""
import math
import torch
from torch.optim import AdamW
from torch.optim._functional import adamw


def _normalize_cpu_step(value):
    if isinstance(value, bool):
        raise ValueError(f'Invalid CPU expert optimizer step: bool {value!r}')
    if torch.is_tensor(value):
        if value.dtype == torch.bool or value.is_complex():
            raise ValueError(f'Invalid CPU expert optimizer step dtype: {value.dtype}')
        if value.ndim != 0:
            raise ValueError(f'CPU expert optimizer step must be a 0-D scalar tensor, got shape {tuple(value.shape)}')
        scalar = float(value.detach().to('cpu').item())
    elif isinstance(value, (int, float)):
        scalar = float(value)
    else:
        raise ValueError(f'Invalid CPU expert optimizer step type: {type(value).__name__}')
    if not math.isfinite(scalar) or scalar < 0.0 or scalar != math.trunc(scalar):
        raise ValueError(f'CPU expert optimizer step must be a finite non-negative integer, got {scalar!r}')
    return torch.tensor(scalar, dtype=torch.float32, device='cpu')


def assert_compute_copy(parameter,master,chunk=1048576):
    assert parameter.device.type==master.device.type=='cpu'
    assert parameter.dtype==torch.bfloat16 and master.dtype==torch.float32
    p,m=parameter.detach().view(-1),master.view(-1)
    for start in range(0,p.numel(),chunk):
        if not torch.equal(p[start:start+chunk],m[start:start+chunk].to(p.dtype)):
            raise RuntimeError('KT BF16 compute buffer differs from rounded FP32 master')


class MasterAdamW(AdamW):
    def __init__(self,params,*,cpu_parameters=(),cpu_threads=48,**kwargs):
        self.cpu_ids={id(p) for p in cpu_parameters}
        self.cpu_threads=cpu_threads
        kwargs.update(foreach=False,fused=False)
        super().__init__(params,**kwargs)
        found={id(p) for g in self.param_groups for p in g['params'] if id(p) in self.cpu_ids}
        assert found==self.cpu_ids
        for g in self.param_groups:
            assert not g['amsgrad'] and not g['maximize'] and not g['capturable'] and not g['differentiable']

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:raise ValueError('MasterAdamW does not support closures')
        owned=[(g,p,p.grad) for g in self.param_groups for p in g['params'] if id(p) in self.cpu_ids]
        for _,p,grad in owned:
            if getattr(p,'_ktrl_bf16_compute_retired',False):
                raise RuntimeError('MasterAdamW.step() refused: CPU BF16 compute copy is retired; restore before stepping')
            st=self.state.get(p)
            if st:
                if 'master' in st and tuple(p.shape)!=tuple(st['master'].shape):
                    raise RuntimeError('MasterAdamW.step() refused: CPU BF16 compute shape differs from FP32 master')
                if grad is not None:
                    for key in ('master','exp_avg','exp_avg_sq'):
                        if key not in st or not torch.is_tensor(st[key]) or st[key].dtype!=torch.float32 or st[key].device.type!='cpu':
                            raise RuntimeError(f'MasterAdamW.step() refused: invalid CPU optimizer {key} state')
                    if 'step' not in st or not torch.is_tensor(st['step']) or st['step'].device.type!='cpu':
                        raise RuntimeError('MasterAdamW.step() refused: invalid CPU optimizer step state')
                    _normalize_cpu_step(st['step'])
        # Let PyTorch update only GPU FP32 shards. CPU BF16 buffers must never
        # receive a second update or get native zeros_like(BF16) moment state.
        try:
            for _,p,_ in owned:p.grad=None
            result=super().step()
        finally:
            for _,p,grad in owned:p.grad=grad
        threads=torch.get_num_threads()
        try:
            if owned:torch.set_num_threads(self.cpu_threads)
            for group,p,grad in owned:
                if grad is None:continue
                assert p.device.type==grad.device.type=='cpu' and p.dtype==grad.dtype==torch.bfloat16
                state=self.state[p]
                if not state:
                    state.update(step=torch.tensor(0.),master=p.detach().float(),
                        exp_avg=torch.zeros_like(p,dtype=torch.float32),
                        exp_avg_sq=torch.zeros_like(p,dtype=torch.float32))
                for key in ('master','exp_avg','exp_avg_sq'):
                    assert state[key].dtype==torch.float32 and state[key].device.type=='cpu'
                adamw([state['master']],[grad.float()],[state['exp_avg']],[state['exp_avg_sq']],[],[state['step']],
                    foreach=False,capturable=False,differentiable=False,fused=False,amsgrad=False,
                    beta1=group['betas'][0],beta2=group['betas'][1],lr=group['lr'],
                    weight_decay=group['weight_decay'],eps=group['eps'],maximize=False)
                p.copy_(state['master'])
                assert_compute_copy(p,state['master'])
        finally:
            if owned:torch.set_num_threads(threads)
        return result

    def load_state_dict(self,state_dict):
        # Optimizer.load_state_dict normally casts all floating state to p.dtype.
        # Strip KT state before that cast, then restore the ORIGINAL FP32 tensors.
        # Validate retired flags, shapes, dtypes, and BF16-vs-master parity BEFORE
        # calling super().load_state_dict() so any rejection leaves live state intact.
        if len(self.param_groups)!=len(state_dict['param_groups']):
            raise ValueError('loaded state dict has a different number of parameter groups')
        cpu=[]
        sanitized=dict(state_dict,state=dict(state_dict['state']))
        for live,saved in zip(self.param_groups,state_dict['param_groups']):
            if len(live['params'])!=len(saved['params']):
                raise ValueError('loaded state dict contains a parameter group that does not match the size of optimizer\'s group')
            for p,index in zip(live['params'],saved['params']):
                if id(p) in self.cpu_ids:
                    if getattr(p,'_ktrl_bf16_compute_retired',False):
                        raise RuntimeError('MasterAdamW.load_state_dict() refused: CPU BF16 compute copy is retired')
                    if index in sanitized['state']:
                        entry=sanitized['state'][index]
                        if entry:
                            for key in ('master','exp_avg','exp_avg_sq'):
                                if key not in entry or not torch.is_tensor(entry[key]) or entry[key].dtype!=torch.float32:
                                    raise ValueError('Cannot resume a legacy BF16-only expert optimizer as FP32 master')
                                if tuple(entry[key].shape)!=tuple(p.shape):
                                    raise ValueError(f'CPU expert optimizer state {key} shape mismatch: {tuple(entry[key].shape)} != {tuple(p.shape)}')
                            if 'step' not in entry:
                                raise ValueError('CPU expert optimizer state missing required step entry')
                            step_tensor=_normalize_cpu_step(entry['step'])
                            prepared={k:v.to('cpu') if torch.is_tensor(v) else v for k,v in entry.items()}
                            prepared['step']=step_tensor
                            assert_compute_copy(p,prepared['master'])
                            cpu.append((p,prepared))
                            sanitized['state'][index]={}
        super().load_state_dict(sanitized)
        for p,prepared in cpu:
            self.state[p]=prepared
