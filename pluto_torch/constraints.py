"""Extra policy support constraints; absent on original native-parity runs."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class PolicyConstraints:
    # World build tiles whose centers can be targeted through the current screen.
    position_tiles: torch.Tensor
    argument_by_action: torch.Tensor | None = None
    # Sparse conditional maps avoid a dense20x233x128x128 allocation per step.
    position_by_action_argument: dict[tuple[int,int],torch.Tensor] | None = None
    required_position_actions: tuple[int,...] = ()
    replace_native_locality_actions: tuple[int,...] = ()
    # Only the separately versioned human-box-state policy consumes this input.
    # The original Observation tensors and absent-state constraints stay intact.
    human_ui_state: torch.Tensor | None = None

    def blocks(self, *, action=None, argument=None, device=None):
        x=self.position_tiles
        if x.shape!=(128,128) or x.dtype!=torch.bool:
            raise ValueError('position constraints require bool128x128')
        if device is not None and x.device!=device:
            raise ValueError('constraint device differs from observation')
        overrides=self.position_overrides(device=device)
        if (action is None)!=(argument is None):raise ValueError('action and argument must be supplied together')
        if action is not None:
            if (action,argument) in overrides:x=x & overrides[action,argument]
            elif action in self.required_position_actions:
                raise ValueError('required conditional position support is missing')
        # Native token = coarse*256+fine, not y*128+x.
        return x.reshape(8,16,8,16).permute(0,2,1,3).reshape(64,256)

    def to(self, device):
        return PolicyConstraints(self.position_tiles.to(device),
            None if self.argument_by_action is None else self.argument_by_action.to(device),
            None if self.position_by_action_argument is None else
                {key:value.to(device) for key,value in self.position_by_action_argument.items()},
            self.required_position_actions,self.replace_native_locality_actions,
            None if self.human_ui_state is None else self.human_ui_state.to(device))

    def human_state(self, *, device=None):
        x=self.human_ui_state
        if x is None:return None
        if not isinstance(x,torch.Tensor) or x.shape!=(3,) or x.dtype!=torch.float32:
            raise ValueError('human UI state requires float32[3]')
        if device is not None and x.device!=device:
            raise ValueError('human UI state device differs from observation')
        if not bool(torch.isfinite(x).all()) or float(x[0]) not in (0.,1.):
            raise ValueError('human UI state requires finite values and a binary pending flag')
        if float(x[0])==0.:
            if bool((x!=0).any()):raise ValueError('inactive human UI state must be all zero')
        else:
            coordinates=x[1:]*4096
            if (bool((coordinates<16).any()) or bool((coordinates>4080).any()) or
                    bool(((coordinates-16).remainder(32)!=0).any())):
                raise ValueError('pending human UI corner must be a policy-grid world center')
        return x

    def position_overrides(self, *, device=None):
        if (not isinstance(self.required_position_actions,tuple) or
            len(set(self.required_position_actions))!=len(self.required_position_actions) or
            any(type(a) is not int or a not in (5,6,12,15) for a in self.required_position_actions)):
            raise ValueError('invalid required position actions')
        if (not isinstance(self.replace_native_locality_actions,tuple) or
            len(set(self.replace_native_locality_actions))!=len(self.replace_native_locality_actions) or
            any(type(a) is not int or a not in self.required_position_actions for a in self.replace_native_locality_actions)):
            raise ValueError('locality replacement requires complete conditional position support')
        maps=self.position_by_action_argument
        if maps is None:
            if self.required_position_actions:raise ValueError('required conditional position maps absent')
            return {}
        if not isinstance(maps,dict):raise ValueError('conditional position maps require a dictionary')
        for key,value in maps.items():
            if (not isinstance(key,tuple) or len(key)!=2 or type(key[0]) is not int or
                type(key[1]) is not int or key[0] not in (5,6,12,15) or not 0<=key[1]<233):
                raise ValueError('invalid conditional position key')
            if value.shape!=(128,128) or value.dtype!=torch.bool:
                raise ValueError('conditional position constraints require bool128x128')
            if device is not None and value.device!=device:
                raise ValueError('conditional constraint device differs from observation')
        return maps

    def arguments(self, *, device=None):
        x=self.argument_by_action
        if x is not None:
            if x.shape!=(20,233) or x.dtype!=torch.bool:raise ValueError('argument constraints require bool20x233')
            if device is not None and x.device!=device:raise ValueError('argument constraint device differs')
        return x
