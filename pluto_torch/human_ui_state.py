"""Opt-in human control state; never part of the recovered Pluto input schema."""
from copy import deepcopy

UI_INTERFACE = 'human-native-fixed-camera-box-v4'
UI_STATE_PROFILE = 'human-box-persistent-corner-v1'
UI_ADAPTER_PROFILE = 'human-box-policy-context-v1'
UI_STATE_SPEC = {
    'profile': UI_STATE_PROFILE,
    'features': ['box_pending', 'first_corner_world_x_over_4096', 'first_corner_world_y_over_4096'],
    'shape': [3], 'dtype': 'float32', 'world_coordinate_scale': 4096,
    'inactive_value': [0.0, 0.0, 0.0],
    'pending_corner': 'retained first decision corner until completion or rejection',
    'source': 'own controller planning state; no additional game information',
}


def adapter_manifest(hidden_size):
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError('positive integer UI adapter hidden size required')
    return {
        'profile': UI_ADAPTER_PROFILE, 'state_spec': deepcopy(UI_STATE_SPEC),
        'parameter': 'human_ui_adapter.weight', 'hidden_size': hidden_size,
        'architecture': 'bias-free-linear-residual-to-policy-hidden',
        'recurrent_state_modified': False, 'critic_receives_UI_context': False,
        'initialization': 'zeros-without-RNG-consumption',
    }
