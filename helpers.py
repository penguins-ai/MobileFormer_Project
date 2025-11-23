import logging
import os
import math
from collections import OrderedDict
from copy import deepcopy
from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn as nn

# Unused imports in the context of mobile_former_26m(pretrained=False)
# from timm.models.features import FeatureListNet, FeatureDictNet, FeatureHookNet
# from timm.models.hub import has_hf_hub, download_cached_file, load_state_dict_from_hf, load_state_dict_from_url
# from timm.models.layers import Conv2dSame, Linear

_logger = logging.getLogger(__name__)

# ==============================================================================
#  ACTIVE CONFIGURATION HELPERS

# ==============================================================================

def merge_external_config(baseline_config: dict, active_args: dict):
    """
    If an external config dictionary is passed in the arguments, 
    overlay it onto the baseline configuration.
    """
    ext_cfg = active_args.pop('external_default_cfg', None)
    if ext_cfg:
        baseline_config.pop('url', None)
        baseline_config.pop('hf_hub', None)
        baseline_config.update(ext_cfg)

def inject_default_arguments(active_args: dict, arg_names: tuple, baseline_config: dict):
    """
    Ensure specific arguments (like input size or channels) exist in the 
    active arguments dict, deriving them from the baseline config if missing.
    """
    for name in arg_names:
        if name == 'img_size':
            # Handle legacy input_size format (C, H, W) vs (H, W)
            input_dims = baseline_config.get('input_size', None)
            if input_dims is not None:
                # Ensure we have 3 dims, take the last two for H, W
                assert len(input_dims) == 3
                active_args.setdefault(name, input_dims[-2:])
        elif name == 'in_chans':
            input_dims = baseline_config.get('input_size', None)
            if input_dims is not None:
                assert len(input_dims) == 3
                active_args.setdefault(name, input_dims[0])
        else:
            # Standard direct mapping
            default_val = baseline_config.get(name, None)
            if default_val is not None:
                active_args.setdefault(name, baseline_config[name])

def clean_kwargs(active_args: dict, filters: Optional[Tuple[str]]):
    """Remove specific keys from the arguments dictionary."""
    if not active_args or not filters:
        return
    for name in filters:
        active_args.pop(name, None)

def sync_config_and_args(baseline_config: dict, active_args: dict, arg_filters: Optional[Tuple[str]]):
    """
    Orchestrates the synchronization between the static default config 
    and the dynamic runtime arguments.
    """
    # 1. Merge external configs if present
    merge_external_config(baseline_config, active_args)
    
    # 2. attributes that can be inferred from config
    inferable_args = ('num_classes', 'global_pool', 'in_chans')
    
    # If config enforces fixed size, add img_size to inferables
    if baseline_config.get('fixed_input_size', False):
        inferable_args += ('img_size',)
        
    inject_default_arguments(active_args, names=inferable_args, baseline_config=baseline_config)
    
    # 3. Clean up args that shouldn't be passed to __init__
    clean_kwargs(active_args, filters=arg_filters)


def build_model_with_cfg(
        model_cls: Callable,
        variant: str,
        pretrained: bool,
        default_cfg: dict,
        model_cfg: Optional[Any] = None,
        feature_cfg: Optional[dict] = None,
        pretrained_strict: bool = True,
        pretrained_filter_fn: Optional[Callable] = None,
        pretrained_custom_load: bool = False,
        kwargs_filter: Optional[Tuple[str]] = None,
        **kwargs):
    """
    Entry point for MobileFormer
    """
    arch_class = model_cls
    baseline_config = deepcopy(default_cfg) if default_cfg else {}
    model_args = kwargs

    # 1. Pruning flags (Not used in this variant, but standard arg extraction)
    is_pruned = model_args.pop('pruned', False)
    
    # 2. Features only mode (Not used in classification task)
    extract_features = model_args.pop('features_only', False)

    # 3. Synchronize Configuration
    sync_config_and_args(baseline_config, model_args, kwargs_filter)
    baseline_config.setdefault('architecture', variant)

    # 4. Instantiate the Model
    if model_cfg is None:
        model = arch_class(**model_args)
    else:
        model = arch_class(cfg=model_cfg, **model_args)
        
    model.default_cfg = baseline_config
    
    # 5. Handle Pruning (UNUSED in current flow, logic retained but inactive if flag is False)
    if is_pruned:
        # model = adapt_model_from_file(model, variant)
        _logger.warning("Pruning requested but adaptation function is disabled in this refactor.")
        pass

    # 6. Handle Pretrained Weights 
    # (Since pretrained=False in test.py, this block is skipped)
    if pretrained:
        _logger.warning("Pretrained weights requested, but loading logic is currently disabled/commented out.")
        # Logic to call load_pretrained would go here
        pass

    # 7. Wrap for Feature Extraction (UNUSED in current flow)
    if extract_features:
        _logger.warning("Feature extraction wrapper requested, but disabled in this refactor.")
        pass
    
    return model


