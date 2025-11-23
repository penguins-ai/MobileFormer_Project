"""Hybrid CNN-Transformer Architecture

PyTorch implementation combining convolutional and transformer-style
components for efficient mobile vision.

Reference: Mobile-Former: Bridging MobileNet and Transformer (CVPR 2022)
           https://arxiv.org/abs/2108.05895
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from helpers import build_model_with_cfg
from registry import register_model
from core_blocks import (HybridConvolutionalBlock, HybridConvolutionalBlock3, 
                          ensure_divisible, FusionClassificationHead, SpatialToGlobalBridge)

__all__ = ['HybridCNNTransformer']


def _config(url='', **kwargs):
    """Create model configuration dictionary."""
    return {
        'url': url, 'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': (1, 1),
        'crop_pct': 0.875, 'interpolation': 'bilinear',
        'mean': IMAGENET_DEFAULT_MEAN, 'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'conv_stem', 'classifier': 'classifier',
        **kwargs
    }


default_configs = {
    'default': _config(url=''),
}


class MobileFormer(nn.Module):
    """Hybrid architecture combining CNN and Transformer components.
    
    This model processes images through alternating convolutional blocks
    and global token interactions, enabling efficient mobile inference
    while maintaining strong performance.
    """
    
    def __init__(self, arch_spec, n_classes=1000, img_sz=224, width_mul=1., 
                 inp_ch=3, stem_ch=16, final_feat=1280, dw_variant='dw', 
                 kern_cfg=(3, 3), cnn_exp_cfg=(6, 4), ch_group=1, se_cfg=[2, 0, 2, 0],
                 tok_idx=0, param_red=4, tok_ch=128, n_tok=6, cls_tok_n=1, 
                 final_act='relu', final_exp=6, bridge_mode='mlp', 
                 dyn_cfg=[False, False, False], bridge_norm='post', use_ffn=False, 
                 bridge_skip=False, bridge_drop=[0.0, 0.0], mlp_exp=4, 
                 cls_drop=0., stoch_depth=0., cnn_stoch=0., n_attn_heads=2,
                 skip_proj=True):
        super().__init__()
        
        cnn_stoch = stoch_depth
        ch_div = 8 if width_mul > 1.01 else 4
        self.n_classes = n_classes
        
        # Learnable global tokens
        self.glob_tokens = nn.Embedding(n_tok, tok_ch)
        
        # Stem convolution
        self.stem_layer = nn.Sequential(
            nn.Conv2d(inp_ch, stem_ch, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True)
        )
        cur_ch = stem_ch
        
        # Build architecture blocks
        n_blocks = len(arch_spec)
        cur_res = img_sz * img_sz // 4
        block_list = []
        
        for idx, spec in enumerate(arch_spec):
            block_name, e1, c, n_repeat, s, e2 = spec
            block_cls = eval(block_name)
            
            exp_tuple = (e1, e2)
            out_ch = ensure_divisible(
                c * width_mul, ch_div
            ) if idx > 0 else ensure_divisible(
                c * width_mul, 4
            )
            
            drop_prob = stoch_depth * (idx + 1) / n_blocks
            cnn_drop_prob = cnn_stoch * (idx + 1) / n_blocks
            
            block_list.append(block_cls(
                cur_ch, out_ch, s, exp_tuple, kern_sz=kern_cfg,
                dw_type=dw_variant, ch_groups=ch_group, se_cfg=se_cfg,
                tok_idx=tok_idx, param_red=param_red, tok_ch=tok_ch, 
                n_tok=n_tok, spat_res=cur_res, bridge_mode=bridge_mode,
                dyn_cfg=dyn_cfg, use_ffn=use_ffn, bridge_skip=bridge_skip,
                mlp_exp=mlp_exp, norm_pos=bridge_norm, drop_p=drop_prob, 
                cnn_drop=cnn_drop_prob, n_heads=n_attn_heads, skip_proj=skip_proj,
            ))
            cur_ch = out_ch
            
            if s == 2:
                cur_res = cur_res // 4
                
            for i in range(1, n_repeat):
                block_list.append(block_cls(
                    cur_ch, out_ch, 1, exp_tuple, kern_sz=kern_cfg,
                    dw_type=dw_variant, ch_groups=ch_group, se_cfg=se_cfg,
                    tok_idx=tok_idx, param_red=param_red, tok_ch=tok_ch, 
                    n_tok=n_tok, spat_res=cur_res, bridge_mode=bridge_mode,
                    dyn_cfg=dyn_cfg, use_ffn=use_ffn, bridge_skip=bridge_skip,
                    mlp_exp=mlp_exp, norm_pos=bridge_norm, drop_p=drop_prob, 
                    cnn_drop=cnn_drop_prob, n_heads=n_attn_heads, skip_proj=skip_proj,
                ))
                cur_ch = out_ch
                
        self.feat_extractor = nn.Sequential(*block_list)
        
        # Final S2G bridge
        self.final_s2g = SpatialToGlobalBridge(
            cur_ch, mode=bridge_mode, tok_ch=tok_ch, n_tok=n_tok,
            spat_res=cur_res, use_dyn=dyn_cfg[0], norm_pos=bridge_norm, 
            drop_p=stoch_depth, n_heads=n_attn_heads
        )
        
        # Classification head
        self.cls_head = FusionClassificationHead(
            cur_ch, mid_ch=final_feat, ch_exp=final_exp, n_classes=n_classes,
            drop_rate=cls_drop, branch_drop=bridge_drop, ch_groups=ch_group, 
            tok_ch=tok_ch, cls_tok_num=cls_tok_n, final_act=final_act,
            tok_idx=tok_idx, param_red=param_red
        )
        
        # Weight initialization
        self._init_weights()

    def _init_weights(self):
        """Initialize model parameters with appropriate distributions."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                fan = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / fan))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

    def forward(self, img):
        """Forward pass through the hybrid network.
        
        Args:
            img: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Classification logits of shape (batch, num_classes)
        """
        bs, _, _, _ = img.shape
        
        # Setup tokens for batch
        tok_w = self.glob_tokens.weight
        tok_batch = tok_w[None].repeat(bs, 1, 1).clone()
        tok_batch = tok_batch.permute(1, 0, 2)
        
        # Forward pass
        feat = self.stem_layer(img)
        feat, tok_batch = self.feat_extractor((feat, tok_batch))
        tok_batch, attn_w = self.final_s2g((feat, tok_batch))
        pred = self.cls_head((feat, tok_batch))
        
        return pred


def _build_hybrid_model(name, pretrained=False, **kwargs):
    """Construct hybrid CNN-Transformer model with specified configuration."""
    mdl = build_model_with_cfg(
        HybridCNNTransformer, name, pretrained,
        default_cfg=default_configs['default'],
        **kwargs
    )
    print(mdl)
    return mdl


# Shared hyperparameters across variants
shared_params = dict(
    cnn_stoch=0.1,
    dw_variant='dw',
    kern_cfg=(3, 3),
    cnn_exp_cfg=(6, 4),
    cls_tok_n=1,
    tok_idx=0,
    param_red=4,
    n_attn_heads=2,
    bridge_norm='post',
    mlp_exp=4,
    bridge_skip=False,
    bridge_drop=[0., 0.],
    final_act='relu',
    skip_proj=True,
)



@register_model
def mobile_former_26m(pretrained=False, **kwargs):
    """Smallest model variant - 26M parameters.
    
    This is the ONLY model variant actually used in the codebase.
    """
    
    arch = [
        # block_type, exp1, channels, n_repeat, stride, exp2
        ['HybridConvolutionalBlock3', 3, 12, 1, 2, 0],  # 56x56
        ['HybridConvolutionalBlock', 3, 12, 1, 1, 3],
        ['HybridConvolutionalBlock3', 6, 24, 1, 2, 4],  # 28x28
        ['HybridConvolutionalBlock', 3, 24, 1, 1, 3],
        ['HybridConvolutionalBlock3', 6, 48, 1, 2, 4],  # 14x14
        ['HybridConvolutionalBlock', 4, 48, 1, 1, 4],
        ['HybridConvolutionalBlock', 6, 64, 1, 1, 4],
        ['HybridConvolutionalBlock3', 6, 96, 1, 2, 4],  # 7x7
        ['HybridConvolutionalBlock', 6, 96, 1, 1, 4],
    ]
    
    params = dict(
        arch_spec=arch,
        width_mul=1.0,
        se_cfg=[2, 0, 2, 0],
        ch_group=4,
        bridge_mode='attn',
        dyn_cfg=[True, False, False],
        use_ffn=True,
        final_feat=1024,
        stem_ch=8,
        n_tok=3,
        tok_ch=128,
        **shared_params,
        **kwargs,
    )
    
    mdl = _build_hybrid_model("mobile_former_26m", pretrained, **params)
    return mdl