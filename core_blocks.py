"""Core building blocks for hybrid CNN-Transformer architecture

PyTorch implementation of modular components combining convolutional
and attention-based processing.

Reference: Mobile-Former: Bridging MobileNet and Transformer (CVPR 2022)
           https://arxiv.org/abs/2108.05895
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath


def ensure_divisible(val, div, min_val=None):
    """Ensure channel counts are divisible by a specified value.
    
    Adapted from TensorFlow MobileNet implementation to maintain
    compatibility with efficient hardware operations.
    """
    min_val = div if min_val is None else min_val
    result = max(min_val, int(val + div / 2) // div * div)
    # Ensure we don't reduce by more than 10%
    result = result + div if result < 0.9 * val else result
    return result


class HardSigmoid(nn.Module):
    """Hard sigmoid activation with configurable maximum."""
    
    def __init__(self, inplace=True, max_val=1):
        super().__init__()
        self.max_val = max_val
        self.relu6 = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu6(x + 3) * self.max_val / 6


class HardSwish(nn.Module):
    """Hard swish activation function."""
    
    def __init__(self, inplace=True):
        super().__init__()
        self.hard_sigmoid = HardSigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.hard_sigmoid(x)


class SpatialChannelShuffle(nn.Module):
    """Shuffle channels across groups for better information flow."""
    
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        b, c, h, w = x.size()
        c_per_group = c // self.groups
        
        # Reshape to separate groups
        x = x.view(b, self.groups, c_per_group, h, w)
        # Transpose groups and channels
        x = x.transpose(1, 2).contiguous()
        # Flatten back
        return x.view(b, -1, h, w)


class AdaptiveReLU(nn.Module):
    """Dynamic ReLU.
    
    Modes:
        -1: No activation
         0: Standard ReLU
         1: SE-style scaling
         2: Dual-coefficient dynamic ReLU
    """
    
    def __init__(self, mode=2, use_bias=False, scale_factor=2., se_relu=False):
        super().__init__()
        assert -1 <= mode <= 2, "Mode must be -1, 0, 1, or 2"
        self.mode = mode
        self.scale_factor = scale_factor
        
        use_serelu = se_relu and mode == 1
        self.base_activation = nn.ReLU6(inplace=True) if mode == 0 or use_serelu else nn.Sequential()

    def forward(self, x):
        # Handle tuple input (features, coefficients)
        if isinstance(x, tuple):
            feat, coeff = x
        else:
            feat = x
            
        feat = self.base_activation(feat)
        
        if self.mode == 1:  # SE-style
            coeff = coeff * self.scale_factor
            feat = feat * coeff
        elif self.mode == 2:  # Dynamic ReLU with dual coefficients
            _, C, _, _ = coeff.shape
            alpha, beta = torch.split(coeff, [C//2, C//2], dim=1)
            alpha = (alpha - 0.5) * self.scale_factor + 1.0  # Range [0, 2]
            beta = (beta - 0.5) * self.scale_factor          # Range [-1, 1]
            feat = torch.max(feat * alpha, feat * beta)
            
        return feat


class ParameterGenerator(nn.Module):
    """Generate dynamic parameters from global tokens for adaptive layers."""
    
    def __init__(self, tok_dim, out_dim, token_idx=0, reduction=4):
        super().__init__()
        self.token_idx = token_idx
        squeeze_dim = tok_dim // reduction
        
        self.generator = nn.Sequential(
            nn.Linear(tok_dim, squeeze_dim),
            nn.ReLU(inplace=True),
            nn.Linear(squeeze_dim, out_dim),
            HardSigmoid()
        )

    def forward(self, x):
        # Handle tuple input (tokens, attention_map)
        tokens, attn_map = x if isinstance(x, tuple) else (x, None)
            
        if self.token_idx == -1:
            # Use attention-weighted aggregation
            hp = self.generator(tokens).permute(1, 2, 0)
            bs, T, H, W = attn_map.shape
            attn_map = attn_map.view(bs, T, H * W)
            hp = torch.matmul(hp, attn_map)
            return hp.view(bs, -1, H, W)
        else:
            # Use specific token
            tok = tokens[self.token_idx]
            h = self.generator(tok)
            return torch.unsqueeze(torch.unsqueeze(h, 2), 3)


# ============================================================================
# UNUSED: MaximalDepthwiseConv - only used if depthwise_type='maxdw'
# mobile_former_26m uses depthwise_type='dw', so this is never called
# ============================================================================
# class MaximalDepthwiseConv(nn.Module):
#     """Depthwise convolution using maximum of horizontal and vertical filters."""
#     
#     def __init__(self, inp_ch, out_ch, stride):
#         super().__init__()
#         self.inp_ch = inp_ch
#         self.out_ch = out_ch
#         
#         self.horiz_conv = nn.Sequential(
#             nn.Conv2d(inp_ch, out_ch, (3, 1), stride, (1, 0), 
#                      bias=False, groups=inp_ch),
#             nn.BatchNorm2d(out_ch)
#         )
#         self.vert_conv = nn.Sequential(
#             nn.Conv2d(inp_ch, out_ch, (1, 3), stride, (0, 1), 
#                      bias=False, groups=inp_ch),
#             nn.BatchNorm2d(out_ch)
#         )
# 
#     def forward(self, x):
#         h_out = self.horiz_conv(x)
#         v_out = self.vert_conv(x)
#         return torch.max(h_out, v_out)


# ============================================================================
# UNUSED: ImageToTokenAttention - simpler/older version, never used
# The architecture uses SpatialToGlobalBridge instead
# ============================================================================
# class ImageToTokenAttention(nn.Module):
#     """Aggregate spatial features into global tokens via attention mechanism."""
#     
#     def __init__(self, feat_ch, tok_ch=128, n_tok=6, 
#                  spat_res=0, norm_pos='post', drop_p=0.):
#         super().__init__()
#         n_heads = 2
#         self.scale = (feat_ch // n_heads) ** -0.5
#         
#         self.q_proj = nn.Linear(tok_ch, feat_ch)
#         self.out_proj = nn.Linear(feat_ch, tok_ch)
#         self.norm = nn.LayerNorm(tok_ch)
#         self.drop = DropPath(drop_p)
# 
#     def forward(self, x):
#         spatial, tokens = x
#         bs, C, _, _ = spatial.shape
#         
#         q = self.q_proj(tokens).permute(1, 0, 2)
#         k = spatial.view(bs, C, -1)
#         
#         attn = (q @ k) * self.scale
#         attn_w = attn.softmax(dim=-1)
#         agg = (attn_w @ k.permute(0, 2, 1))
#         
#         out_tok = self.out_proj(agg.permute(1, 0, 2))
#         tokens = tokens + self.drop(out_tok)
#         tokens = self.norm(tokens)
#         
#         return tokens


class SpatialToGlobalBridge(nn.Module):
    """Bridge local spatial features to global token representations."""
    
    def __init__(self, ch, mode='mlp', tok_ch=128, n_tok=6, spat_res=0, 
                 n_heads=2, use_dyn=False, norm_pos='post', drop_p=0.,
                 skip_proj=True):
        super().__init__()
        
        print(f'SpatialToGlobal: {n_heads} heads, channels: {ch}, tokens: {tok_ch}')
        
        self.n_heads = n_heads
        self.n_tok = n_tok
        self.mode = mode
        self.use_dyn = use_dyn
        self.skip_proj = skip_proj
        
        if self.use_dyn:
            self.dyn_scale = 2.0
            self.dyn_weights = nn.Sequential(
                nn.Linear(tok_ch, ch),
                HardSigmoid(),
            )
        
        if 'mlp' in mode:
            self.mlp = nn.Linear(spat_res, n_tok)
            
        if 'attn' in mode:
            self.scale = (ch // n_heads) ** -0.5
            self.q_proj = nn.Linear(tok_ch, ch)
            
        self.out_proj = nn.Linear(ch, tok_ch)
        self.norm = nn.LayerNorm(tok_ch)
        self.drop = DropPath(drop_p)
        
        if not self.skip_proj:
            self.k_proj = nn.Conv2d(ch, ch, 1, 1, 0, bias=False)
            self.v_proj = nn.Conv2d(ch, ch, 1, 1, 0, bias=False)

    def forward(self, x):
        spatial, tokens = x
        bs, C, H, W = spatial.shape
        T, _, _ = tokens.shape
        attn_map = None
        
        if 'mlp' in self.mode:
            t_agg = self.mlp(spatial.view(bs, C, -1)).permute(2, 0, 1)
            
        if 'attn' in self.mode:
            q = self.q_proj(tokens).view(T, bs, self.n_heads, -1).permute(1, 2, 0, 3)
            
            if self.skip_proj:
                k = spatial.view(bs, self.n_heads, -1, H * W)
                attn = (q @ k) * self.scale
                attn_w = attn.softmax(dim=-1)
                out = (attn_w @ k.transpose(-1, -2))
            else:
                k = self.k_proj(spatial).view(bs, self.n_heads, -1, H * W)
                v = self.v_proj(spatial).view(bs, self.n_heads, -1, H * W)
                attn = (q @ k) * self.scale
                attn_w = attn.softmax(dim=-1)
                out = (attn_w @ v.transpose(-1, -2))
                
            attn_map = attn
            t_attn = out.permute(2, 0, 1, 3).reshape(T, bs, -1)
            
            if 'mlp' in self.mode:
                t_agg = t_agg + t_attn
            else:
                t_agg = t_attn
                
        if self.use_dyn:
            dyn = self.dyn_weights(tokens) * self.dyn_scale
            t_agg = t_agg * dyn
            
        proj = self.out_proj(t_agg)
        tokens = tokens + self.drop(proj)
        tokens = self.norm(tokens)
        
        if attn_map is not None:
            bs, Nh, _, HW = attn_map.shape
            attn_map = attn_map.view(bs, Nh, -1, H, W)
            
        return tokens, attn_map


class GlobalTokenProcessor(nn.Module):
    """Process global tokens through self-attention or MLP operations."""
    
    def __init__(self, mode='mlp', tok_ch=128, n_tok=6, mlp_exp=4, 
                 n_heads=4, use_dyn=False, use_ffn=False, norm_pos='post', drop_p=0.):
        super().__init__()
        
        print(f'GlobalProcessor: {n_heads} heads')
        
        self.mode = mode
        self.n_heads = n_heads
        self.n_tok = n_tok
        self.use_dyn = use_dyn
        self.use_ffn = use_ffn
        self.ffn_exp = 2
        
        if self.use_ffn:
            print('Using feedforward network')
            self.ffn = nn.Sequential(
                nn.Linear(tok_ch, tok_ch * self.ffn_exp),
                nn.GELU(),
                nn.Linear(tok_ch * self.ffn_exp, tok_ch)
            )
            self.ffn_norm = nn.LayerNorm(tok_ch)
            
        if self.use_dyn:
            self.dyn_scale = 2.0
            self.dyn_mod = nn.Sequential(
                nn.Linear(tok_ch, tok_ch),
                HardSigmoid(),
            )
            
        if 'mlp' in self.mode:
            self.tok_mix = nn.Sequential(
                nn.Linear(n_tok, n_tok * mlp_exp),
                nn.GELU(),
                nn.Linear(n_tok * mlp_exp, n_tok),
            )
            
        if 'attn' in self.mode:
            self.scale = (tok_ch // n_heads) ** -0.5
            self.q_trans = nn.Linear(tok_ch, tok_ch)
            
        self.ch_trans = nn.Linear(tok_ch, tok_ch)
        self.norm = nn.LayerNorm(tok_ch)
        self.drop = DropPath(drop_p)

    def forward(self, x):
        tokens = x
        T, bs, C = tokens.shape
        
        if 'mlp' in self.mode:
            mix = self.tok_mix(tokens.permute(1, 2, 0))
            t_agg = mix.permute(2, 0, 1)
            
        if 'attn' in self.mode:
            q = self.q_trans(tokens).view(T, bs, self.n_heads, -1).permute(1, 2, 0, 3)
            k = tokens.permute(1, 2, 0).view(bs, self.n_heads, -1, T)
            
            attn = (q @ k) * self.scale
            attn_w = attn.softmax(dim=-1)
            out = (attn_w @ k.transpose(-1, -2))
            
            t_attn = out.permute(2, 0, 1, 3).reshape(T, bs, -1)
            t_agg = t_agg + t_attn if 'mlp' in self.mode else t_attn
            
        if self.use_dyn:
            mod = self.dyn_mod(tokens) * self.dyn_scale
            t_agg = t_agg * mod
            
        trans = self.ch_trans(t_agg)
        tokens = tokens + self.drop(trans)
        tokens = self.norm(tokens)
        
        if self.use_ffn:
            ffn_out = self.ffn(tokens)
            tokens = tokens + ffn_out
            tokens = self.ffn_norm(tokens)
            
        return tokens


class GlobalToSpatialBridge(nn.Module):
    """Bridge global token representations back to spatial features."""
    
    def __init__(self, ch, spat_res=0, mode='mlp', tok_ch=128, n_tok=6, 
                 n_heads=2, use_dyn=False, drop_p=0., skip_proj=True):
        super().__init__()
        
        print(f'GlobalToSpatial: {n_heads} heads, channels: {ch}, tokens: {tok_ch}')
        
        self.n_tok = n_tok
        self.n_heads = n_heads
        self.mode = mode
        self.use_dyn = use_dyn
        self.skip_proj = skip_proj
        
        if self.use_dyn:
            self.dyn_scale = 2.0
            self.dyn_mod = nn.Sequential(
                nn.Linear(tok_ch, ch),
                HardSigmoid(),
            )
            
        if 'mlp' in self.mode:
            self.mlp_exp = nn.Linear(n_tok, spat_res)
            
        if 'attn' in self.mode:
            self.scale = (ch // n_heads) ** -0.5
            self.k_trans = nn.Linear(tok_ch, ch)
            
        self.v_proj = nn.Linear(tok_ch, ch)
        self.drop = DropPath(drop_p)
        
        if not self.skip_proj:
            self.q_proj = nn.Conv2d(ch, ch, 1, 1, 0, bias=False)
            self.fuse = nn.Conv2d(ch, ch, 1, 1, 0, bias=False)

    def forward(self, x):
        spatial, tokens = x
        
        if self.use_dyn:
            mod = self.dyn_mod(tokens) * self.dyn_scale
            v = self.v_proj(tokens)
            v = (v * mod).permute(1, 2, 0)
        else:
            v = self.v_proj(tokens).permute(1, 2, 0)
            
        bs, C, H, W = spatial.shape
        
        if 'mlp' in self.mode:
            g_mlp = self.mlp_exp(v).view(bs, C, H, W)
            
        if 'attn' in self.mode:
            if self.skip_proj:
                q = spatial.view(bs, self.n_heads, -1, H * W).transpose(-1, -2)
            else:
                q = self.q_proj(spatial).view(bs, self.n_heads, -1, H * W).transpose(-1, -2)
                
            k = self.k_trans(tokens).permute(1, 2, 0).view(bs, self.n_heads, -1, self.n_tok)
            attn = (q @ k) * self.scale
            attn_w = attn.softmax(dim=-1)
            
            v_h = v.view(bs, self.n_heads, -1, self.n_tok)
            out = (attn_w @ v_h.transpose(-1, -2))
            g_attn = out.transpose(-1, -2).reshape(bs, C, H, W)
            
            if not self.skip_proj:
                g_attn = self.fuse(g_attn)
                
            g_mlp = g_mlp + g_attn if 'mlp' in self.mode else g_attn
            
        spatial = spatial + self.drop(g_mlp)
        return spatial


class HybridConvolutionalBlock3(nn.Module):
    """Hybrid block with dual inverted bottleneck structure and token interaction."""
    
    def __init__(self, inp_ch, out_ch, stride, exp_ratios, kern_sz=(3, 3), 
                 dw_type='dw', ch_groups=1, se_cfg=[2, 0, 2, 0], tok_idx=0, 
                 param_red=4, tok_ch=128, n_tok=6, spat_res=49, bridge_mode='mlp', 
                 dyn_cfg=[False, False, False], use_ffn=False, bridge_skip=False,
                 mlp_exp=4, norm_pos='post', drop_p=0., cnn_drop=0., n_heads=2, 
                 skip_proj=True):
        super().__init__()
        
        print(f'Block at resolution {spat_res}, conv-drop {cnn_drop:.4f}, mlp-drop {drop_p:.4f}')
        
        e1, e2 = exp_ratios if isinstance(exp_ratios, tuple) else (exp_ratios, 4)
        k1, k2 = kern_sz
        
        self.stride = stride
        self.tok_idx = tok_idx
        self.has_skip = stride == 1 and inp_ch == out_ch
        self.simple_mode = e1 == 1 or e2 == 0
        
        if self.simple_mode:
            if dw_type == 'dw':
                self.simple_path = nn.Sequential(
                    nn.Conv2d(inp_ch, inp_ch * e1, 3, stride, 1, groups=inp_ch, bias=False),
                    nn.BatchNorm2d(inp_ch * e1),
                    nn.ReLU6(inplace=True),
                    SpatialChannelShuffle(inp_ch) if ch_groups > 1 else nn.Sequential(),
                    nn.Conv2d(inp_ch * e1, out_ch, 1, 1, 0, groups=ch_groups, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
            elif dw_type == 'sepdw':
                self.simple_path = nn.Sequential(
                    nn.Conv2d(inp_ch, inp_ch * e1 // 2, (3, 1), (stride, 1), (1, 0), groups=inp_ch, bias=False),
                    nn.BatchNorm2d(inp_ch * e1 // 2),
                    nn.Conv2d(inp_ch * e1 // 2, inp_ch * e1, (1, 3), (1, stride), (0, 1), groups=inp_ch * e1 // 2, bias=False),
                    nn.BatchNorm2d(inp_ch * e1),
                    nn.ReLU6(inplace=True),
                    SpatialChannelShuffle(inp_ch) if ch_groups > 1 else nn.Sequential(),
                    nn.Conv2d(inp_ch * e1, out_ch, 1, 1, 0, groups=ch_groups, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
        else:
            self.se_cfg = se_cfg
            hid_ch1 = round(inp_ch * e1)
            hid_ch2 = round(out_ch * e2)
            
            # First depthwise
            if dw_type == 'dw':
                self.dw1 = nn.Sequential(
                    nn.Conv2d(inp_ch, hid_ch1, k1, stride, k1 // 2, groups=inp_ch, bias=False),
                    nn.BatchNorm2d(hid_ch1),
                    SpatialChannelShuffle(inp_ch) if ch_groups > 1 else nn.Sequential()
                )
            elif dw_type == 'sepdw':
                self.dw1 = nn.Sequential(
                    nn.Conv2d(inp_ch, hid_ch1 // 2, (3, 1), (stride, 1), (1, 0), groups=inp_ch, bias=False),
                    nn.BatchNorm2d(hid_ch1 // 2),
                    nn.Conv2d(hid_ch1 // 2, hid_ch1, (1, 3), (1, stride), (0, 1), groups=hid_ch1 // 2, bias=False),
                    nn.BatchNorm2d(hid_ch1),
                    SpatialChannelShuffle(inp_ch) if ch_groups > 1 else nn.Sequential()
                )
                
            mode1 = se_cfg[0]
            self.act1 = AdaptiveReLU(mode=mode1, scale_factor=2., se_relu=True)
            self.pgen1 = ParameterGenerator(
                tok_ch, hid_ch1 * mode1, token_idx=tok_idx, reduction=param_red
            ) if se_cfg[0] > 0 else nn.Sequential()
            
            self.pw1 = nn.Sequential(
                nn.Conv2d(hid_ch1, out_ch, 1, 1, 0, groups=ch_groups, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            self.act2 = AdaptiveReLU(mode=-1, scale_factor=2.)
            
            # Second depthwise
            if dw_type == 'dw':
                self.dw2 = nn.Sequential(
                    nn.Conv2d(out_ch, hid_ch2, k2, 1, k2 // 2, groups=out_ch, bias=False),
                    nn.BatchNorm2d(hid_ch2),
                    SpatialChannelShuffle(out_ch) if ch_groups > 1 else nn.Sequential()
                )
            elif dw_type == 'sepdw':
                self.dw2 = nn.Sequential(
                    nn.Conv2d(out_ch, hid_ch2 // 2, (3, 1), (1, 1), (1, 0), groups=out_ch, bias=False),
                    nn.BatchNorm2d(hid_ch2 // 2),
                    nn.Conv2d(hid_ch2 // 2, hid_ch2, (1, 3), (1, 1), (0, 1), groups=hid_ch2 // 2, bias=False),
                    nn.BatchNorm2d(hid_ch2),
                    SpatialChannelShuffle(out_ch) if ch_groups > 1 else nn.Sequential()
                )
                
            mode3 = se_cfg[2]
            self.act3 = AdaptiveReLU(mode=mode3, scale_factor=2., se_relu=True)
            self.pgen3 = ParameterGenerator(
                tok_ch, hid_ch2 * mode3, token_idx=tok_idx, reduction=param_red
            ) if se_cfg[2] > 0 else nn.Sequential()
            
            self.pw2 = nn.Sequential(
                nn.Conv2d(hid_ch2, out_ch, 1, 1, 0, groups=ch_groups, bias=False),
                nn.BatchNorm2d(out_ch)
            )
            mode4 = 1 if se_cfg[3] == 1 else -1
            self.act4 = AdaptiveReLU(mode=mode4, scale_factor=2.)
            self.pgen4 = ParameterGenerator(
                tok_ch, out_ch * mode4, token_idx=tok_idx, reduction=param_red
            ) if se_cfg[3] > 0 else nn.Sequential()
            
            self.res_drop = DropPath(cnn_drop)
            
            # Token bridges
            self.s2g = SpatialToGlobalBridge(
                inp_ch, mode=bridge_mode, tok_ch=tok_ch, n_tok=n_tok, 
                spat_res=spat_res, use_dyn=dyn_cfg[0], norm_pos=norm_pos,
                drop_p=drop_p, n_heads=n_heads, skip_proj=skip_proj,
            )
            
            self.g_proc = GlobalTokenProcessor(
                mode=bridge_mode, tok_ch=tok_ch, n_tok=n_tok, mlp_exp=mlp_exp,
                use_dyn=dyn_cfg[1], use_ffn=use_ffn, norm_pos=norm_pos, drop_p=drop_p
            )
            
            out_res = spat_res // (stride * stride)
            self.g2s = GlobalToSpatialBridge(
                out_ch, out_res, mode=bridge_mode, tok_ch=tok_ch, n_tok=n_tok,
                use_dyn=dyn_cfg[2], drop_p=drop_p, n_heads=n_heads, skip_proj=skip_proj,
            )

    def forward(self, x):
        feat, tok = x
        
        if self.simple_mode:
            out = self.simple_path(feat)
        else:
            # Token interaction
            tok, attn = self.s2g((feat, tok))
            tok = self.g_proc(tok)
            
            # First bottleneck
            out = self.dw1(feat)
            
            # Process attention map
            if self.tok_idx == -1:
                attn = attn.mean(dim=1)
                if self.stride > 1:
                    _, _, h, w = out.shape
                    attn = F.adaptive_avg_pool2d(attn, (h, w))
                attn = torch.softmax(attn, dim=1)
                
            if self.se_cfg[0] > 0:
                hp = self.pgen1((tok, attn))
                out = self.act1((out, hp))
            else:
                out = self.act1(out)
                
            out = self.pw1(out)
            out = self.act2(out)
            
            # Second bottleneck
            out_cp = out
            out = self.dw2(out)
            
            if self.se_cfg[2] > 0:
                hp = self.pgen3((tok, attn))
                out = self.act3((out, hp))
            else:
                out = self.act3(out)
                
            out = self.pw2(out)
            
            if self.se_cfg[3] > 0:
                hp = self.pgen4((tok, attn))
                out = self.act4((out, hp))
            else:
                out = self.act4(out)
                
            out = self.res_drop(out) + out_cp
            out = self.g2s((out, tok))
            
        if self.has_skip:
            out = out + feat
            
        return (out, tok)


class HybridConvolutionalBlock(nn.Module):
    """Hybrid block with single inverted bottleneck and token interaction."""
    
    def __init__(self, inp_ch, out_ch, stride, exp_ratios, kern_sz=(3, 3), 
                 dw_type='dw', ch_groups=1, se_cfg=[2, 0, 2, 0], tok_idx=0, 
                 param_red=4, tok_ch=128, n_tok=6, spat_res=49, bridge_mode='mlp', 
                 dyn_cfg=[False, False, False], use_ffn=False, bridge_skip=False,
                 mlp_exp=4, norm_pos='post', drop_p=0., cnn_drop=0., n_heads=2, 
                 skip_proj=True):
        super().__init__()
        
        print(f'Block at resolution {spat_res}, conv-drop {cnn_drop:.4f}, mlp-drop {drop_p:.4f}')
        
        e1, e2 = exp_ratios if isinstance(exp_ratios, tuple) else (exp_ratios, 4)
        k1, k2 = kern_sz
        
        self.stride = stride
        self.tok_idx = tok_idx
        self.bridge_skip = bridge_skip
        self.has_skip = stride == 1 and inp_ch == out_ch
        self.simple_mode = e1 == 1 or e2 == 0
        
        if self.simple_mode:
            self.simple_path = nn.Sequential(
                nn.Conv2d(inp_ch, inp_ch * e1, 3, stride, 1, groups=inp_ch, bias=False),
                nn.BatchNorm2d(inp_ch * e1),
                nn.ReLU6(inplace=True),
                SpatialChannelShuffle(inp_ch) if ch_groups > 1 else nn.Sequential(),
                nn.Conv2d(inp_ch * e1, out_ch, 1, 1, 0, groups=ch_groups, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.se_cfg = se_cfg
            hid_ch = round(inp_ch * e1)
            
            # Expansion
            self.exp_conv = nn.Sequential(
                nn.Conv2d(inp_ch, hid_ch, 1, 1, 0, groups=ch_groups, bias=False),
                nn.BatchNorm2d(hid_ch),
                SpatialChannelShuffle(ch_groups) if ch_groups > 1 else nn.Sequential()
            )
            
            mode1 = se_cfg[0]
            self.act1 = AdaptiveReLU(mode=mode1, scale_factor=2., se_relu=True)
            self.pgen1 = ParameterGenerator(
                tok_ch, hid_ch * mode1, token_idx=tok_idx, reduction=param_red
            ) if se_cfg[0] > 0 else nn.Sequential()
            
            # Depthwise
            self.dw_conv = nn.Sequential(
                nn.Conv2d(hid_ch, hid_ch, k1, stride, k1 // 2, groups=hid_ch, bias=False),
                nn.BatchNorm2d(hid_ch),
            )
            
            mode2 = se_cfg[2]
            self.act2 = AdaptiveReLU(mode=mode2, scale_factor=2., se_relu=True)
            self.pgen2 = ParameterGenerator(
                tok_ch, hid_ch * mode2, token_idx=tok_idx, reduction=param_red
            ) if se_cfg[2] > 0 else nn.Sequential()
            
            # Projection
            self.proj_conv = nn.Sequential(
                nn.Conv2d(hid_ch, out_ch, 1, 1, 0, groups=ch_groups, bias=False),
                nn.BatchNorm2d(out_ch),
                SpatialChannelShuffle(ch_groups) if ch_groups > 1 else nn.Sequential()
            )
            
            mode3 = 1 if se_cfg[3] == 1 else -1
            self.act3 = AdaptiveReLU(mode=mode3, scale_factor=2.)
            self.pgen3 = ParameterGenerator(
                tok_ch, out_ch * mode3, token_idx=tok_idx, reduction=param_red
            ) if se_cfg[3] > 0 else nn.Sequential()
            
            self.res_drop = DropPath(cnn_drop)
            
            # Token bridges
            self.s2g = SpatialToGlobalBridge(
                inp_ch, mode=bridge_mode, tok_ch=tok_ch, n_tok=n_tok, 
                spat_res=spat_res, use_dyn=dyn_cfg[0], norm_pos=norm_pos,
                drop_p=drop_p, n_heads=n_heads, skip_proj=skip_proj,
            )
            
            self.g_proc = GlobalTokenProcessor(
                mode=bridge_mode, tok_ch=tok_ch, n_tok=n_tok, mlp_exp=mlp_exp,
                use_dyn=dyn_cfg[1], use_ffn=use_ffn, norm_pos=norm_pos, drop_p=drop_p
            )
            
            out_res = spat_res // (stride * stride)
            self.g2s = GlobalToSpatialBridge(
                out_ch, out_res, mode=bridge_mode, tok_ch=tok_ch, n_tok=n_tok,
                use_dyn=dyn_cfg[2], drop_p=drop_p, n_heads=n_heads, skip_proj=skip_proj,
            )

    def forward(self, x):
        feat, tok = x
        
        if self.simple_mode:
            out = self.simple_path(feat)
            if self.has_skip:
                out = self.res_drop(out) + feat
        else:
            # Token interaction
            tok, attn = self.s2g((feat, tok))
            tok = self.g_proc(tok)
            
            # Convolution path
            out = self.exp_conv(feat)
            
            # Process attention map
            if self.tok_idx == -1:
                attn = attn.mean(dim=1)
                if self.stride > 1:
                    _, _, h, w = out.shape
                    attn = F.adaptive_avg_pool2d(attn, (h, w))
                attn = torch.softmax(attn, dim=1)
                
            if self.se_cfg[0] > 0:
                hp = self.pgen1((tok, attn))
                out = self.act1((out, hp))
            else:
                out = self.act1(out)
                
            out = self.dw_conv(out)
            
            if self.se_cfg[2] > 0:
                hp = self.pgen2((tok, attn))
                out = self.act2((out, hp))
            else:
                out = self.act2(out)
                
            out = self.proj_conv(out)
            
            if self.se_cfg[3] > 0:
                hp = self.pgen3((tok, attn))
                out = self.act3((out, hp))
            else:
                out = self.act3(out)
                
            # Skip connection and G2S bridge ordering
            if self.bridge_skip:
                out = self.g2s((out, tok))
                if self.has_skip:
                    out = self.res_drop(out) + feat
            else:
                if self.has_skip:
                    out = self.res_drop(out) + feat
                out = self.g2s((out, tok))
                
        return (out, tok)


class FusionClassificationHead(nn.Module):
    """Classification head that fuses spatial and token features."""
    
    def __init__(self, inp_ch, mid_ch=1280, ch_exp=6, n_classes=1000, 
                 drop_rate=0., branch_drop=[0.0, 0.0], ch_groups=1, tok_ch=128, 
                 cls_tok_num=1, final_act='relu', tok_idx=0, param_red=4):
        super().__init__()
        
        self.branch_drop = branch_drop
        self.cls_tok_num = cls_tok_num
        
        exp_ch = inp_ch * ch_exp
        self.exp_layer = nn.Sequential(
            SpatialChannelShuffle(ch_groups) if ch_groups > 1 else nn.Sequential(),
            nn.Conv2d(inp_ch, exp_ch, 1, 1, 0, groups=ch_groups, bias=False),
            nn.BatchNorm2d(exp_ch)
        )
        
        self.final_act = final_act
        act_mode = 2 if final_act == 'dyrelu' else 0
        self.act = AdaptiveReLU(mode=act_mode, scale_factor=2.)
        
        self.pgen = ParameterGenerator(
            tok_ch, exp_ch * act_mode, token_idx=tok_idx, reduction=param_red
        ) if final_act == 'dyrelu' else nn.Sequential()
        
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            HardSwish()
        )
        
        if cls_tok_num > 0:
            tok_dim = tok_ch * cls_tok_num
        elif cls_tok_num == 0:
            tok_dim = tok_ch
        else:
            tok_dim = 0
            
        self.fuse = nn.Sequential(
            nn.Linear(exp_ch + tok_dim, mid_ch),
            nn.BatchNorm1d(mid_ch),
            HardSwish()
        )
        
        self.cls_layer = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(mid_ch, n_classes)
        )

    def forward(self, x):
        feat, tok = x
        
        # Expand features
        feat = self.exp_layer(feat)
        
        # Apply activation (potentially dynamic)
        if self.final_act == 'dyrelu':
            hp = self.pgen(tok)
            feat = self.act((feat, hp))
        else:
            feat = self.act(feat)
            
        # Global pooling
        feat = self.pool(feat)
        feat = feat.view(feat.size(0), -1)
        
        # Collect components for fusion
        parts = [feat]
        
        if self.cls_tok_num == 0:
            avg_tok = torch.mean(F.relu6(tok), dim=0)
            parts.append(avg_tok)
        elif self.cls_tok_num < 0:
            pass  # No tokens
        else:
            for i in range(self.cls_tok_num):
                parts.append(tok[i])
                
        # Branch dropout during training
        if self.training and self.branch_drop[0] + self.branch_drop[1] > 1e-8:
            rand = torch.rand((feat.shape[0], 1), dtype=feat.dtype, device=feat.device)
            keep_feat = 1 - self.branch_drop[0]
            keep_tok = 1 - self.branch_drop[1]
            mask_feat = (keep_feat + rand).floor_()
            mask_tok = -((rand - keep_tok).floor_())
            parts[0] = parts[0].div(keep_feat) * mask_feat
            parts[1] = parts[1].div(keep_tok) * mask_tok
            
        # Fuse and classify
        fused = torch.cat(parts, dim=1)
        fused = self.fuse(fused)
        logits = self.cls_layer(fused)
        
        return logits