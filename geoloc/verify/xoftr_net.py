"""XoFTR network, inference only: "XoFTR: Cross-modal Feature Matching Transformer" (Tuzcuoglu et al., CVPRW 2024).

Vendored from github.com/OnderT/XoFTR at commit e9635d8 (the commit the MINIMA repository pins as its
third_party/XoFTR submodule), Apache-2.0. Files: src/xoftr/{xoftr.py, backbone/resnet.py,
utils/position_encoding.py, xoftr_module/{linear_attention, transformer, coarse_matching, fine_process,
fine_matching}.py}. Changes: einops `rearrange` replaced by the equivalent torch reshapes (no einops dependency);
the config is a plain dict (CONFIG below, the inference values of MINIMA's src/config/default.py). Module and parameter
names are unchanged, so the MINIMA checkpoint (minima_xoftr.ckpt, keys prefixed `matcher.`) loads with strict keys.

Training mode (fine-tuning, scripts/train_matcher.py): `net.set_supervised(True)` switches the coarse and fine matching
to upstream's training branches (the softmax matrices with gradients, the coarse matches randomly sampled and padded
with the ground-truth matches `spv_b_ids / spv_i_ids / spv_j_ids`, the fine confidence matrix and the un-detached
sub-pixel points `mkpts0_f_train / mkpts1_f_train`). Supervision and loss: geoloc/synth/{supervision,loss}.py. With the
flag off (the default) the output is identical to the inference-only network (tests/test_xoftr.py).

    net = XoFTR(CONFIG); net.load_state_dict(state); net.eval()
    data = {"image0": (1, 1, H0, W0) in [0, 1], "image1": (1, 1, H1, W1)}; net(data)
    data["mkpts0_f"], data["mkpts1_f"], data["mconf_f"]      # (M, 2) px (LoFTR convention), (M,)
H and W must be multiples of 8.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# MINIMA src/config/default.py (inference): RESOLUTION (8, 2), windows 5 / 3, coarse thr 0.3, fine thr 0.1
CONFIG = {
    "resolution": (8, 2), "fine_window_size": 5, "medium_window_size": 3,
    "resnet": {"initial_dim": 128, "block_dims": [128, 196, 256]},
    "coarse": {"inference": True, "d_model": 256, "d_ffn": 256, "nhead": 8, "layer_names": ["self", "cross"] * 4,
               "attention": "linear"},
    "match_coarse": {"inference": True, "d_model": 256, "thr": 0.3, "border_rm": 2, "match_type": "dual_softmax",
                     "dsmax_temperature": 0.1},
    "fine": {"denser": False, "inference": True, "dsmax_temperature": 0.1, "thr": 0.1, "mlp_hidden_dim_coef": 2,
             "nhead_fine_level": 8, "nhead_medium_level": 7},
}
INF = 1e9


# ---- backbone/resnet.py -----------------------------------------------------------------------------------------

def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.conv2 = conv3x3(planes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None if stride == 1 else nn.Sequential(conv1x1(in_planes, planes, stride=stride),
                                                                 nn.BatchNorm2d(planes))

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.downsample is not None:
            x = self.downsample(x)
        return self.relu(x + y)


class ResNet_8_2(nn.Module):
    """ResNet, outputs at 1/8, 1/4 and 1/2."""

    def __init__(self, config):
        super().__init__()
        initial_dim, block_dims = config["initial_dim"], config["block_dims"]
        self.in_planes = initial_dim
        self.conv1 = nn.Conv2d(1, initial_dim, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(initial_dim)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(BasicBlock, block_dims[0], stride=1)  # 1/2
        self.layer2 = self._make_layer(BasicBlock, block_dims[1], stride=2)  # 1/4
        self.layer3 = self._make_layer(BasicBlock, block_dims[2], stride=2)  # 1/8
        self.layer3_outconv = conv1x1(block_dims[2], block_dims[2])

    def _make_layer(self, block, dim, stride=1):
        layers = (block(self.in_planes, dim, stride=stride), block(dim, dim, stride=1))
        self.in_planes = dim
        return nn.Sequential(*layers)

    def forward(self, x):
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        return self.layer3_outconv(x3), x2, x1


# ---- utils/position_encoding.py ---------------------------------------------------------------------------------

class PositionEncodingSine(nn.Module):
    """2-D sinusoidal position encoding; max_shape 256 at 1/8 = 2048 px."""

    def __init__(self, d_model, max_shape=(256, 256)):
        super().__init__()
        pe = torch.zeros((d_model, *max_shape))
        y_position = torch.ones(max_shape).cumsum(0).float().unsqueeze(0)
        x_position = torch.ones(max_shape).cumsum(1).float().unsqueeze(0)
        div_term = torch.exp(torch.arange(0, d_model // 2, 2).float() * (-math.log(10000.0) / (d_model // 2)))
        div_term = div_term[:, None, None]
        pe[0::4, :, :] = torch.sin(x_position * div_term)
        pe[1::4, :, :] = torch.cos(x_position * div_term)
        pe[2::4, :, :] = torch.sin(y_position * div_term)
        pe[3::4, :, :] = torch.cos(y_position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, :, :x.size(2), :x.size(3)]


# ---- xoftr_module/linear_attention.py, transformer.py -----------------------------------------------------------

class LinearAttention(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        Q = F.elu(queries) + 1
        K = F.elu(keys) + 1
        if q_mask is not None:
            Q = Q * q_mask[:, :, None, None]
        if kv_mask is not None:
            K = K * kv_mask[:, :, None, None]
            values = values * kv_mask[:, :, None, None]
        v_length = values.size(1)
        values = values / v_length
        KV = torch.einsum("nshd,nshv->nhdv", K, values)
        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)
        return (torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length).contiguous()


class LoFTREncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, attention="linear"):
        super().__init__()
        if attention != "linear":
            raise ValueError("only linear attention is vendored (the MINIMA checkpoint uses it)")
        self.dim = d_model // nhead
        self.nhead = nhead
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.attention = LinearAttention()
        self.merge = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d_model * 2, d_model * 2, bias=False), nn.ReLU(True),
                                 nn.Linear(d_model * 2, d_model, bias=False))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, source, x_mask=None, source_mask=None):
        bs = x.size(0)
        query = self.q_proj(x).view(bs, -1, self.nhead, self.dim)
        key = self.k_proj(source).view(bs, -1, self.nhead, self.dim)
        value = self.v_proj(source).view(bs, -1, self.nhead, self.dim)
        message = self.attention(query, key, value, q_mask=x_mask, kv_mask=source_mask)
        message = self.norm1(self.merge(message.view(bs, -1, self.nhead * self.dim)))
        message = self.norm2(self.mlp(torch.cat([x, message], dim=2)))
        return x + message


class LocalFeatureTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.d_model = config["d_model"]
        self.layer_names = config["layer_names"]
        layer = LoFTREncoderLayer(config["d_model"], config["nhead"], config["attention"])
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(len(self.layer_names))])

    def forward(self, feat0, feat1, mask0=None, mask1=None):
        for layer, name in zip(self.layers, self.layer_names):
            if name == "self":
                feat0 = layer(feat0, feat0, mask0, mask0)
                feat1 = layer(feat1, feat1, mask1, mask1)
            else:
                feat0 = layer(feat0, feat1, mask0, mask1)
                feat1 = layer(feat1, feat0, mask1, mask0)
        return feat0, feat1


# ---- xoftr_module/coarse_matching.py (inference) ----------------------------------------------------------------

def mask_border(m, b: int, v):
    """Set the b-cell border of m [N, H0, W0, H1, W1] to v, in place."""
    if b <= 0:
        return
    m[:, :b] = v
    m[:, :, :b] = v
    m[:, :, :, :b] = v
    m[:, :, :, :, :b] = v
    m[:, -b:] = v
    m[:, :, -b:] = v
    m[:, :, :, -b:] = v
    m[:, :, :, :, -b:] = v


class CoarseMatching(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.thr = config["thr"]
        self.border_rm = config["border_rm"]
        self.final_proj = nn.Linear(config["d_model"], config["d_model"], bias=True)
        self.temperature = config["dsmax_temperature"]
        self.supervised = False                                   # set_supervised(): the training branches
        self.train_coarse_percent = float(config.get("train_coarse_percent", 0.3))
        self.train_pad_num_gt_min = int(config.get("train_pad_num_gt_min", 200))

    def forward(self, feat_c0, feat_c1, data):
        feat_c0 = self.final_proj(feat_c0)
        feat_c1 = self.final_proj(feat_c1)
        if self.supervised:                       # fp32 for the softmaxes, whatever the autocast
            with torch.autocast(device_type=feat_c0.device.type, enabled=False):
                f0, f1 = (f.float() / f.shape[-1] ** .5 for f in (feat_c0, feat_c1))
                sim_matrix = torch.einsum("nlc,nsc->nls", f0, f1) / self.temperature
                conf_0_to_1, conf_1_to_0 = F.softmax(sim_matrix, 2), F.softmax(sim_matrix, 1)
            data.update({"conf_matrix_0_to_1": conf_0_to_1, "conf_matrix_1_to_0": conf_1_to_0})
            data.update(**self.get_coarse_match_training(conf_0_to_1, conf_1_to_0, data))
            return
        feat_c0, feat_c1 = (f / f.shape[-1] ** .5 for f in (feat_c0, feat_c1))
        sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature
        data.update(**self.get_coarse_match_inference(sim_matrix, data))

    @torch.no_grad()
    def get_coarse_match_training(self, conf_0_to_1, conf_1_to_0, data):
        """Upstream's get_coarse_match_training (no padding masks): the predicted matches (either direction's
        nearest neighbour above thr), randomly subsampled to `train_coarse_percent` of the candidates and padded with
        ground-truth matches (marked by mconf 0) so the fine stage always has samples."""
        (h0c, w0c), (h1c, w1c) = data["hw0_c"], data["hw1_c"]
        device = conf_0_to_1.device
        mask = torch.logical_or(
            (conf_0_to_1 > self.thr) * (conf_0_to_1 == conf_0_to_1.max(dim=2, keepdim=True)[0]),
            (conf_1_to_0 > self.thr) * (conf_1_to_0 == conf_1_to_0.max(dim=1, keepdim=True)[0]))
        b = mask.shape[0]
        mask = mask.reshape(b, h0c, w0c, h1c, w1c)
        mask_border(mask, self.border_rm, False)
        mask = mask.reshape(b, h0c * w0c, h1c * w1c)
        b_ids, i_ids, j_ids = mask.nonzero(as_tuple=True)
        mconf = torch.maximum(conf_0_to_1[b_ids, i_ids, j_ids], conf_1_to_0[b_ids, i_ids, j_ids])
        n_train = int(mask.size(0) * max(mask.size(1), mask.size(2)) * self.train_coarse_percent)
        n_pred = len(b_ids)
        assert self.train_pad_num_gt_min < n_train, "train_pad_num_gt_min must be below the number of training matches"
        if n_pred <= n_train - self.train_pad_num_gt_min:
            pred_idx = torch.arange(n_pred, device=device)
        else:
            pred_idx = torch.randint(n_pred, (n_train - self.train_pad_num_gt_min,), device=device)
        gt_idx = torch.randint(len(data["spv_b_ids"]), (max(n_train - n_pred, self.train_pad_num_gt_min),),
                               device=device)
        mconf_gt = torch.zeros(len(data["spv_b_ids"]), device=device)       # conf 0 marks a ground-truth match
        b_ids, i_ids, j_ids, mconf = (torch.cat([x[pred_idx], y[gt_idx]], dim=0) for x, y in (
            (b_ids, data["spv_b_ids"]), (i_ids, data["spv_i_ids"]), (j_ids, data["spv_j_ids"]), (mconf, mconf_gt)))
        scale = data["hw0_i"][0] / data["hw0_c"][0]
        mkpts0_c = torch.stack([i_ids % w0c, torch.div(i_ids, w0c, rounding_mode="trunc")], dim=1) * scale
        mkpts1_c = torch.stack([j_ids % w1c, torch.div(j_ids, w1c, rounding_mode="trunc")], dim=1) * scale
        keep = mconf != 0
        return {"b_ids": b_ids, "i_ids": i_ids, "j_ids": j_ids, "gt_mask": mconf == 0, "m_bids": b_ids[keep],
                "mkpts0_c": mkpts0_c[keep], "mkpts1_c": mkpts1_c[keep], "mconf": mconf[keep]}

    @torch.no_grad()
    def get_coarse_match_inference(self, sim_matrix, data):
        (h0c, w0c), (h1c, w1c) = data["hw0_c"], data["hw1_c"]
        conf = F.softmax(sim_matrix, 2)
        mask = (conf > self.thr) * (conf == conf.max(dim=2, keepdim=True)[0])
        conf = F.softmax(sim_matrix, 1)
        mask = torch.logical_or(mask, (conf > self.thr) * (conf == conf.max(dim=1, keepdim=True)[0]))
        b = mask.shape[0]
        mask = mask.reshape(b, h0c, w0c, h1c, w1c)
        mask_border(mask, self.border_rm, False)
        mask = mask.reshape(b, h0c * w0c, h1c * w1c)
        b_ids, i_ids, j_ids = mask.nonzero(as_tuple=True)
        scale = data["hw0_i"][0] / data["hw0_c"][0]
        mkpts0_c = torch.stack([i_ids % w0c, torch.div(i_ids, w0c, rounding_mode="trunc")], dim=1) * scale
        mkpts1_c = torch.stack([j_ids % w1c, torch.div(j_ids, w1c, rounding_mode="trunc")], dim=1) * scale
        return {"b_ids": b_ids, "i_ids": i_ids, "j_ids": j_ids, "m_bids": b_ids,
                "mkpts0_c": mkpts0_c, "mkpts1_c": mkpts1_c}


# ---- xoftr_module/fine_process.py -------------------------------------------------------------------------------

class Mlp(nn.Module):
    def __init__(self, in_dim, hidden_dim=None, out_dim=None, act_layer=nn.GELU):
        super().__init__()
        out_dim = out_dim or in_dim
        hidden_dim = hidden_dim or in_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, x):
        x_size = x.size()
        x = self.fc2(self.act(self.fc1(x.view(-1, x_size[-1]))))
        return x.view(*x_size[:-1], self.out_dim)


class VanillaAttention(nn.Module):
    def __init__(self, dim, num_heads=8, proj_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.softmax_temp = self.head_dim ** -0.5
        self.kv_proj = nn.Linear(dim, dim * 2, bias=proj_bias)
        self.q_proj = nn.Linear(dim, dim, bias=proj_bias)
        self.merge = nn.Linear(dim, dim)

    def forward(self, x_q, x_kv=None):
        if x_kv is None:
            x_kv = x_q
        bs, _, dim = x_kv.shape
        kv = self.kv_proj(x_kv).reshape(bs, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = self.q_proj(x_q).reshape(bs, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k, v = kv[0].transpose(-2, -1).contiguous(), kv[1].contiguous()
        attn = ((q @ k) * self.softmax_temp).softmax(dim=-1)
        return self.merge((attn @ v).transpose(1, 2).reshape(bs, -1, dim))


class CrossBidirectionalAttention(nn.Module):
    def __init__(self, dim, num_heads, proj_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.softmax_temp = self.head_dim ** -0.5
        self.qk_proj = nn.Linear(dim, dim, bias=proj_bias)
        self.v_proj = nn.Linear(dim, dim, bias=proj_bias)
        self.merge = nn.Linear(dim, dim, bias=proj_bias)
        self.temperature = nn.Parameter(torch.tensor([0.0]), requires_grad=True)   # unused, in the checkpoint

    def forward(self, x0, x1):
        bs = x0.size(0)
        qk0, qk1 = self.qk_proj(x0), self.qk_proj(x1)
        v0, v1 = self.v_proj(x0), self.v_proj(x1)
        qk0, qk1, v0, v1 = (t.reshape(bs, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
                            for t in (qk0, qk1, v0, v1))
        qk0, qk1 = qk0 * self.softmax_temp ** 0.5, qk1 * self.softmax_temp ** 0.5
        sim = qk0 @ qk1.transpose(-2, -1).contiguous()
        x0 = F.softmax(sim, dim=-1) @ v1
        x1 = F.softmax(sim.transpose(-2, -1).contiguous(), dim=-1) @ v0
        return self.merge(x0.transpose(1, 2).flatten(start_dim=-2)), self.merge(x1.transpose(1, 2).flatten(start_dim=-2))


class SwinPosEmbMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pos_embed = None
        self.pos_mlp = nn.Sequential(nn.Linear(2, 512, bias=True), nn.ReLU(), nn.Linear(512, dim, bias=False))

    def forward(self, x):
        if self.pos_embed is None or self.training:
            n = int(x.shape[1] ** 0.5)
            coords = torch.arange(0, n, device=x.device, dtype=x.dtype)
            grid = torch.stack(torch.meshgrid([coords, coords], indexing="ij")).contiguous().unsqueeze(0)
            grid -= n // 2
            grid /= (n // 2)
            self.pos_embed = self.pos_mlp(grid.flatten(2).transpose(1, 2))
        return x + self.pos_embed


class WindowSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, mlp_hidden_coef, use_pre_pos_embed=False):
        super().__init__()
        self.mlp = Mlp(in_dim=dim * 2, hidden_dim=dim * mlp_hidden_coef, out_dim=dim, act_layer=nn.GELU)
        self.gamma = nn.Parameter(torch.ones(dim))
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = VanillaAttention(dim, num_heads=num_heads)
        self.pos_embed = SwinPosEmbMLP(dim)
        self.pos_embed_pre = SwinPosEmbMLP(dim) if use_pre_pos_embed else nn.Identity()

    def forward(self, x, x_pre):
        ww, ww_pre = x.shape[1], x_pre.shape[1]
        x = torch.cat((self.pos_embed(x), self.pos_embed_pre(x_pre)), dim=1)
        x = x + self.gamma * self.norm1(self.mlp(torch.cat([x, self.attn(self.norm2(x))], dim=-1)))
        return x.split([ww, ww_pre], dim=1)


class WindowCrossAttention(nn.Module):
    def __init__(self, dim, num_heads, mlp_hidden_coef):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_dim=dim * 2, hidden_dim=dim * mlp_hidden_coef, out_dim=dim, act_layer=nn.GELU)
        self.cross_attn = CrossBidirectionalAttention(dim, num_heads=num_heads, proj_bias=False)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x0, x1):
        m_x0, m_x1 = self.cross_attn(self.norm1(x0), self.norm1(x1))
        x0 = x0 + self.gamma * self.norm2(self.mlp(torch.cat([x0, m_x0], dim=-1)))
        x1 = x1 + self.gamma * self.norm2(self.mlp(torch.cat([x1, m_x1], dim=-1)))
        return x0, x1


def _unfold_windows(feat, W, stride):
    """[N, C, H, W] -> [N, L, W*W, C] windows (einops 'n (c ww) l -> n l ww c')."""
    n, c = feat.shape[:2]
    u = F.unfold(feat, kernel_size=(W, W), stride=stride, padding=W // 2)
    return u.view(n, c, W * W, -1).permute(0, 3, 2, 1)


class FineProcess(nn.Module):
    def __init__(self, config):
        super().__init__()
        block_dims = config["resnet"]["block_dims"]
        self.block_dims = block_dims
        self.W_f = config["fine_window_size"]
        self.W_m = config["medium_window_size"]
        nhead_f, nhead_m = config["fine"]["nhead_fine_level"], config["fine"]["nhead_medium_level"]
        coef = config["fine"]["mlp_hidden_dim_coef"]
        self.conv_merge = nn.Sequential(
            nn.Conv2d(block_dims[2] * 2, block_dims[1], kernel_size=1, stride=1, padding=0, bias=False),
            nn.Conv2d(block_dims[1], block_dims[1], kernel_size=3, stride=1, padding=1, groups=block_dims[1],
                      bias=False),
            nn.BatchNorm2d(block_dims[1]))
        self.out_conv_m = nn.Conv2d(block_dims[1], block_dims[1], kernel_size=1, stride=1, padding=0, bias=False)
        self.out_conv_f = nn.Conv2d(block_dims[0], block_dims[0], kernel_size=1, stride=1, padding=0, bias=False)
        self.self_attn_m = WindowSelfAttention(block_dims[1], num_heads=nhead_m, mlp_hidden_coef=coef,
                                               use_pre_pos_embed=False)
        self.cross_attn_m = WindowCrossAttention(block_dims[1], num_heads=nhead_m, mlp_hidden_coef=coef)
        self.self_attn_f = WindowSelfAttention(block_dims[0], num_heads=nhead_f, mlp_hidden_coef=coef,
                                               use_pre_pos_embed=True)
        self.cross_attn_f = WindowCrossAttention(block_dims[0], num_heads=nhead_f, mlp_hidden_coef=coef)
        self.down_proj_m_f = nn.Linear(block_dims[1], block_dims[0], bias=False)

    def pre_process(self, feat_f0, feat_f1, feat_m0, feat_m1, feat_c0, feat_c1, feat_c0_pre, feat_c1_pre, data):
        W_f, W_m = self.W_f, self.W_m
        (h0c, w0c), (h1c, w1c) = data["hw0_c"], data["hw1_c"]
        n = feat_c0.shape[0]
        feat_c0 = feat_c0.transpose(1, 2).reshape(n, -1, h0c, w0c)
        feat_c1 = feat_c1.transpose(1, 2).reshape(n, -1, h1c, w1c)
        feat_c0 = self.conv_merge(torch.cat([feat_c0, feat_c0_pre], dim=1)).flatten(2).transpose(1, 2).unsqueeze(2)
        feat_c1 = self.conv_merge(torch.cat([feat_c1, feat_c1_pre], dim=1)).flatten(2).transpose(1, 2).unsqueeze(2)
        stride_f = data["hw0_f"][0] // data["hw0_c"][0]
        stride_m = data["hw0_m"][0] // data["hw0_c"][0]
        if feat_m0.shape[2:] == feat_m1.shape[2:]:
            feat_m0, feat_m1 = torch.chunk(self.out_conv_m(torch.cat([feat_m0, feat_m1], dim=0)), 2, dim=0)
            feat_f0, feat_f1 = torch.chunk(self.out_conv_f(torch.cat([feat_f0, feat_f1], dim=0)), 2, dim=0)
        else:
            feat_m0, feat_m1 = self.out_conv_m(feat_m0), self.out_conv_m(feat_m1)
            feat_f0, feat_f1 = self.out_conv_f(feat_f0), self.out_conv_f(feat_f1)
        feat_m0_unfold = _unfold_windows(feat_m0, W_m, stride_m)
        feat_m1_unfold = _unfold_windows(feat_m1, W_m, stride_m)
        feat_f0_unfold = _unfold_windows(feat_f0, W_f, stride_f)
        feat_f1_unfold = _unfold_windows(feat_f1, W_f, stride_f)
        b, i, j = data["b_ids"], data["i_ids"], data["j_ids"]
        return (feat_c0[b, i], feat_c1[b, j], feat_m0_unfold[b, i], feat_m1_unfold[b, j],
                feat_f0_unfold[b, i], feat_f1_unfold[b, j])

    def forward(self, feat_f0, feat_f1, feat_m0, feat_m1, feat_c0, feat_c1, feat_c0_pre, feat_c1_pre, data):
        if data["b_ids"].shape[0] == 0:
            empty = torch.empty(0, self.W_f ** 2, self.block_dims[0], device=feat_f0.device)
            return empty, empty.clone()
        feat_c0, feat_c1, feat_m0_unfold, feat_m1_unfold, feat_f0_unfold, feat_f1_unfold = self.pre_process(
            feat_f0, feat_f1, feat_m0, feat_m1, feat_c0, feat_c1, feat_c0_pre, feat_c1_pre, data)
        feat_m_unfold, _ = self.self_attn_m(torch.cat([feat_m0_unfold, feat_m1_unfold], dim=0),
                                            torch.cat([feat_c0, feat_c1], dim=0))
        feat_m0_unfold, feat_m1_unfold = torch.chunk(feat_m_unfold, 2, dim=0)
        feat_m0_unfold, feat_m1_unfold = self.cross_attn_m(feat_m0_unfold, feat_m1_unfold)
        feat_m_unfold = self.down_proj_m_f(torch.cat([feat_m0_unfold, feat_m1_unfold], dim=0))
        feat_m0_unfold, feat_m1_unfold = torch.chunk(feat_m_unfold, 2, dim=0)
        feat_f_unfold, _ = self.self_attn_f(torch.cat([feat_f0_unfold, feat_f1_unfold], dim=0),
                                            torch.cat([feat_m0_unfold, feat_m1_unfold], dim=0))
        feat_f0_unfold, feat_f1_unfold = torch.chunk(feat_f_unfold, 2, dim=0)
        return self.cross_attn_f(feat_f0_unfold, feat_f1_unfold)


# ---- xoftr_module/fine_matching.py (inference) ------------------------------------------------------------------

class FineSubMatching(nn.Module):
    """Fine-level and sub-pixel matching."""

    def __init__(self, config):
        super().__init__()
        self.temperature = config["fine"]["dsmax_temperature"]
        self.W_f = config["fine_window_size"]
        self.denser = config["fine"]["denser"]
        dim_f = config["resnet"]["block_dims"][0]
        self.fine_thr = config["fine"]["thr"]
        self.fine_proj = nn.Linear(dim_f, dim_f, bias=False)
        self.subpixel_mlp = nn.Sequential(nn.Linear(2 * dim_f, 2 * dim_f, bias=False), nn.ReLU(),
                                          nn.Linear(2 * dim_f, 4, bias=False))
        self.supervised = False                                   # set_supervised(): the training branches

    def forward(self, feat_f0_unfold, feat_f1_unfold, data):
        feat_f0 = self.fine_proj(feat_f0_unfold)
        feat_f1 = self.fine_proj(feat_f1_unfold)
        if feat_f0.shape[0] == 0:                       # no coarse matches
            data.update({"mkpts0_f": data["mkpts0_c"], "mkpts1_f": data["mkpts1_c"],
                         "mconf_f": torch.zeros(0, device=feat_f0_unfold.device)})
            return
        if self.supervised:                             # fp32 softmaxes, whatever the autocast
            with torch.autocast(device_type=feat_f0.device.type, enabled=False):
                f0, f1 = (f.float() / f.shape[-1] ** .5 for f in (feat_f0, feat_f1))
                sim_matrix = torch.einsum("nlc,nsc->nls", f0, f1) / self.temperature
                conf_matrix_fine = F.softmax(sim_matrix, 1) * F.softmax(sim_matrix, 2)
            data["conf_matrix_fine"] = conf_matrix_fine
        else:
            feat_f0, feat_f1 = (f / f.shape[-1] ** .5 for f in (feat_f0, feat_f1))
            sim_matrix = torch.einsum("nlc,nsc->nls", feat_f0, feat_f1) / self.temperature
            conf_matrix_fine = F.softmax(sim_matrix, 1) * F.softmax(sim_matrix, 2)
        data.update(**self.get_fine_sub_match(conf_matrix_fine, feat_f0_unfold, feat_f1_unfold, data))

    def get_fine_sub_match(self, conf_matrix_fine, feat_f0_unfold, feat_f1_unfold, data):
        if self.supervised:                             # the in-place edits below must not touch the autograd graph
            conf_matrix_fine = conf_matrix_fine.detach().clone()
        with torch.no_grad():
            W_f = self.W_f
            mask = conf_matrix_fine > self.fine_thr
            if mask.sum() == 0:
                mask[0, 0, 0] = 1
                conf_matrix_fine[0, 0, 0] = 1
            if not self.denser:
                mask = mask * (conf_matrix_fine == conf_matrix_fine.amax(dim=[1, 2], keepdim=True))
            else:
                mask = mask * (conf_matrix_fine == conf_matrix_fine.max(dim=2, keepdim=True)[0]) \
                    * (conf_matrix_fine == conf_matrix_fine.max(dim=1, keepdim=True)[0])
            mask_v, all_j_ids = mask.max(dim=2)
            b_ids, i_ids = torch.where(mask_v)
            j_ids = all_j_ids[b_ids, i_ids]
            mconf = conf_matrix_fine[b_ids, i_ids, j_ids]
            b_ids_c, i_ids_c, j_ids_c = data["b_ids"], data["i_ids"], data["j_ids"]
            scale_f_c = data["hw0_f"][0] // data["hw0_c"][0]
            w0c, w1c = data["hw0_c"][1], data["hw1_c"][1]
            mkpts0_c_scaled_to_f = torch.stack(
                [i_ids_c % w0c, torch.div(i_ids_c, w0c, rounding_mode="trunc")], dim=1) * scale_f_c
            mkpts1_c_scaled_to_f = torch.stack(
                [j_ids_c % w1c, torch.div(j_ids_c, w1c, rounding_mode="trunc")], dim=1) * scale_f_c
            scale = data["hw0_i"][0] / data["hw0_f"][0]
            mkpts0_f_window = torch.stack([i_ids % W_f, torch.div(i_ids, W_f, rounding_mode="trunc")], dim=1)
            mkpts1_f_window = torch.stack([j_ids % W_f, torch.div(j_ids, W_f, rounding_mode="trunc")], dim=1)
        sub_ref = self.subpixel_mlp(torch.cat([feat_f0_unfold[b_ids, i_ids], feat_f1_unfold[b_ids, j_ids]],
                                              dim=-1)).float()        # fp32 keypoints even under autocast
        sub_ref0, sub_ref1 = torch.chunk(sub_ref, 2, dim=-1)
        sub_ref0, sub_ref1 = torch.tanh(sub_ref0) * 0.5, torch.tanh(sub_ref1) * 0.5
        mkpts0_f_train = (mkpts0_f_window + mkpts0_c_scaled_to_f[b_ids] - (W_f // 2) + sub_ref0) * scale
        mkpts1_f_train = (mkpts1_f_window + mkpts1_c_scaled_to_f[b_ids] - (W_f // 2) + sub_ref1) * scale
        mkpts0_f, mkpts1_f = mkpts0_f_train.detach(), mkpts1_f_train.detach()
        keep = mconf != 0                               # conf 0 marks the ground-truth padding of the training matches
        out = {"m_bids": b_ids_c[b_ids[keep]], "mkpts0_f": mkpts0_f[keep], "mkpts1_f": mkpts1_f[keep],
               "mconf_f": mconf[keep]}
        if self.supervised:
            out.update({"mkpts0_f_train": mkpts0_f_train[keep], "mkpts1_f_train": mkpts1_f_train[keep]})
        return out


# ---- xoftr.py ---------------------------------------------------------------------------------------------------

class XoFTR(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.config = config
        self.backbone = ResNet_8_2(config["resnet"])
        self.pos_encoding = PositionEncodingSine(config["coarse"]["d_model"])
        self.loftr_coarse = LocalFeatureTransformer(config["coarse"])
        self.coarse_matching = CoarseMatching(config["match_coarse"])
        self.fine_process = FineProcess(config)
        self.fine_matching = FineSubMatching(config)

    def forward(self, data):
        """data: image0, image1 (N, 1, H, W) in [0, 1]; adds mkpts0_f, mkpts1_f, mconf_f (and the coarse matches)."""
        data.update({"bs": data["image0"].size(0), "hw0_i": data["image0"].shape[2:],
                     "hw1_i": data["image1"].shape[2:]})
        eps = 1e-6
        image0 = (data["image0"] - data["image0"].mean(dim=[2, 3], keepdim=True)) / \
            (data["image0"].std(dim=[2, 3], keepdim=True) + eps)
        image1 = (data["image1"] - data["image1"].mean(dim=[2, 3], keepdim=True)) / \
            (data["image1"].std(dim=[2, 3], keepdim=True) + eps)
        if data["hw0_i"] == data["hw1_i"]:
            feats_c, feats_m, feats_f = self.backbone(torch.cat([image0, image1], dim=0))
            feat_c0, feat_c1 = feats_c.split(data["bs"])
            feat_m0, feat_m1 = feats_m.split(data["bs"])
            feat_f0, feat_f1 = feats_f.split(data["bs"])
        else:
            feat_c0, feat_m0, feat_f0 = self.backbone(image0)
            feat_c1, feat_m1, feat_f1 = self.backbone(image1)
        data.update({"hw0_c": feat_c0.shape[2:], "hw1_c": feat_c1.shape[2:],
                     "hw0_m": feat_m0.shape[2:], "hw1_m": feat_m1.shape[2:],
                     "hw0_f": feat_f0.shape[2:], "hw1_f": feat_f1.shape[2:]})
        feat_c0_pre, feat_c1_pre = feat_c0.clone(), feat_c1.clone()
        feat_c0 = self.pos_encoding(feat_c0).flatten(2).transpose(1, 2)
        feat_c1 = self.pos_encoding(feat_c1).flatten(2).transpose(1, 2)
        feat_c0, feat_c1 = self.loftr_coarse(feat_c0, feat_c1)
        self.coarse_matching(feat_c0, feat_c1, data)
        feat_f0_unfold, feat_f1_unfold = self.fine_process(feat_f0, feat_f1, feat_m0, feat_m1, feat_c0, feat_c1,
                                                           feat_c0_pre, feat_c1_pre, data)
        self.fine_matching(feat_f0_unfold, feat_f1_unfold, data)

    def set_supervised(self, on: bool = True, coarse_thr: float | None = None):
        """Switch the matching heads to the training branches (see the module docstring)."""
        self.coarse_matching.supervised = self.fine_matching.supervised = bool(on)
        if coarse_thr is not None:
            self.coarse_matching.thr = float(coarse_thr)
        return self

    def load_state_dict(self, state_dict, *args, **kwargs):
        state_dict = {k.removeprefix("matcher."): v for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, *args, **kwargs)
