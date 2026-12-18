"""Pure-PyTorch SCRFD (InsightFace) for export, with no mmdetection/mmcv dependency.

The network is rebuilt from the mmdet config that every official SCRFD checkpoint embeds in
``meta['config']``. Module names mirror mmdet/mmcv exactly (ConvModule -> ``conv``/``bn``/``gn``,
DepthwiseSeparableConvModule -> ``depthwise_conv``/``pointwise_conv``) so checkpoints load with
``strict=True``. Covers the configs used by the released models: backbones MobileNetV1 and
ResNetV1e, neck PAFPN, head SCRFDHead/RetinaFaceHead (GN or BN, shared or per-stride convs,
optional depthwise convs, optional keypoints). Reference: deepinsight/insightface detection/scrfd.

Export output (static input [1,3,H,W], RGB, (x-127.5)/128):
    scores    [1, N, 1]   sigmoid
    boxes     [1, N, 4]   left/top/right/bottom distances in *input pixels* (already x stride)
    landmarks [1, N, 10]  5 (dx, dy) offsets in input pixels (only for keypoint models)
with N ordered stride 8, 16, 32; within a stride (row, col, anchor).
"""

from __future__ import annotations

import ast

import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDES = (8, 16, 32)


# ---------------------------------------------------------------- config parsing (no exec)
def _lit(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        vals = [_lit(e) for e in node.elts]
        return vals if isinstance(node, ast.List) else tuple(vals)
    if isinstance(node, ast.Dict):
        return {_lit(k): _lit(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        return {kw.arg: _lit(kw.value) for kw in node.keywords}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_lit(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _lit(node.left) / _lit(node.right)
    raise ValueError(f"unsupported config expression: {ast.dump(node)[:80]}")


def parse_model_config(config_text: str) -> dict:
    """Extract ``model = dict(...)`` from an mmdet config *without executing it*."""
    for stmt in ast.parse(config_text).body:
        if isinstance(stmt, ast.Assign) and any(getattr(t, "id", None) == "model" for t in stmt.targets):
            return _lit(stmt.value)
    raise ValueError("no 'model = dict(...)' in checkpoint config")


# ---------------------------------------------------------------- mmcv building blocks
def _norm(cfg: dict | None, ch: int) -> tuple[str, nn.Module]:
    if cfg is None:
        raise ValueError("norm cfg required")
    if cfg["type"] == "BN":
        return "bn", nn.BatchNorm2d(ch)
    if cfg["type"] == "GN":
        return "gn", nn.GroupNorm(cfg["num_groups"], ch)
    raise ValueError(f"unsupported norm {cfg['type']}")


class ConvModule(nn.Module):
    """mmcv ConvModule: conv -> [norm] -> [ReLU]; bias only when there is no norm."""

    def __init__(self, cin, cout, k, stride=1, padding=0, groups=1, norm_cfg=None, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, padding, groups=groups, bias=norm_cfg is None)
        self.norm_name = None
        if norm_cfg is not None:
            self.norm_name, norm = _norm(norm_cfg, cout)
            self.add_module(self.norm_name, norm)
        self.act = nn.ReLU() if act else None

    def forward(self, x):
        x = self.conv(x)
        if self.norm_name:
            x = getattr(self, self.norm_name)(x)
        return self.act(x) if self.act else x


class DepthwiseSeparableConvModule(nn.Module):
    def __init__(self, cin, cout, norm_cfg):
        super().__init__()
        self.depthwise_conv = ConvModule(cin, cin, 3, 1, 1, groups=cin, norm_cfg=norm_cfg)
        self.pointwise_conv = ConvModule(cin, cout, 1, norm_cfg=norm_cfg)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


# ---------------------------------------------------------------- backbones
class MobileNetV1(nn.Module):
    def __init__(self, block_cfg=None, out_indices=(0, 1, 2, 3), **_):
        super().__init__()

        def conv_bn(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

        def conv_dw(i, o, s):
            return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(),
                                 nn.Conv2d(i, o, 1, 1, 0, bias=False), nn.BatchNorm2d(o), nn.ReLU())

        planes = (block_cfg or {}).get("stage_planes", [8, 16, 32, 64, 128, 256])
        blocks = (block_cfg or {}).get("stage_blocks", [2, 4, 4, 2])
        self.out_indices = out_indices
        self.stem = nn.Sequential(conv_bn(3, planes[0], 2), conv_dw(planes[0], planes[1], 1))
        self.stage_layers = []
        for i, n in enumerate(blocks):
            layers = [conv_dw(planes[i + 1] if j == 0 else planes[i + 2], planes[i + 2], 2 if j == 0 else 1)
                      for j in range(n)]
            self.add_module(f"layer{i + 1}", nn.Sequential(*layers))
            self.stage_layers.append(f"layer{i + 1}")

    def forward(self, x):
        x, outs = self.stem(x), []
        for i, name in enumerate(self.stage_layers):
            x = getattr(self, name)(x)
            if i in self.out_indices:
                outs.append(x)
        return outs


class BasicBlock(nn.Module):
    def __init__(self, cin, planes, stride, downsample):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()
        self.downsample = downsample

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + (self.downsample(x) if self.downsample is not None else x))


class ResNetV1e(nn.Module):
    """ResNet with deep stem (3x 3x3 convs), avg-pool downsampling and a 2x2 max-pool (no_pool33)."""

    def __init__(self, block_cfg, base_channels=64, num_stages=4, out_indices=(0, 1, 2, 3),
                 stem_channels=None, strides=(1, 2, 2, 2), norm_cfg=None, **_):
        super().__init__()
        if block_cfg.get("block", "BasicBlock") != "BasicBlock":
            raise ValueError("only BasicBlock ResNetV1e is implemented (used by SCRFD 1G-10G)")
        if norm_cfg and norm_cfg.get("type") != "BN":
            raise ValueError("ResNetV1e backbone expects BN")
        stem = stem_channels or base_channels
        half = stem // 2
        self.stem = nn.Sequential(
            nn.Conv2d(3, half, 3, 2, 1, bias=False), nn.BatchNorm2d(half), nn.ReLU(),
            nn.Conv2d(half, half, 3, 1, 1, bias=False), nn.BatchNorm2d(half), nn.ReLU(),
            nn.Conv2d(half, stem, 3, 1, 1, bias=False), nn.BatchNorm2d(stem), nn.ReLU())
        self.maxpool = nn.MaxPool2d(2, 2, 0)
        planes_list = block_cfg.get("stage_planes") or [base_channels * 2 ** i for i in range(num_stages)]
        self.out_indices = out_indices
        self.res_layers = []
        cin = stem
        for i, n in enumerate(block_cfg["stage_blocks"][:num_stages]):
            planes, stride = planes_list[i], strides[i]
            down = None
            if stride != 1 or cin != planes:
                pool = [nn.AvgPool2d(stride, stride, ceil_mode=True, count_include_pad=False)] if stride != 1 else []
                down = nn.Sequential(*pool, nn.Conv2d(cin, planes, 1, 1, bias=False), nn.BatchNorm2d(planes))
                if not pool:   # keep mmdet's index layout: avgpool only exists when stride != 1
                    down = nn.Sequential(nn.Identity(), *down)
            blocks = [BasicBlock(cin, planes, stride, down)] + [BasicBlock(planes, planes, 1, None) for _ in range(n - 1)]
            self.add_module(f"layer{i + 1}", nn.Sequential(*blocks))
            self.res_layers.append(f"layer{i + 1}")
            cin = planes

    def forward(self, x):
        x, outs = self.maxpool(self.stem(x)), []
        for i, name in enumerate(self.res_layers):
            x = getattr(self, name)(x)
            if i in self.out_indices:
                outs.append(x)
        return outs


# ---------------------------------------------------------------- neck
class PAFPN(nn.Module):
    def __init__(self, in_channels, out_channels, num_outs, start_level=0, end_level=-1,
                 add_extra_convs=False, norm_cfg=None, **_):
        super().__init__()
        self.start_level = start_level
        self.end_level = len(in_channels) if end_level == -1 else end_level
        self.num_outs = num_outs
        used = self.end_level - start_level
        if num_outs != used:
            raise ValueError("extra FPN levels are not used by the released SCRFD models")
        mk = lambda ci, k, s=1: ConvModule(ci, out_channels, k, s, k // 2, norm_cfg=norm_cfg, act=False)  # noqa: E731
        self.lateral_convs = nn.ModuleList(mk(in_channels[i], 1) for i in range(start_level, self.end_level))
        self.fpn_convs = nn.ModuleList(mk(out_channels, 3) for _ in range(used))
        self.downsample_convs = nn.ModuleList(mk(out_channels, 3, 2) for _ in range(used - 1))
        self.pafpn_convs = nn.ModuleList(mk(out_channels, 3) for _ in range(used - 1))

    def forward(self, inputs):
        lat = [conv(inputs[i + self.start_level]) for i, conv in enumerate(self.lateral_convs)]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[2:], mode="nearest")
        inter = [self.fpn_convs[i](lat[i]) for i in range(len(lat))]
        for i in range(len(lat) - 1):
            inter[i + 1] = inter[i + 1] + self.downsample_convs[i](inter[i])
        return [inter[0]] + [self.pafpn_convs[i - 1](inter[i]) for i in range(1, len(lat))]


# ---------------------------------------------------------------- head
class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * self.scale


class SCRFDHead(nn.Module):
    def __init__(self, in_channels, stacked_convs=4, feat_channels=256, norm_cfg=None, cls_reg_share=False,
                 strides_share=True, scale_mode=1, dw_conv=False, use_kps=False, loss_dfl=None,
                 anchor_generator=None, num_classes=1, feat_mults=None, **_):
        super().__init__()
        if loss_dfl:
            raise ValueError("DFL heads are not supported (not used by the released SCRFD models)")
        if not cls_reg_share:
            raise ValueError("separate cls/reg towers are not supported (not used by released models)")
        ag = anchor_generator or {}
        self.num_anchors = len(ag.get("scales", [1, 2])) * len(ag.get("ratios", [1.0]))
        self.strides = tuple(ag.get("strides", STRIDES))
        self.strides_share, self.use_kps = strides_share, use_kps
        self.use_scale = scale_mode > 0 and (strides_share or scale_mode == 2)
        keys = ["0"] if strides_share else [str(s) for s in self.strides]

        def conv(ci, co):
            return DepthwiseSeparableConvModule(ci, co, norm_cfg) if dw_conv else ConvModule(ci, co, 3, 1, 1, norm_cfg=norm_cfg)

        self.cls_stride_convs = nn.ModuleDict()
        self.reg_stride_convs = nn.ModuleDict()   # empty lists when cls_reg_share (kept for key parity)
        self.stride_cls, self.stride_reg = nn.ModuleDict(), nn.ModuleDict()
        if use_kps:
            self.stride_kps = nn.ModuleDict()
        for k in keys:
            self.cls_stride_convs[k] = nn.ModuleList(conv(in_channels if i == 0 else feat_channels, feat_channels)
                                                     for i in range(stacked_convs))
            self.reg_stride_convs[k] = nn.ModuleList()
            self.stride_cls[k] = nn.Conv2d(feat_channels, num_classes * self.num_anchors, 3, padding=1)
            self.stride_reg[k] = nn.Conv2d(feat_channels, 4 * self.num_anchors, 3, padding=1)
            if use_kps:
                self.stride_kps[k] = nn.Conv2d(feat_channels, 10 * self.num_anchors, 3, padding=1)
        if self.use_scale:
            self.scales = nn.ModuleList(Scale() for _ in self.strides)

    def forward(self, feats):
        scores, boxes, kpss = [], [], []
        for lvl, (x, stride) in enumerate(zip(feats, self.strides)):
            key = "0" if self.strides_share else str(stride)
            for m in self.cls_stride_convs[key]:
                x = m(x)
            b = x.shape[0]
            cls = self.stride_cls[key](x)
            reg = self.stride_reg[key](x)
            if self.use_scale:
                reg = self.scales[lvl](reg)
            scores.append(cls.permute(0, 2, 3, 1).reshape(b, -1, 1).sigmoid())
            boxes.append(reg.permute(0, 2, 3, 1).reshape(b, -1, 4) * stride)
            if self.use_kps:
                kpss.append(self.stride_kps[key](x).permute(0, 2, 3, 1).reshape(b, -1, 10) * stride)
        out = [torch.cat(scores, 1), torch.cat(boxes, 1)]
        if self.use_kps:
            out.append(torch.cat(kpss, 1))
        return tuple(out)


# ---------------------------------------------------------------- full model
BACKBONES = {"MobileNetV1": MobileNetV1, "ResNetV1e": ResNetV1e}


class SCRFD(nn.Module):
    def __init__(self, model_cfg: dict):
        super().__init__()
        bb, neck, head = dict(model_cfg["backbone"]), dict(model_cfg["neck"]), dict(model_cfg["bbox_head"])
        if bb.pop("type") not in BACKBONES:
            raise ValueError(f"unsupported backbone {model_cfg['backbone']['type']}")
        if neck.pop("type") != "PAFPN":
            raise ValueError(f"unsupported neck {model_cfg['neck']['type']}")
        if head.pop("type") not in ("SCRFDHead", "RetinaFaceHead"):
            raise ValueError(f"unsupported head {model_cfg['bbox_head']['type']}")
        self.backbone = BACKBONES[model_cfg["backbone"]["type"]](**bb)
        self.neck = PAFPN(**neck)
        self.bbox_head = SCRFDHead(**head)

    @property
    def has_landmarks(self) -> bool:
        return self.bbox_head.use_kps

    def forward(self, x):
        return self.bbox_head(self.neck(self.backbone(x)))
