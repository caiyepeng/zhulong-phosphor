# 损失函数（§6）：阶段A三目标联合 + 阶段B行为克隆。
from __future__ import annotations
import torch
import torch.nn.functional as F
from .. import config as C


def behavior_loss(out, batch):
    # 动作分类 CE + 工具 CE + 槽位 CE + 指针 span loss + 停止 CE。
    losses = {}
    losses["action"] = F.cross_entropy(out["action"], batch["action"])
    tool_mask = (batch["action"] == C.ACT_TOOL) & (batch["tool"] >= 0)
    if tool_mask.any():
        losses["tool"] = F.cross_entropy(out["tool"][tool_mask], batch["tool"][tool_mask])
    else:
        losses["tool"] = out["tool"].sum() * 0
    B, S = batch["presence"].shape
    pres = batch["presence"].reshape(B * S)
    losses["presence"] = F.cross_entropy(out["presence"].reshape(B * S, 2), pres)
    src_mask = pres == 1
    if src_mask.any():
        losses["source"] = F.cross_entropy(out["source"].reshape(B * S, 2)[src_mask],
                                           batch["source"].reshape(B * S)[src_mask])
    else:
        losses["source"] = out["source"].sum() * 0
    # 指针 span（仅 present 且 source=0）
    span_mask = (pres == 1) & (batch["source"].reshape(B * S) == 0)
    if span_mask.any():
        sl = F.cross_entropy(out["start"].reshape(B * S, C.PERCEIVE_LEN)[span_mask],
                             batch["start"].reshape(B * S)[span_mask])
        el = F.cross_entropy(out["end"].reshape(B * S, C.PERCEIVE_LEN)[span_mask],
                             batch["end"].reshape(B * S)[span_mask])
        losses["span"] = sl + el
    else:
        losses["span"] = out["start"].sum() * 0
    # 记忆复制（仅 present 且 source=1）
    copy_mask = (pres == 1) & (batch["source"].reshape(B * S) == 1)
    if copy_mask.any():
        losses["copy"] = F.cross_entropy(out["copy"].reshape(B * S, C.MEMORY_TOPK)[copy_mask],
                                         batch["copy"].reshape(B * S)[copy_mask])
    else:
        losses["copy"] = out["copy"].sum() * 0
    losses["stop"] = F.cross_entropy(out["stop"], batch["stop"])
    # 工具头单独加权：span CE 量级远大于其余头，工具头梯度易被淹没，致 list_events↔add_event
    # 等误判，进而按错误工具的必需槽触发澄清误报。presence 保持原权重以维持澄清校准
    # （上调 presence 会使其过度自信、压低召回并连带拉低意图/任务成功）。训练超参，非冻结阈值。
    total = (losses["action"] + 3.0 * losses["tool"] + losses["presence"]
             + losses["source"] + losses["span"] + losses["copy"] + losses["stop"])
    return total, losses


def triplet_loss(fp_a, fp_p, fp_n, margin=C.TRIPLET_MARGIN):
    # 跨措辞指纹不变（margin 0.2）。
    d_ap = (fp_a - fp_p).pow(2).sum(dim=-1)
    d_an = (fp_a - fp_n).pow(2).sum(dim=-1)
    return F.relu(d_ap - d_an + margin).mean()


def masked_recon_loss(model, ids, rng):
    # 跨通道掩码重建：随机遮 3 通道，重建被遮通道的感知内容。
    per, char_feat = model.perceive(ids)
    target = per.detach().clone()
    B = per.shape[0]
    mask_idx = torch.stack([torch.randperm(C.N_CHANNELS)[:C.MASK_CHANNELS] for _ in range(B)])
    masked = per.clone()
    for b in range(B):
        masked[b, mask_idx[b]] = 0.0
    S = model.grid(masked, None)
    S, out, _ = model.relax(S, char_feat)
    # 由状态格 t=0 各通道重建感知
    recon = model.recon_head(S[:, :, :, 0, :].mean(dim=2))   # [B,16,64]
    loss = 0.0
    for b in range(B):
        loss = loss + F.mse_loss(recon[b, mask_idx[b]], target[b, mask_idx[b]])
    return loss / B


def temporal_loss(model, ids_ctx, ids_next):
    # 跨时间预测：由当前格(t0..t6)预测下一轮粗特征。
    per_ctx, cf = model.perceive(ids_ctx)
    S = model.grid(per_ctx, None)
    S, out, _ = model.relax(S, cf)
    summary = S[:, :, :, :C.N_SLICES - 1, :].mean(dim=(1, 2, 3))
    pred = model.temporal_head(summary)
    per_next, _ = model.perceive(ids_next)
    target = per_next.mean(dim=1).detach()
    return F.mse_loss(pred, target)