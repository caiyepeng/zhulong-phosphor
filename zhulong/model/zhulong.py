# 烛龙本体组装（§3）：感知器 → 状态格 → K步收敛 → 一次并行读出。
# 无自回归解码 ⛔；置信度唯一来自收敛动力学 ⛔；一切从零初始化 ⛔。
from __future__ import annotations
import torch
import torch.nn as nn
from .. import config as C
from .perceiver import Perceiver
from .state_grid import StateGrid
from .convergence import Convergence
from .readout import Readout


class Zhulong(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.perceiver = Perceiver(vocab_size)
        self.grid = StateGrid()
        self.convergence = Convergence()
        self.readout = Readout()
        # 阶段 A 辅助头（理解预训练）
        self.recon_head = nn.Linear(C.CELL_DIM, C.CHANNEL_DIM)   # 跨通道掩码重建
        self.temporal_head = nn.Linear(C.CELL_DIM, C.CHANNEL_DIM)  # 跨时间预测
        # 记忆注入投影（§4：相关记忆→通道10/11，待澄清→通道14）
        self.memory_proj = nn.Linear(C.FINGERPRINT_DIM, C.CELL_DIM)
        self.clarify_vec = nn.Parameter(torch.randn(C.CELL_DIM) * 0.02)
        # 置信度映射参数（阶段 C 校准后冻结）：由收敛步数与最终 E 直接映射
        self.register_buffer("conf_a", torch.tensor(1.5))
        self.register_buffer("conf_b", torch.tensor(0.8))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # 从零初始化（无任何预训练权重 ⛔）
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv3d)):
            nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def perceive(self, char_ids, char_mask=None):
        return self.perceiver(char_ids, char_mask)

    def relax(self, S, char_feat, inject=None, K=None, eps=None, return_energy=False):
        K = K or C.K_STEPS
        eps = C.CONVERGE_EPS if eps is None else eps
        energies, prev_e, stable, steps_used, converged = [], None, 0, K, False
        energy_tensors = []
        out = None
        for k in range(K):
            S, dnorm = self.convergence.step(S, inject)
            out = self.readout(S, char_feat)
            E = self.readout.energy(out) + C.ENERGY_DELTA_WEIGHT * dnorm
            energy_tensors.append(E)
            e = float(E.item())
            energies.append(e)
            if prev_e is not None and abs(prev_e - e) < eps:
                stable += 1
                if stable >= C.CONVERGE_PATIENCE:
                    steps_used, converged = k + 1, True
                    break
            else:
                stable = 0
            prev_e = e
            steps_used = k + 1
        final_e = energies[-1]
        slope = (energies[-1] - energies[0]) if len(energies) > 1 else 0.0
        conf = torch.sigmoid(self.conf_a * (K - steps_used) - self.conf_b * final_e)
        dynamics = dict(steps_used=steps_used, final_E=final_e, energies=energies,
                        converged=converged, slope=slope, K=K,
                        confidence=float(conf.item()))
        if return_energy:
            return S, out, dynamics, energy_tensors
        return S, out, dynamics

    def forward(self, char_ids, prev_S=None, inject=None, K=None, char_mask=None, eps=None,
                return_energy=False):
        Cper, char_feat = self.perceive(char_ids, char_mask)
        S = self.grid(Cper, prev_S)
        if return_energy:
            S, out, dynamics, energy_tensors = self.relax(S, char_feat, inject, K, eps, return_energy=True)
            fp = self.grid.fingerprint(S)
            return dict(out=out, S=S, perception=Cper, char_feat=char_feat,
                        dynamics=dynamics, fingerprint=fp, energy_tensors=energy_tensors)
        S, out, dynamics = self.relax(S, char_feat, inject, K, eps)
        fp = self.grid.fingerprint(S)
        return dict(out=out, S=S, perception=Cper, char_feat=char_feat,
                    dynamics=dynamics, fingerprint=fp)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    from ..charset import Charset
    C.ensure_dirs()
    cs = Charset.get()
    torch.manual_seed(C.SEED)
    model = Zhulong(cs.size)
    n = model.count_parameters()
    print(f"参数量 = {n/1e6:.2f}M（预算 30M±10M）")
    ids = torch.randint(6, cs.size, (2, 40))
    res = model(ids)
    print("感知 C:", tuple(res["perception"].shape))
    print("状态格 S:", tuple(res["S"].shape))
    print("动作 logits:", tuple(res["out"]["action"].shape))
    print("槽 presence:", tuple(res["out"]["presence"].shape),
          "start:", tuple(res["out"]["start"].shape))
    print("指纹:", tuple(res["fingerprint"].shape))
    print("动力学:", {k: res["dynamics"][k] for k in ("steps_used", "final_E", "converged", "confidence")})
    # 第二轮（带历史状态格）验证时间右移
    res2 = model(ids, prev_S=res["S"])
    print("第二轮 S:", tuple(res2["S"].shape), "OK")