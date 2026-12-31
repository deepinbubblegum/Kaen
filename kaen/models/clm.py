"""Chunk-latent LM (probe): the next K tokens in one step, as a joint distribution through a latent concept z.

    p(x_{c,1..K} | h_c) = integral over z of p(z | h_c) * prod_j p(x_{c,j} | z, h_c, j)

h_c is the trunk's state after the chunk's last context token. Given z the K tokens are independent, so one step
emits all of them. Without z (latent=False) this is the independent-marginals chunk head (the chunk-emit line),
which cannot represent a joint: z is what carries the dependencies between the chunk's tokens. Training maximises the
ELBO, E_q[log p(x | z, h)] - KL(q(z | x, h) || p(z | h)), with a Gaussian prior and posterior per chunk. Eval returns
the importance-weighted bound (iw samples of q): an upper bound on the NLL per token, so it compares with AR's exact
NLL on the same targets (conservatively for this model).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kaen.models.blocks import RMSNorm
from kaen.models.mtp import MTPLM


class _Res(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm, self.up, self.down = RMSNorm(d), nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(F.gelu(self.up(self.norm(x))))


def _gauss_logp(z: torch.Tensor, mu: torch.Tensor, ls: torch.Tensor) -> torch.Tensor:
    return (-0.5 * ((z - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)


class ChunkLatentLM(MTPLM):
    """MTPLM's trunk (AR, mtp_depth 0) with a chunk head: positions 0, K, 2K, .. each predict the next K tokens.
    The head's modules live under `mtp.` so the trainer's Muon takes their matrices, as it takes the trunk's."""

    def __init__(self, chunk: int, dz: int = 64, latent: bool = True, dec_layers: int = 2, iw: int = 8,
                 kl_warm: int = 0, prior_mix: int = 1, **shape):
        super().__init__(**shape, ce_backend="custom_chunked")
        d, self.K, self.latent, self.iw, self.kl_warm, self.M = shape["d_model"], chunk, latent, iw, kl_warm, prior_mix
        self.register_buffer("seen", torch.zeros((), dtype=torch.long), persistent=False)  # training steps (KL warm-up)
        self.offset = nn.Parameter(torch.randn(chunk * d) * 0.02)  # position j in the chunk (1D: AdamW)
        self.mtp = nn.ModuleDict({"dec": nn.ModuleList(_Res(d) for _ in range(dec_layers)), "dnorm": RMSNorm(d)})
        if latent:
            self.mtp.update({"prior": nn.Linear(d, prior_mix * (2 * dz + 1)), "post_in": nn.Linear(d + chunk * d, 2 * d),
                             "post_out": nn.Linear(2 * d, 2 * dz), "zin": nn.Linear(dz, d, bias=False)})
            nn.init.zeros_(self.mtp.zin.weight)
        self.stats = {}

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, T + 1] -> (loss per target token, accuracy). Training: the negative ELBO; eval: the importance-
        weighted bound (an NLL upper bound). Targets: tokens 1..C*K, C = T // K chunks."""
        B, K = ids.shape[0], self.K
        C = (ids.shape[1] - 1) // K
        h = self.norm(self.trunk(ids[:, :-1]))[:, : C * K : K]  # [B, C, d]: after tokens 0, K, 2K, ..
        tgt = ids[:, 1 : C * K + 1].reshape(B, C, K)
        u = h.unsqueeze(2) + self.offset.view(K, -1).to(h.dtype)  # [B, C, K, d]
        n = B * C * K
        if not self.latent:
            for blk in self.mtp.dec:
                u = blk(u)
            return self.head_loss(u.flatten(0, 1), self.mtp.dnorm, tgt.flatten(0, 1))
        pr = self.mtp.prior(h).float().clamp(-30, 30).unflatten(-1, (self.M, -1))  # [B, C, M, 2 dz + 1]
        mp, lp, pi = pr[..., :-1].chunk(2, -1) + (pr[..., -1].log_softmax(-1),)  # M Gaussians and their weights
        e = self.tok_emb(tgt).flatten(2)
        mq, lq = self.mtp.post_out(F.gelu(self.mtp.post_in(torch.cat([h, e], -1)))).float().clamp(-30, 30).chunk(2, -1)
        lp, lq = lp.clamp(-7, 3), lq.clamp(-7, 3)
        S = 1 if self.training else self.iw
        z = mq + lq.exp() * torch.randn((S, *mq.shape), device=mq.device)  # [S, B, C, dz]
        u = u + self.mtp.zin(z.to(u.dtype)).unsqueeze(-2)  # [S, B, C, K, d]
        for blk in self.mtp.dec:
            u = blk(u)
        logp = lambda z: torch.logsumexp(pi + _gauss_logp(z.unsqueeze(-2), mp, lp), -1)  # log p(z | h), [S, B, C]
        if self.training:
            if self.M == 1:  # closed form
                m0, l0 = mp[..., 0, :], lp[..., 0, :]
                kl = (l0 - lq + ((lq.exp() ** 2 + (mq - m0) ** 2) / (2 * (2 * l0).exp())) - 0.5).sum(-1)  # [B, C]
            else:  # one-sample estimate
                kl = (_gauss_logp(z, mq, lq) - logp(z))[0]
            self.seen += 1
            beta = min(1.0, self.seen.item() / self.kl_warm) if self.kl_warm else 1.0
            rec, acc = self.head_loss(u[0].flatten(0, 1), self.mtp.dnorm, tgt.flatten(0, 1))
            self.stats = {"kl": kl.sum().detach() / n, "rec": rec.detach()}
            return rec + beta * kl.sum() / n, acc
        x = self.mtp.dnorm(u).flatten(0, -2)  # [S*B*C*K, d]
        ce = torch.cat([F.cross_entropy(F.linear(x[i : i + 4096], self.lm_head.weight).float(),
                                        tgt.expand(S, -1, -1, -1).flatten()[i : i + 4096], reduction="none")
                        for i in range(0, len(x), 4096)]).view(S, B, C, K).sum(-1)
        logw = -ce + logp(z) - _gauss_logp(z, mq, lq)  # [S, B, C]
        bound = -(torch.logsumexp(logw, 0) - math.log(S))  # per chunk
        self.stats = {"elbo": -logw.mean(0).sum() / n, "kl": (_gauss_logp(z, mq, lq) - logp(z)).mean(0).sum() / n,
                      "rec": ce.mean(0).sum() / n}
        return bound.sum() / n, (ce[0] < 0.69).float().mean()  # acc: chunks the first sample decodes at p > 1/2 per token, rough
