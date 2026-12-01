"""Masked (non-autoregressive) generative transformer baseline (MaskGIT-style; ML-7).

Same backbone budget as the AR model (spec encoder, region/row/col embeddings, d/layers/heads),
but bidirectional self-attention over the 90 half-layout tokens and iterative parallel decoding:

* training: mask a cosine-scheduled random fraction of tokens and predict them (absorbing-state
  discrete diffusion with the MaskGIT schedule), with the same spec augmentation / CFG dropout
  as the AR model;
* sampling: start fully masked; at each of K steps sample all masked tokens, keep the most
  confident ones (Gumbel-annealed confidence) so that cos(pi/2 * k/K) * T remain masked.

Three variants (fair counterparts of masked generators used for EM design, e.g. MR2P):
  * ``exact=False`` + projection Pi (default, like the other unconstrained generators);
  * ``exact=False`` + filtering (evaluate keeps only valid samples: ``maskgit_filter``);
  * ``exact=True``: the SAME layout automaton, used in any order. Tokens chosen at a step are
    committed one at a time; each value is sampled from the model's probabilities renormalised
    over the values that keep the partial layout completable (LayoutAutomaton.feasible,
    forward-backward). Every sample is valid and no valid layout is excluded.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ar_transformer import SpecEncoder
from .automaton import get_automaton
from .positions import token_positions

MASK = 2


class MaskGITTransformer(nn.Module):
    def __init__(self, ds, n_freq: int, d: int = 256, layers: int = 6, heads: int = 8, enc_layers: int = 3):
        super().__init__()
        self.T = ds.n_tokens
        self.ds = ds
        self.auto = None
        self.register_buffer("pos", torch.as_tensor(token_positions(ds)))
        self.spec_enc = SpecEncoder(n_freq, d, enc_layers, heads)
        self.tok = nn.Embedding(3, d)
        self.reg = nn.Embedding(2, d); self.row = nn.Embedding(32, d); self.col = nn.Embedding(32, d)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)

    def _pos_emb(self):
        p = self.pos
        return self.reg(p[:, 0]) + self.row(p[:, 1]) + self.col(p[:, 2])

    def forward(self, x, spec, mem=None):
        """x: (B, T) in {0,1,MASK}; returns logits (B, T, 2)."""
        if mem is None:
            mem = self.spec_enc(spec)
        h = self.dec(self.tok(x) + self._pos_emb(), mem)
        return self.out(self.norm(h))

    @staticmethod
    def _mask_ratio(u):
        return torch.cos(0.5 * math.pi * u)

    def corrupt(self, tokens, generator=None):
        B, T = tokens.shape
        u = torch.rand(B, generator=generator).to(tokens.device)
        n_mask = (self._mask_ratio(u) * T).ceil().clamp(1, T).long()
        score = torch.rand(B, T, generator=generator).to(tokens.device)
        rank = score.argsort(1).argsort(1)
        m = rank < n_mask[:, None]
        return tokens.masked_fill(m, MASK), m

    def loss(self, tokens, spec, generator=None):
        x, m = self.corrupt(tokens, generator)
        logits = self.forward(x, spec)
        return F.cross_entropy(logits[m], tokens[m].long())

    @torch.no_grad()
    def sample(self, spec, n: int, steps: int = 12, temperature: float = 1.0, guidance: float = 1.0,
               choice_temp: float = 4.5, generator: torch.Generator | None = None, exact: bool = False):
        dev = self.pos.device
        if spec.dim() == 1:
            spec = spec[None].expand(n, -1)
        spec = spec.to(dev)
        mem = self.spec_enc(spec)
        use_cfg = guidance != 1.0
        mem_u = self.spec_enc(torch.zeros_like(spec)) if use_cfg else None
        x = torch.full((n, self.T), MASK, dtype=torch.long, device=dev)
        for k in range(steps):
            masked = x == MASK
            lg = self.forward(x, None, mem)
            if use_cfg:
                lu = self.forward(x, None, mem_u)
                lg = lu + guidance * (lg - lu)
            p = F.softmax(lg / max(temperature, 1e-4), -1)
            samp = torch.multinomial(p.reshape(-1, 2), 1, generator=generator).view(n, self.T)
            conf = torch.log(p.gather(2, samp[..., None]).squeeze(-1).clamp_min(1e-12))
            ratio = 1.0 - (k + 1) / steps
            g = -torch.log(-torch.log(torch.rand(conf.shape, generator=generator).to(dev).clamp(1e-20, 1)))
            conf = conf + choice_temp * ratio * g
            conf = conf.masked_fill(~masked, float("inf"))           # already-fixed tokens stay fixed
            n_keep_masked = int(math.floor(self._mask_ratio(torch.tensor((k + 1) / steps)).item() * self.T))
            n_keep_masked = min(n_keep_masked, int(masked.sum(1).min().item()) - 1) if k < steps - 1 else 0
            n_keep_masked = max(n_keep_masked, 0)
            if not exact:
                x = torch.where(masked, samp, x)
                if n_keep_masked > 0:
                    low = conf.argsort(1)[:, :n_keep_masked]            # least confident newly sampled
                    x.scatter_(1, low, MASK)
                continue
            # exact: commit the n_new most confident positions one by one under the automaton
            if self.auto is None:
                self.auto = get_automaton(self.ds)
            n_new = int(masked.sum(1).min().item()) - n_keep_masked
            order = conf.masked_fill(~masked, float("-inf")).argsort(1, descending=True)[:, :n_new]  # masked only
            ar = torch.arange(n, device=dev)
            for r in range(n_new):
                j = order[:, r]
                feas = self.auto.feasible(x)[ar, j]                      # (n, 2), never both False
                pj = p[ar, j] * feas
                pj = torch.where(pj.sum(1, keepdim=True) > 0, pj, feas.float())   # zero-prob fallback
                v = torch.multinomial(pj / pj.sum(1, keepdim=True), 1, generator=generator).squeeze(1)
                x[ar, j] = v
        return x, None
