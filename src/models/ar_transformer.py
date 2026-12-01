"""Spec-conditioned autoregressive transformer for one-to-many inverse design.

* Generates only the half layout (mirror symmetry is built into the
  representation -> every sample is exactly symmetric, sequence length halves).
* Conditions on a per-frequency 3-state spec {don't care, must be unmatched,
  must be matched} so users can state band requirements directly, including
  partial specs ("matched at 2.4 and 5.8 GHz, anything elsewhere").
* Classifier-free guidance (trained with spec dropout) trades diversity for
  spec adherence at sampling time.
* Exact layout-rule decoding (``mask_mode="exact"``): an automaton over the decoding order
  (models.automaton) forbids every token that has no valid completion, so every sample satisfies
  all rules (corner contacts, connectivity, feed contact) with no dead ends and no post-hoc repair;
  every valid layout keeps non-zero probability. ``mask_mode="corner"`` masks only the local
  corner-contact rule (the earlier decoder); ``"none"`` is unconstrained (ablations).
* Optional masked training (``train_mask``): the softmax is normalised over automaton-allowed
  tokens, so training and decoding see the same distribution over valid continuations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .positions import token_positions, diagonal_neighbours
from .automaton import get_automaton

BOS = 2


def get_automaton_from(model):
    raise RuntimeError("masked likelihood needs the automaton: build the model with mask_mode='exact'")


class SpecEncoder(nn.Module):
    def __init__(self, n_freq: int, d: int, layers: int = 3, heads: int = 4):
        super().__init__()
        self.state = nn.Embedding(3, d)
        self.freq = nn.Parameter(torch.randn(1, n_freq, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)

    def forward(self, spec):                     # (B, F) int
        return self.enc(self.state(spec) + self.freq)


class ARTransformer(nn.Module):
    def __init__(self, ds, n_freq: int, d: int = 256, layers: int = 6, heads: int = 8,
                 enc_layers: int = 3, constrained: bool = True, mask_mode: str = "exact",
                 train_mask: bool = False):
        super().__init__()
        self.T = ds.n_tokens
        self.default_mode = mask_mode
        self.mask_mode = mask_mode if constrained else "none"
        self.train_mask = train_mask
        self.auto = get_automaton(ds) if (mask_mode == "exact" or train_mask) else None
        pos = torch.as_tensor(token_positions(ds))
        self.register_buffer("pos", pos)
        nb = diagonal_neighbours(ds)
        for name, arr in zip(["chk", "left", "prev", "prevleft", "prev_c", "prevleft_c"], nb):
            self.register_buffer(name, torch.as_tensor(arr))
        self.spec_enc = SpecEncoder(n_freq, d, enc_layers, heads)
        self.tok = nn.Embedding(3, d)
        self.reg = nn.Embedding(2, d); self.row = nn.Embedding(32, d); self.col = nn.Embedding(32, d)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)
        self.register_buffer("causal", torch.triu(torch.full((self.T, self.T), float("-inf")), 1))

    # position embedding of the *target* cell for each step
    def _pos_emb(self, n):
        p = self.pos[:n]
        return self.reg(p[:, 0]) + self.row(p[:, 1]) + self.col(p[:, 2])

    def forward(self, tokens, spec):
        """Teacher-forced logits (B, T, 2)."""
        B = tokens.shape[0]
        inp = torch.cat([torch.full((B, 1), BOS, device=tokens.device, dtype=tokens.dtype),
                         tokens[:, :-1]], 1)
        x = self.tok(inp) + self._pos_emb(self.T)
        mem = self.spec_enc(spec)
        h = self.dec(x, mem, tgt_mask=self.causal, tgt_is_causal=True)
        return self.out(self.norm(h))

    @property
    def constrained(self):
        return self.mask_mode != "none"

    @constrained.setter
    def constrained(self, on: bool):
        self.mask_mode = self.default_mode if on else "none"

    def _masked_logits(self, tokens, logits):
        """Teacher-forced logits with automaton-forbidden tokens set to -inf (valid sequences only)."""
        if self.auto is None:
            self.auto = get_automaton_from(self)
        allowed = self.auto.allowed_teacher(tokens)
        return logits.masked_fill(~allowed, float("-inf"))

    def loss(self, tokens, spec):
        logits = self.forward(tokens, spec)
        if self.train_mask:
            logits = self._masked_logits(tokens, logits)
        return F.cross_entropy(logits.reshape(-1, 2), tokens.reshape(-1))

    @torch.no_grad()
    def log_likelihood(self, tokens, spec, masked: bool = True, batch: int = 512):
        """Per-sequence log p(x | spec) under the *conditional* model (no guidance, no temperature);
        normalised over automaton-allowed tokens if masked. Used for surrogate-free ranking."""
        out = []
        for k in range(0, len(tokens), batch):
            t, sp = tokens[k:k + batch], spec[k:k + batch]
            lg = self.forward(t, sp)
            if masked and self.auto is not None:
                lg = self._masked_logits(t, lg)
            lp = F.log_softmax(lg, -1).gather(2, t[..., None].long()).squeeze(-1)
            out.append(lp.sum(1))
        return torch.cat(out)

    # ------------------------------------------------------------------ sampling
    def _forbidden(self, seq, i):
        """Value (0/1) forbidden at step i for each batch row, or -1 if none."""
        B = seq.shape[0]
        forb = torch.full((B,), -1, dtype=torch.long, device=seq.device)
        if not (self.mask_mode == "corner" and bool(self.chk[i])):
            return forb
        def val(idx, const):
            return seq[:, idx] if idx >= 0 else torch.full((B,), int(const), device=seq.device)
        a = val(int(self.prevleft[i]), self.prevleft_c[i])   # diagonal partner of new cell
        b = val(int(self.prev[i]), self.prev_c[i])
        c = seq[:, int(self.left[i])]
        # new=1 forbidden if a=1,b=0,c=0 ; new=0 forbidden if b=1,c=1,a=0
        forb[(a == 1) & (b == 0) & (c == 0)] = 1
        forb[(b == 1) & (c == 1) & (a == 0)] = 0
        return forb

    # ------------------------------------------------------------------ KV-cached decoding
    def _cache_memory(self, mem):
        """Per-layer cross-attention keys/values of the spec memory (computed once)."""
        out = []
        for L in self.dec.layers:
            a = L.multihead_attn; d = a.embed_dim; H = a.num_heads
            W, b = a.in_proj_weight, a.in_proj_bias
            k = F.linear(mem, W[d:2 * d], b[d:2 * d]); v = F.linear(mem, W[2 * d:], b[2 * d:])
            B, S, _ = mem.shape
            out.append((k.view(B, S, H, d // H).transpose(1, 2), v.view(B, S, H, d // H).transpose(1, 2)))
        return out

    def _step_cached(self, x, mem_kv, cache):
        """One decoding step for input embedding x (B, 1, d). cache: list of (K, V) or None per layer."""
        for li, L in enumerate(self.dec.layers):
            sa = L.self_attn; d = sa.embed_dim; H = sa.num_heads; B = x.shape[0]
            h = L.norm1(x)
            qkv = F.linear(h, sa.in_proj_weight, sa.in_proj_bias)
            q, k, v = (t.view(B, 1, H, d // H).transpose(1, 2) for t in qkv.split(d, -1))
            if cache[li] is not None:
                k = torch.cat([cache[li][0], k], 2); v = torch.cat([cache[li][1], v], 2)
            cache[li] = (k, v)
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, 1, d)
            x = x + sa.out_proj(o)
            ca = L.multihead_attn
            h = L.norm2(x)
            q = F.linear(h, ca.in_proj_weight[:d], ca.in_proj_bias[:d]).view(B, 1, H, d // H).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, mem_kv[li][0], mem_kv[li][1]).transpose(1, 2).reshape(B, 1, d)
            x = x + ca.out_proj(o)
            x = x + L.linear2(L.activation(L.linear1(L.norm3(x))))
        return self.out(self.norm(x[:, -1]))

    @torch.no_grad()
    def sample(self, spec, n: int, temperature: float = 1.0, guidance: float = 1.0,
               top_p: float = 1.0, generator: torch.Generator | None = None):
        """Draw n layouts for one spec (F,) or a batch of specs (n, F).

        Returns (tokens (n, T) long, logprob (n,)). Uses per-layer KV caches (self- and
        cross-attention), numerically identical to re-encoding the prefix (tests/test_ar_cache.py).
        """
        dev = self.pos.device
        if spec.dim() == 1:
            spec = spec[None].expand(n, -1)
        spec = spec.to(dev)
        mem = self.spec_enc(spec)
        use_cfg = guidance != 1.0
        if use_cfg:
            mem_u = self.spec_enc(torch.zeros_like(spec))
        seq = torch.zeros((n, self.T), dtype=torch.long, device=dev)
        logp = torch.zeros(n, device=dev)
        exact = self.mask_mode == "exact"
        state = torch.zeros(n, dtype=torch.long, device=dev)
        mkv = self._cache_memory(mem); cache = [None] * len(self.dec.layers)
        if use_cfg:
            mkv_u = self._cache_memory(mem_u); cache_u = [None] * len(self.dec.layers)
        pe = self._pos_emb(self.T)
        prev = torch.full((n,), BOS, device=dev, dtype=torch.long)
        # mask diagnostics (critique A2 / GAD): per-sample mean and max mass removed by the automaton
        # and log w = sum_t log Z_t (SIR weight towards the unmasked model conditioned on validity)
        removed = torch.zeros(n, device=dev); removed_max = torch.zeros(n, device=dev)
        log_w = torch.zeros(n, device=dev)
        for i in range(self.T):
            x = (self.tok(prev) + pe[i])[:, None]
            lg = self._step_cached(x, mkv, cache)
            if use_cfg:
                lu = self._step_cached(x, mkv_u, cache_u)
                lg = lu + guidance * (lg - lu)
            lg = lg / max(temperature, 1e-4)
            if exact:
                nxt = self.auto.step(state, i, dev)           # (n, 2) successor ids, -1 = forbidden
                pre = F.log_softmax(lg, -1)
                lz = torch.logsumexp(pre.masked_fill(nxt < 0, float("-inf")), -1)   # log Z_t (mass kept)
                removed += 1 - lz.exp(); log_w += lz; removed_max = torch.maximum(removed_max, 1 - lz.exp())
                lg = lg.masked_fill(nxt < 0, float("-inf"))
            else:
                if self.mask_mode == "corner":
                    forb = self._forbidden(seq, i)
                    ban = torch.stack([forb == 0, forb == 1], 1)
                    lg = lg.masked_fill(ban, float("-inf"))
            p = F.softmax(lg, -1)
            if top_p < 1.0:  # binary nucleus: drop the minority token if below 1-top_p
                p = torch.where(p < (1 - top_p), torch.zeros_like(p), p)
                p = p / p.sum(-1, keepdim=True)
            v = torch.multinomial(p, 1, generator=generator).squeeze(1)
            seq[:, i] = v; prev = v
            if exact:
                state = nxt.gather(1, v[:, None]).squeeze(1)
            logp += torch.log(p.gather(1, v[:, None]).squeeze(1).clamp_min(1e-12))
        if exact:
            self.last_stats = {"mask_removed_mean": removed / self.T, "mask_removed_max": removed_max,
                               "log_w": log_w}
        return seq, logp
