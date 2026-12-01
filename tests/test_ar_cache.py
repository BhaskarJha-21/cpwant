"""KV-cached decoding must match teacher-forced logits exactly (same weights, eval mode)."""
import torch

from cpwgen.geometry import DesignSpace
from models.ar_transformer import ARTransformer, BOS


def test_cache_matches_teacher_forcing():
    torch.manual_seed(0)
    ds = DesignSpace()
    m = ARTransformer(ds, ds.n_freq, d=64, layers=2, heads=4).eval()
    spec = torch.randint(0, 3, (3, ds.n_freq))
    tok = torch.randint(0, 2, (3, ds.n_tokens))
    with torch.no_grad():
        ref = m.forward(tok, spec)                                     # (B, T, 2)
        mem = m.spec_enc(spec); mkv = m._cache_memory(mem); cache = [None] * len(m.dec.layers)
        pe = m._pos_emb(ds.n_tokens); prev = torch.full((3,), BOS, dtype=torch.long); out = []
        for i in range(ds.n_tokens):
            out.append(m._step_cached((m.tok(prev) + pe[i])[:, None], mkv, cache)); prev = tok[:, i]
    assert torch.allclose(torch.stack(out, 1), ref, atol=1e-4), (torch.stack(out, 1) - ref).abs().max()


def test_exact_mask_samples_valid():
    from cpwgen.geometry import is_valid
    torch.manual_seed(0)
    ds = DesignSpace()
    m = ARTransformer(ds, ds.n_freq, d=32, layers=1, heads=2).eval()
    x, _ = m.sample(torch.zeros(ds.n_freq, dtype=torch.long), 64, guidance=2.0)
    assert all(is_valid(ds, t)["valid"] for t in x.numpy())
