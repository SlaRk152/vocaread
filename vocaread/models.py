"""Character-level seq2seq OCR-correction models, written from scratch in PyTorch.

* GRUSeq2Seq  - bidirectional GRU encoder + GRU decoder with Luong (general) attention
* TransformerSeq2Seq - small Transformer encoder-decoder (Vaswani et al.) built on
  torch.nn.Transformer layers, with learned positional embeddings.

Both share the same interface:
  forward(src, tgt_in) -> logits          (teacher forcing, used in training)
  greedy(src, max_len) -> token ids        (inference)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import PAD, BOS, EOS, VOCAB_SIZE, MAX_SEQ_LEN


class TransformerSeq2Seq(nn.Module):
    def __init__(self, d_model=256, nhead=4, num_enc=3, num_dec=3, ff=1024, dropout=0.1,
                 vocab=VOCAB_SIZE, max_len=MAX_SEQ_LEN + 2):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)
        self.tf = nn.Transformer(d_model, nhead, num_enc, num_dec, ff, dropout, batch_first=True,
                                 norm_first=True)
        self.tf.encoder.enable_nested_tensor = False
        self.out = nn.Linear(d_model, vocab)

    def _embed(self, x):
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.emb(x) * math.sqrt(self.d_model) + self.pos(pos)

    def encode(self, src):
        mask = src == PAD
        return self.tf.encoder(self._embed(src), src_key_padding_mask=mask), mask

    def decode(self, mem, src_mask, tgt_in):
        L = tgt_in.size(1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tgt_in.device), 1)
        h = self.tf.decoder(self._embed(tgt_in), mem, tgt_mask=causal,
                            tgt_key_padding_mask=tgt_in == PAD, memory_key_padding_mask=src_mask)
        return self.out(h)

    def forward(self, src, tgt_in):
        mem, m = self.encode(src)
        return self.decode(mem, m, tgt_in)

    @torch.no_grad()
    def greedy(self, src, max_len=MAX_SEQ_LEN):
        mem, m = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        limit = min(max_len, src.size(1) + 20)
        for _ in range(limit):
            nxt = self.decode(mem, m, ys)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
            done |= nxt == EOS
            if done.all():
                break
        return ys[:, 1:]


class GRUSeq2Seq(nn.Module):
    def __init__(self, emb=128, hid=256, layers=2, dropout=0.1, vocab=VOCAB_SIZE):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.enc = nn.GRU(emb, hid, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0)
        self.bridge = nn.Linear(2 * hid, 2 * hid)
        self.dec = nn.GRU(emb, 2 * hid, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0)
        self.attn = nn.Linear(2 * hid, 2 * hid, bias=False)          # Luong "general"
        self.comb = nn.Linear(4 * hid, 2 * hid)
        self.out = nn.Linear(2 * hid, vocab)
        self.layers = layers
        self.drop = nn.Dropout(dropout)

    def encode(self, src):
        lens = (src != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(src), lens, batch_first=True,
                                                   enforce_sorted=False)
        out, h = self.enc(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        # h: (layers*2, B, hid) -> (layers, B, 2*hid)
        h = h.view(self.layers, 2, src.size(0), -1).permute(0, 2, 1, 3).reshape(self.layers, src.size(0), -1)
        return out, torch.tanh(self.bridge(h)), src == PAD

    def _step(self, enc_out, mask, x, h):
        d, h = self.dec(self.drop(self.emb(x)), h)                   # (B, T, 2H)
        scores = torch.bmm(self.attn(d), enc_out.transpose(1, 2))   # (B, T, S)
        scores = scores.masked_fill(mask.unsqueeze(1), -1e9)
        ctx = torch.bmm(F.softmax(scores, -1), enc_out)
        o = torch.tanh(self.comb(torch.cat([d, ctx], -1)))
        return self.out(self.drop(o)), h

    def forward(self, src, tgt_in):
        enc_out, h, mask = self.encode(src)
        logits, _ = self._step(enc_out, mask, tgt_in, h)
        return logits

    @torch.no_grad()
    def greedy(self, src, max_len=MAX_SEQ_LEN):
        enc_out, h, mask = self.encode(src)
        B = src.size(0)
        x = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
        outs = []
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(min(max_len, src.size(1) + 20)):
            logits, h = self._step(enc_out, mask, x, h)
            x = logits[:, -1].argmax(-1, keepdim=True)
            x = torch.where(done.unsqueeze(1), torch.full_like(x, PAD), x)
            outs.append(x)
            done |= x.squeeze(1) == EOS
            if done.all():
                break
        return torch.cat(outs, 1)


def build_model(arch: str, **kw):
    if arch == "transformer":
        return TransformerSeq2Seq(**kw)
    if arch == "gru":
        return GRUSeq2Seq(**kw)
    raise ValueError(arch)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
