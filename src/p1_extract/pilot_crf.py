"""Two first-subtoken BIO heads on a shared encoder, with a word-level CRF for each."""
from __future__ import annotations

import torch
from torch import nn


class BioCRF(nn.Module):
    """State order O, B, I. Masks are contiguous word prefixes with at least one word."""
    def __init__(self):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(3))
        self.end = nn.Parameter(torch.zeros(3))
        self.transitions = nn.Parameter(torch.zeros(3, 3))
        self.register_buffer("legal_start", torch.tensor([True, True, False]))
        legal = torch.ones((3, 3), dtype=torch.bool)
        legal[0, 2] = False
        self.register_buffer("legal_edges", legal)

    def weights(self):
        return self.start.masked_fill(~self.legal_start, -torch.inf), self.transitions.masked_fill(
            ~self.legal_edges, -torch.inf)

    def log_partition(self, emissions, mask):
        start, edges = self.weights()
        alpha = start + emissions[:, 0]
        for i in range(1, emissions.shape[1]):
            update = torch.logsumexp(alpha.unsqueeze(2) + edges, dim=1) + emissions[:, i]
            alpha = torch.where(mask[:, i, None], update, alpha)
        return torch.logsumexp(alpha + self.end, dim=1)

    def nll(self, emissions, tags, mask):
        start, edges = self.weights()
        tags = tags.masked_fill(~mask, 0)
        unary = emissions.gather(2, tags.unsqueeze(-1)).squeeze(-1)
        score = unary.masked_fill(~mask, 0).sum(dim=1) + start[tags[:, 0]]
        score = score + edges[tags[:, :-1], tags[:, 1:]].masked_fill(~mask[:, 1:], 0).sum(dim=1)
        last = tags.gather(1, mask.long().sum(dim=1, keepdim=True) - 1).squeeze(1)
        return (self.log_partition(emissions, mask) - score - self.end[last]).mean()

    @torch.no_grad()
    def decode(self, emissions, mask):
        start, edges = self.weights()
        best = start + emissions[:, 0]
        parents = []
        for i in range(1, emissions.shape[1]):
            values, prev = (best.unsqueeze(2) + edges).max(dim=1)
            best = torch.where(mask[:, i, None], values + emissions[:, i], best)
            parents.append(prev)
        last = (best + self.end).argmax(dim=1).tolist()
        back = torch.stack(parents, dim=1).tolist() if parents else [[] for _ in last]
        paths = []
        for pred, table, length in zip(last, back, mask.sum(dim=1).tolist(), strict=True):
            path = [pred]
            for row in reversed(table[:length - 1]):
                path.append(row[path[-1]])
            paths.append(path[::-1])
        return paths


class DualTagger(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.heads = nn.ModuleList(nn.Linear(encoder.config.hidden_size, 3) for _ in range(2))
        self.crfs = nn.ModuleList([BioCRF(), BioCRF()])

    def forward(self, encoded):
        hidden = self.encoder(**encoded).last_hidden_state
        return torch.stack([head(hidden) for head in self.heads], dim=2)

    def loss(self, emissions, positions, mask, tags):
        rows = torch.arange(emissions.shape[0], device=emissions.device)[:, None]
        word_scores = emissions[rows, positions].float()
        return sum(crf.nll(word_scores[:, :, h], tags[:, :, h], mask) for h, crf in enumerate(self.crfs))
