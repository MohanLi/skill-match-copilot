"""Train and decode the frozen pilot B configuration."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
from seqeval.metrics import precision_score, recall_score, f1_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from ..data.skillspan import record_labels
from .data import LABEL_SPACES
from .pilot_crf import DualTagger
from .pilot_data import COLUMNS
from .predict import _subtoken_windows
from .train_tagger import set_seed

MODEL = "microsoft/deberta-v3-base"
REV = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
MAX_LENGTH = 256


def scores(gold, pred):
    return {k: float(fn(gold, pred, zero_division=0)) for k, fn in
            (("P", precision_score), ("R", recall_score), ("F1", f1_score))}


def first_words(word_ids):
    return [(i, w) for i, w in enumerate(word_ids) if w is not None and (i == 0 or word_ids[i-1] != w)]


def align_layers(row, word_ids):
    words = first_words(word_ids)
    if not words:
        raise ValueError(f"No words in encoded training sentence {row['sid']}")
    ids = {"O": 0, "B": 1, "I": 2}
    tags = [[ids[row["tags_" + c][w]] for c in COLUMNS] for _, w in words]
    return [p for p, _ in words], tags


def encode_fit(tok, rows):
    items = []
    for start in range(0, len(rows), 128):
        group = rows[start:start+128]
        enc = tok([r["tokens"] for r in group], is_split_into_words=True, truncation=True, max_length=MAX_LENGTH)
        for j, row in enumerate(group):
            pos, tags = align_layers(row, enc.word_ids(j))
            items.append(({k: v[j] for k,v in enc.items()}, pos, tags))
    return items


def collate(tok, items, device):
    encoded = tok.pad([x[0] for x in items], return_tensors="pt").to(device)
    longest = max(len(x[1]) for x in items)
    positions = torch.zeros((len(items), longest), dtype=torch.long)
    mask = torch.zeros_like(positions, dtype=torch.bool)
    labels = torch.zeros((*positions.shape, 2), dtype=torch.long)
    for j, (_, pos, tags) in enumerate(items):
        n = len(pos)
        positions[j, :n] = torch.tensor(pos)
        mask[j, :n] = True
        labels[j, :n] = torch.tensor(tags)
    return encoded, positions.to(device), mask.to(device), labels.to(device)


@torch.inference_mode()
def predict(model, tok, sentences, batch_size=16):
    model.eval()
    device = next(model.parameters()).device
    chunks = [(i, off, words) for i, s in enumerate(sentences)
              for off, words in _subtoken_windows(tok, s, MAX_LENGTH)]
    word_scores = [torch.zeros(len(s), 2, 3) for s in sentences]
    priority = [[-1.] * len(s) for s in sentences]
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start+batch_size]
        enc = tok([x[2] for x in batch], is_split_into_words=True, padding=True, truncation=True,
                  max_length=MAX_LENGTH, return_tensors="pt").to(device)
        emissions = model(enc).float().cpu()
        for j, (si, off, words) in enumerate(batch):
            for p, w in first_words(enc.word_ids(j)):
                center = 1 - abs(w / len(words) - 0.5)
                if center > priority[si][off+w]:
                    priority[si][off+w] = center
                    word_scores[si][off+w] = emissions[j, p]
    if any(any(x < 0 for x in order) for order in priority):
        raise ValueError("An inference word received no first-subtoken emission")
    answers = {c: [[] for _ in sentences] for c in COLUMNS}
    nonempty = [i for i, s in enumerate(sentences) if s]
    for start in range(0, len(nonempty), batch_size):
        indices = nonempty[start:start+batch_size]
        data = torch.nn.utils.rnn.pad_sequence([word_scores[i] for i in indices], batch_first=True).to(device)
        lengths = torch.tensor([len(sentences[i]) for i in indices], device=device)
        mask = torch.arange(data.shape[1], device=device)[None, :] < lengths[:, None]
        for h, c in enumerate(COLUMNS):
            for i, ids in zip(indices, model.crfs[h].decode(data[:, :, h], mask), strict=True):
                answers[c][i] = [LABEL_SPACES[c][t] for t in ids]
    return answers


class Divergence(RuntimeError):
    pass


def load_fp32_tagger(model_name, revision):
    encoder = AutoModel.from_pretrained(model_name, revision=revision, dtype=torch.float32)
    model = DualTagger(encoder)
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point() and parameter.dtype != torch.float32:
            raise TypeError(f"B requires FP32 parameters before training: {name} has {parameter.dtype}")
    return model


def fit_model(fit, es, checkpoint: Path, recovery: bool):
    set_seed(42)
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, use_fast=True)
    if not tok.is_fast:
        raise ValueError("B requires first-subtoken word IDs from a fast tokenizer")
    model = load_fp32_tagger(MODEL, REV).cuda()
    items = encode_fit(tok, fit)
    steps = 5 * math.ceil(len(items)/32)
    groups = [{"params": [p for p in model.parameters() if (p.ndim > 1) == decay],
               "weight_decay": 0.01 if decay else 0.0} for decay in (True, False)]
    opt = torch.optim.AdamW(groups, lr=3e-5)
    scheduler = get_linear_schedule_with_warmup(opt, int(0.1*steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=not recovery)
    rng = random.Random(42)
    targets = {c: [record_labels(r, c) for r in es] for c in COLUMNS}
    history, best, best_epoch = [], -1., None
    optimizer_steps = 0
    for epoch in range(1, 6):
        t0 = time.monotonic()
        order = list(range(len(items)))
        rng.shuffle(order)
        model.train()
        loss_total, seen, skipped = 0., 0, 0
        for i in range(0, len(order), 32):
            batch = [items[k] for k in order[i:i+32]]
            encoded, pos, mask, labels = collate(tok, batch, "cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not recovery):
                emissions = model(encoded)
            loss = model.loss(emissions, pos, mask, labels)
            value = loss.item()
            if not math.isfinite(value):
                raise Divergence(f"Nonfinite loss at epoch {epoch}, batch {i//32}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if recovery:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise Divergence(f"Nonfinite FP32 gradients at epoch {epoch}, batch {i//32}")
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before:
                skipped += 1
                if before <= 1:
                    raise Divergence(f"Gradient overflow persisted after scaler recovery at epoch {epoch}")
            else:
                optimizer_steps += 1
                scheduler.step()
            loss_total += value * len(batch)
            seen += len(batch)
        avg = loss_total/seen
        if len(history) >= 2 and min(avg, history[-1]["loss"]) > 4*history[0]["loss"]:
            raise Divergence(f"Two successive epoch losses > 4 x epoch-one loss at epoch {epoch}")
        outputs = predict(model, tok, [r["tokens"] for r in es])
        by_head = {c: scores(targets[c], outputs[c]) for c in COLUMNS}
        criterion = sum(x["F1"] for x in by_head.values())/2
        item = dict(epoch=epoch, seconds=time.monotonic()-t0, loss=avg, scaler_skips=skipped,
                    es=by_head, selection_mean_f1=criterion)
        history.append(item)
        print(item, flush=True)
        if criterion > best:
            best, best_epoch = criterion, epoch
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return model.eval(), tok, dict(es_history=history, best_epoch=best_epoch, optimizer_steps=optimizer_steps,
                                   train_time_s=time.monotonic()-started,
                                   peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                                   parameters=sum(p.numel() for p in model.parameters()))
