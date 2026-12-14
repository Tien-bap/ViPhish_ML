"""Model D: pinned official PhoBERT-base fine-tuning on segmented visible text."""
from __future__ import annotations

from dataclasses import dataclass
import gc
import math
import os
from pathlib import Path
import random
import time

import numpy as np

PHOBERT_REPO = "vinai/phobert-base"
PHOBERT_REVISION = "01daacda68afe13d83023d16ec647239e344a1e6"
MAX_LENGTH = 256
MAX_CHUNKS = 8
LEARNING_RATE = 2e-5
BATCH_SIZE = 2
MAX_EPOCHS = 2
WEIGHT_DECAY = 0.01


@dataclass
class PhoBertFit:
    model: object
    best_epoch: int
    train_seconds: float
    train_loss: list[float]
    validation_macro_f1: list[float]


def set_torch_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits this only before its inter-op pool has been initialized.
        pass


def load_word_segmenter(model_dir: str | Path):
    import os
    import py_vncorenlp
    previous_cwd = os.getcwd()
    try:
        return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(Path(model_dir).resolve()))
    finally:
        # py-vncorenlp changes the process CWD as an implementation detail.
        os.chdir(previous_cwd)


def segment_text(text: str, segmenter) -> str:
    import unicodedata
    normalized = " ".join(unicodedata.normalize("NFC", str(text or "")).split())
    if not normalized:
        return ""
    return " ".join(segmenter.word_segment(normalized))


def prepare_chunk_ids(texts, tokenizer, mode: str, max_length: int = MAX_LENGTH,
                      max_chunks: int = MAX_CHUNKS):
    if mode not in {"first", "multi"}:
        raise ValueError("mode must be 'first' or 'multi'")
    content_budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    result = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        chunks = [ids[i:i + content_budget] for i in range(0, max(len(ids), 1), content_budget)]
        chunks = chunks[:1] if mode == "first" else chunks[:max_chunks]
        result.append([tokenizer.build_inputs_with_special_tokens(chunk) for chunk in chunks])
    return result


def _load_tokenizer(checkpoint_dir: str | Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(Path(checkpoint_dir).resolve()), use_fast=False,
                                         trust_remote_code=False, local_files_only=True)


def _load_classifier(checkpoint_dir: str | Path, seed: int):
    from transformers import AutoModelForSequenceClassification
    set_torch_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(Path(checkpoint_dir).resolve()), num_labels=2, ignore_mismatched_sizes=True,
        local_files_only=True, trust_remote_code=False)
    model.config.id2label = {0: "SAFE", 1: "PHISHING"}
    model.config.label2id = {"SAFE": 0, "PHISHING": 1}
    model.gradient_checkpointing_enable()
    return model


def _batch_inputs(chunk_rows, tokenizer, device):
    import torch
    max_len = max(len(row) for row in chunk_rows)
    pad_id = int(tokenizer.pad_token_id)
    ids = torch.full((len(chunk_rows), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(chunk_rows), max_len), dtype=torch.long)
    for i, row in enumerate(chunk_rows):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        mask[i, :len(row)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def aggregate_probabilities(model, chunk_ids, tokenizer, batch_size: int = BATCH_SIZE):
    import torch
    model.eval()
    probs = []
    flat, owner = [], []
    for sample_idx, chunks in enumerate(chunk_ids):
        for row in chunks:
            flat.append(row); owner.append(sample_idx)
    chunk_probs = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(flat), batch_size):
            batch = _batch_inputs(flat[start:start + batch_size], tokenizer, device)
            logits = model(**batch).logits
            chunk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    per_sample = [[] for _ in chunk_ids]
    for idx, value in zip(owner, chunk_probs):
        per_sample[idx].append(float(value))
    return np.asarray([float(np.mean(values)) if values else 0.5 for values in per_sample])


def _internal_group_validation(y, groups, seed: int):
    from sklearn.model_selection import GroupShuffleSplit
    y, groups = np.asarray(y, dtype=int), np.asarray(groups)
    for candidate_seed in range(seed, seed + 200):
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.20,
                                        random_state=candidate_seed).split(np.zeros(len(y)), y, groups))
        if len(set(y[tr])) == 2 and len(set(y[va])) == 2 and not (set(groups[tr]) & set(groups[va])):
            return tr, va
    raise ValueError("Could not create internal grouped validation split containing both labels")


def fit_phobert(texts, y, groups, chunk_ids, tokenizer, checkpoint_dir: str | Path,
                 seed: int = 42, epochs: int = MAX_EPOCHS, validation_chunk_ids=None,
                 validation_y=None, model_out: str | Path | None = None) -> PhoBertFit:
    """Fine-tune all PhoBERT weights with class-weighted, chunk-normalized loss.

    If validation data is supplied, early stopping picks the best of at most two epochs.
    The trainer never sees outer validation or holdout labels.
    """
    import torch
    from sklearn.metrics import f1_score
    from torch.optim import AdamW
    from torch.nn import functional as F
    y, groups = np.asarray(y, dtype=int), np.asarray(groups)
    set_torch_seed(seed)
    model = _load_classifier(checkpoint_dir, seed).to("cpu")
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pos_weight = max(float((y == 0).sum()) / max(int((y == 1).sum()), 1), 1.0)
    class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32)
    flat = [(row, int(label), 1.0 / len(chunk_ids[i]), i)
            for i, (chunks, label) in enumerate(zip(chunk_ids, y)) for row in chunks]
    rng = np.random.default_rng(seed)
    best_f1, best_epoch, stale = -1.0, 0, 0
    best_state = None
    losses, val_f1s = [], []
    started = time.perf_counter()
    max_epochs = max(1, min(int(epochs), MAX_EPOCHS))
    for epoch in range(max_epochs):
        model.train()
        order = rng.permutation(len(flat))
        epoch_losses = []
        for batch_no, start in enumerate(range(0, len(order), BATCH_SIZE), start=1):
            selected = [flat[i] for i in order[start:start + BATCH_SIZE]]
            batch = _batch_inputs([row for row, _, _, _ in selected], tokenizer, "cpu")
            labels = torch.tensor([label for _, label, _, _ in selected], dtype=torch.long)
            weights = torch.tensor([weight for _, _, weight, _ in selected], dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            per_item = F.cross_entropy(logits, labels, weight=class_weights, reduction="none")
            loss = (per_item * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            if batch_no % 25 == 0:
                print(f"[PhoBERT] epoch {epoch + 1}/{max_epochs}, batch {batch_no}/{math.ceil(len(order) / BATCH_SIZE)}",
                      flush=True)
        losses.append(float(np.mean(epoch_losses)))
        if validation_chunk_ids is None or validation_y is None:
            best_epoch = epoch + 1
            print(f"[PhoBERT] epoch {epoch + 1}/{max_epochs} complete; weighted train loss={losses[-1]:.4f}", flush=True)
            continue
        val_probs = aggregate_probabilities(model, validation_chunk_ids, tokenizer)
        val_pred = (val_probs >= 0.5).astype(int)
        score = float(f1_score(validation_y, val_pred, average="macro", zero_division=0))
        val_f1s.append(score)
        print(f"[PhoBERT] epoch {epoch + 1}/{max_epochs} complete; weighted train loss={losses[-1]:.4f}; internal grouped Macro-F1={score:.4f}", flush=True)
        if score > best_f1:
            best_f1, best_epoch, stale = score, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 1:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if model_out is not None:
        out = Path(model_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
    elapsed = time.perf_counter() - started
    result = PhoBertFit(model=model, best_epoch=best_epoch, train_seconds=elapsed,
                        train_loss=losses, validation_macro_f1=val_f1s)
    return result


def fit_with_internal_early_stopping(texts, y, groups, segmented_by_id, indices,
                                     chunk_mode: str, tokenizer, checkpoint_dir, seed: int):
    """Split the caller's training fold by group; select epochs without outer validation."""
    from src.models.phobert import prepare_chunk_ids
    indices = np.asarray(indices, dtype=int)
    local_y = np.asarray(y, dtype=int)[indices]
    local_groups = np.asarray(groups)[indices]
    tr, va = _internal_group_validation(local_y, local_groups, seed)
    train_texts = [segmented_by_id[i] for i in indices[tr]]
    val_texts = [segmented_by_id[i] for i in indices[va]]
    train_chunks = prepare_chunk_ids(train_texts, tokenizer, chunk_mode)
    val_chunks = prepare_chunk_ids(val_texts, tokenizer, chunk_mode)
    return fit_phobert(train_texts, local_y[tr], local_groups[tr], train_chunks, tokenizer,
                       checkpoint_dir, seed=seed, epochs=MAX_EPOCHS,
                       validation_chunk_ids=val_chunks, validation_y=local_y[va])


def release_fit(fit: PhoBertFit):
    import torch
    del fit.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
