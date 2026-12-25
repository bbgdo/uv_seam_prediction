from __future__ import annotations

import sys
import time
from collections import defaultdict
from typing import Any

import torch

from models.meshcnn_full.mesh import MeshCNNSample
from models.meshcnn_full.model import MeshCNNSegmenter
from models.utils.losses import focal_bce_with_logits
from models.utils.metrics import edge_f1


def append_debug_metrics(
    epoch_debug: dict[str, list[int]],
    model: MeshCNNSegmenter,
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    for layer_idx, pool in enumerate(model.pools):
        for key, value in pool.get_last_debug().items():
            epoch_debug[f'pool/layer{layer_idx}_{key}'].append(value)
    epoch_debug['unpool/final_edge_count_mismatch'].append(abs(logits.numel() - labels.numel()))


def finalize_debug(epoch_debug: dict[str, list[int]]) -> dict[str, float]:
    return {tag: sum(values) / len(values) for tag, values in epoch_debug.items()}


def log_debug_scalars(writer, debug_metrics: dict[str, float], epoch: int, prefix: str = '') -> None:
    if writer is None:
        return
    for tag, value in debug_metrics.items():
        writer.add_scalar(f'{prefix}/{tag}' if prefix else tag, value, epoch)


def format_debug_summary(debug_metrics: dict[str, float], metrics: dict[str, Any]) -> str:
    parts = []
    pred_pos_rate = metrics.get('pred_pos_rate')
    if pred_pos_rate is not None:
        parts.append(f'pred_pos_rate {pred_pos_rate:.4f}')
    mismatch = debug_metrics.get('unpool/final_edge_count_mismatch')
    if mismatch is not None:
        parts.append(f'unpool_mismatch {mismatch:.2f}')
    return ' | '.join(parts)


def run_epoch(
    model: MeshCNNSegmenter,
    samples: list[MeshCNNSample],
    device: torch.device,
    pos_weight: torch.Tensor,
    focal_gamma: float,
    optimizer: torch.optim.Optimizer | None = None,
    grad_accum_steps: int = 1,
    progress_prefix: str | None = None,
) -> tuple[float, dict[str, Any], dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    epoch_debug: dict[str, list[int]] = defaultdict(list)
    is_tty = sys.stdout.isatty()

    if training:
        optimizer.zero_grad(set_to_none=True)

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for idx, sample in enumerate(samples, start=1):
            step_t0 = time.time()
            labels = sample.edge_labels.to(device)
            logits = model(sample)
            append_debug_metrics(epoch_debug, model, logits, labels)
            loss = focal_bce_with_logits(logits, labels, pos_weight, gamma=focal_gamma)

            if training:
                (loss / max(grad_accum_steps, 1)).backward()
                if idx % grad_accum_steps == 0 or idx == len(samples):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            step_time = time.time() - step_t0
            loss_value = float(loss.detach().item())
            total_loss += loss_value
            should_print = (
                training
                and progress_prefix
                and (
                    is_tty
                    or idx % 20 == 0
                    or idx == len(samples)
                )
            )
            if should_print:
                if is_tty:
                    print(
                        f'\r{progress_prefix} loss {total_loss / idx:.4f} | '
                        f'step {idx:03d}/{len(samples)} [{step_time:.2f}s]',
                        end='',
                        flush=True,
                    )
                else:
                    print(
                        f'{progress_prefix} loss {total_loss / idx:.4f} | '
                        f'step {idx:03d}/{len(samples)} [{step_time:.2f}s]',
                        flush=True,
                    )
            all_logits.append(logits.detach().cpu())
            all_labels.append(sample.edge_labels.detach().cpu())

    if training and progress_prefix and is_tty:
        print()

    cat_logits = torch.cat(all_logits)
    cat_labels = torch.cat(all_labels)
    metrics = edge_f1(cat_logits, cat_labels)
    metrics['pred_pos_rate'] = float((torch.sigmoid(cat_logits) >= 0.5).float().mean().item())
    return total_loss / max(len(samples), 1), metrics, finalize_debug(epoch_debug)


@torch.no_grad()
def predict_logits_labels(
    model: MeshCNNSegmenter,
    samples: list[MeshCNNSample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits = []
    labels = []
    for sample in samples:
        logits.append(model(sample).detach().cpu())
        labels.append(sample.edge_labels.detach().cpu())
    return torch.cat(logits), torch.cat(labels)
