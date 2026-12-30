import csv
import json
import math
import re
import numpy as np
import torch
from datetime import datetime
from pathlib import Path

class GradientRecorder:
    """
    Track the batch RMS of loss gradients across
    all trainable parameters before clipping.
    """
    def __init__(self, model, config, model_label='PD-STGNN', root='results'):
        label = re.sub(r'[^A-Za-z0-9_.-]+', '_', model_label)
        self.output_dir = Path(root) / (label + '_gradients_' +
                                      datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.output_dir.mkdir(parents=True, exist_ok=False)
        # Collect all trainable model parameters
        named = [
            (n, p)
            for n, p in model.named_parameters()
            if p.requires_grad
        ]

        if not named:
            raise ValueError("The model has no trainable parameters.")

        self.groups = {
            'Full_model': [p for _, p in named]
        }
        self.pending = []
        metadata = {
            'model_label': model_label,
            'config': config,
            'torch_version': str(torch.__version__),
            'torch_initial_seed': torch.initial_seed(),
            'measurement': 'loss gradients before clipping; not Adam update magnitudes',
            'summary': 'equal-batch RMS statistics, complete finite groups only',
            'groups': {name: sum(p.numel() for p in ps)
                       for name, ps in self.groups.items()},
            'parameter_names': {name: [n for n, p in named
                                     if id(p) in {id(q) for q in ps}]
                                for name, ps in self.groups.items()},
        }
        (self.output_dir / 'gradient_metadata.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
            encoding='utf-8')

    @torch.no_grad()
    def capture(self, epoch, loss, valid_targets):
        """
        Buffer the batch status and pre-clipping gradient RMS when available.
        Only valid batches contribute to the epoch summary.
        """

        rows = []
        for name, params in self.groups.items():
            count = sum(p.numel() for p in params)

            row = dict(
                Epoch=epoch,
                Group=name,
                Grad_RMS=math.nan,
                Status='no_valid_targets'
            )
            if valid_targets > 0:
                device = params[0].device
                ss = torch.zeros((), dtype=torch.float64, device=device)
                bad = torch.zeros((), dtype=torch.int64, device=device)
                observed = 0
                for p in params:
                    if p.grad is None:
                        continue
                    g = p.grad.detach()
                    if g.is_sparse:
                        raise ValueError('This recorder supports only dense gradients.')
                    observed += g.numel()
                    bad += (~torch.isfinite(g)).sum()
                    ss += g.to(torch.float64).square().sum()
                nbad = int(bad.item())

                status = []
                if not math.isfinite(loss):
                    status.append('nonfinite_loss')
                if observed != count:
                    status.append('missing_grad')
                if nbad:
                    status.append('nonfinite_grad')
                value = float(ss.item())
                if not status and not math.isfinite(value):
                    status.append('nonfinite_norm')
                row['Status'] = '|'.join(status) if status else 'ok'
                # Require finite loss and complete, finite gradients.
                # Divide the sum of squared gradients by the number of
                # trainable scalar parameters before taking the square root.
                if not status:
                    row['Grad_RMS'] = math.sqrt(value / count)
            rows.append(row)
        self.pending.extend(rows)

    @staticmethod
    def _append(path, rows):
        if not rows:
            return
        exists = path.exists()
        with path.open('a', newline='', encoding='utf-8' if exists else 'utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if not exists:
                writer.writeheader()
            writer.writerows(rows)
    def finish_epoch(self, epoch):
        """
        Compute the mean and the 25th and 75th percentiles of batch RMS
        values within each epoch. Each valid batch has equal weight.
        """
        if any(r['Epoch'] != epoch for r in self.pending):
            raise ValueError('Call finish_epoch at the end of each epoch.')

        summaries = []

        for name in self.groups:
            values = np.asarray([
                r['Grad_RMS'] for r in self.pending
                if r['Group'] == name and r['Status'] == 'ok'
            ])

            item = dict(
                Epoch=epoch,
                Group=name,
                Grad_RMS_Mean=float(np.mean(values)) if len(values) else math.nan,
                Grad_RMS_P25=float(np.percentile(values, 25)) if len(values) else math.nan,
                Grad_RMS_P75=float(np.percentile(values, 75)) if len(values) else math.nan
            )

            summaries.append(item)

        self._append(self.output_dir / 'gradient_epochs.csv', summaries)
        self.pending.clear()
