"""
SVGA baseline (Yoo et al., KDD 2022) under our protocol (03_new_baselines.md).

Stage 1: the official SVGA model (third_party/svga_models, unmodified) estimates node features.
         - per-dataset hyperparameters from the official main.sh;
         - input = one-hot node identity ('diag'), the published setting;
         - unsupervised (y-ratio 0, official default): no labels in the imputer;
         - trained to reconstruct the features of 90% of the OBSERVED nodes; best epoch chosen on the
           other 10% of observed nodes (early stop after 200 epochs without improvement) (the official code selects on the true features of val nodes,
           which in our protocol are featureless, so that would leak).
Stage 2: the FP baseline's classifier (same GraphSAGE, same training) on [observed true features;
         SVGA estimates for featureless nodes]. Binary features: sigmoid of SVGA's logits.
"""
import io
import time

import numpy as np
import torch
from torch import optim
from torch_sparse import SparseTensor

try:
    from third_party.svga_models.svga import SVGA
except ImportError:  # official SVGA code is not redistributed; see README
    SVGA = None
from FP import train_FP

# official main.sh: cora branch; arxiv branch; everything else (citeseer, computers, photo) = default branch
SVGA_CONFIG = {
    'cora':       dict(emb_norm='unit', dec_bias=False, x_loss='balanced', hidden=256, lamda=1.0, beta=0.1, lr=1e-3, dropout=0.5),
    'ogbn-arxiv': dict(emb_norm='unit', dec_bias=False, x_loss='gaussian', hidden=512, lamda=0.1, beta=1.0, lr=1e-3, dropout=0.0),
    'default':    dict(emb_norm='unit', dec_bias=False, x_loss='balanced', hidden=256, lamda=0.1, beta=0.1, lr=1e-3, dropout=0.5),
}
SVGA_EPOCHS, SVGA_UPDATES = 2000, 10   # official defaults
SVGA_PATIENCE = 200   # official --patience option (default 0 = off); 200 epochs = our early-stopping rule


@torch.no_grad()
def _recall_at_k(pred, target, k=10):
    top = pred.topk(k, dim=1, sorted=False)[1]
    hit = target.gather(1, top).sum(1)
    n = target.sum(1)
    return (hit[n > 0] / n[n > 0]).mean().item()


def run_svga(dataset, graph, features, observable_id, masked_id, device, seed=72,
             epochs=SVGA_EPOCHS, updates=SVGA_UPDATES, patience=SVGA_PATIENCE):
    cfg = SVGA_CONFIG.get(dataset, SVGA_CONFIG['default'])
    continuous = cfg['x_loss'] == 'gaussian'
    N, F_dim = features.shape
    num_classes = 1  # y-decoder unused (no labels)

    obs = observable_id.cpu()
    g = torch.Generator().manual_seed(seed)
    perm = obs[torch.randperm(len(obs), generator=g)]
    n_hold = max(1, int(0.1 * len(obs)))
    hold_nodes, x_nodes = perm[:n_hold], perm[n_hold:]
    x_features = features[x_nodes].float()

    ei = graph.edge_index.cpu()
    edge_index = SparseTensor(row=ei[0], col=ei[1], value=torch.ones(ei.size(1)), sparse_sizes=(N, N)) \
        if N > 100_000 else ei   # official code: SparseTensor for the large graph (arxiv)

    model = SVGA(edge_index, N, F_dim, num_classes, cfg['hidden'], cfg['lamda'], cfg['beta'], 2, 'gcn',
                 cfg['dropout'], 'diag', cfg['x_loss'], cfg['emb_norm'], x_nodes, x_features, cfg['dec_bias'])
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
    model = model.to(device); edge_index = edge_index.to(device)
    x_nodes_d, hold_d = x_nodes.to(device), hold_nodes.to(device)
    x_features = x_features.to(device); hold_true = features[hold_nodes].float().to(device)

    print(f'  SVGA imputer: {cfg} | recon on {len(x_nodes):,} observed, select on {n_hold:,} held-out observed')
    best, best_epoch, buf = (np.inf if continuous else -np.inf), 0, io.BytesIO()
    t0 = time.time()
    for epoch in range(epochs + 1):
        if epoch > 0:
            model.train()
            for _ in range(updates):
                losses = model.to_losses(edge_index, x_nodes_d, x_features)
                optimizer.zero_grad(); sum(losses).backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            x_hat, _ = model(edge_index)
            if continuous:
                score = ((x_hat[hold_d] - hold_true) ** 2).mean(1).sqrt().mean().item()   # RMSE (official)
                better = score <= best
            else:
                score = _recall_at_k(x_hat[hold_d], hold_true, 10)                         # recall@10 (official)
                better = score >= best
        if better:
            best, best_epoch = score, epoch
            buf.seek(0); torch.save(model.state_dict(), buf)
        if epoch % 100 == 0:
            print(f'    SVGA epoch {epoch}/{epochs} | held-out {"RMSE" if continuous else "recall@10"} {score:.4f} '
                  f'| best {best:.4f} @ {best_epoch} | {time.time() - t0:.0f}s')
        if patience > 0 and epoch >= best_epoch + patience:   # official stopping rule
            print(f'    SVGA early stop at epoch {epoch}')
            break
    buf.seek(0); model.load_state_dict(torch.load(buf))
    model.eval()
    with torch.no_grad():
        x_hat, _ = model(edge_index)
        if not continuous:
            x_hat = torch.sigmoid(x_hat)
    imputed = features.clone().float()
    m = masked_id.cpu()
    imputed[m] = x_hat[m.to(device)].cpu()
    print(f'  SVGA done: best epoch {best_epoch}, held-out {best:.4f}, {time.time() - t0:.0f}s')
    del model; torch.cuda.empty_cache()
    return imputed


def train_SVGA(dataset, graph, features, labels, observable_id, masked_id, vali_id, test_id,
               num_classes, device, seed=72, **clf_kwargs):
    if SVGA is None:
        raise ImportError('SVGA needs the official model code in ogbn_benchmarks/third_party/svga_models/ (see README).')
    imputed = run_svga(dataset, graph, features, observable_id, masked_id, device, seed=seed)
    return train_FP(graph, features, labels, observable_id, masked_id, vali_id, test_id,
                    num_classes, device, imputed=imputed, model_name='SVGA', **clf_kwargs)
