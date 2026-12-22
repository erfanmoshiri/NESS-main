"""
D2PT baseline (Liu et al., KDD 2023) under our protocol (03_new_baselines.md).

Official model / propagation / kNN / prototype-alignment code (third_party/d2pt, unmodified);
the training loop follows the official main.py. Adaptations:
  - whole-node missingness: featureless rows are zero (official: entry-wise masking);
  - no edge dropping (official scripts drop 50% of edges; our graphs are complete);
  - our label split; best epoch = highest validation macro-F1 on val ∩ featureless
    (official: val accuracy / loss), same as every other model here;
  - hyperparameters from the official scripts (cora, citeseer, arxiv); amac / amap have no
    official script: the official defaults diverge there, so the official arxiv settings are used
    (chosen by validation, see D2PT_CONFIG).
Inference uses the graph-propagated view only (official).
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from third_party.d2pt.models import DDPT
from third_party.d2pt.utils import (feature_propagation, edge_index_to_sparse_mx, process_adj,
                                    get_knn_graph, get_proto_norm_weighted, proto_align_loss)

_DEFAULT = dict(T=20, alpha=0.01, hidden=64, lr=0.1, weight_decay=0.005, dropout=0.5, lambda_pa=4.0,
                lambda_ce_aug=0.2, num_neighbor=5, batch_size=0, use_bn=False, epochs=2000)
D2PT_CONFIG = {   # scripts/d2pt/<dataset>.sh
    'cora':       dict(_DEFAULT, T=20, hidden=256, lambda_pa=1.5, lambda_ce_aug=1.5, num_neighbor=15),
    'citeseer':   dict(_DEFAULT, T=20, hidden=256, lambda_pa=10.0, lambda_ce_aug=1.0, num_neighbor=5),
    'ogbn-arxiv': dict(_DEFAULT, T=10, epochs=5000, hidden=1024, lr=0.005, weight_decay=0.0005, lambda_pa=5.0,
                       lambda_ce_aug=0.5, num_neighbor=10, batch_size=1024, use_bn=True),
}
# amac / amap: no official script. The official defaults diverge on these graphs (raw bag-of-words row sums ~260;
# test F1 .11 / .38). Chosen by VALIDATION among 14 settings (e_d2pt_fix, 2026-12-11): the official ARXIV settings
# (BN, hidden 1024, T 10, lr 0.005, wd 5e-4), full batch, official 2000-epoch budget.
for _d in ('amac', 'amap'):
    D2PT_CONFIG[_d] = dict(_DEFAULT, T=10, hidden=1024, lr=0.005, weight_decay=0.0005, lambda_pa=5.0,
                           lambda_ce_aug=0.5, num_neighbor=10, use_bn=True)


def _macro_f1(logits, y, idx):
    return f1_score(y[idx].cpu().numpy(), logits[idx].argmax(1).cpu().numpy(), average='macro')


def train_D2PT(dataset, graph, features, labels, observable_id, masked_id, vali_id, test_id,
               num_classes, device, train_id, log_path=None, lr=None, normalize=False):
    cfg = dict(D2PT_CONFIG.get(dataset, _DEFAULT))
    if lr is not None:
        cfg['lr'] = lr                                 # override (validation grid on amac / amap)
    cfg['normalize'] = normalize
    print(f'  D2PT config: {cfg}')
    N = features.size(0)
    x = features.clone().float().cpu()
    x[masked_id.cpu()] = 0.0                          # whole-node missingness
    if normalize:   # the official default normalize_features=True (row sums to 1, as PyG NormalizeFeatures)
        x = x / x.sum(1, keepdim=True).clamp(min=1e-12)
    labels = labels.to(device).view(-1)
    idx_train, idx_val, idx_test = train_id.to(device), vali_id.to(device), test_id.to(device)

    t0 = time.time()
    adj = process_adj(edge_index_to_sparse_mx(graph.edge_index.cpu().numpy(), N))
    x_prop = feature_propagation(adj, x, cfg['T'], cfg['alpha'])
    adj_knn = get_knn_graph(x_prop, cfg['num_neighbor'], knn_metric='cosine',
                            batch_size=5000 if N > 100_000 else 0)   # official: batched kNN on arxiv
    adj_knn = process_adj(adj_knn)
    x_prop_aug = feature_propagation(adj_knn, x, cfg['T'], cfg['alpha'])
    print(f'  propagation + kNN graph: {time.time() - t0:.0f}s')

    model = DDPT(nfeat=x.size(1), nhid=cfg['hidden'], nclass=num_classes, dropout=cfg['dropout'],
                 use_bn=cfg['use_bn']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    x_prop, x_prop_aug = x_prop.to(device), x_prop_aug.to(device)
    train_mask = torch.zeros(N, dtype=torch.bool, device=device); train_mask[idx_train] = True
    idx_not_train = torch.where(~train_mask)[0]

    def losses(feat, output, feat_aug, output_aug, lab_idx, n_lab):
        loss = F.nll_loss(output[:n_lab] if lab_idx is None else output[lab_idx], labels[idx_train])
        if cfg['lambda_ce_aug'] > 0:
            loss = loss + cfg['lambda_ce_aug'] * F.nll_loss(
                output_aug[:n_lab] if lab_idx is None else output_aug[lab_idx], labels[idx_train])
        if cfg['lambda_pa'] > 0:
            p = torch.exp(output)
            conf, pseudo = p.max(1)[0], p.max(1)[1].type_as(labels)
            if lab_idx is None:
                pseudo[:n_lab] = labels[idx_train]; conf[:n_lab] = 1.0
            else:
                pseudo[lab_idx] = labels[lab_idx]; conf[lab_idx] = 1.0
            proto_aug = get_proto_norm_weighted(num_classes, feat_aug, pseudo, conf)
            proto = get_proto_norm_weighted(num_classes, feat, pseudo, conf)
            loss = loss + cfg['lambda_pa'] * proto_align_loss(proto_aug, proto)
        return loss

    best_val, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    for epoch in range(cfg['epochs']):
        model.train()
        if cfg['batch_size'] == 0:                    # official train_full_batch
            feat, output = model(x_prop)
            feat_aug, output_aug = model(x_prop_aug)
            loss = losses(feat, output, feat_aug, output_aug, idx_train, None)
        else:                                         # official train_mini_batch
            unl = idx_not_train[torch.randperm(idx_not_train.size(0), device=device)][:cfg['batch_size']]
            batch = torch.cat((idx_train, unl)); n_lab = idx_train.size(0)
            feat, output = model(x_prop[batch])
            feat_aug, output_aug = model(x_prop_aug[batch])
            loss = losses(feat, output, feat_aug, output_aug, None, n_lab)
        model.zero_grad(); loss.backward(); optimizer.step()

        model.eval()
        with torch.no_grad():
            _, out = model(x_prop, True)
        val_f1 = _macro_f1(out, labels, idx_val)
        if val_f1 > best_val:
            best_val, best_epoch = val_f1, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 100 == 0:
            print(f'  Epoch {epoch}/{cfg["epochs"]} | loss {loss.item():.4f} | Val F1 {val_f1:.4f} '
                  f'| best {best_val:.4f} @ {best_epoch} | {time.time() - t0:.0f}s')

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        _, out = model(x_prop, True)
    test_f1 = _macro_f1(out, labels, idx_test)
    test_acc = (out[idx_test].argmax(1) == labels[idx_test]).float().mean().item()
    print(f'  Best Val F1: {best_val:.4f} @ epoch {best_epoch} | Test F1: {test_f1:.4f} | {time.time() - t0:.0f}s')
    return best_val, test_f1, test_acc
