"""
View quality vs missing rate (research_plan/reviewer_response/09, Part A). No training.
For each rho: view 1 = rescaled-PPR prefill; view 2 = simulated missingness (a share of the
observed nodes hidden and re-imputed), exactly as NESS builds them. Reports
  - share of ALL nodes whose input differs between the views (the hidden observed nodes)
  - class signal of each view: linear probe trained on TRUE features of training nodes,
    macro-F1 on validation featureless nodes and on validation hidden nodes
  - centred cosine / relative difference between the two views, for featureless and hidden nodes
for --sim_hide_mode observed (30% of observed) and graph (6% of all nodes, capped at 50% of observed).

Usage (from ogbn_benchmarks/):  python analyze_views.py [--rates 0.4 0.6 0.8 0.9 0.95] [--device cpu]
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, '..')
from data_loader import load_dataset, get_label_split
from src.utils_ogbn import simulate_node_missingness
from NESS_bench import _impute_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='ogbn-arxiv')
    ap.add_argument('--rates', type=float, nargs='+', default=[0.4, 0.6, 0.8, 0.9, 0.95])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='results_decoupled/analysis_views_vs_rate.json')
    args = ap.parse_args()
    dev = torch.device(args.device)

    g, adj, x, y, C = load_dataset(args.dataset)
    N = x.size(0); ei = g.edge_index
    tr, va, te = get_label_split(args.dataset, N, seed=72)
    yn = y.numpy()
    clf = LogisticRegression(max_iter=300).fit(x[tr].numpy(), yn[tr.numpy()])   # probe on TRUE features
    probe = lambda X, idx: float(f1_score(yn[idx], clf.predict(X[idx].numpy()), average='macro')) if len(idx) else float('nan')
    out = {}
    for rho in args.rates:
        obs, miss = simulate_node_missingness(torch.arange(N), adj, x, y, 'MCAR', rho, 72)
        ob = torch.zeros(N, dtype=torch.bool); ob[obs] = True
        x0 = x.clone(); x0[~ob] = 0.0
        v1 = _impute_features('ppr_rescaled', ei, x0, ob, N, 40, dev, alpha=0.15)
        mu = x[ob].mean(0, keepdim=True)
        for mode in ('observed', 'graph'):
            hide = 0.3 if mode == 'observed' else min(0.5, 0.06 * N / int(ob.sum()))
            gen = torch.Generator().manual_seed(100_019)          # same stream as training (first draw)
            keep = ob & (torch.rand(N, generator=gen) >= hide)
            xk = x.clone(); xk[~keep] = 0.0
            v2 = _impute_features('ppr_rescaled', ei, xk, keep, N, 40, dev, alpha=0.15)
            hidden = ob & ~keep
            va_miss = va[torch.isin(va, miss)].numpy()
            va_hid = va[hidden[va]].numpy()
            def diff(idx):
                A, B = v1[idx], v2[idx]
                cc = F.cosine_similarity(A - mu, B - mu, dim=1).mean().item()
                rd = ((A - B).norm(dim=1) / A.norm(dim=1).clamp(min=1e-9)).mean().item()
                return cc, rd
            cf, rf = diff(torch.as_tensor(va_miss)); ch, rh = diff(torch.as_tensor(va_hid))
            rec = {'hide_frac_of_observed': hide, 'differing_share_of_graph': float(hidden.float().mean()),
                   'probe_featureless_v1': probe(v1, va_miss), 'probe_featureless_v2': probe(v2, va_miss),
                   'probe_hidden_v1_true': probe(v1, va_hid), 'probe_hidden_v2_imputed': probe(v2, va_hid),
                   'centred_cos_featureless': cf, 'rel_diff_featureless': rf,
                   'centred_cos_hidden': ch, 'rel_diff_hidden': rh}
            out[f'{rho}_{mode}'] = rec
            print(f'rho={rho:<4} mode={mode:8} | views differ on {rec["differing_share_of_graph"]:.1%} of nodes '
                  f'(hide {hide:.0%} of observed) | probe featureless v1 {rec["probe_featureless_v1"]:.3f} '
                  f'v2 {rec["probe_featureless_v2"]:.3f} | hidden: true {rec["probe_hidden_v1_true"]:.3f} '
                  f'imputed {rec["probe_hidden_v2_imputed"]:.3f} | cos featureless {cf:.3f} hidden {ch:.3f}', flush=True)
        # ---- imputation pair: view 1 = rescaled PPR, view 2 = random-walk FP (same observed set) ----
        v2a = _impute_features('fp_rw', ei, x0, ob, N, 40, dev, alpha=0.15)
        idx = adj.coalesce().indices()
        A = torch.sparse_coo_tensor(idx, torch.ones(idx.size(1)), (N, N)).coalesce()
        o = ob.float().unsqueeze(1)
        h1 = torch.sparse.mm(A, o).squeeze(1) > 0
        h2 = torch.sparse.mm(A, torch.sparse.mm(A, o)).squeeze(1) > 0
        m_all = ~ob
        buckets = {'all_featureless': m_all, '1hop_observed_nbr': m_all & h1,
                   'nearest_obs_2hops': m_all & ~h1 & h2, 'nearest_obs_3plus': m_all & ~h1 & ~h2}
        rec = {'share_featureless': float(m_all.float().mean())}
        line = f'rho={rho:<4} PAIR PPR-rescaled vs FP-rw | featureless {rec["share_featureless"]:.1%} of nodes'
        for name, msk in buckets.items():
            ids = msk.nonzero().squeeze(1)
            if ids.numel() == 0:
                continue
            A1, B1 = v1[ids], v2a[ids]
            cc = F.cosine_similarity(A1 - mu, B1 - mu, dim=1).mean().item()
            rd = ((A1 - B1).norm(dim=1) / A1.norm(dim=1).clamp(min=1e-9)).mean().item()
            rec[name] = {'share_of_featureless': float(msk.sum()) / float(m_all.sum()), 'centred_cos': cc, 'rel_diff': rd}
            line += f' | {name} ({rec[name]["share_of_featureless"]:.0%}): cos {cc:.3f} rd {rd:.3f}'
        rec['probe_featureless_v1'] = probe(v1, va_miss); rec['probe_featureless_v2'] = probe(v2a, va_miss)
        line += f' | probe v1 {rec["probe_featureless_v1"]:.3f} v2 {rec["probe_featureless_v2"]:.3f}'
        out[f'{rho}_imputation_pair'] = rec
        print(line, flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
