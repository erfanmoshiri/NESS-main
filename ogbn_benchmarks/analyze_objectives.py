"""
Objective analysis (research_plan/reviewer_response/08_objective_analysis.md): for each
auxiliary objective, measure WITHOUT training it
  - class relevance: how much the objective's TARGET tells about the class
  - novelty:         how much of the target the trained backbone (no auxiliary objective)
                     can NOT already predict; plus the same probe on the input prefill alone
Decoupled protocol (labels independent of the feature mask). Probes are fit on TRAINING
nodes and scored on VALIDATION nodes; only training labels enter any target.

Backbone = round-3 run V1x (rescaled-PPR prefill + indicator, simulated-missingness view,
cross-view prediction, no hist/path), loaded from its saved weights.

Usage (from ogbn_benchmarks/):
    python analyze_objectives.py --backbone results_decoupled/<V1x run dir>
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score, roc_auc_score

sys.path.insert(0, '..')
from data_loader import load_dataset, get_label_split
from src.utils_ogbn import simulate_node_missingness
from src.fast_ssl_compute import compute_khop_neighborhood_targets
from NESS_bench import (_build_model, _impute_features, _compute_label_histogram, _build_csr,
                        _random_walk, _within2_pairs, _landmark_distances, UndirectedMaskEdge)


def class_probe(t, y, fit_idx, eval_idx):
    """macro-F1 of a logistic probe target -> class (fit on fit_idx, scored on eval_idx)."""
    clf = LogisticRegression(max_iter=300)
    clf.fit(t[fit_idx], y[fit_idx])
    return float(f1_score(y[eval_idx], clf.predict(t[eval_idx]), average='macro'))


def ridge_r2(rep, t, fit_idx, eval_idx):
    """R^2 (variance-weighted) of a ridge probe representation -> target."""
    m = Ridge(alpha=1.0).fit(rep[fit_idx], t[fit_idx])
    return float(r2_score(t[eval_idx], m.predict(rep[eval_idx]), multioutput='variance_weighted'))


def pair_auc(rep, a_fit, b_fit, l_fit, a_ev, b_ev, l_ev):
    """AUC of a logistic probe on rep[a]*rep[b] (the objectives' pair heads use z_u * z_v)."""
    clf = LogisticRegression(max_iter=500).fit(rep[a_fit] * rep[b_fit], l_fit)
    return float(roc_auc_score(l_ev, clf.predict_proba(rep[a_ev] * rep[b_ev])[:, 1]))


def novelty_from_r2(r2):
    return float(min(1.0, max(0.0, 1.0 - r2)))


def novelty_from_auc(auc):
    return float(min(1.0, max(0.0, 1.0 - (2 * auc - 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, help='run dir of the trained backbone (V1x)')
    ap.add_argument('--n_pairs', type=int, default=40000)
    ap.add_argument('--out', default='results_decoupled/analysis_objectives.json')
    ap.add_argument('--part', default='all', choices=['all', 'new'],
                    help='all = original objectives + candidates; new = only the candidate objectives')
    args = ap.parse_args()
    if args.part == 'new':
        args.out = args.out.replace('.json', '_candidates.json')
    cfg = json.load(open(os.path.join(args.backbone, 'config.json')))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0); np.random.seed(0)

    g, adj, x, y, C = load_dataset(cfg['dataset'])
    N, D = x.shape
    ei = g.edge_index
    obs, miss = simulate_node_missingness(torch.arange(N), adj, x, y, 'MCAR', cfg['miss_rate'], cfg['seed'])
    ob = torch.zeros(N, dtype=torch.bool); ob[obs] = True
    tr, va, te = get_label_split(cfg['dataset'], N, seed=cfg['seed'])
    yn = y.numpy()
    tr_n, va_n = tr.numpy(), va.numpy()
    va_m = va[torch.isin(va, miss)].numpy()          # validation, featureless (evaluation population)

    # ---- inputs exactly as the backbone saw them: prefill + indicator ----
    xm = x.clone(); xm[miss] = 0.0
    pre = xm.clone()
    pre[miss] = _impute_features(cfg['prefill'], ei, xm, ob, N, cfg['fp_iterations'], dev,
                                 alpha=cfg['ppr_alpha'])[miss]
    ind = (~ob).float().unsqueeze(1)
    xin = torch.cat([pre, ind], dim=1)

    # ---- backbone ----
    model = _build_model(D, C, 256, cfg['hidden'], 64, cfg['dropout'], 0.5, dev,
                         encoder_layer=cfg['encoder_layer'], num_layers=cfg['num_layers'],
                         in_channels=D + 1)
    model.load_state_dict(torch.load(os.path.join(args.backbone, 'model_weights.pt'), map_location=dev))
    model.eval()
    enc = lambda feats, edges: model.encoder(feats.to(dev), edges.to(dev)).detach().cpu()
    with torch.no_grad():
        z = enc(xin, ei)
    Z, X = z.numpy(), xin.numpy()
    res = {}

    def report(name, rel, nov_z, nov_x, note=''):
        res[name] = {'class_relevance': rel, 'novelty_backbone': nov_z, 'novelty_input': nov_x, 'note': note}
        print(f'{name:10} | class relevance {rel:7.3f} | novelty: backbone {nov_z:.3f}  input-only {nov_x:.3f}  {note}')

    rowptr, col = _build_csr(ei, N)
    rp, cl = rowptr.to(dev), col.to(dev)
    tr_t, va_t = tr.to(dev), va.to(dev)
    is_tr = torch.zeros(N, dtype=torch.bool); is_tr[tr] = True

    def far_negs(starts, kind):
        cand = (_random_walk(rp, cl, starts, 3)[:, -1] if kind == 'ring3'
                else torch.randint(0, N, (starts.numel(),), device=dev))
        for r in range(8):
            bad = _within2_pairs(rp, cl, N, starts, cand)
            if not bad.any():
                break
            cand[bad] = (_random_walk(rp, cl, starts[bad], 3)[:, -1] if (kind == 'ring3' and r < 6)
                         else torch.randint(0, N, (int(bad.sum()),), device=dev))
        return cand

    def same_class_lift(a, b, l):
        a, b, l = a.cpu(), b.cpu(), np.asarray(l)
        both = (is_tr[a] & is_tr[b]).numpy()
        same = (y[a] == y[b]).numpy()
        return float(same[both & (l == 1)].mean() - same[both & (l == 0)].mean())

    def pair_set(start_pool, kind):
        s = start_pool[torch.randint(0, start_pool.numel(), (args.n_pairs,), device=dev)]
        pos = _random_walk(rp, cl, s, 2)[:, -1]
        neg = far_negs(s, kind)
        a = torch.cat([s, s]); b = torch.cat([pos, neg])
        l = np.r_[np.ones(args.n_pairs), np.zeros(args.n_pairs)]
        return a, b, l

    if args.part == 'all':
        print('\n=== per-node targets (class relevance = probe target->class macro-F1 on val featureless nodes;'
              ' novelty = 1 - R^2 of ridge probe -> target, val nodes) ===')
        # hist: training labels only, own label excluded (as in training)
        hist = _compute_label_histogram(adj.cpu(), y, tr, C, k=2, exclude_self=True).numpy()
        v = hist.sum(1) > 0
        fit, ev = tr_n[v[tr_n]], va_n[v[va_n]]
        evm = va_m[v[va_m]]
        report('hist', class_probe(hist, yn, fit, evm), novelty_from_r2(ridge_r2(Z, hist, fit, ev)),
               novelty_from_r2(ridge_r2(X, hist, fit, ev)))

        # centroid / stats: 2-hop observed-neighbour feature mean / std (as in training)
        cen, std = compute_khop_neighborhood_targets(adj.cpu(), x, obs, k=2)
        cen, std = cen.numpy(), std.numpy()
        for name, t in (('centroid', cen), ('stats', std)):
            v = np.abs(t).sum(1) > 0
            fit, ev, evm = tr_n[v[tr_n]], va_n[v[va_n]], va_m[v[va_m]]
            report(name, class_probe(t, yn, fit, evm), novelty_from_r2(ridge_r2(Z, t, fit, ev)),
                   novelty_from_r2(ridge_r2(X, t, fit, ev)))

        # recon: hide half of the observed nodes (zero rows, indicator 1), predict their true features
        gen = torch.Generator().manual_seed(1)
        held = obs[torch.rand(obs.numel(), generator=gen) < 0.5]
        xr = xin.clone(); xr[held, :D] = 0.0; xr[held, D] = 1.0
        with torch.no_grad():
            zr = enc(xr, ei).numpy()
        held_n = held.numpy(); trs, vas = set(tr_n.tolist()), set(va_n.tolist())
        h_fit = np.array([i for i in held_n if i in trs]); h_ev = np.array([i for i in held_n if i in vas])
        tx = x.numpy()
        rel = class_probe(tx, yn, tr_n, va_n)   # how class-relevant true features are (val nodes)
        report('recon', rel, novelty_from_r2(ridge_r2(zr, tx, h_fit, h_ev)),
               novelty_from_r2(ridge_r2(xr.numpy(), tx, h_fit, h_ev)),
               note='(relevance = true features -> class, all val nodes)')

        # anchor: normalised hop distances to K=16 random landmarks (anchorcls uses the same distances)
        idx = adj.coalesce().indices()
        A = torch.sparse_coo_tensor(idx, torch.ones(idx.size(1)), (N, N)).coalesce().to(dev)
        lm = torch.randperm(N)[:16].to(dev)
        ad = _landmark_distances(A, lm, N, dev).cpu().numpy()
        report('anchor', class_probe(ad, yn, tr_n, va_m), novelty_from_r2(ridge_r2(Z, ad, tr_n, va_n)),
               novelty_from_r2(ridge_r2(X, ad, tr_n, va_n)), note='(anchorcls: same distances, bucketed)')

        print('\n=== pair targets (class relevance = P(same class | positive) - P(same class | negative),'
              ' train-labelled pairs; novelty from AUC of a logistic probe on rep[u]*rep[v], val pairs) ===')
        for name, kind in (('path', 'far'), ('path_ring3', 'ring3')):
            af, bf, lf = pair_set(tr_t, kind)
            ae, be, le = pair_set(va_t, kind)
            rel = same_class_lift(af, bf, lf)
            nz = novelty_from_auc(pair_auc(Z, af.cpu(), bf.cpu(), lf, ae.cpu(), be.cpu(), le))
            nx = novelty_from_auc(pair_auc(X, af.cpu(), bf.cpu(), lf, ae.cpu(), be.cpu(), le))
            report(name, rel, nz, nx, note='(negatives: ' + ('exactly 3 hops' if kind == 'ring3' else 'random >=3 hops') + ')')

        # triplet: anchor closer to a <=2-hop node than to a >=3-hop node, in raw embedding distance
        s = va_t[torch.randint(0, va_t.numel(), (args.n_pairs,), device=dev)]
        p = _random_walk(rp, cl, s, 2)[:, -1]; q = far_negs(s, 'far')
        s, p, q = s.cpu(), p.cpu(), q.cpu()
        def trip_acc(R):
            R = torch.as_tensor(R)
            return float(((R[s] - R[p]).pow(2).sum(1) < (R[s] - R[q]).pow(2).sum(1)).float().mean())
        st = tr_t[torch.randint(0, tr_t.numel(), (args.n_pairs,), device=dev)]
        pt = _random_walk(rp, cl, st, 2)[:, -1]; qt = far_negs(st, 'far')
        lift = same_class_lift(torch.cat([st, st]), torch.cat([pt, qt]), np.r_[np.ones(len(st)), np.zeros(len(st))])
        report('triplet', lift, novelty_from_auc(trip_acc(Z)), novelty_from_auc(trip_acc(X)),
               note='(novelty from triplet accuracy of raw distances, no probe)')

        # edge: hide 30% of undirected edges; can the embedding of the masked graph recover them?
        torch.manual_seed(2)
        rem, hidden = UndirectedMaskEdge(p=0.3)(ei)
        with torch.no_grad():
            ze = enc(xin, rem).numpy()
        perm = torch.randperm(hidden.size(1))
        hf, he = hidden[:, perm[:args.n_pairs]], hidden[:, perm[args.n_pairs:2 * args.n_pairs]]
        nf = torch.randint(0, N, (2, args.n_pairs)); ne = torch.randint(0, N, (2, args.n_pairs))
        af, bf = torch.cat([hf[0], nf[0]]), torch.cat([hf[1], nf[1]]); lf = np.r_[np.ones(hf.size(1)), np.zeros(args.n_pairs)]
        ae, be = torch.cat([he[0], ne[0]]), torch.cat([he[1], ne[1]]); le = np.r_[np.ones(he.size(1)), np.zeros(args.n_pairs)]
        rel = same_class_lift(af, bf, lf)
        report('edge', rel, novelty_from_auc(pair_auc(ze, af, bf, lf, ae, be, le)),
               novelty_from_auc(pair_auc(X, af, bf, lf, ae, be, le)), note='(30% edges hidden; random negatives)')


    # ======================= candidate objectives (08) =======================
    print('\n=== CANDIDATE objectives ===')
    ekeys = torch.sort(ei[0] * N + ei[1]).values.to(dev)
    def adjacent(a, b):
        k = a * N + b
        pos = torch.searchsorted(ekeys, k).clamp(max=ekeys.numel() - 1)
        return ekeys[pos] == k

    # (1) edge with HARD negatives: non-edges 2-3 hops away
    def hard_nonedge(u):
        steps = torch.randint(2, 4, (1,)).item()
        v = _random_walk(rp, cl, u, steps)[:, -1]
        for _ in range(6):
            bad = (v == u) | adjacent(u, v)
            if not bad.any():
                break
            v[bad] = _random_walk(rp, cl, u[bad], torch.randint(2, 4, (1,)).item())[:, -1]
        keep = ~((v == u) | adjacent(u, v))
        return u[keep], v[keep]
    torch.manual_seed(2)
    rem, hidden = UndirectedMaskEdge(p=0.3)(ei)
    with torch.no_grad():
        ze = enc(xin, rem).numpy()
    perm = torch.randperm(hidden.size(1))
    hf, he = hidden[:, perm[:args.n_pairs]], hidden[:, perm[args.n_pairs:2 * args.n_pairs]]
    nfu, nfv = hard_nonedge(hf[0].to(dev)); neu, nev = hard_nonedge(he[0].to(dev))
    af, bf = torch.cat([hf[0], nfu.cpu()]), torch.cat([hf[1], nfv.cpu()]); lf = np.r_[np.ones(hf.size(1)), np.zeros(nfu.numel())]
    ae, be = torch.cat([he[0], neu.cpu()]), torch.cat([he[1], nev.cpu()]); le = np.r_[np.ones(he.size(1)), np.zeros(neu.numel())]
    report('edge_hard', same_class_lift(af, bf, lf), novelty_from_auc(pair_auc(ze, af, bf, lf, ae, be, le)),
           novelty_from_auc(pair_auc(X, af, bf, lf, ae, be, le)), note='(negatives: non-edges 2-3 hops away)')

    # (2) triplet with 3-hop far nodes (relevance on train-start, novelty on val-start triplets)
    def trip_sets(pool):
        a = pool[torch.randint(0, pool.numel(), (args.n_pairs,), device=dev)]
        return a, _random_walk(rp, cl, a, 2)[:, -1], far_negs(a, 'ring3')
    st, pt, qt = trip_sets(tr_t); sv, pv, qv = trip_sets(va_t)
    sv, pv, qv = sv.cpu(), pv.cpu(), qv.cpu()
    def trip_acc2(R):
        R = torch.as_tensor(R)
        return float(((R[sv] - R[pv]).pow(2).sum(1) < (R[sv] - R[qv]).pow(2).sum(1)).float().mean())
    lift = same_class_lift(torch.cat([st, st]), torch.cat([pt, qt]), np.r_[np.ones(len(st)), np.zeros(len(st))])
    report('triplet_ring3', lift, novelty_from_auc(trip_acc2(Z)), novelty_from_auc(trip_acc2(X)),
           note='(far node exactly 3 hops; raw distances)')

    # (3) long-range label mix: two-fold PPR label propagation (own label never used)
    idx2 = adj.coalesce().indices()
    deg2 = torch.bincount(idx2[0], minlength=N).clamp(min=1).float()
    Arw = torch.sparse_coo_tensor(idx2, 1.0 / deg2[idx2[0]], (N, N)).coalesce().to(dev)
    g2 = torch.Generator().manual_seed(3)
    fold = torch.rand(tr.numel(), generator=g2) < 0.5
    trA, trB = tr[fold], tr[~fold]
    def ppr_labels(src, alpha=0.15, iters=10):
        h0 = torch.zeros(N, C, device=dev); h0[src.to(dev), y[src].to(dev)] = 1.0
        h = h0.clone()
        for _ in range(iters):
            h = (1 - alpha) * torch.sparse.mm(Arw, h) + alpha * h0
        return h
    hA, hB = ppr_labels(trA), ppr_labels(trB)
    T = (hA + hB)                                   # unlabelled nodes: both folds
    T[trA.to(dev)] = hB[trA.to(dev)]                # fold-A nodes: only fold-B labels (no self)
    T[trB.to(dev)] = hA[trB.to(dev)]
    T = T / T.sum(1, keepdim=True).clamp(min=1e-12)
    lr = T.cpu().numpy(); v = lr.sum(1) > 0
    fit, ev, evm = tr_n[v[tr_n]], va_n[v[va_n]], va_m[v[va_m]]
    report('lr_hist', class_probe(lr, yn, fit, evm), novelty_from_r2(ridge_r2(Z, lr, fit, ev)),
           novelty_from_r2(ridge_r2(X, lr, fit, ev)), note='(PPR label propagation, alpha .15, 10 iters, two-fold)')

    # (4) view reconstruction: true features of observed nodes hidden in the simulated-missingness
    #     view, predicted from that view's embedding (no extra encoder pass in training)
    g3 = torch.Generator().manual_seed(100_019)
    keep = ob & (torch.rand(N, generator=g3) >= cfg.get('sim_hide', 0.3))
    x0 = x.clone(); x0[~keep] = 0.0
    xs = _impute_features(cfg['prefill'], ei, x0, keep, N, cfg['fp_iterations'], dev, alpha=cfg['ppr_alpha'])
    xs = torch.cat([xs, (~keep).float().unsqueeze(1)], dim=1)
    with torch.no_grad():
        z2 = enc(xs, ei).numpy()
    hid = (ob & ~keep).numpy()
    h_fit = tr_n[hid[tr_n]]; h_ev = va_n[hid[va_n]]
    report('view_recon', class_probe(x.numpy(), yn, tr_n, va_n),
           novelty_from_r2(ridge_r2(z2, x.numpy(), h_fit, h_ev)),
           novelty_from_r2(ridge_r2(xs.numpy(), x.numpy(), h_fit, h_ev)),
           note='(hidden-in-view-2 nodes; relevance = true features -> class)')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({'backbone': args.backbone, 'results': res}, open(args.out, 'w'), indent=2)
    print(f'\nsaved {args.out}')


if __name__ == '__main__':
    main()
