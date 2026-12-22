"""
NESS — our model — as a unified benchmark entry.

NEighborhood Statistics Self-supervision. Predicts neighborhood feature
statistics from graph structure (neighborhood spread + centroid) as SSL objectives,
alongside edge reconstruction, Barlow-Twins contrastive, and classification.

Wraps the model components from models/NESS.py so it runs through the SAME
benchmark runner / logging / saving as the baselines. Small graphs (<100k) train
full-batch; OGBN uses cluster-based training. SSL targets are computed once on
the full graph and indexed per cluster.
"""

import sys
import json
import time
import random
import torch
import torch.nn.functional as F
from torch import optim
from torch_geometric.loader import ClusterData, ClusterLoader
from torch_geometric.utils import add_self_loops, negative_sampling, subgraph

sys.path.insert(0, '..')
from models.NESS import (
    GNNEncoder, EdgeDecoder, Projector, Con_Projector, Model,
)
from src.utils import MaskEdge


def _compute_ssl_targets(adj, features, masked_features, observable_id, device, ssl_hops=1):
    """
    Compute the two SSL targets on the full graph:
      - stats:    neighborhood embedding spread (std)
      - centroid: mean of observable neighbors' embeddings

    ssl_hops=1 uses direct (1-hop) neighbors. ssl_hops>1 aggregates over a k-hop
    ball — needed at high missingness where a 1-hop neighborhood is mostly empty.
    Computed on CPU (one-time precompute); only results move to device.
    """
    adj_cpu = adj.cpu()
    feats_cpu = features.cpu()
    obs_cpu = observable_id.cpu()

    if ssl_hops > 1:
        from src.fast_ssl_compute import compute_khop_neighborhood_targets
        target_centroid, target_stats = compute_khop_neighborhood_targets(
            adj_cpu, feats_cpu, obs_cpu, k=ssl_hops)
    else:
        from src.fast_ssl_compute import (
            compute_neighborhood_embedding_stats as stats_fn,
            compute_neighborhood_centroid as centroid_fn,
        )
        target_stats = stats_fn(adj_cpu, feats_cpu, obs_cpu)
        target_centroid = centroid_fn(adj_cpu, feats_cpu, obs_cpu)

    return target_stats.cpu(), target_centroid.cpu()


def _compute_label_histogram(adj, labels, observable_id, num_classes, k=2, exclude_self=True):
    """
    Deterministic SSL target: for each node, the class distribution of its
    labelled neighbors within a k-hop ball (proximity-weighted: sum of random-walk
    probabilities over 1..k hops).

    `observable_id` = the nodes whose labels may be used (the TRAINING set; no
    val/test leakage). Returns [N, C] probability distributions (rows sum to 1;
    nodes with no labelled neighbor -> 0).

    exclude_self (default True): a k>=2 walk can return to its start
    (i -> j -> i), which would put node i's OWN label into its own target and make
    the objective partly duplicate classification (~10% of the target mass on
    ogbn-arxiv training nodes at k=2). With exclude_self, those self-returns are
    removed, so the target holds only OTHER nodes' labels. Exact for k<=2.
    """
    if exclude_self and k > 2:
        raise NotImplementedError('exclude_self is implemented for k <= 2')
    import torch as _t
    device = 'cpu'
    N = labels.size(0)
    adj = adj.coalesce()
    idx, val = adj.indices(), adj.values()
    deg = _t.zeros(N).scatter_add_(0, idx[0], val).clamp(min=1)
    A = _t.sparse_coo_tensor(idx, val / deg[idx[0]], (N, N)).coalesce()

    # one-hot labels, zeroed for non-observable nodes
    onehot = _t.zeros(N, num_classes)
    onehot[observable_id, labels[observable_id]] = 1.0

    acc = _t.zeros(N, num_classes)
    cur = onehot
    for _ in range(k):
        cur = _t.sparse.mm(A, cur)
        acc += cur

    if exclude_self and k >= 2:
        # (A^2)_ii = sum_j A_ij A_ji = probability a 2-step walk from i returns to i.
        # (A^1)_ii = 0 (no self-loops in adj). Remove that mass from i's own label.
        A_T = _t.sparse_coo_tensor(A.indices().flip(0), A.values(), (N, N)).coalesce()
        prod = (A * A_T).coalesce()                      # elementwise A_ij * A_ji
        ret2 = _t.zeros(N).scatter_add_(0, prod.indices()[0], prod.values())
        acc -= ret2.unsqueeze(1) * onehot                # onehot is zero for unlabelled i
        acc.clamp_(min=0.0)                              # guard tiny negative float error

    row = acc.sum(dim=1, keepdim=True)
    hist = acc / row.clamp(min=1e-12)   # normalize to a distribution
    hist[row.squeeze(1) < 1e-12] = 0.0  # no observable neighbor within k hops
    return hist


def _build_csr(edge_index, num_nodes):
    """CSR (rowptr, col) for O(1) random-neighbor sampling. Built once per cluster."""
    src = edge_index[0]
    order = torch.argsort(src)
    col = edge_index[1][order]
    counts = torch.bincount(src, minlength=num_nodes)
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(counts, 0)
    return rowptr, col


def _random_walk(rowptr, col, start, walk_len):
    """Vectorized random walk: [B] start nodes -> [B, walk_len+1] node sequences.
    Isolated nodes stay put. Fresh each call (stochastic)."""
    cur = start
    seq = [cur]
    ncol = col.size(0)
    for _ in range(walk_len):
        deg = (rowptr[cur + 1] - rowptr[cur])
        rand = (torch.rand(cur.size(0), device=cur.device) * deg.clamp(min=1).float()).long()
        nxt_idx = (rowptr[cur] + rand).clamp(max=ncol - 1)
        nxt = col[nxt_idx]
        cur = torch.where(deg > 0, nxt, cur)
        seq.append(cur)
    return torch.stack(seq, dim=1)


def _within_khop_mask(edge_index, num_nodes, k=3):
    """
    Boolean [N, N] mask: True if j is reachable from i within k hops (incl. self).
    Built once per cluster (cached). Complement = the 'far set' used for
    guaranteed-true negatives in the path objective. Dense; fine for cluster sizes.
    """
    A = torch.zeros(num_nodes, num_nodes)
    A[edge_index[0], edge_index[1]] = 1.0
    reach = (A + torch.eye(num_nodes)) > 0
    cum = reach.float()
    for _ in range(k - 1):
        cum = (cum @ A > 0).float()
        reach = reach | (cum > 0)
    return reach  # [N, N] bool: within-k-hop


def _landmark_distances(sp_adj, landmarks, num_nodes, device, max_hops=None, raw_hops=False):
    """
    Multi-source BFS hop-distance from each landmark to all nodes -> [num_nodes, K],
    normalized by the longest finite shortest path (diameter proxy). Unreachable -> 1.0.
    Vectorized: propagate a [N, K] reached-frontier via one sparse matmul per hop;
    newly-reached (node, landmark) pairs get the current hop as their distance.
    K = len(landmarks). Cheap (K small, few hops); used by the anchor-diff objective.
    """
    K = landmarks.numel()
    INF = float(num_nodes + 1)
    dist = torch.full((num_nodes, K), INF, device=device)
    reached = torch.zeros(num_nodes, K, device=device)
    ar = torch.arange(K, device=device)
    dist[landmarks, ar] = 0.0
    reached[landmarks, ar] = 1.0
    frontier = reached.clone()
    if max_hops is None:
        max_hops = num_nodes
    for hop in range(1, max_hops + 1):
        # who is reachable in exactly one more hop from the current frontier
        nxt = torch.sparse.mm(sp_adj, frontier)          # [N, K]
        newly = (nxt > 0) & (reached == 0)
        if not newly.any():
            break
        dist[newly] = float(hop)
        reached[newly] = 1.0
        frontier = newly.float()
    finite = dist[dist < INF]
    diameter = max(finite.max().item() if finite.numel() > 0 else 1.0, 1.0)
    if raw_hops:
        # integer hop distance; unreachable -> diameter+1 (caller usually buckets/clamps)
        dist[dist >= INF] = diameter + 1.0
        return dist  # [num_nodes, K] raw hops (float-valued integers)
    dist = dist.clamp(max=diameter) / diameter          # unreachable -> 1.0
    return dist  # [num_nodes, K] in [0,1]


def _ppr_diffuse(edge_index, x, num_nodes, alpha=0.15, iters=10):
    """Personalized-PageRank diffusion of features: z = (1-α) Ã z + α x, iterated.
    Static per cluster (precomputed once). Returns diffused feature matrix [N, D]."""
    dev = x.device
    ei = edge_index
    deg = torch.zeros(num_nodes, device=dev).scatter_add_(
        0, ei[0], torch.ones(ei.size(1), device=dev)).clamp(min=1)
    vals = (1.0 / deg[ei[0]].sqrt()) * (1.0 / deg[ei[1]].sqrt())  # sym-norm
    A = torch.sparse_coo_tensor(ei, vals, (num_nodes, num_nodes)).coalesce()
    h = x.clone()
    for _ in range(iters):
        h = (1 - alpha) * torch.sparse.mm(A, h) + alpha * x
    return h


class UndirectedMaskEdge(torch.nn.Module):
    """
    Edge masking on UNDIRECTED pairs (the fixed edge-reconstruction setting).

    The graph stores every edge in both directions. The legacy MaskEdge masked each
    direction independently and then called to_undirected() on the remainder, so a
    masked edge i->j came straight back whenever j->i survived (prob 1-p). With p=0.7
    about 30% of the "masked" target edges were still in the view's own graph, and the
    effective drop rate was ~p^2 (0.49), not p.

    Here each undirected pair {i,j} is kept or masked as a unit: both directions leave
    the view together, so a masked target edge is truly absent from that view.
    Self-loops are never masked.

    Returns (remaining_edge_index [both directions], masked_pairs [one direction, i<j]).
    """

    def __init__(self, p=0.7):
        super().__init__()
        self.p = p

    def forward(self, edge_index):
        src, dst = edge_index
        loops = edge_index[:, src == dst]
        pairs = edge_index[:, src < dst]                     # each undirected edge once
        drop = torch.rand(pairs.size(1), device=edge_index.device) < self.p
        kept, masked = pairs[:, ~drop], pairs[:, drop]
        remaining = torch.cat([kept, kept.flip(0), loops], dim=1)
        return remaining, masked

    def extra_repr(self):
        return f"p={self.p}, undirected_pairs=True"


def _propagate_rw(edge_index, x_zero, obs_mask, num_nodes, iters, device, alpha=0.0):
    """Clamped propagation with RANDOM-WALK normalisation (each step = plain mean of the
    neighbours, weights 1/deg sum to 1, so the scale of features is preserved). Observed
    rows are reset every step. alpha>0 adds a restart toward the zero-filled input."""
    ei = edge_index.to(device)
    deg = torch.bincount(ei[0], minlength=num_nodes).clamp(min=1).float()
    A = torch.sparse_coo_tensor(ei, 1.0 / deg[ei[0]], (num_nodes, num_nodes)).coalesce()
    x0 = x_zero.to(device)
    obs_idx = obs_mask.nonzero(as_tuple=True)[0].to(device)
    known = x0[obs_idx].clone()
    h = x0.clone()
    for _ in range(iters):
        h = torch.sparse.mm(A, h)
        if alpha > 0:
            h = (1 - alpha) * h + alpha * x0
        h[obs_idx] = known
    return h.cpu()


def _impute_features(kind, edge_index, x_zero, obs_mask, num_nodes, iters, device, alpha=0.15):
    """Fill the rows of x_zero NOT in obs_mask; observed rows stay exact. Returns [N, D] (CPU).
      fp            Feature Propagation, symmetric norm (the published FP; shrinks imputed rows)
      fp_rw         Feature Propagation, random-walk norm (scale-preserving)
      ppr_rescaled  clamped PPR (symmetric norm, restart alpha) whose imputed rows are rescaled
                    to the fp_rw row norms: PPR's more class-relevant direction at FP's scale.
    See research_plan/reviewer_response/07_prefill_and_view_quality.md."""
    from FP import feature_propagation
    if kind == 'fp':
        return feature_propagation(edge_index, x_zero, obs_mask, num_nodes,
                                   num_iterations=iters, device=device).cpu()
    if kind == 'fp_rw':
        return _propagate_rw(edge_index, x_zero, obs_mask, num_nodes, iters, device)
    if kind == 'ppr_rescaled':
        pp = feature_propagation(edge_index, x_zero, obs_mask, num_nodes,
                                 num_iterations=iters, device=device, alpha=alpha).cpu()
        rw = _propagate_rw(edge_index, x_zero, obs_mask, num_nodes, iters, device)
        m = ~obs_mask
        scale = rw[m].norm(dim=1, keepdim=True) / pp[m].norm(dim=1, keepdim=True).clamp(min=1e-9)
        pp[m] = pp[m] * scale
        return pp
    raise ValueError(f'unknown imputation kind: {kind}')


def _closed_nbr_keys(rowptr, col, nodes, n):
    """For a batch of nodes, keys i*n + v for every v in the CLOSED neighbourhood of nodes[i]."""
    deg = rowptr[nodes + 1] - rowptr[nodes]
    rep = torch.repeat_interleave(torch.arange(nodes.numel(), device=nodes.device), deg)
    starts = torch.repeat_interleave(rowptr[nodes], deg)
    offs = torch.arange(int(deg.sum()), device=nodes.device) - torch.repeat_interleave(
        torch.cumsum(deg, 0) - deg, deg)
    nbr = col[starts + offs]
    i_all = torch.cat([rep, torch.arange(nodes.numel(), device=nodes.device)])
    v_all = torch.cat([nbr, nodes])
    return i_all * n + v_all, i_all


def _within2_pairs(rowptr, col, n, a, b):
    """Exact, sparse test of dist(a_i, b_i) <= 2 for a batch of node pairs.
    dist <= 2  <=>  the closed neighbourhoods N[a] and N[b] intersect. O(sum of degrees),
    so it works for large merged clusters where a dense N x N reachability mask cannot."""
    ka, _ = _closed_nbr_keys(rowptr, col, a, n)
    kb, ib = _closed_nbr_keys(rowptr, col, b, n)
    hit = torch.isin(kb, ka)
    out = torch.zeros(a.numel(), dtype=torch.bool, device=a.device)
    out[ib[hit]] = True
    return out


def make_views(view2, x, edge_index, num_nodes, encoder, mask_edge, device,
               deep_encoder=None, x_raw=None, ppr_cache=None, single_view=False,
               clean_view1=False):
    """
    Build two encoded views (z1, z2) plus the view-1 masked edges used by edge/path loss.

    view1 is always the standard edge-masked encoding of x.
    view2 depends on `view2`:
      edge_mask         — second independent random edge-mask (default; current behavior)
      dropout           — same graph+features, second stochastic forward pass (dropout only)
      feat_mask         — view2 randomly zeroes a fraction of feature dims
      ppr               — view2 uses PPR-diffused features (static, precomputed in ppr_cache)
      prefill_contrast  — view1 = prefilled x, view2 = raw (zero-filled) x_raw
      deep              — view2 uses a deeper encoder (imbalanced depth)

    single_view=True  — ablation: build ONE view only (z1==z2). Removes the two-view
    structure entirely (contrastive becomes trivial → caller must disable w_con).

    Returns (z1, z2, masked1, masked2): the edges masked out of view 1 and view 2.
    For views that reuse view 1's graph (dropout, single_view), masked2 = masked1.
    """
    rem1, masked1 = mask_edge(edge_index)
    if clean_view1:
        # Asymmetric views: view 1 is the FULL graph (no edges hidden, so it has no
        # edge-reconstruction targets); only view 2 is edge-masked. (mask_edge is still
        # called above so the random stream matches the symmetric setting.)
        rem1, masked1 = edge_index, edge_index[:, :0]

    if single_view:
        z = encoder(x, rem1)
        return z, z, masked1, masked1

    if view2 == 'edge_mask':
        rem2, masked2 = mask_edge(edge_index)
        z1 = encoder(x, rem1)
        z2 = encoder(x, rem2)
    elif view2 == 'dropout':
        # same graph+features; diversity comes only from dropout stochasticity
        z1 = encoder(x, rem1)
        z2 = encoder(x, rem1)
        masked2 = masked1
    elif view2 == 'feat_mask':
        rem2, masked2 = mask_edge(edge_index)
        fmask = (torch.rand(x.size(1), device=device) > 0.3).float()  # drop ~30% dims
        z1 = encoder(x, rem1)
        z2 = encoder(x * fmask, rem2)
    elif view2 == 'ppr':
        rem2, masked2 = mask_edge(edge_index)
        z1 = encoder(x, rem1)
        z2 = encoder(ppr_cache, rem2)         # diffused features (precomputed)
    elif view2 == 'alt_impute':
        # view2 = SAME observed features, but the missing rows imputed by a different method
        # (--alt_impute_kind, default fp_rw) than view 1's prefill. Differs on every featureless
        # node, so its diversity grows with missingness (unlike simmiss). Precomputed in ppr_cache.
        rem2, masked2 = mask_edge(edge_index)
        z1 = encoder(x, rem1)
        z2 = encoder(ppr_cache, rem2)
    elif view2 in ('simmiss', 'stoch_impute'):
        # view2 = simulated missingness / stochastic imputation: a random subset of OBSERVED nodes is hidden and
        # re-imputed (one of K precomputed imputations, passed in ppr_cache). Same graph
        # masking rule as view 1 (none when --mask_rate 0).
        rem2, masked2 = mask_edge(edge_index)
        z1 = encoder(x, rem1)
        z2 = encoder(ppr_cache, rem2)
    elif view2 == 'ppr_missing':
        # view2 = same graph masking, but MISSING rows imputed by clamped PPR instead of FP
        # (observed rows identical to view 1). ppr_cache holds that feature matrix.
        rem2, masked2 = mask_edge(edge_index)
        z1 = encoder(x, rem1)
        z2 = encoder(ppr_cache, rem2)
    elif view2 == 'prefill_contrast':
        # view1 = prefilled x, view2 = raw zero-filled features
        rem2, masked2 = mask_edge(edge_index)
        z1 = encoder(x, rem1)
        z2 = encoder(x_raw, rem2)
    elif view2 == 'deep':
        rem2, masked2 = mask_edge(edge_index)
        z1 = encoder(x, rem1)
        z2 = deep_encoder(x, rem2)            # deeper encoder (imbalanced depth)
    else:
        raise ValueError(f'unknown view2: {view2}')

    return z1, z2, masked1, masked2


def _cluster_to(c, device):
    """Move a cached cluster's tensors to `device` for a single step."""
    out = {
        'x': c['x'].to(device), 'y': c['y'].to(device),
        'edge_index': c['edge_index'].to(device),
        'aug_edge_index': c['aug_edge_index'].to(device),
        'global_indices': c['global_indices'],  # only used on CPU for eval gather
        'obs_mask': c['obs_mask'].to(device),
        'train_mask': c['train_mask'].to(device),
        'num_nodes': c['num_nodes'],
    }
    for key in ('target_stats', 'target_centroid', 'target_hist', 'x_raw', 'x_ppr'):
        if key in c:
            out[key] = c[key].to(device)
    return out


def _barlow_twins(z1, z2, lambda_param=0.005):
    N = z1.size(0)
    D = z1.size(1)
    z1n = (z1 - z1.mean(0)) / (z1.std(0) + 1e-6)
    z2n = (z2 - z2.mean(0)) / (z2.std(0) + 1e-6)
    c = torch.mm(z1n.T, z2n) / N
    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
    off_diag = c.fill_diagonal_(0).pow_(2).sum()
    return (on_diag + lambda_param * off_diag) / D


def _info_nce(z1, z2, temp=0.5, max_nodes=8192):
    # GRACE-style node-level InfoNCE: same node across views = positive; all other
    # nodes = negatives. Subsample rows for tractable N x N similarity.
    N = z1.size(0)
    if N > max_nodes:
        idx = torch.randperm(N, device=z1.device)[:max_nodes]
        z1, z2 = z1[idx], z2[idx]
        N = max_nodes
    h1 = F.normalize(z1, dim=1)
    h2 = F.normalize(z2, dim=1)
    sim = torch.mm(h1, h2.t()) / temp          # [N, N]
    labels = torch.arange(N, device=z1.device)
    # symmetric: view1->view2 and view2->view1
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))


def _proto_info_nce(z1, z2, y, obs_mask, num_classes, temp=0.5):
    # Class-aware (D2PT-style) contrastive: build per-class prototypes from OBSERVABLE
    # nodes in each view, contrast class-j prototype across views (positive) vs other
    # classes (negatives). Semi-supervised; O(C^2) not O(N^2). No leakage (obs only).
    idx = obs_mask.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return z1.new_zeros(())
    yo = y[idx]
    h1 = F.normalize(z1[idx], dim=1)
    h2 = F.normalize(z2[idx], dim=1)
    C, D = num_classes, h1.size(1)
    oh = F.one_hot(yo, C).float()                      # [n_obs, C]
    cnt = oh.sum(0).clamp(min=1).unsqueeze(1)          # [C,1]
    p1 = F.normalize((oh.t() @ h1) / cnt, dim=1)       # [C, D] class prototypes, view1
    p2 = F.normalize((oh.t() @ h2) / cnt, dim=1)       # [C, D] view2
    present = oh.sum(0) > 0
    if present.sum() < 2:
        return z1.new_zeros(())
    p1, p2 = p1[present], p2[present]                  # [C', D] present classes only
    sim = torch.mm(p1, p2.t()) / temp                  # [C', C']
    labels = torch.arange(p1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))


def _build_model(num_features, num_classes, encoder_channels, hidden, decoder_channels,
                 dropout, p, device, encoder_layer='gcn', num_layers=2, in_channels=None):
    # in_channels: encoder input width (num_features, +1 with the missingness indicator).
    # num_features stays the width of feature-space targets (recon/stats/centroid heads).
    encoder = GNNEncoder(in_channels or num_features, encoder_channels, hidden,
                         num_layers=num_layers, dropout=dropout, layer=encoder_layer, activation='elu')
    edge_decoder = EdgeDecoder(hidden, decoder_channels, num_layers=2, dropout=0.3)
    projector = Projector(hidden, encoder_channels, out_channels=num_features,
                          num_layers=2, dropout=0.3)
    con_projector = Con_Projector(hidden, encoder_channels, out_channels=num_features,
                                  num_layers=2, dropout=0.3)
    mask_edge = MaskEdge(p=p)
    model = Model(encoder, edge_decoder, projector, con_projector,
                  temp=0.2, pos_weight_tensor=None, neg_weight_tensor=None,
                  mask=mask_edge, feature_dim=num_features, hidden_dim=hidden,
                  num_classes=num_classes)
    return model.to(device)


def train_NESS(graph, features, labels, observable_id, masked_id, vali_id, test_id,
               num_classes, device, adj=None, hidden=128, encoder_channels=256,
               decoder_channels=64, dropout=0.5, lr=0.001, weight_decay=5e-5,
               epochs=200, patience=20, num_parts=50, p=0.5,
               cache_device='cpu', prefill='fp', fp_iterations=40, ssl_hops=2,
               view2='edge_mask',        # second-view construction (see make_views)
               encoder_layer='gcn',      # encoder conv type: gcn / sage / gat
               num_layers=2,             # encoder depth (message-passing layers)
               single_view=False,        # ablation: one view only (forces w_con=0; no two-view structure)
               con_loss='barlow',         # contrastive loss: 'barlow' or 'infonce'
               no_view_avg=False,         # z=z1 (primary) instead of (z1+z2)/2; contrastive still pulls z1<->z2
               ssl_proj_head=False,       # SimCLR-style: SSL objectives act on proj(z), cls uses z directly
               ssl_warmup=0,              # epochs of SSL-first: cls ramps 0->1 over these epochs (SSL shapes z first)
               ppr_on_raw=True,          # ppr view diffuses raw zero-filled feats (True) vs FP-prefilled (False)
               ssl_objective=('hist', 'path'), # list/tuple of objectives, e.g. ['recon','path']
               walk_len=2,               # hops for 'path' objective (short = tight, discriminative locality)
               num_anchors=16, anchor_resample=5,  # 'anchor' objective: K landmarks, resample every N epochs
               # --- E8 factor-flip toggles (all on the anchor-distance quantity) ---
               freeze_landmarks=False,   # F2: sample landmarks ONCE, never resample (static)
               anchor_local=False,       # F3: use NEAR (k-hop-capped) reference distances vs far landmarks
               anchor_fixed=False,       # F1: per-node regression (predict z_u's K distances) vs pairwise diff
               anchor_local_hops=2,      # F3: hop cap when anchor_local=True
               w_edge=1.0, w_cls=1.0, w_con=1.0, w_recon=1.0, w_hist=1.0, w_path=1.0,
               w_triplet=1.0, w_anchor=1.0, w_stats=1.0, w_centroid=1.0,
               edge_mode='same_view',     # edge reconstruction: 'same_view' (fixed) or 'cross_view' (legacy)
               clean_view1=False,         # view 1 = full graph, only view 2 edge-masked (asymmetric views)
               eval_mode='full',          # 'full' graph inference (default) or legacy per-'cluster'
               hist_include_self=False,   # legacy: let a node's own label enter its hist target via 2-hop returns
               hist_scope='train',        # hist loss on 'train' nodes only, or on 'all' nodes with labelled neighbours
               path_view='fused',         # path objective on the fused z, or on the 'masked' view's z2
               lr_schedule='none',        # 'cosine': lr 1e-3 -> 0 over `epochs` (CosineAnnealingLR, per epoch)
               missing_indicator=False,   # append a 0/1 column: 1 = feature row was imputed
               node_emb=False,            # TRANSDUCTIVE variant (NESS-T): a free per-node vector, zero-init,
                                          # added to the input of every featureless node (x = prefill + e)
               node_emb_wd=5e-5,          # weight decay of those vectors (MATE's best: 5e-5)
               node_emb_scope='featureless',  # 'nontrain': only featureless nodes OUTSIDE the train split
                                              # (no node can store its own label in its vector)
                                              # 'labeltrick' (NESS-T L): vectors on ALL featureless nodes; each
                                              # step a random half of the featureless TRAIN nodes keeps its vector
                                              # but is left out of the classification loss (label carrier for
                                              # neighbours), the other half has it off and is in the loss
               node_emb_drop=0.0,         # per step, this share of vector rows is switched off (prefill only)
               label_shown=0.5,           # NESS-LI: share of training labels shown per step
               label_input=False,         # label trick (NESS-LI): C extra input columns = one-hot TRAINING
                                          # labels; each step a random half of the train nodes shows its label
                                          # and is left out of the loss; eval shows all train labels
               clusters_per_step=1,       # >1: merge that many random METIS clusters per step (Cluster-GCN)
               ppr_alpha=0.15,            # restart prob. for view2='ppr_missing' (clamped PPR imputation)
               sim_hide=0.3,              # view2='simmiss': fraction of OBSERVED nodes hidden + re-imputed
               sim_k=5,                   # view2='simmiss': number of precomputed imputations (one per epoch)
               alt_impute_kind='fp_rw',   # view2='alt_impute': imputation method for view 2's missing rows
               stoch_keep=0.7,            # view2='stoch_impute': share of undirected edges kept for imputing
               con_nodes='all',           # cross-view loss on 'all' nodes or only 'featureless' ones
               sim_hide_mode='observed',  # 'observed': hide sim_hide of the observed nodes; 'graph': hide
                                          # sim_hide_graph of ALL nodes (capped at sim_hide_max of observed)
               sim_hide_graph=0.06,
               sim_hide_max=0.5,
               path_neg='far',            # path negatives: 'far' = random nodes >=3 hops; 'ring3' = nodes exactly 3 hops away
               triplet_neg='far',         # triplet far node: 'far' (random >=3 hops) or 'ring3' (exactly 3 hops)
               edge_neg='random',         # 'edge' objective negatives: 'random' non-edges or 'hard' (non-edges 2-3 hops away)
               edge_ssl_rate=0.3,         # 'edge' objective: fraction of undirected edges hidden in its own extra pass
               w_edge_ssl=1.0,            # weight of the 'edge' objective
               ssl_input='fused',         # embedding the per-node SSL objectives read: 'fused', 'view1' or 'view2'
               log_path=None, weights_path=None, train_id=None, infer=None):
    """
    Args:
        graph: PyG Data with edge_index
        features: [N, D] ground-truth features
        labels: [N] labels
        observable_id, masked_id, vali_id, test_id: node splits
        num_classes: number of classes
        adj: sparse adjacency (needed for SSL target computation)
        ssl_objective: comma-separated list of active SSL objectives. Supported:
            'recon' (masked-feature reconstruction), 'hist' (neighbor label
            histogram — semi-supervised), 'path' (stochastic multi-hop link
            prediction), 'none'.

    Returns:
        val_f1, test_f1
    """
    from data_loader import is_small

    # Two node sets, kept separate (decoupled protocol):
    #   observable_id -> nodes WITH features: FP prefill, feature targets (centroid/stats), recon
    #   train_id      -> nodes with TRAINING LABELS: classification, hist target+loss, proto-InfoNCE
    # coupled protocol: train_id is None -> identical to observable_id (original behavior).
    if train_id is None:
        train_id = observable_id

    # Active SSL objectives as a set (accepts list/tuple; 'none' or empty -> no SSL)
    if ssl_objective is None:
        ssl_set = set()
    elif isinstance(ssl_objective, str):
        ssl_set = set() if ssl_objective in ('none', '') else {ssl_objective}
    else:
        ssl_set = {s for s in ssl_objective if s and s != 'none'}

    # Single-view ablation: z1==z2, so the contrastive (Barlow-Twins) term is trivial
    # and meaningless — force it off regardless of the passed w_con.
    if single_view and w_con != 0:
        print('  single_view=True -> forcing w_con=0 (contrastive is trivial with one view)')
        w_con = 0.0

    num_nodes = features.size(0)
    num_features = features.size(1)

    # Zero out missing nodes
    masked_features = features.clone()
    masked_features[masked_id] = 0.0
    raw_features = masked_features.clone()  # zero-filled (pre-prefill); for prefill_contrast view

    # Optional: prefill missing nodes via Feature Propagation (long-range reach),
    # instead of leaving them at 0. Helps at high missingness where 2-hop
    # aggregation starves.
    if prefill == 'fp':
        from FP import feature_propagation
        obs_mask_bool = torch.zeros(num_nodes, dtype=torch.bool)
        obs_mask_bool[observable_id.cpu()] = True
        print(f'  Prefilling missing nodes via Feature Propagation ({fp_iterations} iters)...')
        propagated = feature_propagation(
            graph.edge_index, masked_features.cpu(), obs_mask_bool, num_nodes,
            num_iterations=fp_iterations, device=device
        ).cpu()
        # Keep observable rows exact; fill only masked rows with propagated values
        masked_features[masked_id] = propagated[masked_id.cpu()]

    elif prefill == 'oracle':
        # ANALYSIS ONLY (ceiling): missing rows get their TRUE features, so the gap to a real
        # prefill on the same nodes = the damage done by missingness. Never a method result.
        print('  Prefill = ORACLE (true features of missing nodes; ceiling analysis only)')
        masked_features[masked_id.cpu()] = features[masked_id.cpu()].to(masked_features.dtype)

    elif prefill in ('fp_rw', 'ppr_rescaled'):
        obs_mask_bool = torch.zeros(num_nodes, dtype=torch.bool)
        obs_mask_bool[observable_id.cpu()] = True
        print(f'  Prefilling missing nodes via {prefill} ({fp_iterations} iters)...')
        imputed = _impute_features(prefill, graph.edge_index, masked_features.cpu(), obs_mask_bool,
                                   num_nodes, fp_iterations, device, alpha=ppr_alpha)
        masked_features[masked_id] = imputed[masked_id.cpu()]

    elif prefill == 'mean':
        # Fill missing nodes with the mean of their OBSERVED neighbors (one hop of
        # neighbor averaging), a simple baseline prefill vs FP's iterative diffusion.
        print('  Prefilling missing nodes via observed-neighbor mean...')
        ei = graph.edge_index
        obs_bool = torch.zeros(num_nodes, dtype=torch.bool)
        obs_bool[observable_id.cpu()] = True
        obs_feat = masked_features.clone()  # observed rows real, missing rows zero
        vals = torch.ones(ei.size(1))
        A = torch.sparse_coo_tensor(ei, vals, (num_nodes, num_nodes)).coalesce()
        obs_ind = obs_bool.float().unsqueeze(1)                       # [N,1]
        nbr_sum = torch.sparse.mm(A, obs_feat)                        # sum of observed-neighbor feats
        nbr_cnt = torch.sparse.mm(A, obs_ind).clamp(min=1)           # count of observed neighbors
        nbr_mean = nbr_sum / nbr_cnt
        masked_features[masked_id] = nbr_mean[masked_id.cpu()]

    # Clamped-PPR imputation for the second view (view2='ppr_missing'): same graph
    # normalisation as FP, observed rows reset every step, restart alpha toward the
    # zero-filled input. Only MISSING rows differ from the FP matrix used by view 1.
    x_ppr = None
    if view2 == 'ppr_missing':
        from FP import feature_propagation
        obs_b = torch.zeros(num_nodes, dtype=torch.bool); obs_b[observable_id.cpu()] = True
        print(f'  Clamped PPR imputation for view 2 (alpha={ppr_alpha}, {fp_iterations} iters)...')
        ppr_full = feature_propagation(graph.edge_index, raw_features.cpu(), obs_b, num_nodes,
                                       num_iterations=fp_iterations, device=device,
                                       alpha=ppr_alpha).cpu()
        x_ppr = masked_features.clone()
        x_ppr[masked_id] = ppr_full[masked_id.cpu()]

    x_alt = None
    if view2 == 'alt_impute':
        obs_a = torch.zeros(num_nodes, dtype=torch.bool); obs_a[observable_id.cpu()] = True
        print(f'  Alternative imputation for view 2: {alt_impute_kind}...')
        alt = _impute_features(alt_impute_kind, graph.edge_index, raw_features.cpu(), obs_a,
                               num_nodes, fp_iterations, device, alpha=ppr_alpha)
        x_alt = masked_features.clone().cpu()
        x_alt[masked_id.cpu()] = alt[masked_id.cpu()]

    # Simulated-missingness view (view2='simmiss'): K alternative inputs, each hiding a random
    # `sim_hide` fraction of the OBSERVED nodes and re-imputing every non-kept row with the
    # same method as the prefill. Built once (CPU); one is sampled per epoch.
    x_sim = None
    if view2 == 'simmiss':
        kind = prefill if prefill in ('fp', 'fp_rw', 'ppr_rescaled') else 'fp'
        obs_b = torch.zeros(num_nodes, dtype=torch.bool); obs_b[observable_id.cpu()] = True
        gen = torch.Generator().manual_seed(100_019)
        # Part C (09): with 'observed', views differ on sim_hide*(1-rho) of the graph, which
        # shrinks as missingness grows (1.5% of nodes at rho=0.95). 'graph' targets a fixed share
        # of all nodes instead, capped so view 2 always keeps >= (1 - sim_hide_max) of observed.
        if sim_hide_mode == 'observed':
            hide_frac = sim_hide
        elif sim_hide_mode == 'graph':
            hide_frac = min(sim_hide_max, sim_hide_graph * num_nodes / max(int(obs_b.sum()), 1))
        else:
            raise ValueError(f'unknown sim_hide_mode: {sim_hide_mode}')
        sims, sim_keeps = [], []
        print(f'  Simulated-missingness view: {sim_k} imputations ({kind}), hiding {hide_frac:.1%} of observed '
              f'(= {hide_frac * int(obs_b.sum()) / num_nodes:.1%} of all nodes; mode={sim_hide_mode})...')
        for _ in range(sim_k):
            keep = obs_b & (torch.rand(num_nodes, generator=gen) >= hide_frac)
            x0 = features.cpu().clone(); x0[~keep] = 0.0
            xs = _impute_features(kind, graph.edge_index, x0, keep, num_nodes,
                                  fp_iterations, device, alpha=ppr_alpha)
            if missing_indicator:
                xs = torch.cat([xs, (~keep).float().unsqueeze(1)], dim=1)
            sims.append(xs)
            sim_keeps.append(keep)
        x_sim = torch.stack(sims)                 # [K, N, D(+1)]
        sim_keep = torch.stack(sim_keeps)         # [K, N] bool: observed AND kept in that imputation
    elif view2 == 'stoch_impute':
        # Stochastic-imputation view (09): the SAME imputation as the prefill, computed over a
        # randomly THINNED copy of the graph (only for imputing; the encoder sees the full graph).
        # Observed rows stay exact; every featureless node gets a different but plausible value.
        # Rows that lose every path to an observed node fall back to view 1's imputation.
        kind = prefill if prefill in ('fp', 'fp_rw', 'ppr_rescaled') else 'fp'
        obs_b = torch.zeros(num_nodes, dtype=torch.bool); obs_b[observable_id.cpu()] = True
        gen = torch.Generator().manual_seed(200_003)
        ei_all = graph.edge_index.cpu()
        pairs = ei_all[:, ei_all[0] < ei_all[1]]
        loops = ei_all[:, ei_all[0] == ei_all[1]]
        print(f'  Stochastic-imputation view: {sim_k} imputations ({kind}) on graphs keeping {stoch_keep:.0%} of edges...')
        sims, sim_keeps = [], []
        n_empty = 0
        for _ in range(sim_k):
            kept = pairs[:, torch.rand(pairs.size(1), generator=gen) < stoch_keep]
            thin = torch.cat([kept, kept.flip(0), loops], dim=1)
            imp = _impute_features(kind, thin, raw_features.cpu(), obs_b, num_nodes,
                                   fp_iterations, device, alpha=ppr_alpha)
            xs = masked_features.clone().cpu()
            mi = masked_id.cpu()
            empty = imp[mi].norm(dim=1) < 1e-6
            n_empty += int(empty.sum())
            new_rows = imp[mi]
            new_rows[empty] = xs[mi][empty]           # fallback: view 1's imputation
            xs[mi] = new_rows
            if missing_indicator:
                xs = torch.cat([xs, (~obs_b).float().unsqueeze(1)], dim=1)
            sims.append(xs)
            sim_keeps.append(obs_b.clone())
        x_sim = torch.stack(sims)
        sim_keep = torch.stack(sim_keeps)
        print(f'    empty rows filled from view 1: {n_empty / (sim_k * max(int(masked_id.numel()), 1)):.1%} of featureless nodes')

    # Missingness indicator: one extra input column, 1 = this row was imputed, 0 = observed.
    # Lets the encoder tell a measurement from a guess. Feature-space targets keep width D.
    in_channels = num_features
    if missing_indicator:
        ind = torch.zeros(num_nodes, 1); ind[masked_id.cpu()] = 1.0
        masked_features = torch.cat([masked_features.cpu(), ind], dim=1)
        raw_features = torch.cat([raw_features.cpu(), ind], dim=1)
        if x_ppr is not None:
            x_ppr = torch.cat([x_ppr, ind], dim=1)
        if x_alt is not None:
            x_alt = torch.cat([x_alt, ind], dim=1)
        in_channels = num_features + 1
    lab_full = None
    if label_input:
        if node_emb:
            raise ValueError('--label_input and --node_emb are separate variants; use one')
        zc = torch.zeros(num_nodes, num_classes)
        masked_features = torch.cat([masked_features.cpu(), zc], dim=1)
        raw_features = torch.cat([raw_features.cpu(), zc], dim=1)
        if x_ppr is not None:
            x_ppr = torch.cat([x_ppr, zc], dim=1)
        if x_alt is not None:
            x_alt = torch.cat([x_alt, zc], dim=1)
        if view2 in ('simmiss', 'stoch_impute'):
            raise ValueError('--label_input supports view2 alt_impute / edge views (not simmiss / stoch_impute)')
        in_channels = in_channels + num_classes
        lab_full = torch.zeros(num_nodes, in_channels, device=device)
        tr = train_id.to(device)
        lab_full[tr, in_channels - num_classes + labels.to(device)[tr].view(-1)] = 1.0
        print(f'  NESS-LI: label trick, {num_classes} label-input columns, {len(train_id):,} training labels')

    # SSL targets (once, on full graph) — only compute if a feature-neighborhood
    # objective (stats/centroid) is actually active (they are fixed-input negatives).
    target_stats = target_centroid = None
    if 'stats' in ssl_set or 'centroid' in ssl_set:
        print(f'  Computing SSL targets (neighborhood stats + centroid, {ssl_hops}-hop)...')
        target_stats, target_centroid = _compute_ssl_targets(
            adj, features, masked_features, observable_id, device, ssl_hops=ssl_hops)

    obs_mask_full = torch.zeros(num_nodes, dtype=torch.bool)
    obs_mask_full[observable_id.cpu()] = True
    train_mask_full = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask_full[train_id.cpu()] = True

    # Neighbor label-histogram target (deterministic; observable labels only)
    target_hist = None
    if 'hist' in ssl_set:
        print(f'  Computing neighbor label-histogram target ({ssl_hops}-hop, training labels)...')
        target_hist = _compute_label_histogram(
            adj.cpu(), labels.cpu(), train_id.cpu(), num_classes, k=ssl_hops,
            exclude_self=not hist_include_self)

    # Edge masking for the two views + edge-reconstruction targets.
    #   same_view  (default, fixed): undirected-pair masking; each view reconstructs the
    #              edges masked out of ITS OWN graph from its own embeddings, so no target
    #              edge is visible to the encoder that predicts it.
    #   cross_view (legacy, original paper runs): per-direction masking + view-1 targets
    #              decoded across views (z1,z2). Targets leak via the reverse direction
    #              and via view 2. Kept only to reproduce / ablate the original setting.
    if clean_view1 and edge_mode != 'same_view':
        raise ValueError('clean_view1 requires edge_mode=same_view')
    if edge_mode == 'same_view':
        mask_edge = UndirectedMaskEdge(p=p)
    elif edge_mode == 'cross_view':
        mask_edge = MaskEdge(p=p)
    else:
        raise ValueError(f'unknown edge_mode: {edge_mode}')
    model = _build_model(num_features, num_classes, encoder_channels, hidden,
                         decoder_channels, dropout, p, device, encoder_layer=encoder_layer,
                         num_layers=num_layers, in_channels=in_channels)
    # Deeper encoder for the 'deep' view2 (imbalanced-depth contrast); built only if needed.
    # One layer deeper than the main encoder.
    deep_encoder = (GNNEncoder(in_channels, encoder_channels, hidden,
                               num_layers=num_layers + 1, dropout=dropout, layer=encoder_layer,
                               activation='elu')
                    .to(device) if view2 == 'deep' else None)
    # Extra prediction heads per objective
    hist_head = torch.nn.Linear(hidden, num_classes).to(device) if 'hist' in ssl_set else None
    # Dedicated path-decoder (separate from edge_decoder, which learns 1-hop edges;
    # sharing would conflict since a k-hop-reachable pair is a negative for edge loss).
    path_head = (torch.nn.Sequential(
        torch.nn.Linear(hidden, decoder_channels), torch.nn.ReLU(),
        torch.nn.Linear(decoder_channels, 1)
    ).to(device) if 'path' in ssl_set else None)
    # Anchor head. Two forms (F1 flip):
    #   pairwise (default): concat(z_u, z_v) -> 1  (signed distance diff; input-varying)
    #   fixed (anchor_fixed): z_u -> K            (per-node distance regression; fixed input)
    if 'anchor' in ssl_set:
        if anchor_fixed:
            anchor_head = torch.nn.Sequential(
                torch.nn.Linear(hidden, decoder_channels), torch.nn.ReLU(),
                torch.nn.Linear(decoder_channels, num_anchors)
            ).to(device)
        else:
            anchor_head = torch.nn.Sequential(
                torch.nn.Linear(2 * hidden, decoder_channels), torch.nn.ReLU(),
                torch.nn.Linear(decoder_channels, 1)
            ).to(device)
    else:
        anchor_head = None
    # anchorcls: per-node hop-bucket CLASSIFICATION of landmark distances (harder,
    # class-relevant target — probe showed anchor-distance predicts class at F1~0.21).
    # Predicts, for each of K landmarks, which hop-bucket the node falls in.
    ANCHORCLS_BUCKETS = 6   # hop buckets: 0,1,2,3,4,>=5
    anchorcls_head = (torch.nn.Sequential(
        torch.nn.Linear(hidden, decoder_channels), torch.nn.ReLU(),
        torch.nn.Linear(decoder_channels, num_anchors * ANCHORCLS_BUCKETS)
    ).to(device) if 'anchorcls' in ssl_set else None)
    # Optional SSL projection head (SimCLR-style): SSL objectives act on proj(z),
    # classification/edge/contrastive keep using z directly. Decouples the pretext
    # geometry from the representation used downstream. Off by default.
    ssl_proj = (torch.nn.Sequential(
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden)
    ).to(device) if ssl_proj_head else None)
    params = list(model.parameters())
    if anchorcls_head is not None:
        params += list(anchorcls_head.parameters())
    if ssl_proj is not None:
        params += list(ssl_proj.parameters())
    if hist_head is not None:
        params += list(hist_head.parameters())
    if path_head is not None:
        params += list(path_head.parameters())
    if anchor_head is not None:
        params += list(anchor_head.parameters())
    if deep_encoder is not None:
        params += list(deep_encoder.parameters())
    # Cross-view prediction (con_loss='xview', SimSiam-style): a small predictor maps view 2's
    # embedding onto view 1's (stop-gradient target). Same cost class as Barlow Twins.
    xview_pred = (torch.nn.Sequential(
        torch.nn.Linear(hidden, hidden), torch.nn.BatchNorm1d(hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden)
    ).to(device) if con_loss == 'xview' else None)
    if xview_pred is not None:
        params += list(xview_pred.parameters())
    # Feature-reconstruction head for 'recon' / 'view_recon' with a LINEAR output. (The old
    # model.projector ends in ReLU, so it could not output negative feature values, which
    # ogbn-arxiv's dense features have. Fixed 2026-12-02.)
    recon_head = (torch.nn.Sequential(
        torch.nn.Linear(hidden, encoder_channels), torch.nn.ReLU(),
        torch.nn.Linear(encoder_channels, num_features)
    ).to(device) if ({'recon', 'view_recon'} & ssl_set) else None)
    if recon_head is not None:
        params += list(recon_head.parameters())
    edge_ssl_mask = UndirectedMaskEdge(p=edge_ssl_rate) if 'edge' in ssl_set else None
    if 'view_recon' in ssl_set and view2 != 'simmiss':
        raise ValueError("'view_recon' needs --view2 simmiss")
    node_vec = node_vec_mask = None
    if node_emb:
        in_dim = masked_features.size(1)          # incl. the missingness-indicator column, if any
        node_vec = torch.nn.Parameter(torch.zeros(num_nodes, in_dim, device=device))
        node_vec_mask = torch.zeros(num_nodes, 1, device=device)
        node_vec_mask[masked_id.to(device)] = 1.0  # featureless nodes only
        if node_emb_scope == 'nontrain':
            node_vec_mask[train_id.to(device)] = 0.0   # train nodes keep the plain prefill
        train_fl = None
        if node_emb_scope == 'labeltrick':
            train_fl = torch.zeros(num_nodes, dtype=torch.bool, device=device)
            train_fl[train_id.to(device)] = True
            train_fl &= node_vec_mask[:, 0] > 0           # featureless training nodes
        col_mask = torch.ones(1, in_dim, device=device)
        if missing_indicator:
            col_mask[0, -1] = 0.0                  # keep the indicator bit fixed
        node_vec_mask = node_vec_mask * col_mask
        print(f'  NESS-T: per-node input vectors for {int(node_vec_mask[:, 0].sum()):,} nodes '
              f'(scope {node_emb_scope}; {num_nodes:,} x {in_dim}), weight decay {node_emb_wd}, '
              f'row dropout {node_emb_drop}')
        optimizer = optim.Adam([{'params': params},
                                {'params': [node_vec], 'weight_decay': node_emb_wd}],
                               lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(params, lr=lr, weight_decay=weight_decay)

    def _node_delta(gidx, train=False):
        g = gidx.to(device)
        d = node_vec[g] * node_vec_mask[g]
        if train and node_emb_drop > 0:          # row dropout on the vectors (training only)
            keep = (torch.rand(d.size(0), 1, device=device) >= node_emb_drop).float()
            d = d * keep
        return d

    if lr_schedule == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    elif lr_schedule == 'none':
        scheduler = None
    else:
        raise ValueError(f'unknown lr_schedule: {lr_schedule}')

    # cache_dev: where cached cluster tensors live.
    #   'gpu' -> preload all clusters on GPU (fast; needs full capacity)
    #   'cpu' -> hold on CPU, move one cluster to GPU per step (frugal)
    cache_dev = device if cache_device == 'gpu' else torch.device('cpu')

    # ---- Build cluster cache (single full-graph cluster if small) ----
    # num_parts=1 forces the full-batch path even for large graphs (METIS can't
    # partition into 1 part). Useful for diagnosing clustering-induced edge loss.
    if is_small(num_nodes) or num_parts == 1:
        print('  Full-batch (single cluster, no partitioning)')
        ei = graph.edge_index
        aug_ei, _ = add_self_loops(ei)
        gidx = torch.arange(num_nodes)
        single = {
            'x': masked_features.to(cache_dev), 'y': labels.to(cache_dev),
            'edge_index': ei.to(cache_dev), 'aug_edge_index': aug_ei.to(cache_dev),
            'global_indices': gidx.to(cache_dev),
            'obs_mask': obs_mask_full.to(cache_dev),
            'train_mask': train_mask_full.to(cache_dev),
            'num_nodes': num_nodes,
        }
        if view2 == 'prefill_contrast' or (view2 == 'ppr' and ppr_on_raw):
            single['x_raw'] = raw_features.to(cache_dev)
        if x_ppr is not None:
            single['x_ppr'] = x_ppr.to(cache_dev)
        if x_alt is not None:
            single['x_alt'] = x_alt.to(cache_dev)
        if x_sim is not None:
            single['x_sim'] = x_sim            # [K, N, D'] kept on CPU; one slice moved per step
            single['sim_keep'] = sim_keep
        if target_stats is not None:
            single['target_stats'] = target_stats.to(cache_dev)
            single['target_centroid'] = target_centroid.to(cache_dev)
        if target_hist is not None:
            single['target_hist'] = target_hist.to(cache_dev)
        cluster_cache = [single]
    else:
        graph_cpu = graph.clone()
        graph_cpu.x = masked_features.cpu()
        graph_cpu.y = labels.cpu()
        if view2 == 'prefill_contrast' or (view2 == 'ppr' and ppr_on_raw):
            graph_cpu.x_raw = raw_features.cpu()  # ClusterData permutes it alongside x
        print(f'  Partitioning graph into {num_parts} clusters (cache_device={cache_device})...')
        cluster_data = ClusterData(graph_cpu, num_parts=num_parts,
                                   save_dir=None, log=False)
        cache_loader = ClusterLoader(cluster_data, batch_size=1, shuffle=False, num_workers=0)
        node_perm = cluster_data.partition.node_perm
        partptr = cluster_data.partition.partptr
        cluster_cache = []
        for i, batch in enumerate(cache_loader):
            gidx_cpu = node_perm[partptr[i]:partptr[i+1]]
            aug_ei, _ = add_self_loops(batch.edge_index)
            entry = {
                'x': batch.x.to(cache_dev), 'y': batch.y.to(cache_dev),
                'edge_index': batch.edge_index.to(cache_dev),
                'aug_edge_index': aug_ei.to(cache_dev),
                'global_indices': gidx_cpu.to(cache_dev),
                'obs_mask': obs_mask_full[gidx_cpu].to(cache_dev),
                'train_mask': train_mask_full[gidx_cpu].to(cache_dev),
                'num_nodes': batch.num_nodes,
            }
            if view2 == 'prefill_contrast' or (view2 == 'ppr' and ppr_on_raw):
                entry['x_raw'] = batch.x_raw.to(cache_dev)
            if x_ppr is not None:
                entry['x_ppr'] = x_ppr[gidx_cpu].to(cache_dev)
            if x_alt is not None:
                entry['x_alt'] = x_alt[gidx_cpu].to(cache_dev)
            if x_sim is not None:
                entry['x_sim'] = x_sim[:, gidx_cpu]  # CPU; one slice moved per step
                entry['sim_keep'] = sim_keep[:, gidx_cpu]
            if target_stats is not None:
                entry['target_stats'] = target_stats[gidx_cpu].to(cache_dev)
                entry['target_centroid'] = target_centroid[gidx_cpu].to(cache_dev)
            if target_hist is not None:
                entry['target_hist'] = target_hist[gidx_cpu].to(cache_dev)
            cluster_cache.append(entry)
        print(f'  Cached {len(cluster_cache)} clusters')

    # Evaluation graph. Training is cluster-wise (METIS), which drops every edge between
    # clusters (25.6% of ogbn-arxiv edges with 20 parts). eval_mode='full' (default) runs
    # inference on the FULL graph in one pass, so evaluation sees every edge, as the
    # neighbor-sampled baselines (FP, GraphSAGE) do. 'cluster' = legacy per-cluster eval.
    if eval_mode == 'full' and len(cluster_cache) > 1:
        eval_cache = [{'x': masked_features.cpu(), 'edge_index': graph.edge_index.cpu(),
                       'global_indices': torch.arange(num_nodes)}]
    elif eval_mode in ('full', 'cluster'):
        eval_cache = cluster_cache
    else:
        raise ValueError(f'unknown eval_mode: {eval_mode}')

    encoder = model.encoder
    edge_decoder = model.edge_decoder

    # Multi-cluster steps (Cluster-GCN): each step trains on the union of `clusters_per_step`
    # random METIS clusters, INCLUDING the edges between them (induced from the full graph).
    # Groups are reshuffled every epoch, so most inter-cluster edges get used; one epoch
    # still visits every node once. Merged subgraphs are built per step (no memo cache).
    if clusters_per_step > 1:
        if len(cluster_cache) == 1:
            print('  clusters_per_step>1 ignored: graph is trained full-batch already')
        bad = ssl_set & {'triplet', 'anchor', 'anchorcls'}
        if bad and len(cluster_cache) > 1:
            raise NotImplementedError(f'clusters_per_step>1 not supported for {sorted(bad)}')
    full_ei_cpu = graph.edge_index.cpu()

    def _merge_clusters(group):
        gidx = torch.cat([g['global_indices'].cpu() for g in group])
        ei, _ = subgraph(gidx, full_ei_cpu, relabel_nodes=True, num_nodes=num_nodes)
        aug, _ = add_self_loops(ei, num_nodes=gidx.numel())
        m = {'x': masked_features.cpu()[gidx], 'y': labels.cpu()[gidx],
             'edge_index': ei, 'aug_edge_index': aug, 'global_indices': gidx,
             'obs_mask': obs_mask_full[gidx], 'train_mask': train_mask_full[gidx],
             'num_nodes': gidx.numel(), 'merged': True}
        for key, full in (('target_hist', target_hist), ('target_stats', target_stats),
                          ('target_centroid', target_centroid), ('x_raw', raw_features),
                          ('x_ppr', x_ppr)):
            if full is not None and key in group[0]:
                m[key] = full.cpu()[gidx]
        if x_sim is not None:
            m['x_sim'] = x_sim[:, gidx]
        if x_alt is not None:
            m['x_alt'] = x_alt[gidx]
            m['sim_keep'] = sim_keep[:, gidx]
        return m

    print(f'  Training NESS for up to {epochs} epochs (patience={patience})...')
    best_val_f1 = 0.0
    best_state = None
    epochs_no_improve = 0
    train_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        el = {'total': 0.0, 'edge': 0.0, 'con': 0.0, 'cls': 0.0,
              'recon': 0.0, 'hist': 0.0, 'path': 0.0, 'triplet': 0.0, 'anchor': 0.0,
              'anchorcls': 0.0, 'stats': 0.0, 'centroid': 0.0, 'edgessl': 0.0, 'view_recon': 0.0}
        random.shuffle(cluster_cache)
        sim_k_epoch = random.randrange(sim_k) if x_sim is not None else None
        if clusters_per_step > 1 and len(cluster_cache) > 1:
            steps = [_merge_clusters(cluster_cache[i:i + clusters_per_step])
                     for i in range(0, len(cluster_cache), clusters_per_step)]
        else:
            steps = cluster_cache

        for c0 in steps:
            # Move this cluster to GPU for the step (no-op if already on GPU)
            c = _cluster_to(c0, device) if (cache_device == 'cpu' or c0.get('merged')) else c0
            edge_index = c['edge_index']
            node_d = None
            self_excl = None
            if node_vec is not None and node_emb_scope == 'labeltrick':
                g = c['global_indices'].to(device)
                d = node_vec[g] * node_vec_mask[g]
                is_tr = train_fl[g]
                coin = torch.rand(d.size(0), device=device) < 0.5
                keep_other = torch.rand(d.size(0), device=device) >= node_emb_drop
                keep = torch.where(is_tr, coin, keep_other)
                node_d = d * keep.float().unsqueeze(1)
                self_excl = is_tr & coin                 # vector on -> not in its own classification loss
                c = dict(c); c['x'] = c['x'] + node_d
            elif node_vec is not None:             # NESS-T: x = prefill + e (featureless rows)
                node_d = _node_delta(c['global_indices'], train=True)
                c = dict(c); c['x'] = c['x'] + node_d   # copy: never mutate the cache
            elif lab_full is not None:             # NESS-LI: half of the train nodes show their label
                g = c['global_indices'].to(device)
                is_tr = c['train_mask'].to(device).bool()
                shown = is_tr & (torch.rand(g.numel(), device=device) < label_shown)
                node_d = lab_full[g] * shown.float().unsqueeze(1)
                self_excl = shown                        # label shown -> not in its own loss
                c = dict(c); c['x'] = c['x'] + node_d

            # PPR-diffused features (static) — precompute once per cluster, memoize on c0
            ppr_cache = None
            if view2 == 'ppr':
                if 'ppr' not in c0:
                    # Diffuse RAW zero-filled features (ppr_on_raw) so the view is a genuine
                    # alternative completion — not a re-diffusion of the FP-prefilled x
                    # (which would double-smooth and make the two views near-redundant).
                    ppr_src = c['x_raw'] if (ppr_on_raw and 'x_raw' in c) else c['x']
                    c0['ppr'] = _ppr_diffuse(edge_index, ppr_src, c['num_nodes']).to(
                        torch.device('cpu') if cache_device == 'cpu' else device)
                ppr_cache = c0['ppr'].to(device)
            elif view2 == 'ppr_missing':
                ppr_cache = c['x_ppr']
            elif view2 in ('simmiss', 'stoch_impute'):
                ppr_cache = c0['x_sim'][sim_k_epoch].to(device)
            elif view2 == 'alt_impute':
                ppr_cache = c0['x_alt'].to(device)
            if node_d is not None and ppr_cache is not None and ppr_cache.shape == node_d.shape:
                ppr_cache = ppr_cache + node_d

            # Build the two views (view1 = edge-masked; view2 per --view2)
            z1, z2, masked1, masked2 = make_views(
                view2, c['x'], edge_index, c['num_nodes'], encoder, mask_edge, device,
                deep_encoder=deep_encoder, x_raw=c.get('x_raw'), ppr_cache=ppr_cache,
                single_view=single_view, clean_view1=clean_view1)
            z = z1 if no_view_avg else (z1 + z2) * 0.5

            # Edge loss (subsample edges). Negatives: non-edges of the FULL graph.
            max_edges = 100000

            def _cap(e):
                if e.size(1) > max_edges:
                    e = e[:, torch.randperm(e.size(1), device=device)[:max_edges]]
                return e

            if w_edge == 0:
                # edge reconstruction off: no targets needed, skip negative sampling entirely
                loss_edge = torch.zeros((), device=device)
            else:
                # (order of sampling kept as in the original code, so cross_view reproduces it)
                num_neg = min((masked2 if clean_view1 else masked1).size(1), 50000)
                neg_edges = negative_sampling(c['aug_edge_index'], num_nodes=c['num_nodes'],
                                              num_neg_samples=num_neg, method='sparse')
                masked1 = _cap(masked1)
                neg_edges = _cap(neg_edges)
                if edge_mode == 'same_view':
                    masked2 = _cap(masked2)

                if edge_mode == 'same_view':
                    # each view predicts the edges removed from its own graph, from its own z.
                    # A view with no hidden edges (clean view 1) contributes no edge term.
                    bce = F.binary_cross_entropy_with_logits
                    terms = []
                    for zv, mv in ((z1, masked1), (z2, masked2)):
                        if mv.size(1) == 0:
                            continue
                        pos = edge_decoder(zv, zv, mv, sigmoid=False)
                        neg = edge_decoder(zv, zv, neg_edges, sigmoid=False)
                        terms.append((bce(pos, torch.ones_like(pos)) + bce(neg, torch.zeros_like(neg))) / 2)
                    loss_edge = (torch.stack(terms).mean() if terms
                                 else torch.zeros((), device=device))
                else:
                    # legacy cross-view decoding of view-1 targets
                    pos1 = edge_decoder(z1, z2, masked1, sigmoid=False)
                    pos2 = edge_decoder(z2, z1, masked1, sigmoid=False)
                    neg1 = edge_decoder(z1, z2, neg_edges, sigmoid=False)
                    neg2 = edge_decoder(z2, z1, neg_edges, sigmoid=False)
                    loss_edge = (
                        F.binary_cross_entropy_with_logits(pos1, torch.ones_like(pos1)) +
                        F.binary_cross_entropy_with_logits(pos2, torch.ones_like(pos2)) +
                        F.binary_cross_entropy_with_logits(neg1, torch.zeros_like(neg1)) +
                        F.binary_cross_entropy_with_logits(neg2, torch.zeros_like(neg2))
                    ) / 4

            # obs = nodes with features (recon); trn = nodes with training labels
            # (classification, hist, proto). Identical under the coupled protocol.
            y = c['y'].squeeze() if c['y'].dim() > 1 else c['y']
            obs = c['obs_mask']
            trn = c['train_mask']
            if self_excl is not None:
                trn = trn & ~self_excl                   # NESS-T L: label carriers skip their own loss

            if con_loss == 'infonce':
                loss_con = _info_nce(z1, z2)
            elif con_loss == 'xview':
                # predict view 1's embedding (stop-gradient target) from view 2's
                p2 = xview_pred(z2)
                cos_ = F.cosine_similarity(p2, z1.detach(), dim=-1)
                if con_nodes == 'featureless':
                    # only nodes whose input is imputed (where the views can differ), so the
                    # missingness question is not diluted by nodes with identical inputs
                    fl = ~c['obs_mask']
                    loss_con = (2 - 2 * cos_[fl]).mean() if fl.any() else cos_.new_zeros(())
                elif con_nodes == 'all':
                    loss_con = (2 - 2 * cos_).mean()
                else:
                    raise ValueError(f'unknown con_nodes: {con_nodes}')
            elif con_loss == 'proto':
                loss_con = _proto_info_nce(z1, z2, y, trn, num_classes)
            else:
                loss_con = _barlow_twins(z1, z2)

            logits = model.forward_classifier(z)
            loss_cls = F.cross_entropy(logits[trn], y[trn])  # train labels only

            # --- SSL objectives (any subset active via ssl_set) ---
            # SSL objectives operate on z_ssl: proj(z) if a projection head is enabled,
            # else z itself. Classification/edge/contrastive above always use z directly.
            # Which embedding the per-node SSL objectives read (--ssl_input): fused (z1+z2)/2,
            # the clean view z1, or the degraded view z2.
            z_src = {'fused': z, 'view1': z1, 'view2': z2}[ssl_input]
            z_ssl = ssl_proj(z_src) if ssl_proj is not None else z_src
            # path on the masked view (z2): part of its positive pairs' connections are hidden
            # from that view, so the encoder cannot read the answer off the input graph.
            if path_view == 'masked':
                z_path = ssl_proj(z2) if ssl_proj is not None else z2
            elif path_view == 'fused':
                z_path = z_ssl
            else:
                raise ValueError(f'unknown path_view: {path_view}')
            loss_ssl = torch.tensor(0.0, device=device)

            ssl_vals = {'recon': 0.0, 'hist': 0.0, 'path': 0.0, 'triplet': 0.0, 'anchor': 0.0,
                        'anchorcls': 0.0, 'stats': 0.0, 'centroid': 0.0,
                        'edgessl': 0.0, 'view_recon': 0.0}  # per-step raw

            if 'centroid' in ssl_set:
                # Fixed-input per-node: predict neighborhood centroid from z (redundant
                # with aggregation — kept as a negative-result baseline for the ablation).
                loss_centroid = F.mse_loss(model.residual_predictor(z_ssl), c['target_centroid'])
                loss_ssl = loss_ssl + w_centroid * loss_centroid
                ssl_vals['centroid'] = loss_centroid.detach().item()

            if 'stats' in ssl_set:
                # Fixed-input per-node: predict neighborhood spread (std) from z.
                loss_stats = F.mse_loss(model.stats_predictor(z_ssl), c['target_stats'])
                loss_ssl = loss_ssl + w_stats * loss_stats
                ssl_vals['stats'] = loss_stats.detach().item()

            if 'recon' in ssl_set:
                # Masked-feature self-reconstruction: hide half the observable nodes,
                # reconstruct their TRUE features from neighbors.
                obs_idx = obs.nonzero(as_tuple=True)[0]
                if obs_idx.numel() > 1:
                    perm = torch.randperm(obs_idx.numel(), device=device)
                    held = obs_idx[perm[:obs_idx.numel() // 2]]
                    x_recon = c['x'].clone()
                    target_feat = x_recon[held, :num_features].clone()
                    x_recon[held, :num_features] = 0.0
                    if missing_indicator:
                        x_recon[held, num_features] = 1.0   # held-out rows now count as missing
                    z_recon = encoder(x_recon, edge_index)
                    pred_feat = recon_head(z_recon[held])
                    loss_recon = F.mse_loss(pred_feat, target_feat)
                    loss_ssl = loss_ssl + w_recon * loss_recon
                    ssl_vals['recon'] = loss_recon.detach().item()

            if 'hist' in ssl_set:
                # Neighbor label-histogram (semi-supervised): predict class distribution
                # of a node's k-hop neighbors that have TRAINING labels. Loss on train nodes.
                # hist_scope='all': every node with >=1 labelled neighbour, incl. unlabelled
                # val/test nodes. No leakage: targets are built from TRAINING labels only, and
                # a node's own label is excluded. This is where hist adds signal the
                # classification loss cannot (train nodes already get the label loss).
                hmask = trn if hist_scope == 'train' else torch.ones_like(trn)
                pred_logp = F.log_softmax(hist_head(z_ssl[hmask]), dim=1)
                target = c['target_hist'][hmask]
                valid = target.sum(dim=1) > 0
                if valid.any():
                    loss_hist = F.kl_div(pred_logp[valid], target[valid], reduction='batchmean')
                    loss_ssl = loss_ssl + w_hist * loss_hist
                    ssl_vals['hist'] = loss_hist.detach().item()

            if 'path' in ssl_set:
                # Stochastic multi-hop link prediction:
                #   positive = (start, endpoint) from a fresh walk_len-hop random walk
                #   negative = (start, node beyond 3 hops) — guaranteed NOT reachable,
                #              so no false negatives; re-sampled each step (stochastic).
                nnodes = c['num_nodes']
                # CSR + far-mask are fixed per cluster — build once, memoize on c0.
                # far = >=3 hops (complement of within-2-hop), so the 3-hop ring counts
                # as far and nothing is discarded between near (<=2) and far (>=3).
                merged = bool(c0.get('merged'))
                if 'csr' not in c0:
                    rp, cl = _build_csr(edge_index.cpu(), nnodes)
                    c0['csr'] = (rp, cl)
                    if not merged:   # merged subgraphs are too big for a dense N x N mask
                        within2 = _within_khop_mask(edge_index.cpu(), nnodes, k=2)
                        c0['far_mask'] = (~within2)  # True where node is >=3 hops away
                rowptr, col = c0['csr']
                rowptr, col = rowptr.to(device), col.to(device)
                far_mask = None if merged else c0['far_mask'].to(device)      # [N, N] bool

                B = min(nnodes, 4096)
                starts = torch.randint(0, nnodes, (B,), device=device)
                walk = _random_walk(rowptr, col, starts, walk_len)
                ends = walk[:, -1]                         # reachable ≤ walk_len hops (positive)

                # Negatives: random node in each start's >=3-hop far set. Resample a few
                # rounds (vectorized) to replace any candidate that isn't actually far.
                # path_neg='ring3' (harder): negatives are exactly 3 hops away (end of a 3-step
                # walk that is NOT within 2 hops), i.e. just outside the positive radius, instead
                # of random far-away nodes that are trivially easy to tell apart. Nodes that cannot
                # reach a 3-hop node fall back to a random far node on the last round.
                if path_neg == 'ring3':
                    cand = _random_walk(rowptr, col, starts, 3)[:, -1]
                elif path_neg == 'far':
                    cand = torch.randint(0, nnodes, (B,), device=device)
                else:
                    raise ValueError(f'unknown path_neg: {path_neg}')
                for r in range(5):
                    bad = (_within2_pairs(rowptr, col, nnodes, starts, cand) if merged
                           else ~far_mask[starts, cand])
                    if not bad.any():
                        break
                    if path_neg == 'ring3' and r < 4:
                        cand[bad] = _random_walk(rowptr, col, starts[bad], 3)[:, -1]
                    else:
                        cand[bad] = torch.randint(0, nnodes, (int(bad.sum()),), device=device)
                # Final check: drop any negative still within 2 hops (the retry loop can give up),
                # so no true positive is ever trained as a negative.
                still_bad = (_within2_pairs(rowptr, col, nnodes, starts, cand) if merged
                             else ~far_mask[starts, cand])
                neg_keep = ~still_bad
                neg_ends = cand

                # Dedicated path head (separate from edge decoder)
                p_out = path_head(z_path[starts] * z_path[ends]).squeeze(-1)
                n_out = path_head(z_path[starts[neg_keep]] * z_path[neg_ends[neg_keep]]).squeeze(-1)
                loss_path = (
                    F.binary_cross_entropy_with_logits(p_out, torch.ones_like(p_out)) +
                    F.binary_cross_entropy_with_logits(n_out, torch.zeros_like(n_out))
                ) / 2
                loss_ssl = loss_ssl + w_path * loss_path
                ssl_vals['path'] = loss_path.detach().item()

            if 'view_recon' in ssl_set:
                # View reconstruction: the observed nodes that view 2 hides (simulated missingness)
                # must have their TRUE features recovered from view 2's embedding. Targets the
                # observed-vs-imputed gap directly; no extra encoder pass.
                keep_k = c0['sim_keep'][sim_k_epoch].to(device)
                hid = obs & ~keep_k
                if hid.any():
                    zv = ssl_proj(z2) if ssl_proj is not None else z2
                    loss_vrec = F.mse_loss(recon_head(zv[hid]), c['x'][hid, :num_features])
                    loss_ssl = loss_ssl + w_recon * loss_vrec
                    ssl_vals['view_recon'] = loss_vrec.detach().item()

            if 'edge' in ssl_set:
                # Masked-edge prediction as a PLUGGABLE objective: its own extra encoder pass on a
                # copy of the graph with `edge_ssl_rate` of undirected edges hidden; the two views
                # keep the full graph. edge_neg='hard': negatives are non-edges 2-3 hops away.
                rem_e, hid_e = edge_ssl_mask(edge_index)
                if hid_e.size(1) > 50000:
                    hid_e = hid_e[:, torch.randperm(hid_e.size(1), device=device)[:50000]]
                if hid_e.size(1) > 0:
                    nnodes = c['num_nodes']
                    z_e = encoder(c['x'], rem_e)
                    z_e = ssl_proj(z_e) if ssl_proj is not None else z_e
                    if edge_neg == 'hard':
                        if 'csr_e' not in c0:
                            c0['csr_e'] = _build_csr(edge_index.cpu(), nnodes)
                        rp_e, cl_e = (t.to(device) for t in c0['csr_e'])
                        ekeys = torch.sort(edge_index[0] * nnodes + edge_index[1]).values

                        def _adjacent(a, b):
                            k = a * nnodes + b
                            pos_ = torch.searchsorted(ekeys, k).clamp(max=ekeys.numel() - 1)
                            return ekeys[pos_] == k
                        u = hid_e[0]
                        v = _random_walk(rp_e, cl_e, u, int(torch.randint(2, 4, (1,))))[:, -1]
                        for _ in range(5):
                            bad = (v == u) | _adjacent(u, v)
                            if not bad.any():
                                break
                            v[bad] = _random_walk(rp_e, cl_e, u[bad], int(torch.randint(2, 4, (1,))))[:, -1]
                        okm = ~((v == u) | _adjacent(u, v))
                        neg_e = torch.stack([u[okm], v[okm]])
                    elif edge_neg == 'random':
                        neg_e = negative_sampling(c['aug_edge_index'], num_nodes=nnodes,
                                                  num_neg_samples=hid_e.size(1), method='sparse')
                    else:
                        raise ValueError(f'unknown edge_neg: {edge_neg}')
                    bce_ = F.binary_cross_entropy_with_logits
                    p_e = edge_decoder(z_e, z_e, hid_e, sigmoid=False)
                    n_e = edge_decoder(z_e, z_e, neg_e, sigmoid=False)
                    loss_edgessl = (bce_(p_e, torch.ones_like(p_e)) + bce_(n_e, torch.zeros_like(n_e))) / 2
                    loss_ssl = loss_ssl + w_edge_ssl * loss_edgessl
                    ssl_vals['edgessl'] = loss_edgessl.detach().item()

            if 'triplet' in ssl_set:
                # Distance-ranking triplet: anchor A, near node (≤walk_len hops),
                # far node (>=3 hops). Embedding of A must be CLOSER to near than far.
                # Fresh triplets each step (stochastic, input-varying); label-free.
                nnodes = c['num_nodes']
                if 'csr' not in c0:
                    rp, cl = _build_csr(edge_index.cpu(), nnodes)
                    c0['csr'] = (rp, cl)
                    within2 = _within_khop_mask(edge_index.cpu(), nnodes, k=2)
                    c0['far_mask'] = (~within2)  # >=3 hops
                rowptr, col = c0['csr']
                rowptr, col = rowptr.to(device), col.to(device)
                far_mask = c0['far_mask'].to(device)

                B = min(nnodes, 4096)
                anchor = torch.randint(0, nnodes, (B,), device=device)
                near = _random_walk(rowptr, col, anchor, walk_len)[:, -1]  # ≤ walk_len hops
                # triplet_neg='ring3': far node exactly 3 hops away (harder), as for path.
                if triplet_neg == 'ring3':
                    far = _random_walk(rowptr, col, anchor, 3)[:, -1]
                elif triplet_neg == 'far':
                    far = torch.randint(0, nnodes, (B,), device=device)
                else:
                    raise ValueError(f'unknown triplet_neg: {triplet_neg}')
                for r in range(5):
                    bad = ~far_mask[anchor, far]
                    if not bad.any():
                        break
                    if triplet_neg == 'ring3' and r < 4:
                        far[bad] = _random_walk(rowptr, col, anchor[bad], 3)[:, -1]
                    else:
                        far[bad] = torch.randint(0, nnodes, (int(bad.sum()),), device=device)
                tkeep = far_mask[anchor, far]          # drop any 'far' node still within 2 hops
                anchor, near, far = anchor[tkeep], near[tkeep], far[tkeep]

                # Distances in embedding space; near should be closer than far by a margin
                d_near = (z_ssl[anchor] - z_ssl[near]).pow(2).sum(dim=1)
                d_far = (z_ssl[anchor] - z_ssl[far]).pow(2).sum(dim=1)
                loss_triplet = F.relu(d_near - d_far + 1.0).mean()   # margin = 1.0
                loss_ssl = loss_ssl + w_triplet * loss_triplet
                ssl_vals['triplet'] = loss_triplet.detach().item()

            if 'anchor' in ssl_set:
                # Anchor-diff (input-varying, global): sample K landmarks (resampled every
                # `anchor_resample` epochs), BFS their normalized distances to all nodes.
                # Each step, sample fresh node pairs (u, v); predict the SIGNED difference
                # d(u,anchor) - d(v,anchor) from concat(z_u, z_v). Relational → input varies.
                nnodes = c['num_nodes']
                # normalized sparse adjacency for multi-source BFS (built once per cluster)
                if 'bfs_adj' not in c0:
                    ei_cpu = edge_index.cpu()
                    vals = torch.ones(ei_cpu.size(1))
                    c0['bfs_adj'] = torch.sparse_coo_tensor(ei_cpu, vals, (nnodes, nnodes)).coalesce()
                # (re)sample references + distances. F2: freeze_landmarks -> sample once,
                # never resample (static). F3: anchor_local -> cap BFS at k hops so the
                # distance signal is local-reach only (else full-reach = global).
                hop_cap = anchor_local_hops if anchor_local else None
                need_resample = (not freeze_landmarks) and \
                    (c0.get('anchor_epoch', -999) // anchor_resample != epoch // anchor_resample)
                if 'anchor_dist' not in c0 or need_resample:
                    lm = torch.randperm(nnodes)[:num_anchors]
                    c0['anchor_dist'] = _landmark_distances(
                        c0['bfs_adj'].to(device), lm.to(device), nnodes, device, max_hops=hop_cap)
                    c0['anchor_epoch'] = epoch
                adist = c0['anchor_dist'].to(device)        # [N, K] in [0,1]

                B = min(nnodes, 4096)
                if anchor_fixed:
                    # F1 fixed-input: per-node regression — predict node u's K distances from z_u.
                    u = torch.randint(0, nnodes, (B,), device=device)
                    target = adist[u]                        # [B, K]
                    pred = anchor_head(z_ssl[u])             # [B, K]
                    loss_anchor = F.mse_loss(pred, target)
                else:
                    # F1 varying-input: pairwise signed distance difference from concat(z_u, z_v).
                    u = torch.randint(0, nnodes, (B,), device=device)
                    v = torch.randint(0, nnodes, (B,), device=device)
                    a = torch.randint(0, num_anchors, (B,), device=device)   # which reference
                    target = adist[u, a] - adist[v, a]       # signed distance difference
                    pred = anchor_head(torch.cat([z_ssl[u], z_ssl[v]], dim=1)).squeeze(-1)
                    loss_anchor = F.mse_loss(pred, target)
                loss_ssl = loss_ssl + w_anchor * loss_anchor
                ssl_vals['anchor'] = loss_anchor.detach().item()

            if 'anchorcls' in ssl_set:
                # Per-node hop-bucket CLASSIFICATION of landmark distances. Fixed-input
                # (target = node's own distances), but hard + class-relevant: predict, for
                # each of K landmarks, which hop-bucket (0,1,2,3,4,>=5) the node falls in.
                # Cross-entropy can't collapse like the MSE-of-differences anchor does.
                nnodes = c['num_nodes']
                if 'bfs_adj' not in c0:
                    ei_cpu = edge_index.cpu()
                    vals = torch.ones(ei_cpu.size(1))
                    c0['bfs_adj'] = torch.sparse_coo_tensor(ei_cpu, vals, (nnodes, nnodes)).coalesce()
                need_resample = (not freeze_landmarks) and \
                    (c0.get('anchorcls_epoch', -999) // anchor_resample != epoch // anchor_resample)
                if 'anchorcls_buckets' not in c0 or need_resample:
                    lm = torch.randperm(nnodes)[:num_anchors]
                    raw = _landmark_distances(c0['bfs_adj'].to(device), lm.to(device),
                                              nnodes, device, raw_hops=True)     # [N, K] int hops
                    c0['anchorcls_buckets'] = raw.clamp(max=ANCHORCLS_BUCKETS - 1).long()  # bucket >=5
                    c0['anchorcls_epoch'] = epoch
                buckets = c0['anchorcls_buckets'].to(device)     # [N, K] in {0..5}

                B = min(nnodes, 4096)
                u = torch.randint(0, nnodes, (B,), device=device)
                logits = anchorcls_head(z_ssl[u]).view(B, num_anchors, ANCHORCLS_BUCKETS)
                loss_anchorcls = F.cross_entropy(
                    logits.reshape(B * num_anchors, ANCHORCLS_BUCKETS),
                    buckets[u].reshape(B * num_anchors))
                loss_ssl = loss_ssl + w_anchor * loss_anchorcls
                ssl_vals['anchorcls'] = loss_anchorcls.detach().item()

            # SSL warmup: for the first `ssl_warmup` epochs, classification is downweighted
            # (ramps linearly 0 -> 1) so the SSL objective shapes the encoder FIRST, before
            # classification dominates. After warmup, cls_scale = 1 (full w_cls).
            cls_scale = min(1.0, epoch / ssl_warmup) if ssl_warmup > 0 else 1.0
            loss_total = w_edge * loss_edge + cls_scale * w_cls * loss_cls + w_con * loss_con + loss_ssl

            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()

            el['total'] += loss_total.detach().item()
            el['edge'] += loss_edge.detach().item()
            el['con'] += loss_con.detach().item()
            el['cls'] += loss_cls.detach().item()
            el['recon'] += ssl_vals['recon']
            el['hist'] += ssl_vals['hist']
            el['path'] += ssl_vals['path']
            el['triplet'] += ssl_vals['triplet']
            el['anchor'] += ssl_vals['anchor']
            el['anchorcls'] += ssl_vals['anchorcls']
            el['stats'] += ssl_vals['stats']
            el['centroid'] += ssl_vals['centroid']
            el['edgessl'] += ssl_vals['edgessl']
            el['view_recon'] += ssl_vals['view_recon']

        if scheduler is not None:
            scheduler.step()
        n = len(steps)
        epoch_time = time.time() - epoch_start
        log_entry = {
            'epoch': epoch,
            'loss_total': el['total'] / n, 'loss_edge': el['edge'] / n,
            'loss_con': el['con'] / n, 'loss_cls': el['cls'] / n,
            'loss_recon': el['recon'] / n, 'loss_hist': el['hist'] / n,
            'loss_path': el['path'] / n, 'loss_triplet': el['triplet'] / n,
            'loss_anchor': el['anchor'] / n, 'loss_anchorcls': el['anchorcls'] / n,
            'loss_stats': el['stats'] / n, 'loss_centroid': el['centroid'] / n,
            'loss_edgessl': el['edgessl'] / n, 'loss_view_recon': el['view_recon'] / n,
            'epoch_time_s': round(epoch_time, 2),
            'lr': optimizer.param_groups[0]['lr'],
        }

        # Loss line every epoch; validation (expensive) every 5 epochs. Only show
        # the SSL objectives that are active.
        ssl_str = ' '.join(f'{name.capitalize()}: {el[name]/n:.4f}'
                           for name in ('centroid', 'stats', 'recon', 'hist', 'path', 'triplet', 'anchor', 'anchorcls', 'view_recon') if name in ssl_set)
        if 'edge' in ssl_set:
            ssl_str += f" EdgeSSL: {el['edgessl']/n:.4f}"
        base = (f'  Epoch {epoch}/{epochs} | Total: {el["total"]/n:.3f} '
                f'Edge: {el["edge"]/n:.3f} Con: {el["con"]/n:.3f} '
                f'Cls: {el["cls"]/n:.3f}' + (f' {ssl_str}' if ssl_str else ''))

        if epoch % 5 == 0:
            val_f1, _ = _eval(model, eval_cache, labels, vali_id, device,
                               node_delta=_node_delta if node_vec is not None else
                               ((lambda g: lab_full[g.to(device)]) if lab_full is not None else None))
            log_entry['val_f1'] = val_f1
            print(f'{base} | Val F1: {val_f1:.4f} | {epoch_time:.1f}s')
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f'  Early stopping at epoch {epoch}')
                    if log_path:
                        with open(log_path, 'a') as f:
                            f.write(json.dumps(log_entry) + '\n')
                    break
        else:
            print(f'{base} | {epoch_time:.1f}s')

        if log_path:
            with open(log_path, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')

    total_train_time = time.time() - train_start
    if best_state is not None:
        model.load_state_dict(best_state)
    if weights_path is not None:
        torch.save(model.state_dict(), weights_path)

    if infer is not None:
        # Inductive (06): new nodes + edges added; the prefill (+ indicator) is recomputed on the full
        # graph from observed features only; one inference pass. NESS-T: new featureless nodes get the
        # mean of their neighbours' trained vectors (as for MATE); old vectors unchanged.
        n, n_old = infer['num_nodes'], num_nodes
        ei_f = infer['edge_index']
        x0 = infer['features'].clone().float(); x0[infer['masked_id']] = 0.0
        obs_f = torch.zeros(n, dtype=torch.bool); obs_f[infer['observable_id']] = True
        if prefill not in ('fp', 'fp_rw', 'ppr_rescaled'):
            raise ValueError(f'inductive inference supports prefill fp / fp_rw / ppr_rescaled, not {prefill}')
        x_full = x0.clone()
        imp = _impute_features(prefill, ei_f, x0, obs_f, n, fp_iterations, device, alpha=ppr_alpha)
        x_full[infer['masked_id']] = imp[infer['masked_id']]
        if missing_indicator:
            ind_f = torch.zeros(n, 1); ind_f[infer['masked_id']] = 1.0
            x_full = torch.cat([x_full, ind_f], dim=1)
        delta_full = None
        if lab_full is not None:                     # old training labels shown; new nodes: none
            x_full = torch.cat([x_full, torch.zeros(n, num_classes)], dim=1)
            delta_full = torch.zeros(n, lab_full.size(1), device=device); delta_full[:n_old] = lab_full
        if node_vec is not None:
            with torch.no_grad():
                old_d = node_vec * node_vec_mask                       # [n_old, D] active vectors
                act = (node_vec_mask[:, 0] > 0)
                full_d = torch.zeros(n, old_d.size(1), device=device); full_d[:n_old] = old_d
                e = ei_f.to(device); src, dst = e[0], e[1]
                use = (src < n_old) & (dst >= n_old)
                use = use & act[src.clamp(max=n_old - 1)]
                agg = torch.zeros_like(full_d).index_add_(0, dst[use], full_d[src[use]])
                cnt = torch.zeros(n, device=device).index_add_(0, dst[use], torch.ones(int(use.sum()), device=device))
                new_mask = torch.zeros(n, dtype=torch.bool, device=device)
                new_mask[infer['masked_id'].to(device)] = True; new_mask[:n_old] = False
                rows = torch.nonzero(new_mask).view(-1)
                full_d[rows] = agg[rows] / cnt[rows, None].clamp(min=1)    # no trained neighbour -> 0 (= NESS)
                if missing_indicator:
                    full_d[:, -1] = 0.0
                delta_full = full_d
            print(f'  [inductive] NESS-T new-node vectors: {int((cnt[rows] > 0).sum()):,} from trained neighbours, '
                  f'{int((cnt[rows] == 0).sum()):,} zero (plain prefill)')
        full_cache = [{'x': x_full, 'edge_index': ei_f, 'global_indices': torch.arange(n)}]
        test_f1, test_acc = _eval(model, full_cache, infer['labels'].to(device), infer['test_id'], device,
                                  node_delta=(lambda g: delta_full[g.to(device)]) if delta_full is not None else None)
        print(f'  [inductive] scored {len(infer["test_id"]):,} unseen featureless nodes')
    else:
        test_f1, test_acc = _eval(model, eval_cache, labels, test_id, device,
                                   node_delta=_node_delta if node_vec is not None else
                                   ((lambda g: lab_full[g.to(device)]) if lab_full is not None else None))
    print(f'  Best Val F1: {best_val_f1:.4f} | Test F1: {test_f1:.4f}')
    print(f'  Total training time: {total_train_time:.1f}s ({total_train_time/60:.1f} min)')
    return best_val_f1, test_f1, test_acc


def _eval(model, cluster_cache, labels, eval_id, device, cache_device='cpu', node_delta=None):
    from sklearn.metrics import f1_score
    model.eval()
    eval_id_set = set(eval_id.cpu().tolist())
    all_preds = {}
    with torch.no_grad():
        for c0 in cluster_cache:
            x = c0['x'].to(device); ei = c0['edge_index'].to(device)
            if node_delta is not None:
                x = x + node_delta(c0['global_indices'])
            z = model.encoder(x, ei)
            preds = model.forward_classifier(z).argmax(dim=1)
            for local_i, g in enumerate(c0['global_indices'].tolist()):
                if g in eval_id_set:
                    all_preds[g] = preds[local_i].item()
    from sklearn.metrics import accuracy_score
    eval_list = [n for n in eval_id.cpu().tolist() if n in all_preds]
    y_pred = [all_preds[n] for n in eval_list]
    y_true = labels[torch.tensor(eval_list)].cpu().tolist()
    return f1_score(y_true, y_pred, average='macro'), accuracy_score(y_true, y_pred)
