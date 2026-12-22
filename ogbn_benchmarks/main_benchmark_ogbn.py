"""
Benchmark runner for OGBN-products under node missingness.

Usage:
    python main_benchmark_ogbn.py --model NeighAggre --missingness MCAR --miss_rate 0.4
    python main_benchmark_ogbn.py --model GraphSAGE --missingness MAR --miss_rate 0.4
"""

import argparse
import sys
import os
import json
import time
import datetime
import torch

sys.path.insert(0, '..')
from src.utils_ogbn import simulate_node_missingness
from src.utils import set_random_seed
from data_loader import load_dataset, SMALL_DATASETS, LARGE_DATASETS

from NeighAggre import train_NeighAggre
from GraphSAGE import train_GraphSAGE
from KNN import train_KNN
from MATE_ogbn import train_MATE_ogbn
from SVGA_bench import train_SVGA
from D2PT_bench import train_D2PT
from FP import train_FP
from PaGCN import train_PaGCN
from NESS_bench import train_NESS

MODELS = ['NeighAggre', 'GraphSAGE', 'KNN', 'MATE', 'FP', 'PaGCN', 'NESS', 'SVGA', 'D2PT']

# Per-dataset learning-rate defaults, applied UNIFORMLY to every learnable model
# for a fair "equal budget" comparison. Large/dense-embedding graphs (arxiv) and the
# larger co-purchase graph (amac) diverge at lr=0.01 (loss oscillates, val F1 collapses),
# so they use 1e-3; small citation graphs tolerate 1e-2. An explicit --lr overrides this.
DATASET_LR = {
    'ogbn-arxiv': 0.001,
    'ogbn-products': 0.001,
    'amac': 0.001,
}
DEFAULT_LR = 0.01  # fallback for datasets not listed above (cora, citeseer, amap, ...)

# Weight decay: 5e-4 for every model, NESS included (author decision 2026-12-14, doc 12; 5e-5 on arxiv was
# tested: better fit, but the auxiliary objectives' gain vanishes -> disclosed in the paper).
# NESS-T (--node_emb) keeps its own tuned setting: shared weights 5e-5 on ogbn-arxiv (doc 11), 5e-4 elsewhere.
NESS_T_WD = {'ogbn-arxiv': 5e-5}
DEFAULT_WD = 5e-4


# Results root per evaluation protocol. 'coupled' (original paper protocol: feature-
# observed nodes = train, feature-missing nodes = val/test) keeps writing to results/,
# so all existing results stay untouched. 'decoupled' (label split independent of the
# feature mask) writes to results_decoupled/.
RESULTS_ROOTS = {'coupled': 'results', 'decoupled': 'results_decoupled', 'inductive': 'results_decoupled'}


def get_run_dir(args):
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    name = f"{args.model}_{args.dataset}_{args.missingness}_{args.miss_rate}_{timestamp}"
    run_dir = os.path.join(RESULTS_ROOTS[args.split], name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    return run_dir


def main():
    # FROZEN NESS DEFAULTS (re-frozen 2026-12-08, research_plan/reviewer_response/09 + 10): rescaled-PPR
    # prefill + missingness indicator; clean view 1 + alternative-imputation view 2 (FP random-walk);
    # no edge masking / reconstruction; InfoNCE contrast (w_con 0.5); hist + path reading view 1;
    # projection head; w_cls 3; cosine LR; 1000 epochs / patience 40; hidden 128; weight decay 5e-4 (NESS-T: 5e-5 on arxiv).
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, choices=MODELS)
    parser.add_argument('--dataset', type=str, default='ogbn-products',
                        choices=SMALL_DATASETS + LARGE_DATASETS)
    parser.add_argument('--missingness', type=str, default='MCAR', choices=['MCAR', 'MAR', 'MNAR'])
    parser.add_argument('--miss_rate', type=float, default=0.4)
    parser.add_argument('--split', type=str, choices=list(RESULTS_ROOTS),
                        default=os.environ.get('NESS_SPLIT', 'coupled'),
                        help='Evaluation protocol. coupled: train = feature-observed nodes, '
                             'val/test = feature-missing nodes (original). decoupled: label split '
                             'independent of the feature mask. Default from env NESS_SPLIT, else coupled. '
                             'Also selects the results root (results/ vs results_decoupled/).')
    parser.add_argument('--seed', type=int, default=72)
    parser.add_argument('--data_root', type=str, default='../data/ogbn_products')
    parser.add_argument('--cuda', action='store_true', default=torch.cuda.is_available())
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--cpu', action='store_true', help='Force CPU even if a GPU is available.')
    # GNN args (GraphSAGE / FP / PaGCN). Default 128: fair common width for all
    # models; NESS locked at SAGE+128 (E11). Pass --hidden 256 for headline numbers.
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.3)  # E11: 0.3 > 0.5 (locked)
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate. If unset, a per-dataset default is used '
                             'uniformly for ALL models (see DATASET_LR).')
    parser.add_argument('--weight_decay', type=float, default=None,
                        help='Default 5e-4 for every model; NESS-T (--node_emb) 5e-5 on ogbn-arxiv (its tuned setting).')
    parser.add_argument('--node_emb', action='store_true',
                        help='NESS-T (transductive variant): free per-node input vector for featureless nodes, '
                             'zero-init, added to the prefill (x = prefill + e). Off = inductive NESS.')
    parser.add_argument('--node_emb_wd', type=float, default=5e-5,
                        help='NESS-T: weight decay of the per-node vectors (MATE best: 5e-5).')
    parser.add_argument('--d2pt_lr', type=float, default=None,
                        help='D2PT only: override its per-dataset learning rate (default: official config).')
    parser.add_argument('--d2pt_normalize', action='store_true',
                        help="D2PT only: row-normalise features (the official code's intended default).")
    parser.add_argument('--node_emb_scope', type=str, default='featureless', choices=['featureless', 'nontrain', 'labeltrick'],
                        help="NESS-T: vectors for all featureless nodes, or only featureless nodes outside the train split.")
    parser.add_argument('--node_emb_drop', type=float, default=0.0,
                        help='NESS-T: per step, share of vector rows switched off (encoder sees the plain prefill).')
    parser.add_argument('--mate_load_weights', type=str, default=None,
                        help='MATE only: load trained weights and skip training (evaluation only).')
    parser.add_argument('--mate_new_init', type=str, default='neighbour', choices=['neighbour', 'global'],
                        help="MATE --split inductive: new nodes' vectors = mean of trained neighbours' (default) or the global mean.")
    parser.add_argument('--label_input', action='store_true',
                        help='NESS-LI: label trick - one-hot training labels as extra input columns; each step half of '
                             'the train nodes show their label and skip their own loss; eval shows all train labels.')
    parser.add_argument('--label_shown', type=float, default=0.5,
                        help='NESS-LI: share of training labels shown in the input each step (default 0.5).')
    parser.add_argument('--mate_edge_p', type=float, default=0.7,
                        help='MATE only: fraction of edges dropped in each of its two views (original 0.7).')
    parser.add_argument('--epochs', type=int, default=1000,
                        help='Max training epochs (revision default; early stopping usually ends sooner).')
    parser.add_argument('--patience', type=int, default=40,
                        help='Early stopping patience (in eval intervals of 5 epochs)')
    parser.add_argument('--batch_size', type=int, default=512)
    # KNN specific
    parser.add_argument('--K', type=int, default=3)
    parser.add_argument('--max_hops', type=int, default=10)
    # NESS SSL loss weights (rebalanced: old 100/50 starved classification)
    parser.add_argument('--w_edge', type=float, default=0.0)   # edge reconstruction
    parser.add_argument('--w_cls', type=float, default=3.0)    # classification (E11: upweighted, locked)
    parser.add_argument('--w_con', type=float, default=0.5)    # Barlow-Twins contrastive (E11: reduced, locked)
    parser.add_argument('--w_recon', type=float, default=1.0)  # masked-feature recon SSL
    parser.add_argument('--w_hist', type=float, default=1.0)   # neighbor label-histogram SSL
    parser.add_argument('--w_path', type=float, default=1.0)   # multi-hop link-pred SSL
    parser.add_argument('--w_triplet', type=float, default=1.0)  # distance-ranking triplet SSL
    parser.add_argument('--w_anchor', type=float, default=1.0)   # anchor-distance-diff SSL
    parser.add_argument('--w_stats', type=float, default=1.0)    # neighbor-std SSL (fixed-input negative)
    parser.add_argument('--w_centroid', type=float, default=1.0) # neighbor-centroid SSL (fixed-input negative)
    parser.add_argument('--walk_len', type=int, default=2,
                        help="Hops for the 'path' SSL objective. Short (2-3) keeps "
                             "reachability discriminative; large values make ~all pairs reachable.")
    parser.add_argument('--num_anchors', type=int, default=16,
                        help="K landmarks for the 'anchor' SSL objective.")
    parser.add_argument('--anchor_resample', type=int, default=5,
                        help="Resample anchor landmarks every N epochs (input-varying).")
    parser.add_argument('--ssl_objective', type=str, nargs='*', default=['hist', 'path'],
                        help="Space-separated SSL objectives for NESS: any of "
                             "recon, hist, path, triplet, anchor, anchorcls, stats, centroid — "
                             "e.g. --ssl_objective path anchor. Pass nothing for no SSL. "
                             "(anchorcls = per-node hop-bucket classification of landmark distances.)")
    parser.add_argument('--view2', type=str, default='alt_impute',
                        choices=['edge_mask', 'dropout', 'feat_mask', 'ppr',
                                 'prefill_contrast', 'deep', 'ppr_missing', 'simmiss', 'alt_impute', 'stoch_impute'],
                        help="How the SECOND contrastive view is built (view1 = edge-mask).")
    parser.add_argument('--encoder_layer', type=str, default='sage',
                        choices=['gcn', 'sage', 'gat'],
                        help="NESS encoder conv type. sage keeps a self-transform "
                             "(preserves per-node FP-prefilled signal); gcn blends self+neighbors.")
    parser.add_argument('--num_layers', type=int, default=3,
                        help="NESS encoder depth (message-passing layers). E11: 3 > 2 > 1 "
                             "under high missingness; 3 is the locked default.")
    # E8 factor-flip toggles (anchor-distance objective; see research plan E8)
    parser.add_argument('--freeze_landmarks', action='store_true',
                        help="E8-F2: sample anchor landmarks ONCE, never resample (static).")
    parser.add_argument('--anchor_local', action='store_true',
                        help="E8-F3: use NEAR (k-hop-capped) reference distances instead of "
                             "far landmarks (tests global vs local reach).")
    parser.add_argument('--anchor_fixed', action='store_true',
                        help="E8-F1: per-node distance regression (fixed input z_u -> K dists) "
                             "instead of pairwise signed-difference (varying input).")
    parser.add_argument('--anchor_local_hops', type=int, default=2,
                        help="E8-F3: hop cap when --anchor_local is set.")
    parser.add_argument('--ssl_warmup', type=int, default=0,
                        help="SSL-first warmup: classification weight ramps 0->1 over the first "
                             "N epochs, so SSL shapes the encoder before classification dominates. "
                             "0 = off (joint from start).")
    parser.add_argument('--ssl_proj_head', action=argparse.BooleanOptionalAction, default=True,
                        help="(default ON, chosen by e_sslfix) SimCLR-style projection head: SSL objectives act on proj(z), "
                             "while classification uses z directly (decouples pretext geometry "
                             "from the downstream representation).")
    parser.add_argument('--no_view_avg', action='store_true',
                        help="Use z=z1 (primary view) for cls+SSL instead of averaging views; "
                             "contrastive still pulls z1 toward z2 (GRACE-style, not fusion).")
    parser.add_argument('--con_loss', type=str, default='infonce', choices=['barlow', 'infonce', 'proto', 'xview'],
                        help="Contrastive loss: barlow, infonce (GRACE-style), or proto "
                             "(class-aware prototype InfoNCE, D2PT-style, semi-supervised), or xview "
                             "(SimSiam-style: predict view 1's embedding from view 2's).")
    parser.add_argument('--aux_hist', action='store_true',
                        help="E7b: add the hist (neighbor label-histogram) auxiliary objective "
                             "to a baseline backbone (GraphSAGE / PaGCN) to test transfer.")
    parser.add_argument('--mask_rate', type=float, default=0.0,
                        help='NESS edge-mask rate (fraction of undirected edges hidden in the masked view). '
                             'Default 0.3, chosen by e_viewmask (legacy p=0.7 per direction dropped ~49%% of pairs).')
    parser.add_argument('--eval_mode', type=str, default='full', choices=['full', 'cluster'],
                        help='NESS/MATE/PaGCN evaluation on large graphs. full (default): one inference pass '
                             'on the whole graph (all edges). cluster (legacy): per METIS cluster, which drops '
                             'inter-cluster edges (25.6%% of arxiv edges with 20 parts).')
    parser.add_argument('--lr_schedule', type=str, default='cosine', choices=['none', 'cosine'],
                        help='Learning-rate schedule for ALL learnable models (NESS, FP, GraphSAGE, PaGCN, MATE). '
                             'cosine (default): lr -> 0 over --epochs; none: constant (legacy).')
    parser.add_argument('--missing_indicator', action=argparse.BooleanOptionalAction, default=True,
                        help='NESS: append a 0/1 input column (1 = feature row was imputed).')
    parser.add_argument('--clusters_per_step', type=int, default=1,
                        help='NESS large graphs: merge this many random METIS clusters per training step '
                             '(Cluster-GCN), using the edges between them. 1 = one cluster per step.')
    parser.add_argument('--ppr_alpha', type=float, default=0.15,
                        help="Restart probability of the clamped PPR imputation used by --view2 ppr_missing.")
    parser.add_argument('--sim_hide', type=float, default=0.3,
                        help='--view2 simmiss: fraction of OBSERVED nodes whose features view 2 hides and re-imputes.')
    parser.add_argument('--alt_impute_kind', type=str, default='fp_rw', choices=['fp', 'fp_rw', 'ppr_rescaled'],
                        help='--view2 alt_impute: imputation method for view 2 (view 1 keeps --prefill).')
    parser.add_argument('--stoch_keep', type=float, default=0.7,
                        help='--view2 stoch_impute: share of undirected edges kept in each thinned imputation graph.')
    parser.add_argument('--con_nodes', type=str, default='all', choices=['all', 'featureless'],
                        help="cross-view loss over all nodes (default) or only featureless (imputed) nodes.")
    parser.add_argument('--sim_hide_mode', type=str, default='observed', choices=['observed', 'graph'],
                        help="simmiss: 'observed' = hide --sim_hide of the observed nodes (default); 'graph' = hide "
                             "--sim_hide_graph of ALL nodes, capped at --sim_hide_max of the observed (09 Part C).")
    parser.add_argument('--sim_hide_graph', type=float, default=0.06)
    parser.add_argument('--sim_hide_max', type=float, default=0.5)
    parser.add_argument('--sim_k', type=int, default=5,
                        help='--view2 simmiss: number of precomputed simulated-missingness imputations (one per epoch).')
    parser.add_argument('--path_neg', type=str, default='far', choices=['far', 'ring3'],
                        help="NESS path negatives: far (random nodes >=3 hops, default) or ring3 (exactly 3 hops; harder).")
    parser.add_argument('--triplet_neg', type=str, default='far', choices=['far', 'ring3'])
    parser.add_argument('--edge_neg', type=str, default='random', choices=['random', 'hard'],
                        help="'edge' objective negatives: random non-edges or hard (non-edges 2-3 hops away).")
    parser.add_argument('--edge_ssl_rate', type=float, default=0.3,
                        help="'edge' objective: fraction of undirected edges hidden in its own extra encoder pass.")
    parser.add_argument('--w_edge_ssl', type=float, default=1.0)
    parser.add_argument('--ssl_input', type=str, default='view1', choices=['fused', 'view1', 'view2'],
                        help='Embedding the per-node SSL objectives read (fused = (z1+z2)/2).')
    parser.add_argument('--hist_scope', type=str, default='all', choices=['train', 'all'],
                        help="NESS hist loss on all nodes with labelled neighbours (default, chosen by e_sslfix) or on "
                             "training nodes only. Targets always use training labels only.")
    parser.add_argument('--path_view', type=str, default='fused', choices=['fused', 'masked'],
                        help='NESS path objective on the masked view z2 (default, chosen by e_sslfix) or on the fused embedding.')
    parser.add_argument('--hist_include_self', action='store_true',
                        help="Legacy NESS hist target: keep 2-hop walks that return to the node, so a node's "
                             "own label enters its own target. Default: excluded.")
    parser.add_argument('--clean_view1', action=argparse.BooleanOptionalAction, default=True,
                        help='NESS asymmetric views (default ON): view 1 = full graph, only view 2 is '
                             'edge-masked (only view 2 has edge-reconstruction targets). '
                             '--no-clean_view1 = symmetric (both views masked). Chosen by e_viewmask.')
    parser.add_argument('--edge_mode', type=str, default='same_view', choices=['same_view', 'cross_view'],
                        help='NESS edge reconstruction. same_view (default, fixed): undirected-pair masking, '
                             'each view reconstructs the edges removed from its own graph. cross_view (legacy, '
                             'original paper runs): per-direction masking + cross-view decoding (target leakage).')
    parser.add_argument('--single_view', action='store_true',
                        help="Ablation: build ONE contrastive view (z1==z2). Removes the "
                             "two-view structure and forces contrastive off. Tests whether "
                             "the two-view/contrastive machinery helps at all.")
    parser.add_argument('--ppr_on_prefilled', action='store_true',
                        help="For --view2 ppr: diffuse the FP-prefilled features instead of "
                             "the raw zero-filled ones (default: diffuse raw, avoids double-smoothing).")
    # Clustering (NESS / MATE / PaGCN large-graph path)
    parser.add_argument('--num_parts', type=int, default=50,
                        help='METIS partitions for OGBN-scale clustering')
    parser.add_argument('--cache_device', type=str, default='cpu', choices=['cpu', 'gpu'],
                        help='Where to hold the cluster cache. cpu=frugal (1 cluster on '
                             'GPU at a time, works in tight memory); gpu=fast (all clusters '
                             'preloaded on GPU, needs full capacity).')
    parser.add_argument('--prefill', type=str, default='ppr_rescaled', choices=['zero', 'fp', 'mean', 'fp_rw', 'ppr_rescaled', 'oracle'],
                        help='NESS missing-node init: fp (Feature Propagation, default) or zero.')
    parser.add_argument('--fp_iterations', type=int, default=40,
                        help='Number of Feature-Propagation prefill iterations (NESS).')
    parser.add_argument('--ssl_hops', type=int, default=2,
                        help='Neighborhood size for NESS SSL targets (k-hop). >1 aggregates '
                             'over a k-hop ball — needed at high missingness.')
    args = parser.parse_args()

    # Resolve learning rate: explicit --lr wins; otherwise per-dataset default,
    # applied identically to every model for a fair comparison.
    if args.lr is None:
        args.lr = DATASET_LR.get(args.dataset, DEFAULT_LR)
    if args.weight_decay is None:
        args.weight_decay = (NESS_T_WD.get(args.dataset, DEFAULT_WD) if (args.model == 'NESS' and args.node_emb)
                             else DEFAULT_WD)


    set_random_seed(args.seed)
    if args.cpu:
        args.cuda = False
    device = torch.device(f'cuda:{args.device}' if args.cuda else 'cpu')

    print('=' * 70)
    print(f'  {args.model} | {args.dataset} | {args.missingness} @ {args.miss_rate*100:.0f}% | lr={args.lr}')
    print('=' * 70)

    # Load data (unified loader handles all datasets)
    print(f'[1/3] Loading {args.dataset}...')
    graph, adj, features, labels, num_classes = load_dataset(args.dataset, args.data_root)
    num_nodes = features.size(0)
    print(f'  {num_nodes:,} nodes | {features.size(1)} dims | {num_classes} classes')

    # Simulate missingness
    print(f'[2/3] Simulating {args.missingness} missingness...')
    all_nodes = torch.arange(num_nodes, dtype=torch.long)
    observable_id, masked_id = simulate_node_missingness(
        all_nodes, adj, features, labels,
        missingness_type=args.missingness,
        miss_rate=args.miss_rate,
        seed=args.seed
    )
    if args.split == 'coupled':
        # Original protocol: feature-observed nodes are the training set; the
        # feature-missing nodes are split in half into validation and test.
        train_id = observable_id
        split_point = len(masked_id) // 2
        vali_id = masked_id[:split_point]
        test_id = masked_id[split_point:]
        print(f'  [coupled] Train(=observable): {len(train_id):,} | '
              f'Val: {len(vali_id):,} | Test: {len(test_id):,}')
    else:
        # Decoupled protocol (also the base of --split inductive): label split drawn independently of the feature mask.
        # Training uses ALL train-split nodes (with or without features); model
        # selection and test are on the feature-MISSING part of val / test.
        from data_loader import get_label_split
        train_id, val_all, test_all = get_label_split(
            args.dataset, num_nodes, seed=args.seed, data_root=args.data_root)
        masked_cpu = masked_id.cpu()
        vali_id = val_all[torch.isin(val_all, masked_cpu)]
        test_id = test_all[torch.isin(test_all, masked_cpu)]
        n_tr_missing = int(torch.isin(train_id, masked_cpu).sum())
        print(f'  [decoupled] Train: {len(train_id):,} ({n_tr_missing:,} without features) | '
              f'Val∩missing: {len(vali_id):,} / {len(val_all):,} | '
              f'Test∩missing: {len(test_id):,} / {len(test_all):,}')

    infer = None
    if args.split == 'inductive':
        # INDUCTIVE (06): train on the old papers only (official train + val split, <= 2018) and the edges
        # among them; the 2019 test papers and all their edges are invisible during training. At test time
        # they are added back and the trained model predicts once on the full graph. Nodes are re-ordered
        # old-first, so the old graph = nodes [0, N_old) and per-node vectors keep their indices.
        if args.model not in ('NESS', 'MATE', 'FP'):
            raise ValueError('--split inductive is implemented for NESS (incl. NESS-T), MATE and FP only')
        from torch_geometric.data import Data
        old = torch.sort(torch.cat([train_id.cpu(), val_all.cpu()]))[0]
        new_mask = torch.ones(num_nodes, dtype=torch.bool); new_mask[old] = False
        new = torch.nonzero(new_mask).view(-1)
        perm = torch.cat([old, new]); inv = torch.empty_like(perm); inv[perm] = torch.arange(num_nodes)
        n_old = len(old)
        ei_full = inv[graph.edge_index.cpu()]
        features = features.cpu()[perm]; labels = labels.cpu()[perm]
        obs_full = torch.sort(inv[observable_id.cpu()])[0]; mask_full = torch.sort(inv[masked_id.cpu()])[0]
        test_full = torch.sort(inv[test_id.cpu()])[0]
        assert bool((test_full >= n_old).all())
        infer = dict(edge_index=ei_full, features=features.clone(), labels=labels.clone(),
                     observable_id=obs_full, masked_id=mask_full, test_id=test_full, num_nodes=num_nodes)
        keep = (ei_full[0] < n_old) & (ei_full[1] < n_old)
        ei_old = ei_full[:, keep]
        graph = Data(edge_index=ei_old, num_nodes=n_old)
        adj = torch.sparse_coo_tensor(ei_old, torch.ones(ei_old.size(1)), (n_old, n_old)).coalesce()
        features, labels = features[:n_old], labels[:n_old]
        observable_id, masked_id = obs_full[obs_full < n_old], mask_full[mask_full < n_old]
        train_id = torch.sort(inv[train_id.cpu()])[0]; vali_id = torch.sort(inv[vali_id.cpu()])[0]
        test_id = vali_id.clone()   # placeholder for the trainers' own final eval; replaced by infer
        print(f'  [inductive] old graph: {n_old:,} nodes, {ei_old.size(1):,} edges (of {ei_full.size(1):,}) | '
              f'new (test) nodes: {num_nodes - n_old:,}, scored: {len(test_full):,} featureless')
        num_nodes = n_old

    labels = labels.to(device)
    train_id = train_id.to(device)
    observable_id = observable_id.to(device)
    masked_id = masked_id.to(device)
    vali_id = vali_id.to(device)
    test_id = test_id.to(device)

    # Non-parametric methods need adj+features on GPU for sparse imputation ops.
    # Clustering methods (NESS/MATE/PaGCN) keep them on CPU (they cluster on CPU),
    # which frees several GB on large graphs.
    if args.model in ('NeighAggre', 'KNN'):
        features = features.to(device)
        adj = adj.to(device)

    run_dir = get_run_dir(args)
    log_path = os.path.join(run_dir, 'training_log.jsonl')
    weights_path = os.path.join(run_dir, 'model_weights.pt')

    # Run model
    print(f'[3/3] Running {args.model}...')
    start = time.time()

    if args.model == 'NeighAggre':
        imputed = train_NeighAggre(adj, features, observable_id, masked_id, device)

        # Evaluate: train a simple linear classifier on imputed features
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score
        import numpy as np

        print('  Training linear classifier on imputed features...')
        X_train = imputed[train_id].cpu().numpy()
        y_train = labels[train_id].cpu().numpy()
        X_val = imputed[vali_id].cpu().numpy()
        y_val = labels[vali_id].cpu().numpy()
        X_test = imputed[test_id].cpu().numpy()
        y_test = labels[test_id].cpu().numpy()

        from sklearn.metrics import accuracy_score
        clf = LogisticRegression(max_iter=1000, C=1.0, solver='saga')
        clf.fit(X_train, y_train)
        test_pred = clf.predict(X_test)
        val_f1 = f1_score(y_val, clf.predict(X_val), average='macro')
        test_f1 = f1_score(y_test, test_pred, average='macro')
        test_acc = accuracy_score(y_test, test_pred)

        # Non-parametric: save the fitted downstream classifier as "weights"
        import pickle
        with open(weights_path, 'wb') as wf:
            pickle.dump(clf, wf)

    elif args.model == 'GraphSAGE':
        val_f1, test_f1, test_acc = train_GraphSAGE(
            graph, features, labels,
            observable_id, masked_id, vali_id, test_id,
            num_classes=num_classes,
            train_id=train_id,
            device=device,
            hidden=args.hidden,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            aux_hist=args.aux_hist,
            w_hist=args.w_hist,
            ssl_hops=args.ssl_hops,
            log_path=log_path,
            lr_schedule=args.lr_schedule,
            weights_path=weights_path,
        )

    elif args.model == 'FP':
        val_f1, test_f1, test_acc = train_FP(
            graph, features, labels,
            observable_id, masked_id, vali_id, test_id,
            num_classes=num_classes,
            train_id=train_id,
            device=device,
            hidden=args.hidden,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            log_path=log_path,
            lr_schedule=args.lr_schedule,
            weights_path=weights_path,
            infer=infer,
        )

    elif args.model == 'SVGA':
        # official SVGA imputer, then the FP baseline's classifier (same settings as FP)
        val_f1, test_f1, test_acc = train_SVGA(
            args.dataset, graph, features, labels,
            observable_id, masked_id, vali_id, test_id,
            num_classes=num_classes, device=device, seed=args.seed,
            train_id=train_id, hidden=args.hidden, dropout=args.dropout, lr=args.lr,
            weight_decay=args.weight_decay, epochs=args.epochs, patience=args.patience,
            batch_size=args.batch_size, log_path=log_path, lr_schedule=args.lr_schedule,
            weights_path=weights_path,
        )

    elif args.model == 'D2PT':
        # official D2PT, its own per-dataset hyperparameters and epoch budget
        val_f1, test_f1, test_acc = train_D2PT(
            args.dataset, graph, features, labels,
            observable_id, masked_id, vali_id, test_id,
            num_classes=num_classes, device=device, train_id=train_id, log_path=log_path,
            lr=args.d2pt_lr, normalize=args.d2pt_normalize,
        )

    elif args.model == 'PaGCN':
        val_f1, test_f1, test_acc = train_PaGCN(
            graph, features, labels,
            observable_id, masked_id, vali_id, test_id,
            num_classes=num_classes,
            train_id=train_id,
            device=device,
            hidden=args.hidden,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            patience=args.patience,
            num_parts=args.num_parts,
            aux_hist=args.aux_hist,
            w_hist=args.w_hist,
            ssl_hops=args.ssl_hops,
            log_path=log_path,
            eval_mode=args.eval_mode,
            lr_schedule=args.lr_schedule,
            weights_path=weights_path,
        )

    elif args.model == 'NESS':
        val_f1, test_f1, test_acc = train_NESS(
            graph, features, labels,
            observable_id, masked_id, vali_id, test_id,
            num_classes=num_classes,
            train_id=train_id,
            device=device,
            adj=adj,
            hidden=args.hidden,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            patience=args.patience,
            num_parts=args.num_parts,
            cache_device=args.cache_device,
            prefill=args.prefill,
            fp_iterations=args.fp_iterations,
            ssl_hops=args.ssl_hops,
            view2=args.view2,
            encoder_layer=args.encoder_layer,
            num_layers=args.num_layers,
            single_view=args.single_view,
            con_loss=args.con_loss,
            no_view_avg=args.no_view_avg,
            ssl_proj_head=args.ssl_proj_head,
            ssl_warmup=args.ssl_warmup,
            edge_mode=args.edge_mode,
            p=args.mask_rate,
            clean_view1=args.clean_view1,
            ppr_on_raw=not args.ppr_on_prefilled,
            ssl_objective=args.ssl_objective,
            walk_len=args.walk_len,
            num_anchors=args.num_anchors,
            anchor_resample=args.anchor_resample,
            freeze_landmarks=args.freeze_landmarks,
            anchor_local=args.anchor_local,
            anchor_fixed=args.anchor_fixed,
            anchor_local_hops=args.anchor_local_hops,
            w_edge=args.w_edge,
            w_cls=args.w_cls,
            w_con=args.w_con,
            w_recon=args.w_recon,
            w_hist=args.w_hist,
            w_path=args.w_path,
            w_triplet=args.w_triplet,
            w_anchor=args.w_anchor,
            w_stats=args.w_stats,
            w_centroid=args.w_centroid,
            log_path=log_path,
            eval_mode=args.eval_mode,
            hist_include_self=args.hist_include_self,
            hist_scope=args.hist_scope,
            path_view=args.path_view,
            lr_schedule=args.lr_schedule,
            missing_indicator=args.missing_indicator,
            node_emb=args.node_emb,
            node_emb_wd=args.node_emb_wd,
            node_emb_scope=args.node_emb_scope,
            node_emb_drop=args.node_emb_drop,
            label_input=args.label_input,
            label_shown=args.label_shown,
            clusters_per_step=args.clusters_per_step,
            ppr_alpha=args.ppr_alpha,
            sim_hide=args.sim_hide,
            sim_k=args.sim_k,
            alt_impute_kind=args.alt_impute_kind,
            stoch_keep=args.stoch_keep,
            con_nodes=args.con_nodes,
            sim_hide_mode=args.sim_hide_mode,
            sim_hide_graph=args.sim_hide_graph,
            sim_hide_max=args.sim_hide_max,
            path_neg=args.path_neg,
            triplet_neg=args.triplet_neg,
            edge_neg=args.edge_neg,
            edge_ssl_rate=args.edge_ssl_rate,
            w_edge_ssl=args.w_edge_ssl,
            ssl_input=args.ssl_input,
            weights_path=weights_path,
            infer=infer,
        )

    elif args.model == 'MATE':
        val_f1, test_f1, test_acc = train_MATE_ogbn(
            graph, features, labels,
            observable_id, masked_id, vali_id, test_id,
            num_classes=num_classes,
            train_id=train_id,
            device=device,
            hidden=args.hidden,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            patience=args.patience,
            num_parts=args.num_parts,
            log_path=log_path,
            eval_mode=args.eval_mode,
            lr_schedule=args.lr_schedule,
            weights_path=weights_path,
            p=args.mate_edge_p,
            load_weights=args.mate_load_weights,
            new_node_init=args.mate_new_init,
            infer=infer,
        )

    elif args.model == 'KNN':
        imputed = train_KNN(
            adj, features, observable_id, masked_id, device,
            K=args.K, max_hops=args.max_hops,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score

        print('  Training linear classifier on imputed features...')
        X_train = imputed[train_id].cpu().numpy()
        y_train = labels[train_id].cpu().numpy()
        X_val = imputed[vali_id].cpu().numpy()
        y_val = labels[vali_id].cpu().numpy()
        X_test = imputed[test_id].cpu().numpy()
        y_test = labels[test_id].cpu().numpy()

        from sklearn.metrics import accuracy_score
        clf = LogisticRegression(max_iter=1000, C=1.0, solver='saga', n_jobs=-1)
        clf.fit(X_train, y_train)
        test_pred = clf.predict(X_test)
        val_f1 = f1_score(y_val, clf.predict(X_val), average='macro')
        test_f1 = f1_score(y_test, test_pred, average='macro')
        test_acc = accuracy_score(y_test, test_pred)

        # Non-parametric: save the fitted downstream classifier as "weights"
        import pickle
        with open(weights_path, 'wb') as wf:
            pickle.dump(clf, wf)

    elapsed = time.time() - start
    peak_mem_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if args.cuda else 0.0

    print('\n' + '=' * 70)
    print(f'  Val  Macro-F1: {val_f1:.4f}')
    print(f'  Test Macro-F1: {test_f1:.4f}')
    print(f'  Test Accuracy: {test_acc:.4f}')
    print(f'  Time: {elapsed:.1f}s')
    print(f'  Peak GPU mem: {peak_mem_gb:.2f} GB')
    print('=' * 70)

    results = {
        'model': args.model,
        'dataset': args.dataset,
        'missingness': args.missingness,
        'miss_rate': args.miss_rate,
        'seed': args.seed,
        'split': args.split,
        'val_f1_macro': val_f1,
        'test_f1_macro': test_f1,
        'test_accuracy': test_acc,
        'train_time_s': round(elapsed, 1),
        'peak_gpu_mem_gb': round(peak_mem_gb, 2),
    }
    with open(os.path.join(run_dir, 'final_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n  Results saved to: {run_dir}')


if __name__ == '__main__':
    main()
