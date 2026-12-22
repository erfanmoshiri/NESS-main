# NESS: Robust Graph Learning under Severe Missingness

Code for *NESS: Robust Graph Learning under Severe Missingness, and an Analysis of Self-Supervised and Auxiliary Objectives*.

NESS is a graph neural network for node classification when entire node feature vectors are missing. The code for the first submitted version is kept under the tag `v1-submission`.

## Model

1. **Prefill.** Missing feature rows are filled by rescaled personalized PageRank (α = 0.15, 40 iterations), with a missingness indicator.
2. **Views.** View 1 is the prefilled graph. View 2 fills the missing rows by feature propagation with random-walk normalization. Both views use the full graph.
3. **Encoder.** A shared 3-layer GraphSAGE encoder (hidden 128) encodes both views, and the two representations are averaged for classification.
4. **Objectives.** Classification (on all training nodes, with or without features), an InfoNCE contrastive term between the views, and the auxiliary objectives: neighbor label-histogram (hist) and multi-hop reachability (path).
5. **NESS-TC.** The transductive variant adds a learnable vector to each feature-missing node outside the training set.

The defaults of `main_benchmark_ogbn.py` are the final NESS configuration.

## Installation

```bash
pip install -r requirements.txt
```

## Data

- **ogbn-arxiv** is downloaded automatically to `data/ogbn_arxiv/` by the OGB package.
- **Cora and CiteSeer** use the Planetoid files (`ind.<name>.*`) in `data/cora/` and `data/citeseer/`, from https://github.com/kimiyoung/planetoid.
- **AMAC and AMAP** use `amazon_electronics_computers.npz` and `amazon_electronics_photo.npz` in `data/amac/` and `data/amap/`, from https://github.com/shchur/gnn-benchmark.

## Usage

Run from `ogbn_benchmarks/`:

```bash
cd ogbn_benchmarks

# NESS, main protocol
python main_benchmark_ogbn.py --model NESS --dataset ogbn-arxiv --miss_rate 0.8 \
    --split decoupled --num_parts 20

# NESS-TC (transductive variant)
python main_benchmark_ogbn.py --model NESS --dataset ogbn-arxiv --miss_rate 0.8 \
    --split decoupled --num_parts 20 \
    --node_emb --node_emb_scope nontrain --node_emb_drop 0.5
```

- `--model`: `NESS`, `FP`, `PaGCN`, `MATE`, `SVGA`, `D2PT`, `GraphSAGE`, `NeighAggre`, `KNN`
- `--dataset`: `ogbn-arxiv`, `cora`, `citeseer`, `amac`, `amap`
- `--miss_rate`: fraction of nodes whose entire feature vector is removed
- `--split`: evaluation protocol
  - `decoupled`: main protocol. Labels are split independently of the feature mask; training uses all training nodes; model selection and evaluation use the feature-missing validation and test nodes.
  - `coupled`: cold-start protocol. Only feature-observed nodes are labelled for training.
  - `inductive`: ogbn-arxiv only. Test papers and their edges are removed during training and added at inference.
- `--seed`: random seed (default 72)

Results are written to `results_decoupled/` (`decoupled`, `inductive`) or `results/` (`coupled`).

### Baseline settings

All learnable methods share 1000 epochs, early stopping with a patience of 200 epochs (`--patience 40`, validation every 5 epochs), Adam with a cosine schedule, and the per-dataset learning rate. On ogbn-arxiv, the paper uses:

| Model | Extra flags |
|---|---|
| FP, GraphSAGE, PaGCN, SVGA | `--weight_decay 5e-5` |
| MATE | `--weight_decay 5e-5 --mate_edge_p 0.7 --dropout 0.3` |
| D2PT | none (published settings) |

### SVGA

SVGA's licence permits use for research evaluation only, so its code is not included. To run `--model SVGA`, copy `src/models/` from https://github.com/snudatalab/SVGA (commit `190468027aada6cf497993c5bd8aaeb6208931f4`) to `ogbn_benchmarks/third_party/svga_models/`.

### D²PT

`ogbn_benchmarks/third_party/d2pt/` contains the official D²PT model code (https://github.com/yixinliu233/D2PT, commit `fc2fe2c53fa8bce9f8d5767b2cc2989e2b7fab6f`), unmodified, under its MIT licence.

## Analysis

- `analyze_objectives.py`: class relevance of each objective's target, compared with its downstream lift (Figure 4).
- `analyze_views.py`: quality and class signal of the prefills and second views across missing rates.

## License

Apache 2.0 (see `LICENSE`). Third-party code keeps its own licence.
