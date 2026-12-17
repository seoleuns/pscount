# Particle Counting with Cluster Analysis for Fluorescence Microscopic Images

Counts fluorescent particles in TIF images using the PSCOUNT model, and classifies them by cluster size (singles, doublets, triplets, ...).

## Features

- Particle counting with a pretrained or custom Cellpose model
- Cluster-size statistics: groups touching particles by center-to-center distance
  (linking distance auto-estimated from particle size, or set manually)
- Per-image and aggregate statistics saved to CSV
- Visualization with contours color-coded by cluster size:
  green = single, yellow = doublet, orange = triplet, red = 4+
- Cellpose probability map output
- Evaluation against ground truth (labeled filenames or CSV) with MAE

## Requirements

```
cellpose
numpy
scipy
opencv-python
tifffile
matplotlib
pandas
```

GPU (CUDA-enabled PyTorch) is recommended; the code falls back to CPU, which is much slower.

## Usage

Prediction only:

```bash
python pipeline_fluo.py --model path/to/model --input ./images --output ./results
```


Options:

| Option | Description |
|---|---|
| `--model` | Path to a trained PSCount model version 1.0, "polystyrend_model_1" in our predict_fluo.sh |
| `--input` | Directory of input `.tif` images |
| `--output` | Output directory (default `./results`) |
| `--test-labeled` | Labeled directory for ground-truth evaluation |
| `--no-images` | Skip saving visualization images |

Evaluation with a CSV ground truth (`filename,count`) is available via the
`evaluate_with_csv()` function.

## Output

`evaluation_results.csv`, one row per image:

| Column | Description |
|---|---|
| `count` / `pred` | Predicted particle count |
| `n_clusters` | Number of clusters (singles included) |
| `cluster_1` ... `cluster_4` | Number of clusters of each size |
| `cluster_5plus` | Number of clusters with 5+ particles |
| `n_clustered` | Number of clusters with >= 2 particles |
| `clustered_particles` | Particles belonging to such clusters |
| `clustered_fraction` | Fraction of all particles that are clustered |

Also saved per image: `*_result.png` (contour visualization) and
`*_prob_map.png` (Cellpose probability map). An aggregate summary over all
images is printed at the end of each run.

## Cluster definition

Two particles belong to the same cluster if their centroids are closer than
`link_dist = link_factor x median particle diameter` (default `link_factor = 1.3`).
Clusters are the connected components of this relation. Adjust `link_factor`
(e.g. 1.2) in `analyze_clusters()` if nearby but non-touching particles get merged.
