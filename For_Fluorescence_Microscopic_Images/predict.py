"""
Predict and visualize particle counts using trained model.
+ Added routine for cluster size statistics (singles, doublets, triplets, ...)
"""
import numpy as np
import tifffile
import cv2
from pathlib import Path
import argparse
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter


# ===================== Cluster analysis routine (added) =====================

def analyze_clusters(masks, link_dist=None, link_factor=1.3):
    """
    Aggregate cluster-size statistics from a Cellpose instance mask.

    Args:
        masks      : Cellpose label mask (0 = background, 1..N = particles)
        link_dist  : Maximum center-to-center distance (px) to consider two
                     particles part of the same cluster. If None, the particle
                     diameter is estimated from mask areas and
                     link_dist = link_factor * median_diameter is used.
        link_factor: Multiplier applied to the estimated diameter when
                     link_dist is auto-set (1.2-1.4 recommended for touching
                     particles).

    Returns:
        dict:
          n_particles   : number of particles
          n_clusters    : number of clusters (including single particles)
          size_counts   : {cluster size: count}, e.g. {1: 10, 2: 3, 3: 1}
          link_dist     : linking distance actually used
          particle_cluster_size : cluster size for each particle
                                  (ordered by label 1..N)
    """
    from scipy.spatial import cKDTree

    n = int(masks.max())
    if n == 0:
        return {'n_particles': 0, 'n_clusters': 0, 'size_counts': {},
                'link_dist': link_dist, 'particle_cluster_size': np.array([], int)}

    # Centroid and area of each particle (vectorized; one pass over the mask)
    ys, xs = np.nonzero(masks)
    lbl = masks[ys, xs]
    areas = np.bincount(lbl, minlength=n + 1)[1:].astype(float)
    sum_x = np.bincount(lbl, weights=xs, minlength=n + 1)[1:]
    sum_y = np.bincount(lbl, weights=ys, minlength=n + 1)[1:]
    valid = areas > 0
    centers = np.zeros((n, 2))
    centers[valid, 0] = sum_x[valid] / areas[valid]
    centers[valid, 1] = sum_y[valid] / areas[valid]

    # Estimate particle diameter -> auto-set linking distance
    if link_dist is None:
        median_d = 2.0 * np.sqrt(np.median(areas) / np.pi)
        link_dist = link_factor * median_d

    # Distance-based connected components (Union-Find)
    tree = cKDTree(centers)
    pairs = tree.query_pairs(r=link_dist, output_type='ndarray')
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)

    cluster_sizes = Counter(labels)                    # cluster id -> size
    size_counts = dict(sorted(Counter(cluster_sizes.values()).items()))
    particle_cluster_size = np.array([cluster_sizes[l] for l in labels])

    return {
        'n_particles': n,
        'n_clusters': len(cluster_sizes),
        'size_counts': size_counts,
        'link_dist': float(link_dist),
        'particle_cluster_size': particle_cluster_size,
    }


def cluster_stats_to_row(stats, max_size=5):
    """Flatten size_counts into a dict for CSV output.
    Sizes >= max_size are merged into 'cluster_{max_size}plus'.
    Also adds:
      n_clustered        : number of clusters with >= 2 particles
      clustered_particles: number of particles belonging to such clusters
      clustered_fraction : fraction of all particles that are clustered
    """
    row = {'n_clusters': stats['n_clusters']}
    for k in range(1, max_size):
        row[f'cluster_{k}'] = stats['size_counts'].get(k, 0)
    row[f'cluster_{max_size}plus'] = sum(
        v for k, v in stats['size_counts'].items() if k >= max_size)

    n_clustered = stats['n_clusters'] - stats['size_counts'].get(1, 0)
    clustered_particles = sum(
        k * v for k, v in stats['size_counts'].items() if k >= 2)
    row['n_clustered'] = n_clustered
    row['clustered_particles'] = clustered_particles
    row['clustered_fraction'] = (
        round(clustered_particles / stats['n_particles'], 4)
        if stats['n_particles'] else 0.0)
    return row


def cluster_color(size):
    """Contour color by cluster size (BGR):
    single = green, doublet = yellow, triplet = orange, 4+ = red."""
    if size == 1:
        return (0, 255, 0)
    elif size == 2:
        return (0, 255, 255)
    elif size == 3:
        return (0, 165, 255)
    else:
        return (0, 0, 255)

# ============================================================================


def predict_and_visualize(model_path, image_dir, output_dir, save_images=True):
    """
    Predict particle counts and optionally save visualizations.
    """
    from cellpose import models
    import pandas as pd

    if save_images:
        os.makedirs(output_dir, exist_ok=True)

    print("Loading model...")
    if model_path == "default":
        model = models.CellposeModel(gpu=True)
    else:
        model = models.CellposeModel(gpu=True, pretrained_model=model_path)

    image_dir = Path(image_dir)
    tif_files = sorted(image_dir.glob("*.tif"))

    if not tif_files:
        print(f"No TIF files found in {image_dir}")
        return []

    results = []

    for tif_file in tif_files:
        img = tifffile.imread(str(tif_file))
        img[img < 5] = 0
        _mask = img > 0
        if _mask.any():
            img[_mask] = np.clip(img[_mask] * 3, 0, 255).astype(np.uint8)
        if len(img.shape) == 3:
            img_input = img[:, :, 1]
        else:
            img_input = img

        masks, flows, _ = model.eval(
            img_input.astype(np.float32) / 255.0,
            cellprob_threshold=-4, flow_threshold=1.5, normalize=False)
        pred_count = int(masks.max())

        # ---------- Cluster statistics (added) ----------
        cstats = analyze_clusters(masks)
        row = {'filename': tif_file.name, 'count': pred_count}
        row.update(cluster_stats_to_row(cstats))
        results.append(row)

        print(f"{tif_file.name}: {pred_count} particles, "
              f"{cstats['n_clusters']} clusters, "
              f"sizes={cstats['size_counts']}")
        # -------------------------------------------------

        if save_images:
            if img.max() > 255:
                img_vis = (img / img.max() * 255).astype(np.uint8)
            else:
                img_vis = img.astype(np.uint8)

            if len(img_vis.shape) == 2:
                img_vis = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)

            pcs = cstats['particle_cluster_size']
            for i in range(1, pred_count + 1):
                mask_i = (masks == i).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                # Color contours by cluster size (added)
                cv2.drawContours(img_vis, contours, -1,
                                 cluster_color(int(pcs[i - 1])), 1)

                M = cv2.moments(mask_i)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(img_vis, str(i), (cx - 5, cy + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)

            output_path = Path(output_dir) / f"{tif_file.stem}_result.png"
            cv2.imwrite(str(output_path), img_vis)

            # Probability Mapping
            cellprob = flows[2]
            cellprob_normalized = 1 / (1 + np.exp(-cellprob))
            plt.figure()
            plt.imshow(cellprob_normalized, cmap='hot')
            plt.clim(0, 1)
            plt.axis("off")
            plt.tight_layout()
            plt.colorbar()
            output_path = Path(output_dir) / f"{tif_file.stem}_result_prob_map.png"
            plt.savefig(output_path)
            plt.close()

    print(f"\nTotal: {len(results)} images processed")
    if save_images:
        print(f"Visualizations saved to {output_dir}")

    results_df = pd.DataFrame(results)

    # ---------- Overall cluster statistics summary (added) ----------
    cluster_cols = [c for c in results_df.columns if c.startswith('cluster_')]
    totals = results_df[cluster_cols].sum()
    total_clusters = int(results_df['n_clusters'].sum())
    print("\n=== Cluster statistics (all images) ===")
    print(f"Total clusters: {total_clusters}")
    for col in cluster_cols:
        n = int(totals[col])
        frac = n / total_clusters if total_clusters else 0
        print(f"  {col}: {n} ({frac:.1%})")
    pcol = 'count' if 'count' in results_df.columns else 'pred'
    total_particles = int(results_df[pcol].sum())
    total_clustered = int(results_df['n_clustered'].sum())
    total_cp = int(results_df['clustered_particles'].sum())
    cf = total_cp / total_particles if total_particles else 0
    print(f"Clustered (size>=2): {total_clustered} clusters, "
          f"{total_cp}/{total_particles} particles ({cf:.1%})")
    # -----------------------------------------------------------------

    results_df.to_csv(Path(output_dir) / "evaluation_results.csv", index=False)

    return results


def evaluate_with_ground_truth(model_path, image_dir, labeled_dir, output_dir, save_images=True):
    """
    Evaluate predictions against ground-truth counts encoded in labeled
    filenames (e.g. 'image_12count.tif'), with cluster-size statistics.
    """
    import re
    import pandas as pd
    from cellpose import models

    os.makedirs(output_dir, exist_ok=True)

    print("Loading model...")
    if model_path == "default":
        print("Default CellPose model...")
        model = models.CellposeModel(gpu=True)
    else:
        print("Trained model...")
        model = models.CellposeModel(gpu=True, pretrained_model=model_path)

    labeled_files = sorted(Path(labeled_dir).glob("*.tif"))
    results = []

    for labeled_path in labeled_files:
        labeled_stem = labeled_path.stem      # Excluding the extension
        labeled_ext = labeled_path.suffix     # .tif

        match = re.search(r'_(\d+)count$', labeled_stem)
        if not match:
            continue
        true_count = int(match.group(1))

        original_stem = re.sub(r'_\d+count$', '', labeled_stem)
        original_name = original_stem + labeled_ext
        img_path = Path(image_dir) / original_name

        if not img_path.exists():
            continue

        img = tifffile.imread(str(img_path))
        img[img < 5] = 0
        _mask = img > 0
        if _mask.any():
            img[_mask] = np.clip(img[_mask] * 3, 0, 255).astype(np.uint8)
        if len(img.shape) == 3:
            img_input = img[:, :, 1]
        else:
            img_input = img

        masks, flows, _ = model.eval(
            img_input.astype(np.float32) / 255.0,
            cellprob_threshold=-4, flow_threshold=1.5, normalize=False)
        pred_count = int(masks.max())

        error = pred_count - true_count

        # ---------- Cluster statistics (added) ----------
        cstats = analyze_clusters(masks)
        row = {
            'filename': original_name,
            'true': true_count,
            'pred': pred_count,
            'error': error,
        }
        row.update(cluster_stats_to_row(cstats))
        results.append(row)

        print(f"{original_name}: true={true_count}, pred={pred_count}, "
              f"error={error:+d}, clusters={cstats['size_counts']}")
        # -------------------------------------------------

        if save_images:
            if img.max() > 255:
                img_vis = (img / img.max() * 255).astype(np.uint8)
            else:
                img_vis = img.astype(np.uint8)

            if len(img_vis.shape) == 2:
                img_vis = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)

            pcs = cstats['particle_cluster_size']
            for i in range(1, pred_count + 1):
                mask_i = (masks == i).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                # Color contours by cluster size (added)
                cv2.drawContours(img_vis, contours, -1,
                                 cluster_color(int(pcs[i - 1])), 1)

                M = cv2.moments(mask_i)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(img_vis, str(i), (cx - 5, cy + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)

            cv2.imwrite(str(Path(output_dir) / f"{img_path.stem}_result.png"), img_vis)

            # Probability Mapping
            cellprob = flows[2]
            cellprob_normalized = 1 / (1 + np.exp(-cellprob))
            plt.figure()
            plt.imshow(cellprob_normalized, cmap='hot')
            plt.clim(0, 1)
            plt.axis("off")
            plt.colorbar()
            plt.tight_layout()
            plt.savefig(Path(output_dir) / f"{img_path.stem}_prob_map.png")
            plt.close()

    print(f"results : {len(results)}")
    results_df = pd.DataFrame(results)
    mae = results_df['error'].abs().mean()
    mae = round(mae, 1)
    print(f"MAE: {mae:.1f}")

    # ---------- Overall cluster statistics summary (added) ----------
    cluster_cols = [c for c in results_df.columns if c.startswith('cluster_')]
    totals = results_df[cluster_cols].sum()
    total_clusters = int(results_df['n_clusters'].sum())
    print("\n=== Cluster statistics (all images) ===")
    print(f"Total clusters: {total_clusters}")
    for col in cluster_cols:
        n = int(totals[col])
        frac = n / total_clusters if total_clusters else 0
        print(f"  {col}: {n} ({frac:.1%})")
    pcol = 'count' if 'count' in results_df.columns else 'pred'
    total_particles = int(results_df[pcol].sum())
    total_clustered = int(results_df['n_clustered'].sum())
    total_cp = int(results_df['clustered_particles'].sum())
    cf = total_cp / total_particles if total_particles else 0
    print(f"Clustered (size>=2): {total_clustered} clusters, "
          f"{total_cp}/{total_particles} particles ({cf:.1%})")
    # -----------------------------------------------------------------

    results_df.to_csv(Path(output_dir) / "evaluation_results.csv", index=False)

    return results_df


def evaluate_with_csv(model_path, image_dir, csv_path, output_dir, save_images=True):
    """
    Evaluate model with ground truth from CSV file, with cluster-size statistics.

    CSV format: filename,count
    """
    import pandas as pd
    from cellpose import models

    os.makedirs(output_dir, exist_ok=True)

    print("Loading model...")
    if model_path == "default":
        model = models.CellposeModel(gpu=True)
    else:
        model = models.CellposeModel(pretrained_model=model_path, gpu=True)

    df = pd.read_csv(csv_path)
    results = []

    for _, row_csv in df.iterrows():
        filename = row_csv['filename']
        true_count = int(row_csv['count'])

        img_path = Path(image_dir) / filename
        if not img_path.exists():
            print(f"Not found: {img_path}")
            continue

        img = tifffile.imread(str(img_path))
        img[img < 5] = 0
        _mask = img > 0
        if _mask.any():
            img[_mask] = np.clip(img[_mask] * 3, 0, 255).astype(np.uint8)
        if len(img.shape) == 3:
            img_input = img[:, :, 1]
        else:
            img_input = img

        masks, flows, _ = model.eval(
            img_input.astype(np.float32) / 255.0,
            cellprob_threshold=-4, flow_threshold=1.5, normalize=False)
        pred_count = int(masks.max())

        error = pred_count - true_count

        # ---------- Cluster statistics (added) ----------
        cstats = analyze_clusters(masks)
        row = {
            'filename': filename,
            'true': true_count,
            'pred': pred_count,
            'error': error,
        }
        row.update(cluster_stats_to_row(cstats))
        results.append(row)

        print(f"{filename}: true={true_count}, pred={pred_count}, "
              f"error={error:+d}, clusters={cstats['size_counts']}")
        # -------------------------------------------------

        if save_images:
            if img.max() > 255:
                img_vis = (img / img.max() * 255).astype(np.uint8)
            else:
                img_vis = img.astype(np.uint8)

            if len(img_vis.shape) == 2:
                img_vis = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)

            pcs = cstats['particle_cluster_size']
            for i in range(1, pred_count + 1):
                mask_i = (masks == i).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                # Color contours by cluster size (added)
                cv2.drawContours(img_vis, contours, -1,
                                 cluster_color(int(pcs[i - 1])), 1)

                M = cv2.moments(mask_i)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(img_vis, str(i), (cx - 5, cy + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)

            cv2.imwrite(str(Path(output_dir) / f"{img_path.stem}_result.png"), img_vis)

            # Probability Mapping
            cellprob = flows[2]
            cellprob_normalized = 1 / (1 + np.exp(-cellprob))
            plt.figure()
            plt.imshow(cellprob_normalized, cmap='hot')
            plt.colorbar()
            plt.clim(0, 1)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(Path(output_dir) / f"{img_path.stem}_prob_map.png")
            plt.close()

    results_df = pd.DataFrame(results)
    mae = results_df['error'].abs().mean()
    mae = round(mae, 1)
    print(f"MAE: {mae:.1f}")

    # ---------- Overall cluster statistics summary (added) ----------
    cluster_cols = [c for c in results_df.columns if c.startswith('cluster_')]
    totals = results_df[cluster_cols].sum()
    total_clusters = int(results_df['n_clusters'].sum())
    print("\n=== Cluster statistics (all images) ===")
    print(f"Total clusters: {total_clusters}")
    for col in cluster_cols:
        n = int(totals[col])
        frac = n / total_clusters if total_clusters else 0
        print(f"  {col}: {n} ({frac:.1%})")
    pcol = 'count' if 'count' in results_df.columns else 'pred'
    total_particles = int(results_df[pcol].sum())
    total_clustered = int(results_df['n_clustered'].sum())
    total_cp = int(results_df['clustered_particles'].sum())
    cf = total_cp / total_particles if total_particles else 0
    print(f"Clustered (size>=2): {total_clustered} clusters, "
          f"{total_cp}/{total_particles} particles ({cf:.1%})")
    # -----------------------------------------------------------------

    results_df.to_csv(Path(output_dir) / "evaluation_results.csv", index=False)

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict particle counts")
    parser.add_argument("--model", required=True, help="Path to trained model")
    parser.add_argument("--input", required=True, help="Input image directory")
    parser.add_argument("--output", default="./results", help="Output directory")
    parser.add_argument("--test-labeled", default=None, help="Labeled directory for evaluation")
    parser.add_argument("--no-images", action="store_true", help="Skip saving visualizations")
    args = parser.parse_args()

    if args.test_labeled:
        evaluate_with_ground_truth(args.model, args.input, args.test_labeled,
                                   args.output, not args.no_images)
    else:
        predict_and_visualize(args.model, args.input, args.output, not args.no_images)
