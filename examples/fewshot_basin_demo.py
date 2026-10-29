"""Controlled few-label experiments; synthetic results are not a real-data benchmark."""

from __future__ import annotations

import numpy as np
import topapprox as ta

SEED = 20261030
LEVELS = np.linspace(.15, .85, 15)
BANDWIDTH = .04
SYNTHETIC_METHODS = (
    "Raw + linear", "Raw + RBF", "Registered raw + RBF",
    "Histogram + linear", "PD + linear", "Pooled hierarchy + linear",
)
COLORS = {
    "Raw + linear": "#626973", "Raw + RBF": "#bd842e",
    "Registered raw + RBF": "#738345", "Histogram + linear": "#969696",
    "PD + linear": "#a35078", "Pooled hierarchy + linear": "#275d8a",
    "Spatial anchors + linear": "#275d8a", "Spatial soft area + linear": "#a35078",
}


def make_pair(rng, size=32, *, bent=False):
    """Same levels, histogram, finite H0 diagram and nuisance transform; different merges."""
    birth = rng.uniform(.08, .12)
    saddles = np.array([.3, .5, .7]) + rng.uniform(-.025, .025, 3)
    if bent:
        choices = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
        bends = choices[int(rng.integers(len(choices)))]
    else:
        bends = (0, 0)
    directions = ((0, 1), (1, 0), (0, -1), (-1, 0))
    heading = 0
    centers = [np.array([0, 0]), np.array([0, 6])]
    for bend in bends:
        heading = (heading+bend) % 4
        centers.append(centers[-1]+6*np.array(directions[heading]))
    centers = np.array(centers)
    centers += 1-centers.min(axis=0)
    patches = []
    for order in ((0, 2, 1), (0, 1, 2)):
        patch = np.ones(centers.max(axis=0)+2)
        for row, col in centers:
            patch[row-1:row+2, col-1:col+2] = birth
        for a, b, saddle in zip(centers[:-1], centers[1:], saddles[list(order)]):
            direction = (b-a)//6
            for step in (2, 3, 4):
                patch[tuple(a+step*direction)] = saddle
        patches.append(patch)
    turns, reflect = int(rng.integers(4)), bool(rng.integers(2))
    patches = [np.rot90(np.fliplr(p) if reflect else p, turns) for p in patches]
    height, width = patches[0].shape
    row = int(rng.integers(2, size-height-1))
    col = int(rng.integers(2, size-width-1))
    images = np.ones((2, size, size))
    for image, patch in zip(images, patches):
        image[row:row+height, col:col+width] = patch
    return images, {
        "birth": float(birth), "saddles": saddles.tolist(),
        "bends": list(bends),
        "quarter_turns": turns, "reflection": reflect, "row": row, "column": col,
    }


def register_raw(image):
    """Label-blind, task-specific alignment using the known bright background.

    It uses pixels only, not generating coordinates or class labels. This is a
    strong nuisance-aware control, and is not a general image-registration tool.
    """
    rows, cols = np.where(image < .9)
    patch = image[rows.min():rows.max()+1, cols.min():cols.max()+1]
    # Center in a common frame, then canonicalize all eight square symmetries.
    frame = np.ones((21, 21))
    row, col = (21-np.array(patch.shape))//2
    frame[row:row+patch.shape[0], col:col+patch.shape[1]] = patch
    candidates = [np.rot90(view, k) for view in (frame, np.fliplr(frame)) for k in range(4)]
    return min(candidates, key=lambda p: tuple(p.ravel()))


def finite_diagram(image):
    diagram = ta.ImageFilter(image).diagram()[:, :2]
    diagram = diagram[np.isfinite(diagram).all(axis=1)]
    return diagram[np.lexsort((diagram[:, 1], diagram[:, 0]))]


def make_synthetic(train_groups=64, test_groups=128, seed=SEED, *, bent=False):
    rng = np.random.default_rng(seed)
    images, metadata = [], []
    for _ in range(train_groups+test_groups):
        pair, meta = make_pair(rng, bent=bent)
        images.extend(pair)
        metadata.append(meta)
    images = np.asarray(images)
    labels = np.tile([0, 1], len(metadata))
    group_ids = np.repeat(np.arange(len(metadata)), 2)
    features = {name: [] for name in SYNTHETIC_METHODS}
    for image in images:
        features[SYNTHETIC_METHODS[0]].append(image.ravel())
        features[SYNTHETIC_METHODS[1]].append(image.ravel())
        features[SYNTHETIC_METHODS[2]].append(register_raw(image).ravel())
        features[SYNTHETIC_METHODS[3]].append(np.histogram(image, bins=32, range=(0, 1))[0])
        features[SYNTHETIC_METHODS[4]].append(finite_diagram(image).ravel())
        features[SYNTHETIC_METHODS[5]].append(
            ta.ImageFilter(image).pooled_component_profiles(LEVELS, BANDWIDTH))
    features = {name: np.asarray(values) for name, values in features.items()}
    # Stronger than matching a coarse histogram: the entire sorted pixel list agrees.
    np.testing.assert_array_equal(np.sort(images[::2].reshape(-1, images.shape[1]**2)),
                                  np.sort(images[1::2].reshape(-1, images.shape[1]**2)))
    np.testing.assert_array_equal(features["PD + linear"][::2], features["PD + linear"][1::2])
    assert features["PD + linear"].shape[1] == 6  # Three positive-persistence pairs.
    train = np.flatnonzero(group_ids < train_groups)
    test = np.flatnonzero(group_ids >= train_groups)
    assert not np.intersect1d(group_ids[train], group_ids[test]).size
    return {"images": images, "labels": labels, "groups": group_ids, "metadata": metadata,
            "train": train, "test": test, "features": features,
            "train_groups": train_groups, "test_groups": test_groups, "bent": bent}


def fit_predict(name, x, labels, train, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    center, scale = x[train].mean(axis=0), x[train].std(axis=0)
    scale[scale < 1e-9] = 1
    model = (SVC(C=1, kernel="rbf", gamma="scale") if "RBF" in name else
             LogisticRegression(C=1, max_iter=2000, random_state=0))
    model.fit((x[train]-center)/scale, labels[train])
    return model.predict((x[test]-center)/scale)


def summarize(records):
    summary = []
    for name in dict.fromkeys(r["method"] for r in records):
        for shot in sorted({r["shots_per_class"] for r in records}):
            rows = [r for r in records if r["method"] == name and r["shots_per_class"] == shot]
            values = np.array([r["accuracy"] for r in rows])
            summary.append({"method": name, "shots_per_class": shot,
                            "mean": float(values.mean()), "std": float(values.std(ddof=1)),
                            "q10": float(np.quantile(values, .1)),
                            "q90": float(np.quantile(values, .9)), "repeats": len(rows)})
    return summary


def synthetic_learning_curve(data, shots=(1, 2, 4, 8, 16, 32), repeats=20, seed=SEED+1):
    """Nested paired training subsets; groups are disjoint from the fixed test set."""
    rng, records, selections = np.random.default_rng(seed), [], []
    for repeat in range(repeats):
        order = rng.permutation(data["train_groups"])
        for shot in shots:
            train = (2*order[:shot, None] + [0, 1]).ravel()
            selections.append({"repeat": repeat, "shots_per_class": shot, "indices": train.tolist()})
            for name, x in data["features"].items():
                pred = fit_predict(name, x, data["labels"], train, data["test"])
                correct = pred == data["labels"][data["test"]]
                records.append({"method": name, "repeat": repeat, "shots_per_class": shot,
                                "accuracy": float(correct.mean()), "correct": int(correct.sum()),
                                "total": len(pred), "prediction": pred.tolist()})
    for row in records:
        if row["method"] in ("Histogram + linear", "PD + linear"):
            assert row["accuracy"] == .5
    return {"records": records, "summary": summarize(records), "selections": selections}


def digit_learning_curve(shots=(1, 2, 4, 8, 16, 32, 60), repeats=20, seed=SEED+2):
    """Reuse the previously disclosed digits split; this is exploratory test-set reuse."""
    from sklearn.datasets import load_digits
    from examples.stable_basin_demo import digit_features, METHODS

    source = load_digits()
    original, train, test = [], [], []
    rng = np.random.default_rng(20261007)
    for label in (0, 6, 8, 9):
        selected = rng.permutation(np.flatnonzero(source.target == label))[:90]
        offset = len(original)
        original.extend(selected)
        train.extend(range(offset, offset+60))
        test.extend(range(offset+60, offset+90))
    original, train, test = map(np.asarray, (original, train, test))
    images, labels = 1-source.images[original]/16, source.target[original]
    existing = digit_features(images)
    features = {
        "Raw + linear": existing[METHODS[0]], "Raw + RBF": existing[METHODS[0]],
        "Spatial anchors + linear": existing[METHODS[2]],
        "Spatial soft area + linear": existing[METHODS[3]],
        "Pooled hierarchy + linear": np.array([
            np.concatenate([ta.ImageFilter(image, dual=dual).pooled_component_profiles(
                LEVELS * (-1 if dual else 1), BANDWIDTH) for dual in (False, True)])
            for image in images]),
    }
    rng, records, selections = np.random.default_rng(seed), [], []
    for repeat in range(repeats):
        orders = [rng.permutation(train[labels[train] == label]) for label in (0, 6, 8, 9)]
        for shot in shots:
            chosen = np.concatenate([order[:shot] for order in orders])
            selections.append({"repeat": repeat, "shots_per_class": shot, "indices": chosen.tolist()})
            for name, x in features.items():
                pred = fit_predict(name, x, labels, chosen, test)
                correct = pred == labels[test]
                records.append({"method": name, "repeat": repeat, "shots_per_class": shot,
                                "accuracy": float(correct.mean()), "correct": int(correct.sum()),
                                "total": len(test), "prediction": pred.tolist()})
    return {"images": images, "labels": labels, "original_indices": original,
            "train": train, "test": test, "records": records, "summary": summarize(records),
            "selections": selections, "source_description": source.DESCR}


def plot_examples(data):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5), layout="constrained")
    for row in range(2):
        for col, group in enumerate((0, 1, 2, 3)):
            ax = axes[row, col]
            ax.imshow(data["images"][2*group+row], cmap="cividis", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Paired specimen {group+1}")
            if col == 0:
                ax.set_ylabel(("Balanced: 2 + 2", "Chain: 3 + 1")[row])
    fig.suptitle("Synthetic inputs: shared nuisance parameters within each column", fontsize=13)
    return fig


def plot_components(data, group=0):
    import matplotlib.pyplot as plt
    from scipy.ndimage import label

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), layout="constrained")
    for row in range(2):
        image = data["images"][2*group+row]
        components, count = label(image <= .6)
        sizes = np.bincount(components.ravel())
        assert count == 2
        np.testing.assert_array_equal(np.sort(sizes[1:]), [21, 21] if row == 0 else [9, 33])
        mass_map = sizes[components].astype(float)
        mass_map[components == 0] = np.nan
        soft = ta.ImageFilter(image).soft_component_profiles([.6], BANDWIDTH)[..., 0]
        np.testing.assert_allclose(soft.mean(), ta.ImageFilter(image).pooled_component_profiles(
            [.6], BANDWIDTH)[0])
        axes[row, 0].imshow(image, cmap="cividis", vmin=0, vmax=1)
        im_mass = axes[row, 1].imshow(mass_map, cmap="cividis", vmin=0, vmax=36)
        im_soft = axes[row, 2].imshow(soft, cmap="cividis", vmin=0, vmax=.04)
        for component in (1, 2):
            y, x = np.array(np.where(components == component)).mean(axis=1)
            axes[row, 1].annotate(
                str(sizes[component]), (x, y), xytext=(x+4, y),
                ha="center", va="center", color="black", weight="bold", fontsize=11,
                arrowprops={"arrowstyle": "-", "color": "#626973", "linewidth": .8},
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9},
            )
        axes[row, 0].set_ylabel(("Balanced", "Chain")[row])
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], ("Input image", "Components at t = 0.60", "Soft area at t = 0.60")):
        ax.set_title(title)
    fig.colorbar(im_mass, ax=list(axes[:, 1]), shrink=.65, label="Component size (pixels)")
    fig.colorbar(im_soft, ax=list(axes[:, 2]), shrink=.65, label="Connected-area fraction")
    fig.suptitle("Spatial maps explain the global descriptor; identical histograms and finite H0 diagrams",
                 fontsize=12)
    return fig


def _draw_learning(ax, result, names, chance):
    markers = ("o", "s", "^", "D", "v")
    for name, marker in zip(names, markers):
        rows = [r for r in result["summary"] if r["method"] == name]
        shots = [r["shots_per_class"] for r in rows]
        ax.plot(shots, [100*r["mean"] for r in rows], marker=marker, color=COLORS[name],
                label=name, linewidth=1.7, markersize=5)
        ax.fill_between(shots, [100*r["q10"] for r in rows], [100*r["q90"] for r in rows],
                        color=COLORS[name], alpha=.12)
    ax.axhline(100*chance, color="#969696", linestyle="--", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set(xticks=shots, xticklabels=shots, ylim=(0, 104),
           xlabel="Labeled training images per class", ylabel="Test accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)


def plot_synthetic_learning(straight, bent):
    import matplotlib.pyplot as plt
    names = ("Raw + linear", "Raw + RBF", "Registered raw + RBF", "Pooled hierarchy + linear")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, result, title in zip(axes, (straight, bent), ("Straight placement", "Bent placement")):
        _draw_learning(ax, result, names, .5)
        ax.set_title(title)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[1].text(.98, .07, "Histogram and PD: exactly 50%", transform=axes[1].transAxes,
                 ha="right", fontsize=9, color="#626973")
    fig.suptitle("256 fixed test images per task; 20 training draws; bands = 10th–90th percentiles",
                 fontsize=12)
    return fig


def plot_digit_learning(result):
    import matplotlib.pyplot as plt
    names = ("Raw + linear", "Raw + RBF", "Spatial anchors + linear",
             "Spatial soft area + linear", "Pooled hierarchy + linear")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    # Pooling and spatial anchors use different marks as well as colors.
    _draw_learning(ax, result, names, .25)
    ax.legend(frameon=True, facecolor="white", edgecolor="white", framealpha=1,
              fontsize=9, loc="lower right")
    ax.set_title("Digits 0, 6, 8, 9: fewer labels alone do not establish a hierarchy advantage", fontsize=12)
    fig.suptitle("120 fixed test images; 20 training draws; bands = 10th–90th percentiles", fontsize=11)
    return fig
