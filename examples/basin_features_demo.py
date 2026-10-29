"""Reproducible small-data experiments for the basin-feature notebook.

Synthetic pairs are counterfactual rearrangements with identical H0 PDs and
node attribute multisets. The second experiment uses sklearn's bundled 8x8
digits, with no download. Run from the repository root or import in the notebook.
"""

from __future__ import annotations

import numpy as np

import topapprox as ta

ATTRIBUTES = ("persistence", "area_fraction", "mean", "std")
METHODS = ("PD moments", "Depth/height profiles", "Node moments", "Relations", "Split energy")
COLORS = ("#6b7280", "#8c6d31", "#d98b39", "#245e91", "#76558d")


def context_dataset(n_pairs=80, seed=20261007):
    """Two containers: which one contains nested microstructure?

    Containers have equal areas and persistence, but different surrounding
    intensities (12 and 16). Swapping nested/sibling arrangements preserves
    each container's intensity multiset and all micro-basin attribute multisets.
    It also preserves depth/height histograms with count, area, persistence,
    and area*persistence weights. Geometry/contrast nuisances are paired.
    """
    rng = np.random.default_rng(seed)
    patterns = ([0, 2, 5, 10, 1, 5, 2], [5, 2, 1, 10, 0, 5, 2])
    images, labels, groups, scales = [], [], [], []
    for group in range(n_pairs):
        # One-cell saddle barriers avoid index-dependent partial absorption of
        # thick death-level plateaus. Vary the transverse extent instead.
        height, width = int(rng.integers(3, 8)), 1
        rotation, flip = int(rng.integers(0, 4)), bool(rng.integers(2))
        reverse = rng.integers(2, size=2)
        contrast, offset = rng.uniform(.8, 1.2), rng.uniform(-1, 1)
        left = int(rng.integers(2, 5))
        columns = [left, left + 7*width + 4 + int(rng.integers(3, 6))]
        if rng.integers(2):
            columns.reverse()
        tops = rng.integers(2, 48-height-5, size=2)
        for label in (0, 1):
            image = np.full((48, 48), -1.)
            for context in (0, 1):
                profile = np.array(patterns[0 if context == label else 1], dtype=float)
                profile[profile == 0] = .5 * context
                if reverse[context]:
                    profile = profile[::-1]
                core = np.repeat(np.tile(profile, (height, 1)), width, axis=1)
                block = np.pad(core, 1, constant_values=12 + 4*context)
                block = np.pad(block, 1, constant_values=20 + .5*context)
                row, col = int(tops[context]), columns[context]
                image[row:row+block.shape[0], col:col+block.shape[1]] = block
            image = np.rot90(image, rotation)
            if flip:
                image = np.fliplr(image)
            images.append(contrast * image + offset)
            labels.append(label)
            groups.append(group)
            scales.append(contrast)
    return {
        "images": np.asarray(images), "labels": np.asarray(labels),
        "groups": np.asarray(groups), "scales": np.asarray(scales),
    }


def pd_moments(h):
    """Count plus five summaries of birth/death; root excluded."""
    result = [float(h.n_nodes - 1)]
    for values in (h.birth[1:], h.death[1:]):
        result.extend(
            [values.mean(), values.std(), *np.quantile(values, [0, .5, 1])]
            if values.size else [0.] * 5
        )
    return np.asarray(result)


def depth_height_profiles(h, max_level=8):
    """Counts and the three existing weighting choices; overflow in last bin."""
    weights = (np.ones(h.n_nodes), h.area, h.persistence, h.area*h.persistence)
    blocks = []
    for levels in (h.depth, h.height):
        for weight in weights:
            blocks.append(np.bincount(
                np.minimum(levels[1:], max_level), weights=weight[1:], minlength=max_level+1,
            ))
    return np.concatenate(blocks)


def verify_context_pairs(data, hierarchies):
    """Audit every pair, independently of the classifier's feature aggregation."""
    columns = ("persistence", "area", "mean", "std", "fill_volume")
    max_error = 0.
    for i in range(0, len(hierarchies), 2):
        a, b = hierarchies[i:i+2]
        np.testing.assert_allclose(np.sort(data["images"][i], axis=None),
                                   np.sort(data["images"][i+1], axis=None))
        diagrams = []
        for h in (a, b):
            pairs = np.column_stack((h.birth[1:], h.death[1:]))
            diagrams.append(pairs[np.lexsort(pairs.T[::-1])])
        np.testing.assert_allclose(*diagrams, atol=1e-10)
        rows = []
        for h in (a, b):
            table = h.node_features()
            # Round only for canonical row matching, not classifier fitting.
            array = np.round(np.column_stack([table[c][1:] for c in columns]), 9)
            rows.append(array[np.lexsort(array.T[::-1])])
        np.testing.assert_allclose(*rows, atol=1e-8)
        ha, hb = depth_height_profiles(a), depth_height_profiles(b)
        np.testing.assert_allclose(ha, hb, atol=1e-9)
        max_error = max(max_error, float(np.max(np.abs(ha-hb))))
    return {"verified_pairs": len(hierarchies)//2, "max_weighted_profile_error": max_error}


def fit_classifier(x, y):
    """Fixed logistic model; all scaling is learned from training samples.

    Near-constant columns are not amplified into floating-point label cues.
    No hyperparameter selection uses the test set.
    """
    from sklearn.linear_model import LogisticRegression

    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1.
    classifier = LogisticRegression(C=1., max_iter=2000, random_state=0)
    classifier.fit((x-center)/scale, y)
    return {"classifier": classifier, "center": center, "scale": scale}


def predict(model, x):
    return model["classifier"].predict((x-model["center"])/model["scale"])


def _features(train, test):
    """Fit each vectorizer on training hierarchies only."""
    for name, function in ((METHODS[0], pd_moments), (METHODS[1], depth_height_profiles)):
        yield name, np.stack([function(h) for h in train]), np.stack([function(h) for h in test]), None
    for name, kind in zip(METHODS[2:], ("nodes", "relations", "energy")):
        vectorizer = ta.BasinVectorizer(kind=kind, features=ATTRIBUTES)
        x_train = vectorizer.fit_transform(train)
        yield name, x_train, vectorizer.transform(test), vectorizer


def run_context_experiment(data, seed=20261007, noise_levels=(0., .05, .15, .3)):
    hierarchies = [
        ta.ImageFilter(image).basin_hierarchy(.75*scale)
        for image, scale in zip(data["images"], data["scales"])
    ]
    audit = verify_context_pairs(data, hierarchies)
    group_ids = np.unique(data["groups"])
    test_groups = np.random.default_rng(seed+1).permutation(group_ids)[:max(1, len(group_ids)*3//10)]
    test = np.flatnonzero(np.isin(data["groups"], test_groups))
    train = np.flatnonzero(~np.isin(data["groups"], test_groups))
    assert not set(data["groups"][train]) & set(data["groups"][test])
    train_h, test_h = [hierarchies[i] for i in train], [hierarchies[i] for i in test]
    models, summary = {}, []
    for name, x_train, x_test, vectorizer in _features(train_h, test_h):
        model = fit_classifier(x_train, data["labels"][train])
        model["vectorizer"] = vectorizer
        models[name] = model
        correct = int(np.sum(predict(model, x_test) == data["labels"][test]))
        summary.append({
            "method": name, "dimensions": x_train.shape[1], "correct": correct,
            "test_count": len(test), "accuracy": correct/len(test),
            "train_accuracy": float(np.mean(predict(model, x_train) == data["labels"][train])),
        })
    rng = np.random.default_rng(seed+2)
    base_noise = rng.normal(size=data["images"][test].shape)
    robustness = []
    for sigma in noise_levels:
        # Same noise draw is scaled across amplitudes, with clean training fixed.
        noisy_h = test_h if sigma == 0 else [
            ta.ImageFilter(image + sigma*scale*noise).basin_hierarchy(.75*scale)
            for image, scale, noise in zip(data["images"][test], data["scales"][test], base_noise)
        ]
        for name, model in models.items():
            if model["vectorizer"] is not None:
                x = model["vectorizer"].transform(noisy_h)
            else:
                function = pd_moments if name == METHODS[0] else depth_height_profiles
                x = np.stack([function(h) for h in noisy_h])
            robustness.append({"method": name, "sigma": sigma,
                               "accuracy": float(np.mean(predict(model, x) == data["labels"][test])),
                               "test_count": len(test)})
    return {"hierarchies": hierarchies, "train": train, "test": test, "models": models,
            "summary": summary, "robustness": robustness, "audit": audit}


def run_digits_experiment(seed=20261007, classes=(0, 6, 8, 9), train_per_class=60, test_per_class=30):
    """A small, fixed, stratified subset of sklearn's bundled UCI digits."""
    from sklearn.datasets import load_digits
    from sklearn.metrics import confusion_matrix

    digits = load_digits()
    rng = np.random.default_rng(seed)
    original, train, test = [], [], []
    for label in classes:
        selected = rng.permutation(np.flatnonzero(digits.target == label))[:train_per_class+test_per_class]
        offset = len(original)
        original.extend(selected.tolist())
        train.extend(range(offset, offset+train_per_class))
        test.extend(range(offset+train_per_class, offset+len(selected)))
    train, test, original = np.asarray(train), np.asarray(test), np.asarray(original)
    images, labels = 1-digits.images[original]/16., digits.target[original]
    # Low values represent ink. Dual basins capture the complementary H1 view.
    hierarchies = [[ta.ImageFilter(image, dual=dual).basin_hierarchy(1/16)
                    for image in images] for dual in (False, True)]
    feature_sets = {}
    for dual_h in hierarchies:
        for name, x_train, x_test, vectorizer in _features(
            [dual_h[i] for i in train], [dual_h[i] for i in test]
        ):
            feature_sets.setdefault(name, []).append((x_train, x_test, vectorizer))
    # Preserve location instead of globally pooling the hierarchy. Thresholds
    # are fixed in normalized gray units; no tuning on held-out digits.
    profiles = np.concatenate([
        np.stack([h.path_features((1/16, .25, .5),
                                 features=("mean", "persistence", "area_fraction")).ravel()
                  for h in dual_h])
        for dual_h in hierarchies
    ], axis=1)
    feature_sets["Spatial basin profiles"] = [(profiles[train], profiles[test], None)]
    summary, models, predictions = [], {}, {}
    feature_sets["Raw pixels"] = [(images[train].reshape(len(train), -1),
                                   images[test].reshape(len(test), -1), None)]
    for name, blocks in feature_sets.items():
        x_train = np.concatenate([block[0] for block in blocks], axis=1)
        x_test = np.concatenate([block[1] for block in blocks], axis=1)
        model = fit_classifier(x_train, labels[train])
        models[name] = model
        prediction = predict(model, x_test)
        predictions[name] = prediction
        correct = int(np.sum(prediction == labels[test]))
        summary.append({
            "method": name, "dimensions": x_train.shape[1], "correct": correct,
            "test_count": len(test), "accuracy": correct/len(test),
            "train_accuracy": float(np.mean(predict(model, x_train) == labels[train])),
            "confusion": confusion_matrix(labels[test], prediction, labels=classes).tolist(),
        })
    return {"images": images, "labels": labels, "original_indices": original,
            "train": train, "test": test, "classes": classes, "hierarchies": hierarchies,
            "summary": summary, "models": models, "predictions": predictions,
            "description": digits.DESCR}


def plot_tree(ax, h):
    """Tiny ordered-for-display tree; ordering is never used as a feature."""
    position, leaf = {}, 0
    for v in range(h.n_nodes-1, -1, -1):
        children = h.children(v)
        if children.size:
            position[v] = np.mean([position[int(c)] for c in children])
        else:
            position[v] = leaf
            leaf += 1
    for v in range(1, h.n_nodes):
        p = int(h.parent[v])
        ax.plot([position[p], position[v]], [-h.depth[p], -h.depth[v]], color="#b4bdc8", zorder=1)
    mean = h.node_features()["mean"]
    ax.scatter([position[v] for v in range(h.n_nodes)], -h.depth, c=mean,
               cmap="viridis", s=360, edgecolor="white", zorder=2)
    for v in range(h.n_nodes):
        label = "root" if v == 0 else f"{v}: p={h.persistence[v]:.1f}\nmean={mean[v]:.1f}"
        ax.annotate(label, (position[v], -h.depth[v]), xytext=(0, 14), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_ylim(-max(h.depth)-.35, .8)
    ax.set_xlim(-.6, max(position.values())+.6)
    ax.set_axis_off()


def plot_context_pair(data, result, group=0):
    import matplotlib.pyplot as plt

    indices = np.flatnonzero(data["groups"] == group)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    lo, hi = data["images"][indices].min(), data["images"][indices].max()
    for row, i in enumerate(indices):
        h = result["hierarchies"][i]
        axes[row, 0].imshow(data["images"][i], cmap="gray", vmin=lo, vmax=hi)
        axes[row, 0].set_title(f"Class {data['labels'][i]}: nested in context {data['labels'][i]}")
        depth = axes[row, 1].imshow(h.project(h.depth), cmap="cividis", vmin=0, vmax=3)
        axes[row, 1].set_title("Basin depth on original pixels")
        for ax in axes[row, :2]:
            ax.set_axis_off()
        plot_tree(axes[row, 2], h)
        axes[row, 2].set_title("Hierarchy (p = persistence)")
    fig.colorbar(depth, ax=axes[:, 1], shrink=.65, ticks=range(4), label="Depth")
    fig.suptitle("Same H0 diagram, basin attributes and weighted depth/height profiles", fontsize=14)
    return fig


def plot_context_scores(result):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    rows = result["summary"]
    axes[0].barh([r["method"] for r in rows], [100*r["accuracy"] for r in rows], color=COLORS)
    for i, row in enumerate(rows):
        axes[0].text(max(2,100*row["accuracy"]-2), i, f"{row['correct']}/{row['test_count']}",
                     va="center", ha="right", color="white", fontsize=10)
    axes[0].invert_yaxis()
    axes[0].set(xlim=(0, 105), xlabel="Test accuracy (%)", title="Clean held-out nuisance groups")
    for name, color, marker in zip(METHODS, COLORS, ("o", "s", "^", "D", "v")):
        values = [r for r in result["robustness"] if r["method"] == name]
        axes[1].plot([r["sigma"] for r in values], [100*r["accuracy"] for r in values],
                     marker=marker, color=color, label=name, linewidth=1.8)
    axes[1].set(ylim=(0, 105), xlabel="Noise std in base intensity units (range = 21.5)",
                ylabel="Test accuracy (%)", title="Train clean; test with additive Gaussian noise")
    axes[1].legend(fontsize=9, loc="lower left")
    axes[1].grid(axis="y", alpha=.2)
    return fig


def plot_contributions(data, result):
    import matplotlib.pyplot as plt

    candidates = result["test"][data["labels"][result["test"]] == 1]
    i = int(candidates[0])
    h, model = result["hierarchies"][i], result["models"]["Relations"]
    vectorizer = model["vectorizer"]
    coefficient = model["classifier"].coef_[0] / model["scale"]
    intercept = float(model["classifier"].intercept_[0] - model["center"] @ coefficient)
    contributions = vectorizer.linear_contributions(h, coefficient)
    heatmap = h.project_contributions(contributions)
    expected = float(model["classifier"].decision_function(
        ((vectorizer.transform_one(h)-model["center"])/model["scale"])[None]
    )[0])
    np.testing.assert_allclose(heatmap.sum()+intercept, expected, atol=1e-9)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    axes[0].imshow(data["images"][i], cmap="gray")
    axes[0].set_title("Held-out class 1 image")
    limit = max(abs(heatmap.min()), abs(heatmap.max()), 1e-12)
    artist = axes[1].imshow(heatmap, cmap="RdBu", vmin=-limit, vmax=limit)
    axes[1].set_title("Signed contribution to class 1 vs 0")
    fig.colorbar(artist, ax=axes[1], shrink=.7, label="Logit contribution / pixel")
    for ax in axes[:2]:
        ax.set_axis_off()
    axes[2].barh(np.arange(h.n_nodes), contributions, color=np.where(contributions >= 0, "#245e91", "#c68542"))
    axes[2].axvline(0, color="#777777", lw=.8)
    axes[2].set(xlabel="Additive logit contribution", ylabel="Compact basin ID", title="Node terms")
    fig.suptitle(f"Pixel sum {heatmap.sum():.3f} + intercept {intercept:.3f} = logit {expected:.3f}")
    return fig


def plot_path_profiles(data, result):
    import matplotlib.pyplot as plt

    h = result["hierarchies"][1]
    base_thresholds = np.array([0., 3.1, 10.1, 20.1])
    profiles = h.path_features(base_thresholds*data["scales"][1], features=("depth",))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), layout="constrained")
    for i, (ax, epsilon) in enumerate(zip(axes, base_thresholds)):
        artist = ax.imshow(profiles[..., i], cmap="cividis", vmin=0, vmax=3)
        ax.set_title(f"Threshold / contrast = {epsilon:g}")
        ax.set_axis_off()
    fig.colorbar(artist, ax=axes, shrink=.8, ticks=range(4), label="Retained depth")
    fig.suptitle("A fixed-channel descriptor at every pixel")
    return fig


def plot_digit_results(result):
    import matplotlib.pyplot as plt

    rows = result["summary"]
    relation = next(row for row in rows if row["method"] == "Relations")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    axes[0].barh([r["method"] for r in rows], [100*r["accuracy"] for r in rows],
                 color=(*COLORS, "#467b64", "#42504a"))
    for i, row in enumerate(rows):
        axes[0].text(100*row["accuracy"]-2, i, f"{row['correct']}/{row['test_count']}",
                     va="center", ha="right", color="white", fontsize=10)
    axes[0].invert_yaxis()
    axes[0].set(xlim=(0,105), xlabel="Test accuracy (%)", title="Digits 0, 6, 8, 9: 240 train / 120 test")
    cm = np.asarray(relation["confusion"])
    artist = axes[1].imshow(cm, vmin=0, vmax=30, cmap="Blues")
    for i, j in np.ndindex(cm.shape):
        axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i,j] > 15 else "#202124")
    axes[1].set(xticks=range(4), yticks=range(4), xticklabels=result["classes"],
                yticklabels=result["classes"], xlabel="Predicted digit", ylabel="True digit",
                title="Relations: held-out confusion matrix")
    fig.colorbar(artist, ax=axes[1], shrink=.8, label="Images")
    return fig
