"""Reproducible illustrations for stable, spatially labeled basin hierarchies."""

from __future__ import annotations

import numpy as np
import topapprox as ta

SEED = 20261029
BLUE, GOLD, PINK, GRAY = "#275d8a", "#bd842e", "#a35078", "#626973"
METHODS = ("Raw pixels", "Hard basin profiles", "Stable anchor profiles", "Soft area profiles")
COLORS = dict(zip(METHODS, (GRAY, GOLD, BLUE, PINK)))


def two_wells(size=24):
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    image = (1 - .85*np.exp(-((x+.42)**2+(y+.15)**2)/.11)
             - .68*np.exp(-((x-.43)**2+(y-.2)**2)/.13)
             + .035*np.sin(3*np.pi*x)*np.sin(2*np.pi*y))
    return (image-image.min())/(image.max()-image.min())


def grid_anchors(shape):
    axes = [np.linspace(1, n-2, 3).astype(int) for n in shape]
    return np.ravel_multi_index(np.meshgrid(*axes, indexing="ij"), shape).ravel()


def elder_experiment():
    records = []
    for eta in np.logspace(-7, -1, 7):
        f, g = [ta.ImageFilter(x) for x in ([0,2,1,3,eta], [eta,2,1,3,0])]
        h, k = f.basin_hierarchy(), g.basin_hierarchy()
        distance = f.hierarchy_distance(g)
        np.testing.assert_allclose(distance, np.sqrt(2)*eta/5, rtol=1e-12)
        np.testing.assert_array_equal(f.spatial_merge_profiles([1,2,3]),
                                      g.spatial_merge_profiles([1,2,3]))
        records.append({"eta": float(eta), "distance": distance,
                        "depth_jump": int(k.depth.max()-h.depth.max()),
                        "area_jump": 2, "anchor_blind_distance": 0.})
    return records


def noise_experiment(seed=SEED, repeats=4):
    image = two_wells(16)
    anchors = grid_anchors(image.shape)
    rng = np.random.default_rng(seed)
    noises = rng.uniform(-1, 1, (repeats, *image.shape))
    noises /= np.max(np.abs(noises), axis=(1,2), keepdims=True)
    records = []
    for dual in (False, True):
        f = ta.ImageFilter(image, dual=dual)
        base = f.spatial_merge_profiles(anchors)
        levels = np.array([.25,.5,.75]) * (-1 if dual else 1)
        soft = f.soft_component_profiles(levels, .08)
        for requested in np.logspace(-5, -1, 5):
            for trial, noise in enumerate(noises):
                perturbed = image + requested*noise
                delta = float(np.max(np.abs(perturbed-image)))
                g = ta.ImageFilter(perturbed, dual=dual)
                d2 = f.hierarchy_distance(g)
                di = f.hierarchy_distance(g, p=np.inf)
                anchor_error = float(np.linalg.norm(base-g.spatial_merge_profiles(anchors),
                                                    axis=-1).max())
                soft_error = float(np.max(np.abs(soft-g.soft_component_profiles(levels, .08))))
                assert d2 <= delta+1e-12 and anchor_error <= delta+1e-12
                assert soft_error <= delta/(4*.08)+1e-12
                np.testing.assert_allclose(di, delta, atol=1e-14)
                records.append({"dual": dual, "trial": trial, "requested": float(requested),
                                "delta": delta, "distance": d2, "sup_distance": di,
                                "anchor_error": anchor_error, "soft_error": soft_error,
                                "soft_bound": delta/(4*.08)})
    return {"image": image, "anchors": anchors, "noise": noises, "records": records}


def bottleneck_experiment():
    records = []
    for n in (5,9,17,33,65,129):
        f = np.zeros(n); f[n//2] = 1
        g = f.copy(); g[n//2] -= .05
        distance = ta.ImageFilter(f).hierarchy_distance(ta.ImageFilter(g))
        m = n//2
        np.testing.assert_allclose(distance, .05*np.sqrt(2*m*m+4*m+1)/n)
        records.append({"n": n, "input_rms": float(np.sqrt(np.mean((f-g)**2))),
                        "distance": distance, "input_sup": .05})
    return records


def sampling_experiment(seed=SEED, repeats=100):
    n, delta = 41, .25
    f = np.zeros(n); f[n//2] = 1
    g = f.copy(); g[n//2] -= delta
    a, b = ta.ImageFilter(f), ta.ImageFilter(g)
    exact_squared = a.hierarchy_distance(b)**2
    rng, records = np.random.default_rng(seed+1), []
    for q in (16,64,256,1024,4096):
        pairs = rng.integers(0, n, size=(repeats,q,2))
        estimates = np.mean((a.merge_height(pairs)-b.merge_height(pairs))**2, axis=1)
        errors = np.abs(estimates-exact_squared)
        bound = delta**2*np.sqrt(np.log(2/.05)/(2*q))
        records.append({"q": q, "mean_estimate": float(estimates.mean()),
                        "median_absolute_error": float(np.median(errors)),
                        "q05_error": float(np.quantile(errors,.05)),
                        "q95_error": float(np.quantile(errors,.95)),
                        "bound": float(bound), "coverage": float(np.mean(errors<=bound)),
                        "estimates": estimates.tolist()})
    return {"records": records, "exact_squared": exact_squared, "delta": delta,
            "repeats": repeats, "alpha": .05}


def digit_features(images):
    anchors = grid_anchors((8,8))
    result = {name: [] for name in METHODS}
    for image in images:
        hard, stable, soft = [], [], []
        for dual in (False, True):
            f = ta.ImageFilter(image, dual=dual)
            hard.append(f.basin_hierarchy(1/16).path_features(
                (1/16,.25,.5), features=("mean","persistence","area_fraction")).ravel())
            stable.append(f.spatial_merge_profiles(anchors).ravel()/np.sqrt(image.size))
            levels = np.array([.25,.5,.75]) * (-1 if dual else 1)
            soft.append(f.soft_component_profiles(levels,.1).ravel()/np.sqrt(image.size*3))
        result[METHODS[0]].append(image.ravel()/np.sqrt(image.size))
        result[METHODS[1]].append(np.concatenate(hard))
        result[METHODS[2]].append(np.concatenate(stable)/np.sqrt(2))
        result[METHODS[3]].append(np.concatenate(soft)/np.sqrt(2))
    return {name: np.stack(rows) for name,rows in result.items()}


def run_digits(seed=20261007):
    """Same fixed split as the earlier demo; no held-out parameter search."""
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression

    source = load_digits()
    original, train, test = [], [], []
    rng = np.random.default_rng(seed)
    for label in (0,6,8,9):
        chosen = rng.permutation(np.flatnonzero(source.target==label))[:90]
        offset = len(original)
        original.extend(chosen)
        train.extend(range(offset,offset+60)); test.extend(range(offset+60,offset+90))
    original, train, test = map(np.asarray, (original,train,test))
    images, labels = 1-source.images[original]/16, source.target[original]
    features = digit_features(images)
    models, records = {}, []
    for name,x in features.items():
        center, scale = x[train].mean(axis=0), x[train].std(axis=0)
        scale[scale<1e-9] = 1
        model = LogisticRegression(C=1, max_iter=2000, random_state=0)
        model.fit((x[train]-center)/scale, labels[train])
        prediction = model.predict((x[test]-center)/scale)
        models[name] = (model,center,scale)
        records.append({"method": name, "dimensions": x.shape[1],
                        "correct": int(np.sum(prediction==labels[test])), "total": len(test),
                        "accuracy": float(np.mean(prediction==labels[test])),
                        "train_accuracy": float(np.mean(
                            model.predict((x[train]-center)/scale)==labels[train]))})
    noise = np.random.default_rng(SEED+5).uniform(-1,1,(len(test),8,8))
    noise /= np.max(np.abs(noise),axis=(1,2),keepdims=True)
    robustness = [{"method": r["method"], "delta": 0., "accuracy": r["accuracy"],
                   "correct": r["correct"], "total": len(test)} for r in records]
    for delta in (.05,.1,.2):
        changed = np.clip(images[test]+delta*noise,0,1)
        transformed = digit_features(changed)
        # The guarantee is for unstandardized descriptors. Scaling/learning can amplify it.
        input_error = np.max(np.abs(changed-images[test]),axis=(1,2))
        stable_error = np.linalg.norm(transformed[METHODS[2]]-features[METHODS[2]][test],axis=1)
        soft_error = np.linalg.norm(transformed[METHODS[3]]-features[METHODS[3]][test],axis=1)
        assert np.all(stable_error <= input_error+1e-12)
        assert np.all(soft_error <= input_error/(4*.1)+1e-12)
        for name, (model,center,scale) in models.items():
            pred = model.predict((transformed[name]-center)/scale)
            robustness.append({"method": name, "delta": delta,
                               "accuracy": float(np.mean(pred==labels[test])),
                               "correct": int(np.sum(pred==labels[test])), "total": len(test)})
    return {"images": images, "labels": labels, "original_indices": original,
            "train": train, "test": test, "anchors": grid_anchors((8,8)),
            "summary": records, "robustness": robustness, "noise": noise,
            "source_description": source.DESCR}


def plot_elder(eta=.15):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    images = ([0,2,1,3,eta], [eta,2,1,3,0])
    for values,color,marker,label in zip(images,(BLUE,GOLD),("o","x"),("f","g")):
        axes[0].plot(values,color=color,marker=marker,label=label,linewidth=1.8)
    axes[0].set(xlabel="Pixel index",ylabel="Intensity",title=rf"Input difference $\eta={eta:g}$",
                xticks=range(5),ylim=(-.15,3.35))
    axes[0].legend(frameon=False)
    for ax,values,label in zip(axes[1:],images,("f: two siblings","g: a nested pair")):
        h = ta.ImageFilter(values).basin_hierarchy()
        if h.depth.max()==1:
            positions=np.array([[.5,1],[.2,.25],[.8,.25]])
        else:
            positions=np.array([[.5,1],[.5,.6],[.5,.2]])
        for v in range(1,h.n_nodes):
            xy=positions[[h.parent[v],v]]
            ax.plot(xy[:,0],xy[:,1],color=GRAY,linewidth=2,zorder=1)
        ax.scatter(positions[:,0],positions[:,1],s=360,
                   c=[GRAY,*[BLUE]*(h.n_nodes-1)],edgecolor="white",zorder=2)
        for v,(x,y) in enumerate(positions):
            name="root" if v==0 else ("A" if h.persistence[v]>2 else "B")
            ax.annotate(f"{name}: area {h.area[v]}",(x,y),xytext=(0,15),
                        textcoords="offset points",ha="center",fontsize=11)
        ax.set(xlim=(0,1),ylim=(0,1.3),title=label)
        ax.set_axis_off()
    fig.suptitle("Elder-rule branches can jump while intensities converge",fontsize=14)
    return fig


def plot_matrices(eta=.15):
    import matplotlib.pyplot as plt
    a,b = [ta.ImageFilter(x).spatial_merge_profiles(range(5),normalize=False)
           for x in ([0,2,1,3,eta],[eta,2,1,3,0])]
    fig,axes=plt.subplots(1,3,figsize=(10,3.2),layout="constrained")
    for ax,matrix,title,vmax in zip(axes,(a,b,np.abs(a-b)),("C(f)","C(g)","Absolute difference"),(3,3,eta)):
        im=ax.imshow(matrix,cmap="cividis",vmin=0,vmax=vmax)
        for y,x in np.ndindex(matrix.shape):
            ax.text(x,y,f"{matrix[y,x]:g}",ha="center",va="center",
                    color="white" if matrix[y,x] < vmax*.55 else "black",fontsize=10)
        ax.set(title=title,xlabel="Pixel y",ylabel="Pixel x",xticks=range(5),yticks=range(5))
        fig.colorbar(im,ax=ax,shrink=.8,label="Intensity")
    return fig


def plot_scaling(records):
    import matplotlib.pyplot as plt
    eta=np.array([r["eta"] for r in records])
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    axes[0].loglog(eta,eta,"--",color=GRAY,label="Input sup bound")
    axes[0].loglog(eta,[r["distance"] for r in records],"-o",color=BLUE,label="Exact hierarchy distance")
    axes[0].set(xlabel=r"Input perturbation $\eta$",ylabel="Intensity distance",title="Stable distance")
    axes[0].legend(frameon=False)
    axes[1].semilogx(eta,[r["area_jump"] for r in records],"-s",color=GOLD,label="Area difference (pixels)")
    axes[1].semilogx(eta,[r["depth_jump"] for r in records],"-o",color=PINK,label="Maximum-depth difference (edges)")
    axes[1].set(xlabel=r"Input perturbation $\eta$",ylabel="Discrete difference",
                ylim=(0,2.5),title="Discontinuous elder summaries")
    axes[1].legend(frameon=False,fontsize=9)
    return fig


def plot_spatial(image):
    import matplotlib.pyplot as plt
    f=ta.ImageFilter(image)
    # Fixed interior coordinates show both wells; no data-dependent selection.
    coords=np.rint(np.array([[.42,.29],[.60,.72]])*(np.array(image.shape)-1)).astype(int)
    anchors=np.ravel_multi_index(coords.T,image.shape)
    raw=f.spatial_merge_profiles(anchors,normalize=False)
    soft=f.soft_component_profiles([.25,.5,.75],.08)
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    panels=[image,raw[...,0],raw[...,1],soft[...,0],soft[...,1],soft[...,2]]
    titles=["Input image","Height to anchor A","Height to anchor B",
            "Soft area: t = 0.25","Soft area: t = 0.50","Soft area: t = 0.75"]
    for i,(ax,data,title) in enumerate(zip(axes.ravel(),panels,titles)):
        im=ax.imshow(data,cmap="cividis",vmin=0,vmax=1)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        if i<3:
            use=anchors if i==0 else [anchors[i-1]]
            y,x=np.unravel_index(use,image.shape)
            ax.scatter(x,y,c="white",s=80,marker="x",linewidths=2)
            labels=("A","B") if i==0 else ("AB"[i-1],)
            for xx,yy,label in zip(x,y,labels):
                ax.annotate(label,(xx,yy),xytext=(5,5),textcoords="offset points",
                            color="white",weight="bold")
    fig.colorbar(im,ax=list(axes[0]),shrink=.85,label="Intensity / filtration height")
    fig.colorbar(im,ax=list(axes[1]),shrink=.85,label="Connected-area fraction")
    fig.suptitle("Spatial correspondence without selecting a surviving basin",fontsize=14)
    return fig


def plot_noise(result):
    import matplotlib.pyplot as plt
    records=result["records"]
    values=np.unique([r["requested"] for r in records])
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for key,color,label in (("distance",BLUE,"Exact hierarchy distance"),
                            ("anchor_error",GOLD,"Largest pixel anchor error")):
        rows=np.array([[r[key] for r in records if r["requested"]==v] for v in values])
        axes[0].loglog(values,np.median(rows,axis=1),"-o",color=color,label=label)
        axes[0].fill_between(values,rows.min(axis=1),rows.max(axis=1),color=color,alpha=.14)
    axes[0].loglog(values,values,"--",color=GRAY,label="Sup-norm bound")
    soft=np.array([[r["soft_error"] for r in records if r["requested"]==v] for v in values])
    axes[1].loglog(values,np.median(soft,axis=1),"-o",color=PINK,label="Soft-area error")
    axes[1].fill_between(values,soft.min(axis=1),soft.max(axis=1),color=PINK,alpha=.14)
    axes[1].loglog(values,values/(4*.08),"--",color=GRAY,label=r"Bound $\delta/(4h)$")
    for ax,title,ylabel in zip(axes,("Connection features","Smooth area; h = 0.08"),
                               ("Intensity error","Area-fraction error")):
        ax.set(xlabel=r"Bounded noise amplitude $\delta$",ylabel=ylabel,title=title)
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle("16 x 16 image: four noise draws, both polarities; bands show observed ranges",fontsize=12)
    return fig


def plot_bottleneck(records):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.7),layout="constrained")
    n=[r["n"] for r in records]
    ax.semilogx(n,[r["distance"] for r in records],"-o",color=BLUE,label="Hierarchy distance")
    ax.semilogx(n,[r["input_rms"] for r in records],"-s",color=GOLD,label="Input RMS error")
    ax.axhline(.05,color=GRAY,linestyle="--",label="Input sup error")
    ax.set(xlabel="Number of path vertices",ylabel="Intensity error",ylim=(0,.056),
           title="Lower one bottleneck pixel by 0.05",xticks=n,xticklabels=n)
    ax.legend(frameon=False)
    return fig


def plot_sampling(result):
    import matplotlib.pyplot as plt
    rows=result["records"]; q=[r["q"] for r in rows]
    fig,ax=plt.subplots(figsize=(8,3.7),layout="constrained")
    ax.loglog(q,[r["median_absolute_error"] for r in rows],"-o",color=BLUE,label="Median absolute error")
    ax.fill_between(q,[r["q05_error"] for r in rows],[r["q95_error"] for r in rows],
                    color=BLUE,alpha=.18,label="5th--95th percentiles of 100 draws")
    ax.loglog(q,[r["bound"] for r in rows],"--",color=GRAY,label="Pointwise 95% Hoeffding bound")
    ax.set(xlabel="Number of iid ordered pairs Q",ylabel="Error in squared distance",
           title="Sampling approximates the full metric; arbitrary subsets may miss changes")
    ax.legend(frameon=False,fontsize=9)
    return fig


def plot_digits(result):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    records=result["summary"]
    y=np.arange(len(records))
    axes[0].barh(y,[100*r["accuracy"] for r in records],
                 color=[COLORS[r["method"]] for r in records])
    axes[0].set(yticks=y,yticklabels=[r["method"] for r in records],xlim=(0,105),
                xlabel="Held-out accuracy (%)",title="240 train / 120 test; digits 0, 6, 8, 9")
    axes[0].invert_yaxis()
    for i,r in enumerate(records):
        axes[0].text(100*r["accuracy"]-1,i,f'{r["correct"]}/120',ha="right",va="center",color="white")
    for name,marker in zip(METHODS,("o","s","^","D")):
        rows=[r for r in result["robustness"] if r["method"]==name]
        axes[1].plot([r["delta"] for r in rows],[100*r["accuracy"] for r in rows],
                     marker=marker,color=COLORS[name],label=name)
    axes[1].set(xlabel="Bounded test noise amplitude",ylabel="Held-out accuracy (%)",
                ylim=(0,105),xticks=[0,.05,.1,.2],
                title="Clean-trained models; one shared noise field")
    axes[1].legend(frameon=False,fontsize=9,loc="lower left")
    return fig
