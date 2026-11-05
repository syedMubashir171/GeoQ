"""Why every eight-dimensional model sits near chance on Lee2019_MI.

What the replication showed
---------------------------
Tangent space + logistic regression on all 1953 tangent dimensions reaches
kappa 0.38, while the circuit and both MLPs, which all receive the same
eight principal components, stay between 0.03 and 0.06. The MLP collapses
as much as the circuit, so the loss lies in the reduction, not in the
quantum model: with 62 channels, the eight directions of largest variance
across subjects need not carry the left/right signal.

What this script measures
-------------------------
1. Channel names, read once from subject 1 (about 2.4 GB downloaded and
   deleted again) and saved as channels.json. On the same subject, the
   20-channel submatrix of the 62-channel OAS covariance is compared with
   OAS re-estimated on the 20 channels.
2. For the full montage (62 channels) and the authors' sensorimotor montage
   (20 channels), the same six folds as lee2019_experiment.py, with a
   fold-wise Riemannian reference, and logistic regression (C tuned by
   inner grouped CV) on Std -> PCA(k) features for k = 8, 16, 32, 64 and on
   all features.

Decision rule (fixed before running)
------------------------------------
If logistic regression on eight components of the 20-channel montage
reaches kappa >= 0.15, the eight-qubit models have signal to work with
there, and the circuit stages are rerun on that montage
(lee2019_experiment.py core motor20, then controls motor20). Otherwise the
62-channel replication is reported as it stands, as evidence that the
unsupervised reduction to n qubits limits all matched-input models on
high-density montages.

Usage (repository root, Drive mounted)
--------------------------------------
    !python scripts/lee2019_diagnose.py

Output (paper2 results folder)
------------------------------
lee2019_diagnose.csv   kappa per montage, k and held-out subject
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.lee2019_montage import (
    MONTAGES,
    MOTOR20,
    channel_index,
    select,
)
from scripts.lee2019_prepare import delete_new, snapshot
from scripts.seeds_stats import CACHE, RESULTS
from scripts.standard_baselines import logistic, tune_logistic

from geoq.features.covariance import Covariances
from geoq.features.tangent_space import TangentSpace

DATA = Path(CACHE) / "lee2019"
N_FOLDS = 6
COMPONENTS = (8, 16, 32, 64, None)
THRESHOLD = 0.15


def channel_names() -> None:
    """Save the channel order and check the submatrix approximation."""
    path = DATA / "channels.json"
    if path.exists():
        print(f"channels.json present ({len(json.loads(path.read_text()))} names)")
        return
    import moabb.datasets as moabb_datasets
    from moabb.paradigms import LeftRightImagery

    paradigm = LeftRightImagery(fmin=8.0, fmax=30.0, tmin=0.5, tmax=2.5, resample=250.0)
    dataset = moabb_datasets.Lee2019_MI()
    before = snapshot()
    epochs, _, _ = paradigm.get_data(dataset=dataset, subjects=[1], return_epochs=True)
    names = list(epochs.ch_names)
    #  MNE epochs are in volts. MOABB's array output, which
    #  lee2019_prepare.py saved, is multiplied by the dataset's unit factor
    #  (1e6, microvolts). OAS is scale-equivariant, so only the units differ.
    signal = epochs.get_data() * getattr(dataset, "unit_factor", 1e6)
    del epochs
    freed = delete_new(before)
    print(f"Subject 1 read for channel names; freed {freed:.2f} GB")

    with np.load(DATA / "subject_01.npz") as archive:
        stored = archive["covariances"]
    full = Covariances(estimator="oas").fit_transform(signal)
    ratio = (
        np.trace(stored, axis1=1, axis2=2).mean()
        / np.trace(full, axis1=1, axis2=2).mean()
    )
    print(f"Scale ratio stored / recomputed: {ratio:.4g} (1 expected)")
    mismatch = np.linalg.norm(full - stored) / np.linalg.norm(stored)
    print(f"Recomputed vs stored covariances, relative difference {mismatch:.2e}")
    if mismatch > 1e-4:
        raise SystemExit(
            "Recomputed covariances differ from subject_01.npz; the channel "
            "order cannot be trusted. Stop and report this output."
        )
    path.write_text(json.dumps(names))
    print(f"Saved {len(names)} channel names; order matches subject_01.npz")

    index = np.array([names.index(n) for n in MOTOR20])
    direct = Covariances(estimator="oas").fit_transform(signal[:, index])
    sub = full[:, index][:, :, index]
    relative = np.linalg.norm(sub - direct, axis=(1, 2)) / np.linalg.norm(
        direct, axis=(1, 2)
    )
    print(
        "20-channel submatrix vs OAS on 20 channels, relative Frobenius "
        f"difference: mean {relative.mean():.4f}, max {relative.max():.4f}"
    )


def load():
    """All covariances, labels and subjects, as in lee2019_experiment.py."""
    covariances, labels, subjects = [], [], []
    for path in sorted(DATA.glob("subject_*.npz")):
        with np.load(path) as archive:
            covariances.append(archive["covariances"])
            labels.append(archive["labels"])
            subjects.append(np.full(len(archive["labels"]), int(path.stem[-2:])))
    return (
        np.concatenate(covariances),
        LabelEncoder().fit_transform(np.concatenate(labels)),
        np.concatenate(subjects),
    )


def main() -> None:
    """Channel names, then the reduction sweep on both montages."""
    channel_names()
    output = RESULTS / "lee2019_diagnose.csv"
    records = pd.read_csv(output).to_dict("records") if output.exists() else []
    done = {(r["montage"], str(r["k"]), r["fold"]) for r in records}

    covariances, labels, subjects = load()
    order = {s: i % N_FOLDS for i, s in enumerate(np.unique(subjects))}
    fold_index = np.array([order[s] for s in subjects])

    for montage in MONTAGES:
        chosen = select(covariances, channel_index(DATA, montage))
        print(f"\n{montage}: {chosen.shape[1]} channels", flush=True)
        for fold in range(N_FOLDS):
            todo = [k for k in COMPONENTS if (montage, str(k), fold) not in done]
            if not todo:
                print(f"  fold {fold} cached", flush=True)
                continue
            started = time.perf_counter()
            train = fold_index != fold
            reference = TangentSpace().fit(chosen[train])
            x_train = reference.transform(chosen[train])
            x_test = reference.transform(chosen[~train])
            scaler = StandardScaler().fit(x_train)
            for k in todo:
                if k is None:
                    a, b = x_train, x_test
                else:
                    pca = PCA(n_components=k, random_state=0)
                    a = pca.fit_transform(scaler.transform(x_train))
                    b = pca.transform(scaler.transform(x_test))
                value = tune_logistic(a, labels[train], subjects[train])
                predicted = logistic(value).fit(a, labels[train]).predict(b)
                test_subjects = subjects[~train]
                for subject in np.unique(test_subjects):
                    mask = test_subjects == subject
                    records.append(
                        {
                            "montage": montage,
                            "k": "all" if k is None else k,
                            "fold": fold,
                            "subject": int(subject),
                            "C": value,
                            "kappa": float(
                                cohen_kappa_score(labels[~train][mask], predicted[mask])
                            ),
                        }
                    )
                pd.DataFrame(records).to_csv(output, index=False)
            print(
                f"  fold {fold} done ({(time.perf_counter() - started) / 60:.1f} min)",
                flush=True,
            )

    table = pd.DataFrame(records)
    table["k"] = table["k"].astype(str)
    pivot = table.pivot_table(index="montage", columns="k", values="kappa").reindex(
        columns=[str(k) for k in COMPONENTS[:-1]] + ["all"]
    )
    print("\nMean kappa over 54 held-out subjects, Std -> PCA(k) -> logistic")
    print(pivot.round(4).to_string())
    above = (
        table[(table.montage == "motor20") & (table.k == "8")]
        .groupby("subject")
        .kappa.mean()
    )
    print(f"\nmotor20, k = 8: kappa > 0.10 for {(above > 0.10).sum()} of {len(above)}")
    verdict = (
        "rerun the circuit on motor20"
        if pivot.loc["motor20", "8"] >= THRESHOLD
        else "report the 62-channel replication as it stands"
    )
    print(f"Decision (motor20, k = 8 vs {THRESHOLD}): {verdict}")


if __name__ == "__main__":
    main()
