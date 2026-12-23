import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from neuro_py.plotting.figure_helpers import set_size
import matplotlib.pyplot as plt

from scipy.stats import chi2


def _residual_log_likelihood(X, pca, scores, n_pcs, residual_variance):
    """Evaluate the isotropic residual part of a PCA density model."""
    n_features = X.shape[1]
    n_residual_features = n_features - n_pcs
    if n_residual_features == 0:
        return np.zeros(X.shape[0])

    reconstruction = scores[:, :n_pcs] @ pca.components_[:n_pcs] + pca.mean_
    residual_sum_squares = np.sum((X - reconstruction) ** 2, axis=1)
    return -0.5 * (
        n_residual_features * np.log(2 * np.pi * residual_variance)
        + residual_sum_squares / residual_variance
    )


def _full_profile_log_likelihood(
    X_train, X_test, pca, train_scores, test_scores, gmm, n_pcs
):
    """Score held-out profiles in the original feature space.

    The GMM models the retained PC scores.  The residual subspace is modeled
    as an isotropic Gaussian estimated from the training profiles.  Combining
    these terms gives a proper density in the original CSD-profile space, so
    candidates with different numbers of PCs can be compared directly.
    """
    n_features = X_train.shape[1]
    if n_pcs == n_features:
        return gmm.score_samples(test_scores[:, :n_pcs])

    train_reconstruction = train_scores[:, :n_pcs] @ pca.components_[:n_pcs] + pca.mean_
    residual_dof = X_train.shape[0] * (n_features - n_pcs)
    residual_variance = np.sum((X_train - train_reconstruction) ** 2) / residual_dof

    # A floor avoids numerical failures when a profile is exactly low-rank.
    feature_variance = np.var(X_train, axis=0).mean()
    variance_floor = np.finfo(float).eps * max(feature_variance, 1.0)
    residual_variance = max(residual_variance, variance_floor)

    return gmm.score_samples(test_scores[:, :n_pcs]) + _residual_log_likelihood(
        X_test, pca, test_scores, n_pcs, residual_variance
    )


## Model selection using PCA and GMM
def find_best_k(
    X,
    min_k=2,
    max_k=6,
    max_pca_components=8,
    cv_folds=5,
    random_state=42,
    n_init=50,
    cv_n_init=5,
    reg_covar=1e-6,
    plot_fig=True,
):
    """Jointly choose PCA dimensionality and GMM components by CV.

    PCA is fit separately in each contiguous event fold.  Candidate models
    are evaluated on the held-out CSD profiles, not merely on retained PC
    scores: discarded dimensions are represented by a shared isotropic
    residual Gaussian.  This makes log likelihood comparable across PCA
    dimensionalities.

    Parameters
    ----------
    X : array-like, shape (n_events, n_features)
        Event-level CSD profiles before PCA.
    min_k : int, optional
        Smallest number of GMM components to consider. Defaults to 2 because
        clustering requires at least two components.
    max_k : int, optional
        Largest number of GMM components to consider.
    max_pca_components : int, optional
        Largest number of retained PCs to consider.
    cv_folds : int, optional
        Number of contiguous event folds.  Contiguous folds limit leakage
        between temporally adjacent events.
    random_state : int, optional
        Random seed passed to each GMM fit.
    n_init : int, optional
        Number of GMM initializations when refitting the selected model on all
        events.
    cv_n_init : int, optional
        Number of GMM initializations per cross-validation candidate fit.
        This is lower than ``n_init`` by default to keep the grid search
        practical.
    reg_covar : float, optional
        Non-negative covariance regularization for GMM fitting.
    plot_fig : bool, optional
        Whether to plot CV scores.

    Returns
    -------
    pca : sklearn.decomposition.PCA
        PCA refit on all events with the selected number of components.
    best_model : sklearn.mixture.GaussianMixture
        GMM refit on the selected full-data PCA scores.
    model_fits : pandas.DataFrame
        One row per ``(n_pcs, k)`` candidate, including fold scores, mean,
        SEM, and selection indicator.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of event profiles.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")
    if min_k < 1 or max_k < min_k:
        raise ValueError("min_k must be at least 1 and no greater than max_k.")
    if max_pca_components < 1 or n_init < 1 or cv_n_init < 1:
        raise ValueError(
            "max_pca_components, n_init, and cv_n_init must all be at least 1."
        )
    if cv_folds < 2 or cv_folds > X.shape[0]:
        raise ValueError("cv_folds must be between 2 and the number of events.")

    folds = [
        fold for fold in np.array_split(np.arange(X.shape[0]), cv_folds) if fold.size
    ]
    min_train_size = X.shape[0] - max(fold.size for fold in folds)
    max_available_pcs = min(X.shape[1], min_train_size)
    n_pcs_values = range(1, min(max_pca_components, max_available_pcs) + 1)
    if not n_pcs_values:
        raise ValueError(
            "Not enough training events to fit PCA cross-validation folds."
        )

    results = []
    all_indices = np.arange(X.shape[0])
    for n_pcs in n_pcs_values:
        for k in range(min_k, max_k + 1):
            fold_scores = []
            valid = True
            for test_idx in folds:
                train_idx = np.setdiff1d(all_indices, test_idx, assume_unique=True)
                if k > train_idx.size:
                    valid = False
                    break

                X_train, X_test = X[train_idx], X[test_idx]
                pca = PCA(n_components=n_pcs, svd_solver="full")
                train_scores = pca.fit_transform(X_train)
                test_scores = pca.transform(X_test)
                try:
                    gmm = GaussianMixture(
                        n_components=k,
                        covariance_type="full",
                        n_init=cv_n_init,
                        reg_covar=reg_covar,
                        random_state=random_state,
                    ).fit(train_scores)
                except ValueError:
                    valid = False
                    break

                fold_scores.append(
                    _full_profile_log_likelihood(
                        X_train, X_test, pca, train_scores, test_scores, gmm, n_pcs
                    ).mean()
                )

            if valid:
                scores = np.asarray(fold_scores)
                results.append(
                    {
                        "n_pcs": n_pcs,
                        "k": k,
                        "cv_fold_log_likelihood": scores.tolist(),
                        "cv_mean_log_likelihood": scores.mean(),
                        "cv_sem": scores.std(ddof=1) / np.sqrt(scores.size),
                    }
                )

    if not results:
        raise ValueError("No PCA/GMM candidate could be fit to the CV folds.")

    model_fits = pd.DataFrame(results)
    best_idx = model_fits["cv_mean_log_likelihood"].idxmax()
    best_score = model_fits.loc[best_idx, "cv_mean_log_likelihood"]
    best_sem = model_fits.loc[best_idx, "cv_sem"]
    within_one_se = model_fits["cv_mean_log_likelihood"] >= best_score - best_sem
    # Select the model with the strongest held-out fit.  The one-SE status is
    # retained for review, but is not used to collapse an interpretable
    # multi-component solution to a simpler model.
    selected_idx = best_idx
    model_fits["within_one_se"] = within_one_se
    model_fits["selected"] = model_fits.index == selected_idx

    selected_n_pcs = int(model_fits.loc[selected_idx, "n_pcs"])
    selected_k = int(model_fits.loc[selected_idx, "k"])
    pca = PCA(n_components=selected_n_pcs, svd_solver="full")
    X_pca = pca.fit_transform(X)
    best_model = GaussianMixture(
        n_components=selected_k,
        covariance_type="full",
        n_init=n_init,
        reg_covar=reg_covar,
        random_state=random_state,
    ).fit(X_pca)

    if plot_fig:
        fig, ax = plt.subplots(
            1,
            1,
            figsize=set_size(width="paper", fraction=0.45, subplots=(1, 1)),
            dpi=150,
        )
        for n_pcs, fits in model_fits.groupby("n_pcs"):
            ax.errorbar(
                fits["k"],
                fits["cv_mean_log_likelihood"],
                yerr=fits["cv_sem"],
                marker="o",
                capsize=3,
                label=f"{n_pcs} PCs",
            )
        selected = model_fits.loc[selected_idx]
        ax.plot(
            selected["k"],
            selected["cv_mean_log_likelihood"],
            "go",
            label=f"Selected: {selected_n_pcs} PCs, k={selected_k}",
        )
        ax.set_xlabel("Number of GMM components (k)")
        ax.set_ylabel("Held-out full-profile log likelihood")
        ax.set_title("Cross-validated PCA and GMM selection")
        ax.legend()
        plt.show()

    return pca, best_model, model_fits


## Cluster metrics
def add_gmm_fit_metrics(X_pca, gmm, labels=None, q=0.99):
    """
    Add per-event fit metrics after GMM clustering.

    Parameters
    ----------
    X_pca : array, shape (n_events, n_pcs)
    gmm : fitted sklearn GaussianMixture
    labels : array or None
        If None, labels are predicted from gmm.
    q : float
        Chi-square cutoff for Mahalanobis outlier flag.

    Returns
    -------
    event_metrics : pd.DataFrame
    """

    X = np.asarray(X_pca)

    if labels is None:
        labels = gmm.predict(X)

    # Compute probabilities, Mahalanobis distances, and log likelihoods
    probs = gmm.predict_proba(X)

    assigned_prob = probs[np.arange(X.shape[0]), labels]

    sorted_probs = np.sort(probs, axis=1)
    if gmm.n_components == 1:
        # A one-component solution has no competing assignment.
        prob_margin = np.ones(X.shape[0])
    else:
        prob_margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    mahal_dist = np.full(X.shape[0], np.nan)
    logpdf_assigned = np.full(X.shape[0], np.nan)

    for k in range(gmm.n_components):
        idx = labels == k
        if not np.any(idx):
            continue

        mu = gmm.means_[k]
        cov = gmm.covariances_[k]

        # inverse covariance
        VI = np.linalg.pinv(cov)

        X_centered = X[idx] - mu

        # squared Mahalanobis distance
        md2 = np.sum((X_centered @ VI) * X_centered, axis=1)
        mahal_dist[idx] = np.sqrt(md2)

        # cluster-specific Gaussian log likelihood
        _, logdet = np.linalg.slogdet(cov)
        n_dim = X.shape[1]

        logpdf_assigned[idx] = -0.5 * (n_dim * np.log(2 * np.pi) + logdet + md2)

    mahal_sq = mahal_dist**2
    mahal_p = 1 - chi2.cdf(mahal_sq, df=X.shape[1])

    event_metrics = pd.DataFrame(
        {
            "cluster": labels,
            "cluster_prob": assigned_prob,
            "prob_margin": prob_margin,
            "mahal_dist": mahal_dist,
            "mahal_sq": mahal_sq,
            "mahal_p": mahal_p,
            "neg_log_likelihood": -logpdf_assigned,
        }
    )

    event_metrics["is_mahal_outlier"] = event_metrics["mahal_sq"] > chi2.ppf(
        q, df=X.shape[1]
    )

    event_metrics["is_low_confidence"] = (
        (event_metrics["cluster_prob"] < 0.80)
        | (event_metrics["prob_margin"] < 0.20)
        | event_metrics["is_mahal_outlier"]
    )

    return event_metrics


def add_csd_influence_metrics(event_metrics, csd_all):
    """Attach event and cluster-level influence on the mean event CSD.

    The per-event score is the squared leave-one-out change in its cluster
    mean, normalized by that cluster's mean squared CSD scatter. Cluster-level
    metrics compare the all-event mean and scatter with the mean of events not
    marked as Mahalanobis outliers.
    """
    metrics = event_metrics.copy()
    csd_all = np.asarray(csd_all, dtype=float)
    if csd_all.ndim != 3 or csd_all.shape[2] != len(metrics):
        raise ValueError("csd_all must have shape depth x time x event_metrics rows")
    required = {"cluster", "is_mahal_outlier"}
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"event_metrics is missing columns: {sorted(missing)}")

    metrics["csd_mean_influence"] = np.nan
    metrics["cluster_outlier_mean_shift_fraction"] = np.nan
    metrics["cluster_outlier_scatter_fraction"] = np.nan
    event_csd = np.moveaxis(csd_all, 2, 0).reshape(len(metrics), -1)

    for cluster in metrics["cluster"].dropna().unique():
        positions = np.flatnonzero(metrics["cluster"].to_numpy() == cluster)
        values = event_csd[positions]
        if not np.isfinite(values).all():
            continue
        mean_all = values.mean(axis=0)
        squared_distance = np.sum((values - mean_all) ** 2, axis=1)
        mean_scatter = float(np.mean(squared_distance))
        if len(positions) > 1 and mean_scatter > 0:
            influence = squared_distance / ((len(positions) - 1) ** 2 * mean_scatter)
            metrics.loc[metrics.index[positions], "csd_mean_influence"] = influence

        outlier = metrics.iloc[positions]["is_mahal_outlier"].to_numpy(dtype=bool)
        if np.all(outlier):
            continue
        mean_inlier = values[~outlier].mean(axis=0)
        denominator = float(np.linalg.norm(mean_inlier))
        mean_shift = (
            float(np.linalg.norm(mean_all - mean_inlier) / denominator)
            if denominator > 0
            else np.nan
        )
        scatter = np.sum((values - mean_inlier) ** 2, axis=1)
        total_scatter = float(np.sum(scatter))
        scatter_fraction = (
            float(np.sum(scatter[outlier]) / total_scatter)
            if total_scatter > 0
            else 0.0
        )
        cluster_rows = metrics.index[positions]
        metrics.loc[cluster_rows, "cluster_outlier_mean_shift_fraction"] = mean_shift
        metrics.loc[cluster_rows, "cluster_outlier_scatter_fraction"] = scatter_fraction

    return metrics
