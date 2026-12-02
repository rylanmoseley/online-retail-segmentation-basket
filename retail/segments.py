"""Fit reproducible RFM segments and score frozen model parameters."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ['Recency', 'Frequency', 'Monetary']
SEED = 42


def rfm(history, cutoff):
    known = history.loc[history.InvoiceDate.lt(cutoff)].dropna(subset=['CustomerID'])
    profile = known.groupby('CustomerID').agg(
        Last=('InvoiceDate', 'max'), Frequency=('InvoiceNo', 'nunique'),
        Monetary=('GrossGBP', 'sum'), Country=('Country', lambda s: s.mode().iat[0]))
    profile['Recency'] = (cutoff.normalize() - profile.pop('Last').dt.normalize()).dt.days
    return profile


def fit_segments(profile):
    if len(profile) < 30:
        raise ValueError('Segmentation requires at least 30 identified training customers.')
    log_rfm = np.log1p(profile[FEATURES].to_numpy())
    scaler = StandardScaler().fit(log_rfm)
    scaled = scaler.transform(log_rfm)
    rng = np.random.default_rng(SEED)
    runs, models = [], {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(scaled)
        labels = model.labels_
        if len(np.unique(labels)) != k:
            continue
        stability = []
        for seed in range(5):
            subset = rng.choice(len(scaled), size=int(len(scaled) * .8), replace=False)
            trial_scaler = StandardScaler().fit(log_rfm[subset])
            trial = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(
                trial_scaler.transform(log_rfm[subset]))
            stability.append(adjusted_rand_score(labels, trial.predict(trial_scaler.transform(log_rfm))))
        runs.append({'k': k, 'silhouette': silhouette_score(
            scaled, labels, sample_size=min(2000, len(scaled)), random_state=SEED),
            'mean_ARI': np.mean(stability), 'smallest_share': np.bincount(labels).min() / len(labels)})
        models[k] = model
    comparison = pd.DataFrame(runs).set_index('k')
    passing = comparison.query('mean_ARI >= 0.75 and smallest_share >= 0.05')
    pool = passing if not passing.empty else comparison
    winner = pool.sort_values(['silhouette', 'mean_ARI'], ascending=False).index[0]
    model = models[winner]
    ordered = np.argsort(-model.cluster_centers_[:, 2], kind='stable')
    labels = np.empty(winner, dtype=int)
    labels[ordered] = np.arange(1, winner + 1)
    spec = {'features': FEATURES, 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
            'centroids': model.cluster_centers_.tolist(), 'labels': labels.tolist(),
            'passes_stability_and_size': bool(winner in passing.index)}
    return comparison, spec, scaled


def score_segments(profile, spec):
    values = np.log1p(profile[spec['features']].to_numpy())
    standardized = (values - spec['mean']) / spec['scale']
    distance = ((standardized[:, None, :] - np.asarray(spec['centroids'])) ** 2).sum(axis=2)
    labels = np.asarray(spec['labels'])[distance.argmin(axis=1)]
    return pd.Series(labels, index=profile.index, name='Segment')
