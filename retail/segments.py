"""Customer RFM feature engineering, clustering comparison, PCA, and segment scoring."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

RFM_FEATURES = ['Recency', 'Frequency', 'Monetary']
BEHAVIOR_FEATURES = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'DistinctSKUs']
SEED = 42

PERSONA_NAMES_4 = {
    0: 'Champions',
    1: 'Loyalists',
    2: 'Promising',
    3: 'At-Risk / Dormant',
}


def rfm_features(history, cutoff):
    """Build customer-level RFM and behavioral features strictly before cutoff."""
    known = history.loc[history['InvoiceDate'].lt(cutoff)].dropna(subset=['CustomerID']).copy()
    profile = known.groupby('CustomerID').agg(
        First=('InvoiceDate', 'min'),
        Last=('InvoiceDate', 'max'),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('GrossGBP', 'sum'),
        TotalUnits=('Quantity', 'sum'),
        DistinctSKUs=('StockCode', 'nunique'),
        Country=('Country', lambda s: s.mode().iat[0]),
    )
    cutoff_day = cutoff.normalize()
    profile['Recency'] = (cutoff_day - profile.pop('Last').dt.normalize()).dt.days.clip(lower=0)
    profile['TenureDays'] = (cutoff_day - profile.pop('First').dt.normalize()).dt.days.clip(lower=0)
    profile['AvgOrderValue'] = profile['Monetary'] / profile['Frequency']
    profile['ItemsPerOrder'] = profile['TotalUnits'] / profile['Frequency']
    return profile


def evaluate_k_range(profile, k_range=range(2, 8), features=RFM_FEATURES):
    """Evaluate K=2..7 using inertia, silhouette, Calinski-Harabasz, Davies-Bouldin, bootstrap ARI, and Ward ARI."""
    log_rfm = np.log1p(profile[features].to_numpy())
    scaler = StandardScaler().fit(log_rfm)
    scaled = scaler.transform(log_rfm)
    rng = np.random.default_rng(SEED)

    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(scaled)
        hc = AgglomerativeClustering(n_clusters=k, linkage='ward').fit(scaled)
        labels = km.labels_
        ari_runs = []
        for s in range(10):
            idx = rng.choice(len(scaled), size=int(len(scaled) * 0.8), replace=False)
            sub_scaler = StandardScaler().fit(log_rfm[idx])
            sub_km = KMeans(n_clusters=k, n_init=15, random_state=s).fit(sub_scaler.transform(log_rfm[idx]))
            ari_runs.append(adjusted_rand_score(labels, sub_km.predict(sub_scaler.transform(log_rfm))))
        shares = np.bincount(labels) / len(labels)
        rows.append({
            'k': k,
            'inertia': float(km.inertia_),
            'silhouette': float(silhouette_score(scaled, labels)),
            'calinski_harabasz': float(calinski_harabasz_score(scaled, labels)),
            'davies_bouldin': float(davies_bouldin_score(scaled, labels)),
            'bootstrap_ari': float(np.mean(ari_runs)),
            'ward_agreement_ari': float(adjusted_rand_score(labels, hc.labels_)),
            'smallest_share': float(shares.min()),
            'largest_share': float(shares.max()),
        })
    return pd.DataFrame(rows).set_index('k'), scaler, scaled


def assign_personas_k4(centroids_scaled):
    """Map raw K=4 cluster IDs deterministically to business personas by RFM centroids.

    Standardized centroid columns are [Recency, Frequency, Monetary]:
    - Champions: highest Monetary & Frequency, lowest Recency
    - At-Risk / Dormant: highest Recency, lowest Frequency & Monetary
    - Promising vs Loyalists (remaining two): Promising has lower Recency (more recent),
      while Loyalists have higher Monetary/Frequency.
    """
    remaining = list(range(len(centroids_scaled)))
    # Highest Monetary = Champions
    champ = max(remaining, key=lambda c: centroids_scaled[c, 2] + centroids_scaled[c, 1])
    remaining.remove(champ)
    # Highest Recency & lowest Frequency = At-Risk / Dormant
    dormant = max(remaining, key=lambda c: centroids_scaled[c, 0] - centroids_scaled[c, 2])
    remaining.remove(dormant)
    # Between remaining two: more recent (smaller Recency) = Promising, higher Monetary = Loyalists
    if centroids_scaled[remaining[0], 0] < centroids_scaled[remaining[1], 0]:
        promising, loyal = remaining[0], remaining[1]
    else:
        loyal, promising = remaining[0], remaining[1]
    return {
        champ: 'Champions',
        loyal: 'Loyalists',
        promising: 'Promising',
        dormant: 'At-Risk / Dormant',
    }


def fit_kmeans_ward_pca(profile, k=4, features=RFM_FEATURES):
    """Fit K-Means, Ward Hierarchical Clustering, and PCA on standardized log1p(RFM)."""
    log_rfm = np.log1p(profile[features].to_numpy())
    scaler = StandardScaler().fit(log_rfm)
    scaled = scaler.transform(log_rfm)

    km = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(scaled)
    ward = AgglomerativeClustering(n_clusters=k, linkage='ward').fit(scaled)
    pca = PCA(n_components=min(3, len(features)), random_state=SEED).fit(scaled)

    if k == 4:
        km_map = assign_personas_k4(km.cluster_centers_)
        # Align Ward labels to K-Means personas via greedy centroid matching
        ward_centroids = np.vstack([scaled[ward.labels_ == i].mean(axis=0) for i in range(k)])
        ward_map = assign_personas_k4(ward_centroids)
    else:
        order = np.argsort(-km.cluster_centers_[:, 2], kind='stable')
        km_map = {int(c): f'Segment {rank + 1}' for rank, c in enumerate(order)}
        ward_centroids = np.vstack([scaled[ward.labels_ == i].mean(axis=0) for i in range(k)])
        w_order = np.argsort(-ward_centroids[:, 2], kind='stable')
        ward_map = {int(c): f'Segment {rank + 1}' for rank, c in enumerate(w_order)}

    km_labels = pd.Series(km.labels_, index=profile.index).map(km_map)
    ward_labels = pd.Series(ward.labels_, index=profile.index).map(ward_map)
    pca_coords = pd.DataFrame(
        pca.transform(scaled),
        index=profile.index,
        columns=[f'PC{i + 1}' for i in range(pca.n_components_)],
    )

    spec = {
        'k': k,
        'features': features,
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'centroids': km.cluster_centers_.tolist(),
        'cluster_to_persona': {str(c): p for c, p in km_map.items()},
    }
    return {
        'spec': spec,
        'scaler': scaler,
        'scaled': scaled,
        'kmeans': km,
        'ward': ward,
        'pca': pca,
        'pca_coords': pca_coords,
        'km_labels': km_labels,
        'ward_labels': ward_labels,
    }


def score_segments(profile, spec):
    """Score new customer snapshots using frozen scaler and K-Means centroids."""
    values = np.log1p(profile[spec['features']].to_numpy())
    standardized = (values - np.asarray(spec['mean'])) / np.asarray(spec['scale'])
    centroids = np.asarray(spec['centroids'])
    dist_sq = ((standardized[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    raw_labels = dist_sq.argmin(axis=1)
    mapping = {int(k): v for k, v in spec['cluster_to_persona'].items()}
    return pd.Series([mapping[int(c)] for c in raw_labels], index=profile.index, name='Segment')
