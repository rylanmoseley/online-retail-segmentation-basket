"""Train and evaluate a single-SKU association-rule ranker."""
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

MIN_TRAIN_PAIR = 25
MIN_TRAIN_CONFIDENCE = .10
MIN_TRAIN_LIFT = 2.0
TOP_K = 5
SEED = 42


def invoices(sales):
    """Use one dated basket per invoice, with each SKU represented once."""
    return sales.groupby('InvoiceNo', sort=True).agg(
        Date=('InvoiceDate', 'min'),
        CustomerID=('CustomerID', 'first'),
        skus=('StockCode', lambda codes: tuple(sorted(set(codes)))),
    )


def incidence(baskets, catalog):
    columns = {sku: i for i, sku in enumerate(catalog)}
    rows, cols = [], []
    for row, skus in enumerate(baskets.skus):
        for sku in skus:
            if sku in columns:
                rows.append(row)
                cols.append(columns[sku])
    return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                      shape=(len(baskets), len(catalog)))


def fit_rules(train):
    """Mine 1→1 rules with binary invoice support and train-only thresholds."""
    counts = train.skus.explode().value_counts().rename_axis('sku').reset_index(name='count')
    counts = counts.sort_values(['count', 'sku'], ascending=[False, True])
    popularity = counts.sku.tolist()
    catalog = np.array(counts.loc[counts['count'].ge(MIN_TRAIN_PAIR), 'sku'])
    matrix = incidence(train, catalog)
    sku_counts = np.asarray(matrix.sum(axis=0)).ravel()
    pairs = (matrix.T @ matrix).tocoo()
    keep = (pairs.row != pairs.col) & (pairs.data >= MIN_TRAIN_PAIR)
    a, b, ab = pairs.row[keep], pairs.col[keep], pairs.data[keep]
    rules = pd.DataFrame({
        'antecedent': catalog[a],
        'consequent': catalog[b],
        'train_count': ab,
        'train_support': ab / len(train),
        'train_confidence': ab / sku_counts[a],
        'train_lift': (ab / sku_counts[a]) / (sku_counts[b] / len(train)),
    })
    rules = rules.loc[(rules.train_confidence >= MIN_TRAIN_CONFIDENCE)
                      & (rules.train_lift >= MIN_TRAIN_LIFT)]
    order = ['antecedent', 'train_confidence', 'train_count', 'train_lift', 'consequent']
    return rules.sort_values(order, ascending=[True, False, False, False, True]), popularity


def check_rules(rules, holdout):
    """Measure the same directional rules in later invoices without refitting."""
    catalog = list(dict.fromkeys([*rules.antecedent, *rules.consequent]))
    columns = {sku: i for i, sku in enumerate(catalog)}
    matrix = incidence(holdout, catalog)
    sku_counts = np.asarray(matrix.sum(axis=0)).ravel()
    pairs = (matrix.T @ matrix).tocsr()
    a = rules.antecedent.map(columns).to_numpy()
    b = rules.consequent.map(columns).to_numpy()
    counts = np.asarray(pairs[a, b]).ravel() if len(a) else np.array([], dtype=int)
    with np.errstate(divide='ignore', invalid='ignore'):
        conf = counts / sku_counts[a].astype(float)
        lift = conf / (sku_counts[b] / len(holdout))
    return rules.assign(holdout_count=counts, holdout_support=counts / len(holdout),
                        holdout_confidence=conf, holdout_lift=lift)


def _recommend(visible, ranked_candidates, fallback, k):
    """Return at most k different unseen SKUs in priority order."""
    excluded = set(visible)
    for sku in ranked_candidates:
        if sku not in excluded:
            excluded.add(sku)
            yield sku
            k -= 1
            if k == 0:
                return
    for sku in fallback:
        if sku not in excluded:
            yield sku
            k -= 1
            if k == 0:
                return


def evaluate_ranker(holdout, rules, popularity, k=TOP_K):
    """Reveal half the basket, mask a random target, compare on identical carts."""
    rng = np.random.default_rng(SEED)
    by_anchor = defaultdict(list)
    for row in rules.itertuples(index=False):
        by_anchor[row.antecedent].append(row)
    records = []
    for invoice, date, customer, skus in holdout.itertuples():
        if len(skus) < 2:
            continue
        order = rng.permutation(skus)
        target = order[0]
        visible = set(order[1 : 1 + len(skus) // 2])
        matching = [rule for anchor in visible for rule in by_anchor[anchor]
                    if rule.consequent not in visible]
        ranked = sorted(matching, key=lambda rule: (
            -rule.train_confidence, -rule.train_count, -rule.train_lift, rule.consequent))
        baseline = tuple(_recommend(visible, (), popularity, k))
        hybrid = tuple(_recommend(visible, (r.consequent for r in ranked), popularity, k))
        records.append({
            'InvoiceNo': invoice,
            'Date': date,
            'cluster': f'customer:{customer}' if pd.notna(customer) else f'invoice:{invoice}',
            'identified': pd.notna(customer),
            'size': len(skus),
            'target': target,
            'popularity_hit': target in baseline,
            'rules_hit': target in hybrid,
            'rule_covered': bool(ranked),
        })
    return pd.DataFrame(records)


def paired_hit_ci(results, replicates=1000):
    """Percentile bootstrap of the paired difference, clustered by customer."""
    delta = results.rules_hit.astype(int) - results.popularity_hit.astype(int)
    sizes = results.assign(delta=delta).groupby('cluster').delta.agg(['size', 'sum'])
    n, difference = sizes['size'].to_numpy(), sizes['sum'].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(replicates):
        idx = rng.integers(0, len(sizes), len(sizes))
        draws.append(difference[idx].sum() / n[idx].sum())
    return np.quantile(draws, [.025, .975]) * 100
