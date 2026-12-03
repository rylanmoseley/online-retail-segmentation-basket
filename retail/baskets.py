"""Market basket analysis via FP-Growth (multi-item) and fast sparse pair mining, plus cart replay evaluation."""
from collections import defaultdict
import re

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from scipy.sparse import csr_matrix

MIN_TRAIN_PAIR = 25
MIN_TRAIN_CONFIDENCE = 0.10
MIN_TRAIN_LIFT = 2.0
SEED = 42

STOP_WORDS = {
    'OF', 'AND', 'THE', 'IN', 'WITH', 'SET', 'PACK', 'RED', 'BLUE', 'PINK',
    'WHITE', 'GREEN', 'BLACK', 'GREY', 'YELLOW', 'PURPLE', 'SILVER', 'GOLD',
    'ORANGE', 'CREAM', 'IVORY', 'BROWN', 'MINI', 'LARGE', 'SMALL', 'MEDIUM',
    'DESIGN', 'STYLE', 'VINTAGE', 'RETROSPOT', 'HEART', 'CHRISTMAS', 'XMAS',
    '6', '12', '20', '3', '4', '2', '50S', "50'S", '60S', "60'S", '70S',
}


def invoices(sales):
    """Aggregate clean merchandise sales into one deduplicated SKU basket per invoice."""
    return sales.groupby('InvoiceNo', sort=True).agg(
        Date=('InvoiceDate', 'min'),
        CustomerID=('CustomerID', 'first'),
        Country=('Country', 'first'),
        GrossGBP=('GrossGBP', 'sum'),
        skus=('StockCode', lambda codes: tuple(sorted(set(codes)))),
    )


def sku_name_lookup(sales):
    """Return modal clean Description per StockCode."""
    return (
        sales.dropna(subset=['Description'])
        .groupby(['StockCode', 'Description'])
        .size()
        .rename('uses')
        .reset_index()
        .sort_values(['uses', 'Description'], ascending=[False, True])
        .drop_duplicates('StockCode')
        .set_index('StockCode')['Description']
        .str.strip()
        .to_dict()
    )


def sku_median_price(sales):
    """Return median UnitPrice per StockCode."""
    return sales.groupby('StockCode')['UnitPrice'].median().to_dict()


def classify_rule_relationship(ant_skus, con_skus, names_map):
    """Classify a rule as 'Set / Variant Bundle' vs 'Cross-Category Complement'."""
    ant_list = [ant_skus] if isinstance(ant_skus, str) else list(ant_skus)
    con_list = [con_skus] if isinstance(con_skus, str) else list(con_skus)

    # Check 4-char SKU prefix overlap (often indicates product line / colorway variants)
    ant_prefixes = {s[:4] for s in ant_list}
    con_prefixes = {s[:4] for s in con_list}
    if ant_prefixes & con_prefixes:
        return 'Set / Variant Bundle'

    def _tokens(sku):
        desc = names_map.get(sku, sku).upper()
        tokens = set(re.findall(r'[A-Z0-9]+', desc)) - STOP_WORDS
        return tokens

    ant_tok = set().union(*[_tokens(s) for s in ant_list])
    con_tok = set().union(*[_tokens(s) for s in con_list])
    jaccard = len(ant_tok & con_tok) / max(1, len(ant_tok | con_tok))
    if jaccard >= 0.30:
        return 'Set / Variant Bundle'
    return 'Cross-Category Complement'


def fit_fpgrowth(train_baskets, min_support=0.008, min_confidence=0.25, min_lift=2.0, max_len=3):
    """Run FP-Growth on deduplicated invoice baskets and extract 1-item and multi-item rules."""
    tx_list = [list(skus) for skus in train_baskets['skus']]
    te = TransactionEncoder()
    encoded = te.fit(tx_list).transform(tx_list, sparse=True)
    df_sparse = pd.DataFrame.sparse.from_spmatrix(encoded, columns=te.columns_)

    freq_itemsets = fpgrowth(df_sparse, min_support=min_support, use_colnames=True, max_len=max_len)
    freq_itemsets['length'] = freq_itemsets['itemsets'].apply(len)

    rules = association_rules(freq_itemsets, metric='lift', min_threshold=min_lift)
    rules = rules[rules['confidence'] >= min_confidence].copy()
    rules['antecedent_len'] = rules['antecedents'].apply(len)
    rules['consequent_len'] = rules['consequents'].apply(len)
    rules['co_invoices'] = np.round(rules['support'] * len(train_baskets)).astype(int)
    rules = rules.sort_values(['lift', 'confidence', 'support'], ascending=False).reset_index(drop=True)
    return freq_itemsets, rules


def check_fpgrowth_rules_holdout(rules, holdout_baskets):
    """Evaluate exact multi-item FP-Growth rules on chronological holdout baskets without refitting."""
    tx_sets = [set(skus) for skus in holdout_baskets['skus']]
    n_holdout = len(tx_sets)
    # Precompute item -> set of basket indices for fast exact evaluation
    inv_idx = defaultdict(set)
    for idx, basket in enumerate(tx_sets):
        for sku in basket:
            inv_idx[sku].add(idx)

    h_sup, h_conf, h_lift, h_cnt = [], [], [], []
    for row in rules.itertuples(index=False):
        ant = list(row.antecedents)
        con = list(row.consequents)
        ant_hits = set.intersection(*(inv_idx[s] for s in ant)) if all(s in inv_idx for s in ant) else set()
        con_hits = set.intersection(*(inv_idx[s] for s in con)) if all(s in inv_idx for s in con) else set()
        both_hits = ant_hits & con_hits
        cnt = len(both_hits)
        sup = cnt / n_holdout
        conf = cnt / len(ant_hits) if ant_hits else np.nan
        con_sup = len(con_hits) / n_holdout
        lift = (conf / con_sup) if (ant_hits and con_sup > 0) else np.nan
        h_cnt.append(cnt)
        h_sup.append(sup)
        h_conf.append(conf)
        h_lift.append(lift)

    return rules.assign(
        holdout_count=h_cnt,
        holdout_support=h_sup,
        holdout_confidence=h_conf,
        holdout_lift=h_lift,
    )


def incidence(baskets, catalog):
    columns = {sku: i for i, sku in enumerate(catalog)}
    rows, cols = [], []
    for row, skus in enumerate(baskets['skus']):
        for sku in skus:
            if sku in columns:
                rows.append(row)
                cols.append(columns[sku])
    return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                      shape=(len(baskets), len(catalog)))


def fit_pair_rules(train, min_pair=MIN_TRAIN_PAIR, min_conf=MIN_TRAIN_CONFIDENCE, min_lift=MIN_TRAIN_LIFT):
    """Mine broad 1->1 rules with binary invoice support for full-catalog cart recommendations."""
    counts = train['skus'].explode().value_counts().rename_axis('sku').reset_index(name='count')
    counts = counts.sort_values(['count', 'sku'], ascending=[False, True])
    popularity = counts['sku'].tolist()
    catalog = np.array(counts.loc[counts['count'].ge(min_pair), 'sku'])
    matrix = incidence(train, catalog)
    sku_counts = np.asarray(matrix.sum(axis=0)).ravel()
    pairs = (matrix.T @ matrix).tocoo()
    keep = (pairs.row != pairs.col) & (pairs.data >= min_pair)
    a, b, ab = pairs.row[keep], pairs.col[keep], pairs.data[keep]
    rules = pd.DataFrame({
        'antecedent': catalog[a],
        'consequent': catalog[b],
        'train_count': ab,
        'train_support': ab / len(train),
        'train_confidence': ab / sku_counts[a],
        'train_lift': (ab / sku_counts[a]) / (sku_counts[b] / len(train)),
    })
    rules = rules.loc[(rules['train_confidence'] >= min_conf) & (rules['train_lift'] >= min_lift)]
    order = ['antecedent', 'train_confidence', 'train_count', 'train_lift', 'consequent']
    return rules.sort_values(order, ascending=[True, False, False, False, True]).reset_index(drop=True), popularity


def check_pair_rules(rules, holdout):
    """Measure the same directional 1->1 rules on chronological holdout invoices."""
    catalog = list(dict.fromkeys([*rules['antecedent'], *rules['consequent']]))
    columns = {sku: i for i, sku in enumerate(catalog)}
    matrix = incidence(holdout, catalog)
    sku_counts = np.asarray(matrix.sum(axis=0)).ravel()
    pairs = (matrix.T @ matrix).tocsr()
    a = rules['antecedent'].map(columns).to_numpy()
    b = rules['consequent'].map(columns).to_numpy()
    counts = np.asarray(pairs[a, b]).ravel() if len(a) else np.array([], dtype=int)
    with np.errstate(divide='ignore', invalid='ignore'):
        conf = counts / sku_counts[a].astype(float)
        lift = conf / (sku_counts[b] / len(holdout))
    return rules.assign(
        holdout_count=counts,
        holdout_support=counts / len(holdout),
        holdout_confidence=conf,
        holdout_lift=lift,
    )


def _recommend(visible, ranked_candidates, fallback, k):
    excluded = set(visible)
    out = []
    for sku in ranked_candidates:
        if sku not in excluded:
            excluded.add(sku)
            out.append(sku)
            if len(out) == k:
                return out
    for sku in fallback:
        if sku not in excluded:
            excluded.add(sku)
            out.append(sku)
            if len(out) == k:
                return out
    return out


def evaluate_ranker(holdout, pair_rules, popularity, fp_multi_rules=None, k_values=(1, 3, 5, 10)):
    """Masked-cart evaluation across multiple K values, comparing Popularity vs 1->1 Rules vs Multi-Item+Pair Hybrid."""
    rng = np.random.default_rng(SEED)
    by_anchor = defaultdict(list)
    for row in pair_rules.itertuples(index=False):
        by_anchor[row.antecedent].append(row)

    # Index multi-item antecedent rules (len==2 -> len==1) for hybrid boost
    multi_by_item = defaultdict(list)
    if fp_multi_rules is not None and not fp_multi_rules.empty:
        sub = fp_multi_rules[(fp_multi_rules['antecedent_len'] == 2) & (fp_multi_rules['consequent_len'] == 1)]
        for row in sub.itertuples(index=False):
            ant_set = frozenset(row.antecedents)
            con_sku = next(iter(row.consequents))
            for item in ant_set:
                multi_by_item[item].append((ant_set, con_sku, row.confidence, row.lift))

    max_k = max(k_values)
    records = []
    for invoice, row in holdout.iterrows():
        skus = row['skus']
        if len(skus) < 2:
            continue
        order = rng.permutation(skus)
        target = order[0]
        visible = set(order[1 : 1 + len(skus) // 2])

        # 1->1 aggregated scoring: sum confidence across matching visible anchors (or max confidence)
        cand_scores = defaultdict(float)
        for anchor in visible:
            for rule in by_anchor[anchor]:
                if rule.consequent not in visible:
                    if rule.train_confidence > cand_scores[rule.consequent]:
                        cand_scores[rule.consequent] = rule.train_confidence
        ranked_1to1 = [sku for sku, _ in sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

        # Multi-item + 1->1 hybrid: boost consequents whose 2-item antecedent is fully present in visible cart
        hybrid_scores = dict(cand_scores)
        if multi_by_item:
            checked_pairs = set()
            for item in visible:
                for ant_set, con_sku, conf, _lift in multi_by_item.get(item, ()):
                    if con_sku not in visible and ant_set not in checked_pairs and ant_set.issubset(visible):
                        checked_pairs.add(ant_set)
                        # Multi-item exact match gets a modest +0.05 tie-break boost without overriding top 1->1 rules
                        hybrid_scores[con_sku] = max(hybrid_scores.get(con_sku, 0.0), conf + 0.05)
        ranked_hybrid = [sku for sku, _ in sorted(hybrid_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

        pop_recs = _recommend(visible, (), popularity, max_k)
        rule_recs = _recommend(visible, ranked_1to1, popularity, max_k)
        hyb_recs = _recommend(visible, ranked_hybrid, popularity, max_k)

        cust = row['CustomerID']
        rec = {
            'InvoiceNo': invoice,
            'Date': row['Date'],
            'CustomerID': cust,
            'cluster': f'customer:{cust}' if pd.notna(cust) else f'invoice:{invoice}',
            'identified': pd.notna(cust),
            'Country': row['Country'],
            'size': len(skus),
            'target': target,
            'rule_covered': bool(ranked_1to1),
            'multi_covered': any(v > 1.0 for v in hybrid_scores.values()),
        }
        for k in k_values:
            rec[f'pop_hit@{k}'] = target in pop_recs[:k]
            rec[f'rule_hit@{k}'] = target in rule_recs[:k]
            rec[f'hybrid_hit@{k}'] = target in hyb_recs[:k]
        # Reciprocal rank
        rec['pop_rr'] = (1.0 / (pop_recs.index(target) + 1)) if target in pop_recs else 0.0
        rec['rule_rr'] = (1.0 / (rule_recs.index(target) + 1)) if target in rule_recs else 0.0
        rec['hybrid_rr'] = (1.0 / (hyb_recs.index(target) + 1)) if target in hyb_recs else 0.0
        records.append(rec)

    return pd.DataFrame(records)


def paired_hit_ci(results, col_a='pop_hit@5', col_b='hybrid_hit@5', replicates=1000):
    """Cluster-bootstrap 95% CI for paired difference (col_b - col_a) in percentage points."""
    delta = results[col_b].astype(int) - results[col_a].astype(int)
    sizes = results.assign(delta=delta).groupby('cluster')['delta'].agg(['size', 'sum'])
    n, difference = sizes['size'].to_numpy(), sizes['sum'].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(replicates):
        idx = rng.integers(0, len(sizes), len(sizes))
        draws.append(difference[idx].sum() / n[idx].sum())
    return np.quantile(draws, [0.025, 0.975]) * 100.0
