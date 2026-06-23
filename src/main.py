# -*- coding: utf-8 -*-
"""DiscreteProject.ipynb
Members:
Arshian Ali (24i-0687)
Huda Ali (24i-0701)
Hadia Sajjad (24i-0552)

The project was done on google colab with all the files connected to Arshian's google drive for easy online access instead of running it locally

Original file is located at
    https://colab.research.google.com/drive/1smZkiToU4iU_rwgRUJTv0ihOGqRSmpLw
"""

import os
import re
import math
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import seaborn as sns
from matplotlib.lines import Line2D


# Use relative paths for local execution
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(BASE_DIR, "data", "raw_data.xlsx")
OUT_DIR = os.path.join(BASE_DIR, "CitySimilarity_outputs")
THRESHOLDS = [0.7]
CATEGORIES_TO_DEMO = [
    "Food Staples & Grains",
    "Meat, Poultry & Dairy",
    "Oils, Condiments & Sweeteners",
    "Fruits & Vegetables",
    "Non-Food Essentials",
    "Utilities & Transport",
    "Clothing & Miscellaneous"
]

ALPHA_EQUAL = True
SAVE_PLOTS = True

os.makedirs(OUT_DIR, exist_ok=True)

# -------------------- HELPERS --------------------
def safe_row_zscore(df_row):
    arr = np.array(df_row, dtype=float)
    if arr.size == 0:
        return pd.Series([0.0] * len(df_row), index=df_row.index)
    mu = np.nanmean(arr)
    sd = np.nanstd(arr, ddof=0)
    if sd == 0 or np.isnan(sd):
        return pd.Series([0.0] * len(df_row), index=df_row.index)
    return pd.Series((arr - mu) / sd, index=df_row.index)

def apply_mapping(product, product_to_category, keyword_category_map):
    if pd.isna(product):
        return np.nan
    p = str(product).strip()
    if p in product_to_category:
        return product_to_category[p]
    for k in product_to_category:
        if k.lower() == p.lower():
            return product_to_category[k]
    for kw, cat in keyword_category_map.items():
        if kw in p.lower():
            return cat
    return np.nan

def compute_centralities_for_graph(G):
    if len(G) == 0 or G.number_of_edges() == 0:
        return {n: {'degree': 0.0, 'closeness': 0.0, 'betweenness': 0.0, 'eigenvector': 0.0} for n in G.nodes()}
    deg = nx.degree_centrality(G)
    clo = nx.closeness_centrality(G)
    btw = nx.betweenness_centrality(G, weight='weight')
    try:
        eig = nx.eigenvector_centrality_numpy(G, weight='weight')
    except Exception:
        eig = {n: float(d) for n, d in dict(G.degree()).items()}
    out = {}
    for n in G.nodes():
        out[n] = {
            'degree': float(deg.get(n, 0.0)),
            'closeness': float(clo.get(n, 0.0)),
            'betweenness': float(btw.get(n, 0.0)),
            'eigenvector': float(eig.get(n, 0.0))
        }
    return out

def correlation_based_weights(df):
    # df: DataFrame where columns are centrality metrics
    c = df.corr().abs()
    w = {}
    for col in c.columns:
        s = c[col].sum() - c.loc[col, col]  # sum of correlations with others
        w[col] = 1.0 / (1.0 + s)
    total = sum(w.values())
    if total == 0:
        return {col: 1.0 / len(c.columns) for col in c.columns}
    return {k: v / total for k, v in w.items()}


#-----------ENTROPY FUNC
def entropy_based_weights(df):
    """
    df: DataFrame of centralities (cities x metrics)
    returns: dictionary of entropy-based weights summing to 1
    """
    # Step 1: normalize each column to [0,1]
    df_norm = df.copy()
    for col in df.columns:
        col_min = df[col].min()
        col_max = df[col].max()
        if col_max == col_min:
            df_norm[col] = 0.0
        else:
            df_norm[col] = (df[col] - col_min) / (col_max - col_min)

    # Step 2: compute proportion for each city
    # p_ij = value_ij / sum_i value_ij
    eps = 1e-12  # avoid log(0)
    p = df_norm / (df_norm.sum(axis=0) + eps)

    # Step 3: compute entropy for each metric
    n = df.shape[0]  # number of cities
    k = 1.0 / np.log(n) if n > 1 else 1.0
    entropy = -k * (p * np.log(p + eps)).sum(axis=0)

    # Step 4: information content
    info_content = 1 - entropy

    # Step 5: normalize to get weights
    w = info_content / info_content.sum()

    return w.to_dict()


# -------------------- CATEGORY MAP --------------------
# mapping plus keyword fallback. Extend product_to_category if needed.
product_to_category = {
    # --- Food Staples & Grains ---
    "Wheat Flour Bag - 20kg": "Food Staples & Grains",
    "Rice Basmati Broken (Average Quality)": "Food Staples & Grains",
    "Rice IRRI-6/9 (Sindh/Punjab)": "Food Staples & Grains",
    "Bread plain (Small Size)": "Food Staples & Grains",
    "Sugar Refined": "Food Staples & Grains",
    "Gur (Average Quality)": "Food Staples & Grains",
    "Cooked Daal at Average Hotel (per plate)": "Food Staples & Grains", # Specific cooked daal

    # --- Meat, Poultry & Dairy ---
    "Beef with Bone (Average Quality)": "Meat, Poultry & Dairy",
    "Mutton (Average Quality)": "Meat, Poultry & Dairy",
    "Chicken Farm Broiler (Live)": "Meat, Poultry & Dairy",
    "Milk fresh (Un-boiled)": "Meat, Poultry & Dairy",
    "Curd (Dahi) Loose": "Meat, Poultry & Dairy",
    "Powdered Milk NIDO 390 gm Polybag": "Meat, Poultry & Dairy",
    "Eggs Hen (Farm) - 1 Dozen": "Meat, Poultry & Dairy",
    "Cooked Beef at Average Hotel (per plate)": "Meat, Poultry & Dairy",

    # --- Oils, Condiments & Sweeteners ---
    "Mustard Oil (Average Quality)": "Oils, Condiments & Sweeteners",
    "Cooking Oil DALDA or Other Similar B": "Oils, Condiments & Sweeteners",
    "Vegetable Ghee DALDA/HABIB 2.5 kg": "Oils, Condiments & Sweeteners",
    "Salt Powdered (NATIONAL/SHAN) 80": "Oils, Condiments & Sweeteners",
    "Chilies Powder NATIONAL 200 gm Pa": "Oils, Condiments & Sweeteners",
    "Tea Lipton Yellow Label 190 gm Pack": "Oils, Condiments & Sweeteners",
    "Tea Prepared Ordinary (per cup)": "Oils, Condiments & Sweeteners",

    # --- Fruits & Vegetables ---
    "Bananas (Kela) Local - 1 Dozen": "Fruits & Vegetables",
    "Potatoes": "Fruits & Vegetables",
    "Onions": "Fruits & Vegetables",
    "Tomatoes": "Fruits & Vegetables",
    "Garlic (Lehsun)": "Fruits & Vegetables",

    # --- Non-Food Essentials ---
    "Sufi Washing Soap 250 gm Cake": "Non-Food Essentials",

    # --- Utilities & Transport ---
    "Hi-Speed Diesel": "Utilities & Transport",
    "Petrol Super": "Utilities & Transport",

    # --- Clothing & Misc ---
    "Long Cloth 57\" Gul Ahmed/Al Karam": "Clothing & Miscellaneous",
    "Shirting (Average Quality)": "Clothing & Miscellaneous",
    "Lawn Printed Gul Ahmed/Al Karam": "Clothing & Miscellaneous",
    "Cigarettes Capstan 20'S Packet": "Clothing & Miscellaneous",
}
keyword_category_map = {
    # Food Staples & Grains
    "wheat": "Food Staples & Grains",
    "flour": "Food Staples & Grains",
    "rice": "Food Staples & Grains",
    "bread": "Food Staples & Grains",
    "pulse": "Food Staples & Grains",
    "daal": "Food Staples & Grains",
    "lentil": "Food Staples & Grains",
    "sugar": "Food Staples & Grains",
    "gur": "Food Staples & Grains",
    "atta": "Food Staples & Grains",

    # Meat, Poultry & Dairy (Egg category merged here for consistency)
    "beef": "Meat, Poultry & Dairy",
    "mutton": "Meat, Poultry & Dairy",
    "chicken": "Meat, Poultry & Dairy",
    "egg": "Meat, Poultry & Dairy",
    "milk": "Meat, Poultry & Dairy",
    "curd": "Meat, Poultry & Dairy",
    "dahi": "Meat, Poultry & Dairy",

    # Oils, Condiments & Sweeteners
    "oil": "Oils, Condiments & Sweeteners",
    "ghee": "Oils, Condiments & Sweeteners",
    "salt": "Oils, Condiments & Sweeteners",
    "tea": "Oils, Condiments & Sweeteners",
    "chili": "Oils, Condiments & Sweeteners",
    "spice": "Oils, Condiments & Sweeteners",
    "masala": "Oils, Condiments & Sweeteners",
    "jam": "Oils, Condiments & Sweeteners",

    # Fruits & Vegetables
    "potato": "Fruits & Vegetables",
    "tomato": "Fruits & Vegetables",
    "onion": "Fruits & Vegetables",
    "apple": "Fruits & Vegetables",
    "banana": "Fruits & Vegetables",
    "garlic": "Fruits & Vegetables",
    "fruit": "Fruits & Vegetables",
    "vegetable": "Fruits & Vegetables",

    # Non-Food Essentials
    "soap": "Non-Food Essentials",
    "toilet": "Non-Food Essentials",
    "washing": "Non-Food Essentials",
    "detergent": "Non-Food Essentials",
    "shampoo": "Non-Food Essentials",

    # Utilities & Transport
    "electric": "Utilities & Transport",
    "petrol": "Utilities & Transport",
    "diesel": "Utilities & Transport",
    "lpg": "Utilities & Transport",
    "gas": "Utilities & Transport",

    # Clothing & Misc
    "shirt": "Clothing & Miscellaneous",
    "cloth": "Clothing & Miscellaneous",
    "shirting": "Clothing & Miscellaneous",
    "lawn": "Clothing & Miscellaneous",
    "shoe": "Clothing & Miscellaneous",
    "notebook": "Clothing & Miscellaneous",
    "cigarette": "Clothing & Miscellaneous",
}

# -------------------- LOAD DATA --------------------
if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(f"Input file not found at {INPUT_PATH}. Upload your Excel to this path.")

df_raw = pd.read_excel(INPUT_PATH)
df_raw.columns = [c.strip() for c in df_raw.columns]

# Expecting at least: City, Product, Price, Month, Year (case-insensitive)
required_cols = ['City','Product','Price','Month','Year']
present_lower = [c.lower() for c in df_raw.columns]
for needed in required_cols:
    if needed.lower() not in present_lower:
        raise ValueError(f"Input missing expected column: {needed}. Found columns: {df_raw.columns.tolist()}")

# Normalize column names to canonical ones
cols_map = {}
for c in df_raw.columns:
    lc = c.lower()
    if lc == 'city': cols_map[c] = 'City'
    elif lc == 'product': cols_map[c] = 'Product'
    elif lc == 'price': cols_map[c] = 'Price'
    elif lc == 'month': cols_map[c] = 'Month'
    elif lc == 'year': cols_map[c] = 'Year'
df_raw = df_raw.rename(columns=cols_map)

# Clean Month -> two-digit where possible, Year -> str, create 'date' as YYYY-MM
df_raw['Month'] = df_raw['Month'].astype(str).str.strip()
month_map = {
    "January":"01","February":"02","March":"03","April":"04","May":"05","June":"06",
    "July":"07","August":"08","September":"09","October":"10","November":"11","December":"12"
}
def month_fix(m):
    if pd.isna(m): return np.nan
    s = str(m).strip()
    if s.isdigit():
        return s.zfill(2)
    s_title = s.title()
    if s_title in month_map:
        return month_map[s_title]
    if len(s_title) >= 3:
        key3 = s_title[:3]
        for k in month_map:
            if k[:3] == key3:
                return month_map[k]
    return np.nan
df_raw['Month'] = df_raw['Month'].apply(month_fix)
df_raw['Year'] = df_raw['Year'].astype(str).str.strip()
df_raw['date'] = df_raw.apply(lambda r: f"{r['Year']}-{r['Month']}" if pd.notna(r['Year']) and pd.notna(r['Month']) else np.nan, axis=1)

# -------------------- PRODUCT -> CATEGORY --------------------
df_raw['category'] = df_raw['Product'].apply(lambda p: apply_mapping(p, product_to_category, keyword_category_map))
unmapped_count = df_raw[df_raw['category'].isna()]['Product'].nunique()
print(f"Unmapped unique products: {unmapped_count}")

# Filter out unmapped categories for downstream steps
df_processed = (
    df_raw[df_raw['category'].notna()]
    .groupby(["City","date","category"], dropna=False)["Price"]
    .mean()
    .reset_index()
    .rename(columns={"Price":"price_index"})
)
print("Processed rows (city-category-date):", len(df_processed))

# -------------------- DETERMINE MODE --------------------
unique_dates = sorted(df_processed['date'].dropna().unique())
years = sorted(set([d.split('-')[0] for d in unique_dates if isinstance(d,str)]))
use_time_based = len(years) >= 2
print("Detected years:", years)
print("Using time-based (multi-year) analysis?", use_time_based)

# -------------------- PER-CATEGORY SIMILARITY MATRICES --------------------
categories = sorted(df_processed['category'].dropna().unique())
if CATEGORIES_TO_DEMO:
    categories = [c for c in categories if c in CATEGORIES_TO_DEMO]
print("Categories processed:", categories)

time_results = {}
for cat in categories:
    sub = df_processed[df_processed['category'] == cat]
    if sub.empty:
        continue
    # pivot City x date (columns are dates)
    mat = sub.pivot(index='City', columns='date', values='price_index').fillna(0)
    mat_norm = mat.apply(lambda r: safe_row_zscore(r), axis=1).fillna(0)
    arr = mat_norm.values.astype(float)
    if arr.shape[0] == 0:
        continue
    sims = cosine_similarity(arr)
    S = pd.DataFrame(sims, index=mat_norm.index, columns=mat_norm.index)
    time_results[cat] = {'matrix': mat_norm, 'similarity': S}

# -------------------- TEMPORAL RELATION: earliest vs latest --------------------
temporal_summary = {}
if use_time_based:
    earliest = sorted(unique_dates)[0]
    latest = sorted(unique_dates)[-1]
    print("Comparing earliest date", earliest, "vs latest date", latest)
    for cat in categories:
        # Build per-year similarity using only rows for that year (so city vectors reflect months of that year)
        def build_year_similarity_matrix(df_proc, category, year):
          """
          Computes city similarity for a year based on mean annual price index level.
          This creates a more stable matrix for the Hasse subset comparison.
          """
          rows = df_proc[(df_proc["category"] == category) & (df_proc["date"].str.startswith(str(year)))]
          if rows.empty:
              return None

          # Calculate the mean price index for the entire year for each city
          city_means = rows.groupby('City')['price_index'].mean()

          if city_means.shape[0] < 2:
              return None

          # Calculate the absolute price difference matrix
          diff_matrix = abs(city_means.values[:, None] - city_means.values)

          # Normalize the differences to create a simple similarity score S between 0 and 1.
          # S = 1 / (1 + |diff|) is a common way to convert distance to similarity.
          # Note: If prices are large, this might still lead to sparse results. We will use a scaling factor.
          # A more robust normalization for comparison is a max-min normalization of the difference

          max_diff = np.max(diff_matrix)
          if max_diff == 0:
              # If all prices are identical, all cities are fully similar (S=1)
              S = pd.DataFrame(1.0, index=city_means.index, columns=city_means.index)
              return S

          # Normalize the difference (distance) to a 0-1 range (0=min dist, 1=max dist)
          normalized_dist = diff_matrix / max_diff

          # Similarity S = 1 - normalized_dist (S=1 for min dist, S=0 for max dist)
          S = 1 - normalized_dist
          S = pd.DataFrame(S, index=city_means.index, columns=city_means.index)

          return S

        S_e = build_year_similarity_matrix(df_processed, cat, earliest)
        S_l = build_year_similarity_matrix(df_processed, cat, latest)

        if S_e is None or S_l is None:
            temporal_summary[cat] = {'earliest': None, 'latest': None, 'subset': None}
            continue


        # threshold graphs at first threshold
        t = THRESHOLDS[0]
        Ge = nx.Graph(); Gl = nx.Graph()
        Ge.add_nodes_from(S_e.index); Gl.add_nodes_from(S_l.index)
        for i in range(len(S_e.index)):
            for j in range(i+1, len(S_e.index)):
                if float(S_e.iloc[i,j]) >= t:
                    Ge.add_edge(S_e.index[i], S_e.index[j], weight=float(S_e.iloc[i,j]))
        for i in range(len(S_l.index)):
            for j in range(i+1, len(S_l.index)):
                if float(S_l.iloc[i,j]) >= t:
                    Gl.add_edge(S_l.index[i], S_l.index[j], weight=float(S_l.iloc[i,j]))

        edges_e = set(tuple(sorted((u,v))) for u,v in Ge.edges())
        edges_l = set(tuple(sorted((u,v))) for u,v in Gl.edges())
        is_subset = edges_e.issubset(edges_l)
        temporal_summary[cat] = {'earliest': Ge, 'latest': Gl, 'subset': is_subset,
                                 'edges_earliest_count': len(edges_e), 'edges_latest_count': len(edges_l)}

# -------------------- CENTRALITIES + WEIGHTING --------------------
centrality_results = {}
weighted_results = {}

for cat, val in time_results.items():
    S = val['similarity']
    cities = list(S.index)
    t = THRESHOLDS[0]
    G = nx.Graph(); G.add_nodes_from(cities)
    for i in range(len(cities)):
        for j in range(i+1, len(cities)):
            sim = float(S.iloc[i,j])
            if sim >= t:
                G.add_edge(cities[i], cities[j], weight=sim)

    centr = compute_centralities_for_graph(G)
    centrality_df = pd.DataFrame.from_dict(centr, orient='index').fillna(0)
    centrality_df.to_csv(os.path.join(OUT_DIR, f"centrality_{re.sub('[^0-9a-zA-Z]+','_',cat)}_thr{t}.csv"))
    centrality_results[cat] = {'graph': G, 'centrality_df': centrality_df, 'similarity': S}

    # weighting: equal & correlation-based
    w_equal = {'degree':0.25, 'closeness':0.25, 'betweenness':0.25, 'eigenvector':0.25}
    w_corr = correlation_based_weights(centrality_df)

    score_eq = (centrality_df * pd.Series(w_equal)).sum(axis=1)
    score_corr = (centrality_df * pd.Series(w_corr)).sum(axis=1)
    weighted_results[cat] = {'equal': score_eq, 'corr': score_corr}

    score_eq.to_csv(os.path.join(OUT_DIR, f"weighted_{re.sub('[^0-9a-zA-Z]+','_',cat)}_equal.csv"))
    score_corr.to_csv(os.path.join(OUT_DIR, f"weighted_{re.sub('[^0-9a-zA-Z]+','_',cat)}_corr.csv"))

    w_entropy = entropy_based_weights(centrality_df)
    score_entropy = (centrality_df * pd.Series(w_entropy)).sum(axis=1)

    # Save scores
    score_entropy.to_csv(os.path.join(OUT_DIR, f"weighted_{re.sub('[^0-9a-zA-Z]+','_',cat)}_entropy.csv"))

    # Add to weighted_results dictionary
    weighted_results[cat]['entropy'] = score_entropy




# -------------------- CATEGORY-LEVEL AGGREGATION (alpha equal) --------------------
overall_scores_equal = None
overall_scores_corr = None
if weighted_results:
    cats = list(weighted_results.keys())
    if ALPHA_EQUAL:
        alpha = {c: 1.0/len(cats) for c in cats}
    else:
        # default to equal if ALPHA_EQUAL False (could add custom logic)
        alpha = {c: 1.0/len(cats) for c in cats}

    all_cities = sorted(set().union(*[weighted_results[c]['equal'].index.tolist() for c in weighted_results]))
    df_eq = pd.DataFrame({c: weighted_results[c]['equal'].reindex(all_cities).fillna(0) for c in weighted_results})
    df_corr = pd.DataFrame({c: weighted_results[c]['corr'].reindex(all_cities).fillna(0) for c in weighted_results})

    overall_scores_equal = (df_eq * pd.Series(alpha)).sum(axis=1)
    overall_scores_corr  = (df_corr * pd.Series(alpha)).sum(axis=1)

    overall_scores_equal.to_csv(os.path.join(OUT_DIR, "overall_scores_equal_alpha.csv"))
    overall_scores_corr.to_csv(os.path.join(OUT_DIR, "overall_scores_corr_alpha.csv"))


# -------------------- BAR CHARTS FOR OVERALL SCORES --------------------
if overall_scores_equal is not None:

    print("Generating bar charts for OVERALL scores...")

    df_overall = pd.DataFrame({
        "equal_alpha": overall_scores_equal,
        "corr_alpha": overall_scores_corr
    })

    df_sorted = df_overall.sort_values("corr_alpha", ascending=False)

    plt.figure(figsize=(12,6))
    sns.barplot(
        x=df_sorted.index,
        y=df_sorted["corr_alpha"],
    )

    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.ylabel("Overall Similarity Score", fontsize=14)
    plt.xlabel("City", fontsize=14)
    plt.title("Overall City Similarity Ranking — Correlation-Weighted (Alpha Equal)", fontsize=16)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "bar_overall_corr_alpha.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Saved overall correlation-weighted bar chart to:", out_path)




# -------------------- SAVE MINIMAL PLOTS --------------------
if SAVE_PLOTS:
    for cat, info in centrality_results.items():
        # heatmap (simple)
        S = info['similarity']

        plt.figure(figsize=(8,6))
        sns.heatmap(
            S,
            cmap='viridis',
            xticklabels=S.columns,
            yticklabels=S.index
        )

        plt.title(f"Cosine similarity \u2014 {cat}")
        plt.tight_layout()
        plt.savefig(os.path.join(
            OUT_DIR,
            f"heatmap_{re.sub('[^0-9a-zA-Z]+','_',cat)}.png"
        ))
        plt.close()


        # thresholded graph
        G = info['graph']
        plt.figure(figsize=(15,12)) # Changed figure size to (15,12)
        pos = nx.spring_layout(G, seed=42, k=0.7) # Slightly increased k for more spacing

        # Retrieve nodes and generate colors for custom legend
        node_list = list(G.nodes())
        num_nodes = len(node_list)
        # Ensure colors are generated based on the actual node list
        colors = [plt.cm.viridis(i/num_nodes) for i in range(num_nodes)]

        # Create legend elements
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label=node,
                   markerfacecolor=colors[i], markersize=10)
            for i, node in enumerate(node_list)
        ]

        # Extract and scale edge weights
        if G.edges():
            edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
            min_weight = min(edge_weights)
            max_weight = max(edge_weights)
            if max_weight > min_weight:
                # Scale weights to a range (e.g., 1 to 5)
                scaled_weights = [((w - min_weight) / (max_weight - min_weight) * 4 + 1) for w in edge_weights]
            else:
                # All weights are the same or only one edge, set to a default size
                scaled_weights = [1.0] * len(edge_weights)
        else:
            scaled_weights = [] # No edges

        # --- Improved graph styling for readability ---
        plt.figure(figsize=(16, 12))
        pos = nx.spring_layout(G, seed=42, k=1.1)   # More spacing between nodes

        node_list = list(G.nodes())
        num_nodes = len(node_list)

        # Softer color scheme (soft blues/greens)
        node_colors = [plt.cm.Blues(0.4 + 0.5*i/num_nodes) for i in range(num_nodes)]

        # Scale edge thickness (but thinner overall)
        if G.edges():
            edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
            min_w, max_w = min(edge_weights), max(edge_weights)
            if max_w > min_w:
                scaled_weights = [((w - min_w) / (max_w - min_w) * 1.5 + 0.4) for w in edge_weights]
            else:
                scaled_weights = [0.7 for _ in edge_weights]
        else:
            scaled_weights = []

        nx.draw_networkx_nodes(
            G, pos,
            node_size=2500,        # Bigger nodes
            node_color=node_colors,
            alpha=0.95,
        )

        nx.draw_networkx_labels(
            G, pos,
            font_size=14,          # Larger text
            font_weight='bold'
        )

        nx.draw_networkx_edges(
            G, pos,
            width=scaled_weights,  # Thinner edges
            alpha=0.65,
            edge_color="black",
        )

        plt.title(f"Thresholded Graph ({THRESHOLDS[0]}) — {cat}", fontsize=18)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"graph_{re.sub('[^0-9a-zA-Z]+','_',cat)}.png"), dpi=300)
        plt.close()



# -------------------- BAR CHARTS FOR EQUAL-WEIGHTED OVERALL SCORES --------------------
if overall_scores_equal is not None:
    print("Generating bar charts for OVERALL equal-weighted scores...")

    df_overall = pd.DataFrame({
        "equal_alpha": overall_scores_equal,
        "corr_alpha": overall_scores_corr
    })

    df_sorted = df_overall.sort_values("equal_alpha", ascending=False)

    plt.figure(figsize=(12,6))
    sns.barplot(
        x=df_sorted.index,
        y=df_sorted["equal_alpha"],
    )

    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.ylabel("Overall Similarity Score", fontsize=14)
    plt.xlabel("City", fontsize=14)
    plt.title("Overall City Similarity Ranking — Equal-Weighted (Alpha Equal)", fontsize=16)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "bar_overall_equal_alpha.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Saved overall equal-weighted bar chart to:", out_path)


# -------------------- PER-CATEGORY COMPARISON CHARTS --------------------
for cat in weighted_results:
    df_w = pd.DataFrame({
        "Equal Weighted": weighted_results[cat]['equal'],
        "Correlation Weighted": weighted_results[cat]['corr'],
        "Entropy Weighted": weighted_results[cat]['entropy'],
    })

    # Sort by Correlation Weighted score for consistent ranking
    df_sorted = df_w.sort_values("Correlation Weighted", ascending=False)

    plt.figure(figsize=(12,6))
    df_sorted.plot(
        kind='bar',
        figsize=(12,6),
        width=0.8,
        rot=45,
        fontsize=12,
        color=['#4C72B0', '#55A868', '#C44E52']
    )

    plt.ylabel("Weighted Score", fontsize=14)
    plt.xlabel("City", fontsize=14)
    plt.title(f"City Ranking by Weighting Method — {cat}", fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.legend(fontsize=12)
    plt.tight_layout()

    out_path = os.path.join(
        OUT_DIR,
        f"bar_weighted_comparison_{re.sub('[^0-9a-zA-Z]+','_',cat)}.png"
    )
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved combined weighted bar chart for {cat}: {out_path}")


# -------------------- IMPROVED FULL HASSE DIAGRAM (TEMPORAL POSET) --------------------
# For each category, build one similarity graph per year, compare all pairs (y_i < y_j),
# keep only immediate cover relations (true Hasse), and plot a readable diagram.

def build_year_similarity_matrix(df_proc, category, year):
    rows = df_proc[(df_proc["category"] == category) & (df_proc["date"].str.startswith(str(year)))]
    if rows.empty:
        return None

    mat = rows.pivot(index="City", columns="date", values="price_index").fillna(0)
    if mat.empty:
        return None

    mat_norm = mat.apply(lambda r: safe_row_zscore(r), axis=1).fillna(0)
    sims = cosine_similarity(mat_norm.values.astype(float))
    S = pd.DataFrame(sims, index=mat_norm.index, columns=mat_norm.index)
    return S


def threshold_graph_from_similarity(S, threshold):
    G = nx.Graph()
    G.add_nodes_from(S.index)
    for i in range(len(S.index)):
        for j in range(i+1, len(S.index)):
            if float(S.iloc[i,j]) >= threshold:
                G.add_edge(S.index[i], S.index[j], weight=float(S.iloc[i,j]))
    return G


def build_temporal_poset(df_proc, category, years, threshold):
    """Return year_graphs and true Hasse edges using transitive reduction."""

    year_graphs = {}
    for y in years:
        S_y = build_year_similarity_matrix(df_proc, category, y)
        if S_y is not None:
            year_graphs[y] = threshold_graph_from_similarity(S_y, threshold)

    sorted_years = sorted(year_graphs.keys())
    covers = []

    # determine subset relations
    for i in range(len(sorted_years)):
        for j in range(i+1, len(sorted_years)):
            y1, y2 = sorted_years[i], sorted_years[j]
            E1 = set(tuple(sorted(e)) for e in year_graphs[y1].edges())
            E2 = set(tuple(sorted(e)) for e in year_graphs[y2].edges())

            if E1.issubset(E2):
                covers.append((y1, y2))

    # TRUE HASSE: remove transitive edges via transitive reduction
    Htemp = nx.DiGraph()
    Htemp.add_edges_from(covers)

    try:
        H_reduced = nx.transitive_reduction(Htemp)
        hasse_edges = list(H_reduced.edges())
    except Exception:
        # fallback: if only 2 nodes, it's fine
        hasse_edges = covers

    return year_graphs, hasse_edges


def draw_hasse(category, years, hasse_edges, output_path):
    plt.figure(figsize=(12, 4))

    # sort for consistent ordering
    years = sorted(years)
    H = nx.DiGraph()

    # Add nodes with index-based "subset" attribute for multipartite layout
    for idx, y in enumerate(years):
        H.add_node(y, subset=idx)

    for a, b in hasse_edges:
        H.add_edge(a, b)

    # clean layout with even horizontal spacing
    pos = nx.multipartite_layout(H, subset_key="subset", align="horizontal")

    # expand spacing
    for i, y in enumerate(years):
        pos[y][0] = i * 2.5  # increase horizontal spacing
        pos[y][1] = 0        # center vertically

    nx.draw(
        H, pos,
        with_labels=True,
        node_size=3800,
        node_color="#A7C7E7",
        font_size=16,
        font_weight="bold",
        arrows=True,
        arrowstyle="-|>",
        arrowsize=25,
        width=2.8
    )

    plt.title(f"Temporal Hasse Diagram — {category}", fontsize=18, pad=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Saved Hasse diagram:", output_path)



# -------------------- RUN IMPROVED HASSE FOR EACH CATEGORY --------------------
if use_time_based:
    for cat in categories:
        print(f"Building temporal Hasse diagram for category: {cat}")

        year_graphs, hasse_edges = build_temporal_poset(
            df_processed, cat, years, THRESHOLDS[0]
        )

        if len(year_graphs) >= 2:
            draw_hasse(
                cat,
                sorted(year_graphs.keys()),
                hasse_edges,
                os.path.join(OUT_DIR, f"hasse_full_{re.sub('[^0-9a-zA-Z]+','_',cat)}.png")
            )


# -------------------- MANIFEST & SUMMARY --------------------
manifest = {
    "categories": list(centrality_results.keys()),
    "threshold": THRESHOLDS[0],
    "outputs_dir": OUT_DIR,
    "detected_years": years,
    "use_time_based": use_time_based
}
pd.Series(manifest).to_csv(os.path.join(OUT_DIR, "manifest.csv"))

print("\n=== Minimal pipeline complete ===")
print("Outputs saved to:", OUT_DIR)
print("Categories processed:", list(centrality_results.keys()))
print("Temporal subset summary (earliest subset of latest?):")
for cat, tinfo in temporal_summary.items():
    print(f" - {cat}: subset? {tinfo['subset']}, edges earliest={tinfo.get('edges_earliest_count')}, latest={tinfo.get('edges_latest_count')}")

# -------------------- END --------------------

