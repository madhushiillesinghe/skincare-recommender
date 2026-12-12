"""Recommend skin care products for a skin type and a list of concerns.

Uses the Kaggle "Cosmetics Datasets" (cosmetics.csv, 1,472 Sephora products)
with columns: Label, Brand, Name, Price, Rank, Ingredients,
              Combination, Dry, Normal, Oily, Sensitive
If that file is missing, the small built-in sample catalogue is used.

Scoring = product rating
        + points for ingredients that help the chosen concerns
        + points for ingredients that suit the skin type
        - points for ingredients that may not suit the skin type
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

import config

# ---------- Ingredient knowledge (simple, editable rules) ----------
CONCERN_INGREDIENTS = {
    "acne": ["salicylic acid", "niacinamide", "zinc", "tea tree", "benzoyl peroxide",
             "sulfur", "azelaic acid", "willow bark"],
    "dark spots / uneven tone": ["ascorbic acid", "ascorbyl", "niacinamide", "arbutin",
                                 "kojic acid", "licorice", "glycyrrhiza", "tranexamic acid",
                                 "azelaic acid"],
    "fine lines / ageing": ["retinol", "retinyl", "retinal", "peptide", "bakuchiol",
                            "ascorbic acid", "adenosine"],
    "dryness / dehydration": ["hyaluronic acid", "sodium hyaluronate", "glycerin", "ceramide",
                              "squalane", "shea butter", "butyrospermum", "urea",
                              "panthenol"],
    "redness": ["centella", "madecassoside", "allantoin", "panthenol", "oat", "avena",
                "bisabolol", "green tea", "camellia sinensis", "aloe"],
    "large pores / oil control": ["niacinamide", "salicylic acid", "kaolin", "bentonite",
                                  "clay", "zinc", "charcoal"],
    "dullness": ["glycolic acid", "lactic acid", "mandelic acid", "ascorbic acid",
                 "niacinamide", "papain", "papaya"],
    "sun protection": ["zinc oxide", "titanium dioxide", "avobenzone", "octinoxate",
                       "homosalate", "octocrylene", "spf"],
}

SKIN_GOOD = {
    "dry": ["ceramide", "hyaluronic", "glycerin", "squalane", "shea", "butyrospermum",
            "cholesterol", "panthenol"],
    "oily": ["niacinamide", "salicylic acid", "kaolin", "clay", "zinc", "green tea"],
    "combination": ["niacinamide", "hyaluronic", "glycerin", "green tea"],
    "normal": ["glycerin", "hyaluronic", "niacinamide", "ceramide"],
    "sensitive": ["centella", "allantoin", "panthenol", "oat", "avena", "bisabolol",
                  "ceramide"],
}

SKIN_AVOID = {
    "dry": ["alcohol denat", "sd alcohol", "witch hazel", "menthol"],
    "oily": ["coconut oil", "cocos nucifera", "cocoa butter", "theobroma",
             "isopropyl myristate", "mineral oil"],
    "combination": ["coconut oil", "cocos nucifera", "alcohol denat"],
    "normal": [],
    "sensitive": ["fragrance", "parfum", "alcohol denat", "sd alcohol", "menthol",
                  "peppermint", "eucalyptus", "lavender", "citrus", "limonene",
                  "linalool", "essential oil"],
}

# Product categories in cosmetics.csv -> routine step names
ROUTINE_STEPS = {
    "Cleanser": "Cleanser",
    "Treatment": "Treatment / Serum",
    "Moisturizer": "Moisturizer",
    "Sun protect": "Sunscreen",
    "Eye cream": "Eye cream",
    "Face Mask": "Face mask (1-2x per week)",
}


@dataclass
class UserProfile:
    skin_type: str                      # dry | normal | oily | combination
    is_sensitive: bool = False
    concerns: tuple[str, ...] = ()
    max_price: float | None = None


# ---------- Loading ----------
def load_products(path=None) -> tuple[pd.DataFrame, str]:
    """Return (products, source_name)."""
    if path is None:
        path = config.PRODUCTS_CSV if config.PRODUCTS_CSV.exists() else config.SAMPLE_PRODUCTS_CSV
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"label", "brand", "name", "price", "rank", "ingredients",
                "combination", "dry", "normal", "oily", "sensitive"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df["ingredients"] = df["ingredients"].fillna("").astype(str)
    df["ingredients_lc"] = df["ingredients"].str.lower()
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce").fillna(0)
    for col in config.SKIN_TYPES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    # Some rows have no ingredient list ("#NAME?" / "No Info") - drop them
    df = df[df["ingredients_lc"].str.len() > 20].reset_index(drop=True)
    source = "Kaggle cosmetics.csv" if path == config.PRODUCTS_CSV else "built-in sample catalogue"
    return df, source


def _matches(text: str, words: list[str]) -> list[str]:
    return [w for w in words if re.search(r"\b" + re.escape(w), text)]


# ---------- Scoring ----------
def score_products(df: pd.DataFrame, user: UserProfile) -> pd.DataFrame:
    skin = user.skin_type.lower()
    mask = df[skin] == 1
    if user.is_sensitive:
        mask &= df["sensitive"] == 1
    cand = df[mask].copy()
    # Sunscreens are often not tagged for every skin type; keep them in as a step
    if cand.empty:
        cand = df[df[skin] == 1].copy()
    if user.max_price:
        cand = cand[cand["price"] <= user.max_price]

    good_words = SKIN_GOOD.get(skin, []) + (SKIN_GOOD["sensitive"] if user.is_sensitive else [])
    avoid_words = SKIN_AVOID.get(skin, []) + (SKIN_AVOID["sensitive"] if user.is_sensitive else [])

    scores, reasons, warnings = [], [], []
    for ing in cand["ingredients_lc"]:
        concern_hits = {}
        for c in user.concerns:
            hits = _matches(ing, CONCERN_INGREDIENTS.get(c, []))
            if hits:
                concern_hits[c] = hits
        good = _matches(ing, good_words)
        bad = _matches(ing, avoid_words)
        # each concern helped: 1 point, +0.5 per extra helpful ingredient (max +1)
        concern_pts = sum(1.0 + 0.5 * min(len(h) - 1, 2) for h in concern_hits.values())
        s = 1.5 * concern_pts + 0.4 * min(len(good), 3) - 0.8 * min(len(bad), 3)
        scores.append(s)
        r = [f"{c}: {', '.join(h[:3])}" for c, h in concern_hits.items()]
        if good:
            r.append(f"suits your skin: {', '.join(good[:3])}")
        reasons.append("; ".join(r))
        warnings.append(", ".join(bad[:3]))

    cand["match_score"] = scores
    cand["why"] = reasons
    cand["watch_out"] = warnings
    # rating (0-5) counts too, so well-reviewed products rise
    cand["final_score"] = cand["match_score"] + 0.6 * cand["rank"]
    return cand.sort_values("final_score", ascending=False)


def recommend(df: pd.DataFrame, user: UserProfile, per_category: int = 3) -> dict:
    """Return {routine step name: DataFrame of top products}."""
    ranked = score_products(df, user)
    out = {}
    for label, step in ROUTINE_STEPS.items():
        part = ranked[ranked["label"].str.lower() == label.lower()].head(per_category)
        if not part.empty:
            out[step] = part[["brand", "name", "price", "rank", "final_score",
                              "why", "watch_out", "ingredients"]]
    return out


def build_routine(user: UserProfile) -> dict:
    """Simple morning / night routine text for the skin type."""
    skin = user.skin_type
    am = ["Gentle cleanser" if skin in ("dry", "normal") else "Foaming / gel cleanser"]
    pm = ["Cleanser (double-cleanse if you wore sunscreen or makeup)"]
    if "acne" in user.concerns or "large pores / oil control" in user.concerns:
        pm.append("Treatment with salicylic acid or niacinamide (start 3 nights a week)")
    if "dark spots / uneven tone" in user.concerns or "dullness" in user.concerns:
        am.append("Vitamin C serum")
    if "fine lines / ageing" in user.concerns:
        pm.append("Retinol (start 2 nights a week; not on the same night as acids)")
    if "redness" in user.concerns or user.is_sensitive:
        am.append("Soothing serum (centella / panthenol)")
    am.append({"dry": "Rich cream with ceramides",
               "oily": "Light oil-free gel moisturizer",
               "combination": "Light lotion (a bit more on dry areas)",
               "normal": "Light moisturizer"}.get(skin, "Moisturizer"))
    pm.append({"dry": "Rich cream or a few drops of squalane",
               "oily": "Light gel moisturizer",
               "combination": "Lotion",
               "normal": "Moisturizer"}.get(skin, "Moisturizer"))
    am.append("Sunscreen SPF 30+ (every day, re-apply every 2 hours outdoors)")
    tips = []
    if user.is_sensitive:
        tips.append("Patch-test new products on your inner arm for 48 hours first.")
    tips.append("Add one new product at a time, two weeks apart.")
    return {"Morning": am, "Night": pm, "Tips": tips}


# ---------- Similar products (content-based, by ingredients) ----------
def similar_products(df: pd.DataFrame, product_name: str, top_n: int = 5) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    idx = df.index[df["name"].str.lower() == product_name.lower()]
    if len(idx) == 0:
        raise ValueError(f"Product not found: {product_name}")
    i = idx[0]
    vec = TfidfVectorizer(tokenizer=lambda s: [t.strip() for t in s.split(",") if t.strip()],
                          token_pattern=None, lowercase=False)
    m = vec.fit_transform(df["ingredients_lc"])
    sims = cosine_similarity(m[i], m).ravel()
    same_cat = df["label"] == df.loc[i, "label"]
    res = df.assign(similarity=sims)[same_cat].drop(index=i)
    return res.sort_values("similarity", ascending=False).head(top_n)[
        ["brand", "name", "price", "rank", "similarity"]]
