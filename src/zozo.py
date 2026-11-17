"""Shared helpers for the ZOZO notebooks."""
import pandas as pd
import numpy as np

UF = ["user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3"]
CAMPAIGNS = ["all", "men", "women"]
RAW = "data/raw/extracted/open_bandit_dataset"


def load(path="data/obd_slim.parquet"):
    """Load the slim table, drop exact duplicate rows, and add a UTC day column."""
    df = pd.read_parquet(path)
    for c in ["policy", "campaign"] + UF:
        df[c] = df[c].astype(str)
    df = df[~df.duplicated()].reset_index(drop=True)
    df["day"] = df["timestamp"].str[:10]
    return df


def align_user_features(df):
    """The Random and bandit files hash one level of each user feature differently. It is
    the same visitors in all four (35% of all-items rows, 29% of men's, 23% of women's; 30% overall) features, so it looks like users with no profile
    data. Within each campaign (hashes also differ across campaigns), map each bandit-only
    hash to the Random-only hash with the closest share, label that level 'unknown', and
    label the rest by share within the campaign: 'L1' = largest known level, and so on."""
    df = df.copy()
    for f in UF:
        out = pd.Series(index=df.index, dtype=object)
        for c in df.campaign.unique():
            m = df.campaign == c
            r = df[m & (df.policy == "random")][f].value_counts(normalize=True)
            b = df[m & (df.policy == "bts")][f].value_counts(normalize=True)
            r_only, b_only = r[~r.index.isin(b.index)], b[~b.index.isin(r.index)]
            col = df.loc[m, f].copy()
            unknown = set()
            if len(r_only):
                big = r_only.idxmax()
                unknown.add(big)
                mapping = {h: (big if abs(share - r_only.max()) < 0.02 else (r_only - share).abs().idxmin())
                           for h, share in b_only.items()}
                col[df.policy[m] == "bts"] = col[df.policy[m] == "bts"].replace(mapping)
            order = [h for h in col.value_counts().index if h not in unknown]
            labels = {h: f"L{i+1}" for i, h in enumerate(order)}
            labels.update({h: "unknown" for h in unknown})
            out[m] = col.map(labels)
        df[f] = out
    return df


def item_context(campaign):
    return pd.read_csv(f"{RAW}/random/{campaign}/item_context.csv", index_col=0)
