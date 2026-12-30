"""Cleans the raw Olympics data before the app uses it."""
import pandas as pd


def preprocess(df, region_df):
    """Keep Summer Olympics, add country names and one column per medal colour."""
    df = df[df["Season"] == "Summer"]
    # NOC is the 3-letter country code; this adds the country name ("region").
    df = df.merge(region_df, on="NOC", how="left")
    df = df.drop_duplicates()
    # Turns the Medal column into Gold / Silver / Bronze columns holding 0 or 1.
    medals = pd.get_dummies(df["Medal"], dtype=int)
    medals = medals.reindex(columns=["Gold", "Silver", "Bronze"], fill_value=0)
    return pd.concat([df, medals], axis=1)
