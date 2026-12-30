"""The web page. Run locally with:  streamlit run app.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts without a screen (needed on a server)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from scipy.stats import gaussian_kde

import helper
import preprocessor

st.set_page_config(page_title="Olympics Analysis", layout="wide")

FOLDER = Path(__file__).parent  # the data files sit next to this file


@st.cache_data  # read the big file once, not on every click
def load_data():
    df = pd.read_csv(FOLDER / "athlete_events.csv.gz")  # pandas unzips it itself
    region_df = pd.read_csv(FOLDER / "noc_regions.csv")
    return preprocessor.preprocess(df, region_df)


def heatmap(table):
    """Draw a numbered heatmap, or a message if there is nothing to show."""
    if table.empty:
        st.write("No medals to show.")
        return
    fig, ax = plt.subplots(figsize=(20, max(4, len(table) * 0.5)))
    sns.heatmap(table, annot=True, fmt="g", ax=ax)
    st.pyplot(fig)
    plt.close(fig)


def age_plot(groups, names, title):
    """Age distribution curves. A curve needs at least two different ages."""
    fig = go.Figure()
    for ages, name in zip(groups, names):
        if ages.nunique() > 1:
            x = np.linspace(ages.min(), ages.max(), 300)
            # gaussian_kde draws a smooth curve through the age counts.
            fig.add_scatter(x=x, y=gaussian_kde(ages)(x), mode="lines", name=name)
    fig.update_layout(height=600, xaxis_title="Age", yaxis_title="Density")
    st.title(title)
    st.plotly_chart(fig)


df = load_data()

# ---------- Sidebar ----------
st.sidebar.title("Olympics Analysis")
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/5/5c/Olympic_rings_without_rims.svg")
user_menu = st.sidebar.radio(
    "Select an Option",
    ("Medal Tally", "Overall Analysis", "Country-wise Analysis", "Athlete wise Analysis"),
)
sport_list = ["Overall"] + sorted(df["Sport"].unique().tolist())

# ---------- Medal tally ----------
if user_menu == "Medal Tally":
    st.sidebar.header("Medal Tally")
    years, countries = helper.country_year_list(df)
    year = st.sidebar.selectbox("Select Year", years)
    country = st.sidebar.selectbox("Select Country", countries)

    if year == "Overall" and country == "Overall":
        st.title("Overall Tally")
    elif country == "Overall":
        st.title(f"Medal Tally in {year} Olympics")
    elif year == "Overall":
        st.title(f"{country} overall performance")
    else:
        st.title(f"{country} performance in {year} Olympics")
    st.dataframe(helper.fetch_medal_tally(df, year, country), hide_index=True)

# ---------- Overall analysis ----------
elif user_menu == "Overall Analysis":
    st.title("Top Statistics")
    stats = {
        "Editions": df["Year"].nunique() - 1,  # 1906 games are not officially counted
        "Hosts": df["City"].nunique(),
        "Sports": df["Sport"].nunique(),
        "Events": df["Event"].nunique(),
        "Nations": df["region"].nunique(),
        "Athletes": df["ID"].nunique(),
    }
    columns = st.columns(3) + st.columns(3)  # two rows of three
    for column, (label, value) in zip(columns, stats.items()):
        column.metric(label, f"{value:,}")

    for col, title in [("region", "Participating Nations over the years"),
                       ("Event", "Events over the years"),
                       ("ID", "Athletes over the years")]:
        data = helper.data_over_time(df, col)
        st.title(title)
        label = {"region": "Nations", "Event": "Events", "ID": "Athletes"}[col]
        st.plotly_chart(px.line(data, x="Edition", y=col, labels={col: label}))

    st.title("No. of Events over time (Every Sport)")
    events = df.drop_duplicates(["Year", "Sport", "Event"])
    heatmap(events.pivot_table(index="Sport", columns="Year", values="Event",
                               aggfunc="count", fill_value=0))

    st.title("Most successful Athletes")
    sport = st.selectbox("Select a Sport", sport_list)
    st.dataframe(helper.most_successful(df, sport), hide_index=True)

# ---------- Country-wise analysis ----------
elif user_menu == "Country-wise Analysis":
    st.sidebar.title("Country-wise Analysis")
    countries = sorted(df["region"].dropna().unique().tolist())
    country = st.sidebar.selectbox("Select a Country", countries)

    st.title(f"{country} Medal Tally over the years")
    st.plotly_chart(px.line(helper.yearwise_medal_tally(df, country), x="Year", y="Medal"))

    st.title(f"{country} excels in the following sports")
    heatmap(helper.country_event_heatmap(df, country))

    st.title(f"Top 10 athletes of {country}")
    st.dataframe(helper.most_successful_countrywise(df, country), hide_index=True)

# ---------- Athlete-wise analysis ----------
else:
    # One row per athlete per medal colour, so every medal winner is included.
    athletes = df.drop_duplicates(subset=["ID"])
    winners = df.drop_duplicates(subset=["ID", "Medal"])

    groups = [athletes["Age"].dropna()]
    groups += [winners[winners["Medal"] == medal]["Age"].dropna()
               for medal in ("Gold", "Silver", "Bronze")]
    age_plot(groups, ["Overall Age", "Gold Medalist", "Silver Medalist", "Bronze Medalist"],
             "Distribution of Age")

    famous_sports = [
        "Basketball", "Judo", "Football", "Tug-Of-War", "Athletics", "Swimming",
        "Badminton", "Sailing", "Gymnastics", "Art Competitions", "Handball",
        "Weightlifting", "Wrestling", "Water Polo", "Hockey", "Rowing", "Fencing",
        "Shooting", "Boxing", "Taekwondo", "Cycling", "Diving", "Canoeing", "Tennis",
        "Golf", "Softball", "Archery", "Volleyball", "Synchronized Swimming",
        "Table Tennis", "Baseball", "Rhythmic Gymnastics", "Rugby Sevens",
        "Beach Volleyball", "Triathlon", "Rugby", "Polo", "Ice Hockey",
    ]
    gold = df[df["Medal"] == "Gold"].drop_duplicates(subset=["ID", "Sport"])
    age_plot([gold[gold["Sport"] == sport]["Age"].dropna() for sport in famous_sports],
             famous_sports, "Distribution of Age wrt Sports (Gold Medalist)")

    st.title("Height Vs Weight")
    sport = st.selectbox("Select a Sport", sport_list)
    data = helper.weight_v_height(df, sport)
    if data.empty:
        st.write("No height and weight data for this sport.")
    else:
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.scatterplot(data=data, x="Weight", y="Height", hue="Medal", style="Sex", s=60, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    st.title("Men Vs Women Participation Over the Years")
    fig = px.line(helper.men_vs_women(df), x="Year", y=["Male", "Female"])
    fig.update_layout(height=600, yaxis_title="Athletes")
    st.plotly_chart(fig)
