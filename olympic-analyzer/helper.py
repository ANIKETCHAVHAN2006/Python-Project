"""All the calculations. app.py only displays what these functions return."""
import numpy as np

# A team event gives one medal row per player. Dropping duplicates on these
# columns makes a team medal count once for the country.
ONE_MEDAL = ["Team", "NOC", "Games", "Year", "City", "Sport", "Event", "Medal"]


def fetch_medal_tally(df, year, country):
    """Medal table for the chosen year and country ('Overall' means all)."""
    medals = df.drop_duplicates(subset=ONE_MEDAL)
    if year != "Overall":
        medals = medals[medals["Year"] == int(year)]
    if country != "Overall":
        medals = medals[medals["region"] == country]

    # One country over all years is listed by year, otherwise by country.
    by_year = year == "Overall" and country != "Overall"
    group = "Year" if by_year else "region"
    table = medals.groupby(group)[["Gold", "Silver", "Bronze"]].sum().reset_index()
    if not by_year:
        table = table.sort_values(["Gold", "Silver", "Bronze"], ascending=False)
    table["total"] = table[["Gold", "Silver", "Bronze"]].sum(axis=1)
    return table


def country_year_list(df):
    """Options for the Year and Country drop-downs."""
    years = ["Overall"] + sorted(df["Year"].unique().tolist())
    countries = ["Overall"] + np.unique(df["region"].dropna()).tolist()
    return years, countries


def data_over_time(df, col):
    """Number of different values of `col` (nations, events...) in each edition."""
    counts = df.drop_duplicates(["Year", col])["Year"].value_counts().sort_index()
    return counts.rename_axis("Edition").reset_index(name=col)


def top_athletes(medal_rows, number):
    """The athletes with the most medals. ID keeps same-named people apart."""
    table = (medal_rows.groupby("ID")
             .agg(Name=("Name", "first"), Medals=("Medal", "count"),
                  Sport=("Sport", "first"), region=("region", "first"))
             .sort_values("Medals", ascending=False))
    return table.head(number).reset_index(drop=True)


def most_successful(df, sport):
    """Top 15 athletes, for one sport or overall."""
    medals = df.dropna(subset=["Medal"])
    if sport != "Overall":
        medals = medals[medals["Sport"] == sport]
    return top_athletes(medals, 15)


def most_successful_countrywise(df, country):
    """Top 10 athletes of one country."""
    medals = df.dropna(subset=["Medal"])
    return top_athletes(medals[medals["region"] == country], 10).drop(columns="region")


def country_medals(df, country):
    """A country's medals, with team medals counted once."""
    medals = df.dropna(subset=["Medal"]).drop_duplicates(subset=ONE_MEDAL)
    return medals[medals["region"] == country]


def yearwise_medal_tally(df, country):
    """Total medals of a country in each year."""
    return country_medals(df, country).groupby("Year")["Medal"].count().reset_index()


def country_event_heatmap(df, country):
    """Sport x year table of a country's medals."""
    return country_medals(df, country).pivot_table(
        index="Sport", columns="Year", values="Medal", aggfunc="count", fill_value=0)


def weight_v_height(df, sport):
    """One row per athlete per sport, showing their best medal."""
    if sport != "Overall":
        df = df[df["Sport"] == sport]
    df = df.assign(Medal=df["Medal"].fillna("No Medal"))
    rank = {"Gold": 0, "Silver": 1, "Bronze": 2, "No Medal": 3}
    df = df.sort_values("Medal", key=lambda column: column.map(rank), kind="stable")
    return df.drop_duplicates(subset=["ID", "Sport"]).dropna(subset=["Height", "Weight"])


def men_vs_women(df):
    """Number of male and female athletes in each edition."""
    athletes = df.drop_duplicates(subset=["Year", "ID"])
    table = athletes.groupby(["Year", "Sex"]).size().unstack(fill_value=0)
    table = table.reindex(columns=["M", "F"], fill_value=0)
    return table.rename(columns={"M": "Male", "F": "Female"}).reset_index()
