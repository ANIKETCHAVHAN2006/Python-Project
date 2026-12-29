"""All the calculations. app.py only displays what these functions return."""
from collections import Counter
from pathlib import Path

import emoji
import pandas as pd
from urlextract import URLExtract
from wordcloud import WordCloud

from preprocessor import period_label

extract = URLExtract()

# Full path, so the file is found no matter which folder the app is started from.
STOP_WORDS_FILE = Path(__file__).with_name("stop_hinglish.txt")

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def load_stop_words():
    """Read common words to ignore, one per line. Lines starting with # are comments."""
    lines = STOP_WORDS_FILE.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def filter_user(selected_user, df):
    """Keep only the chosen person's messages ('Overall' keeps everything)."""
    return df if selected_user == "Overall" else df[df["user"] == selected_user]


def is_media(messages):
    """True for placeholders such as '<Media omitted>' or 'image omitted'."""
    pattern = r"^(?:<Media omitted>|(?:image|video|audio|sticker|GIF|document) omitted)$"
    return messages.str.match(pattern)


def text_messages(selected_user, df):
    """Only real typed messages: no notifications, media or deleted messages."""
    df = filter_user(selected_user, df)
    deleted = df["message"].isin(["This message was deleted", "You deleted this message"])
    keep = (df["user"] != "group_notification") & ~is_media(df["message"]) & ~deleted
    return df[keep]


def meaningful_words(selected_user, df):
    """All words from typed messages, minus the stop words."""
    stop_words = load_stop_words()
    return [word
            for message in text_messages(selected_user, df)["message"]
            for word in message.lower().split()
            if word not in stop_words]


def fetch_stats(selected_user, df):
    """Return (messages, words, media files, links)."""
    chosen = filter_user(selected_user, df)
    chosen = chosen[chosen["user"] != "group_notification"]
    typed = text_messages(selected_user, df)["message"]
    words = sum(len(message.split()) for message in typed)
    links = sum(len(extract.find_urls(message)) for message in typed)
    return len(chosen), words, int(is_media(chosen["message"]).sum()), links


def most_busy_users(df):
    """Top 5 senders, plus every sender's share of messages in percent."""
    counts = df[df["user"] != "group_notification"]["user"].value_counts()
    percent = (counts / counts.sum() * 100).round(2)
    table = percent.rename_axis("name").reset_index(name="percent")
    return counts.head(), table


def create_wordcloud(selected_user, df):
    """Word cloud image, or None if there are no words to draw."""
    words = meaningful_words(selected_user, df)
    if not words:
        return None
    cloud = WordCloud(width=500, height=500, min_font_size=10, background_color="white")
    return cloud.generate_from_frequencies(Counter(words))


def most_common_words(selected_user, df):
    """The 20 most used words."""
    counts = Counter(meaningful_words(selected_user, df))
    return pd.DataFrame(counts.most_common(20), columns=["word", "count"])


def emoji_helper(selected_user, df):
    """Count each emoji. emoji_list also handles multi-part emojis correctly."""
    found = [item["emoji"]
             for message in filter_user(selected_user, df)["message"]
             for item in emoji.emoji_list(message)]
    return pd.DataFrame(Counter(found).most_common(), columns=["emoji", "count"])


def monthly_timeline(selected_user, df):
    """Messages per month, oldest first."""
    df = filter_user(selected_user, df)
    timeline = df.groupby(["year", "month_num", "month"]).size().reset_index(name="message")
    timeline["time"] = timeline["month"] + "-" + timeline["year"].astype(str)
    return timeline


def daily_timeline(selected_user, df):
    """Messages per day."""
    return filter_user(selected_user, df).groupby("only_date").size().reset_index(name="message")


def week_activity_map(selected_user, df):
    """Messages per weekday, Monday to Sunday."""
    return filter_user(selected_user, df)["day_name"].value_counts().reindex(DAYS, fill_value=0)


def month_activity_map(selected_user, df):
    """Messages per month name, January to December."""
    counts = filter_user(selected_user, df)["month"].value_counts()
    return counts.reindex(MONTHS).dropna()


def activity_heatmap(selected_user, df):
    """Weekday x hour table, with hours in order from 12 AM to 11 PM."""
    df = filter_user(selected_user, df)
    table = df.pivot_table(index="day_name", columns="period", values="message", aggfunc="count")
    columns = [period_label(hour) for hour in range(24)]
    return table.reindex(index=DAYS, columns=columns).fillna(0)
