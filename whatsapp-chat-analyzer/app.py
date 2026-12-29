"""The web page. Run locally with:  streamlit run app.py"""
import matplotlib

matplotlib.use("Agg")  # draw charts without a screen (needed on a server)

import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

import helper
import preprocessor

st.set_page_config(page_title="WhatsApp Chat Analyzer", layout="wide")


def show(fig):
    """Display a matplotlib figure, then close it to free memory."""
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def line_chart(x, y, color):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y, color=color)
    ax.tick_params(axis="x", rotation=90)
    show(fig)


def bar_chart(x, y, color):
    fig, ax = plt.subplots()
    ax.bar(x, y, color=color)
    ax.tick_params(axis="x", rotation=90)
    show(fig)


# ---------- Sidebar: upload the chat and pick a person ----------
st.sidebar.title("WhatsApp Chat Analyzer")
uploaded_file = st.sidebar.file_uploader("Choose an exported chat (.txt)", type="txt")

if uploaded_file is None:
    st.info("Export a chat from WhatsApp (Without media) and upload the .txt file in the sidebar.")
    st.stop()

# utf-8-sig also removes the hidden marker some files have at the start.
data = uploaded_file.getvalue().decode("utf-8-sig", errors="replace")
df = preprocessor.preprocess(data)

if df.empty:
    st.error("No messages were recognised. Please upload a WhatsApp chat export.")
    st.stop()

user_list = sorted(user for user in df["user"].unique() if user != "group_notification")
selected_user = st.sidebar.selectbox("Show analysis for", ["Overall"] + user_list)

if not st.sidebar.button("Show Analysis"):
    st.stop()

if helper.filter_user(selected_user, df).empty:
    st.warning("No messages to analyse.")
    st.stop()

# ---------- Top statistics ----------
st.title("Top Statistics")
stats = helper.fetch_stats(selected_user, df)
labels = ["Total Messages", "Total Words", "Media Shared", "Links Shared"]
for column, label, value in zip(st.columns(4), labels, stats):
    column.metric(label, value)

# ---------- Timelines ----------
st.title("Monthly Timeline")
timeline = helper.monthly_timeline(selected_user, df)
line_chart(timeline["time"], timeline["message"], "green")

st.title("Daily Timeline")
daily = helper.daily_timeline(selected_user, df)
line_chart(daily["only_date"], daily["message"], "black")

# ---------- Activity ----------
st.title("Activity Map")
col1, col2 = st.columns(2)
with col1:
    st.header("Most busy day")
    busy_day = helper.week_activity_map(selected_user, df)
    bar_chart(busy_day.index, busy_day.values, "purple")
with col2:
    st.header("Most busy month")
    busy_month = helper.month_activity_map(selected_user, df)
    bar_chart(busy_month.index, busy_month.values, "orange")

st.title("Weekly Activity Map")
fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(helper.activity_heatmap(selected_user, df), ax=ax)
ax.set_xlabel("Time (12-hour)")
ax.set_ylabel("")
show(fig)

# ---------- Busiest people (whole group only) ----------
if selected_user == "Overall" and user_list:
    st.title("Most Busy Users")
    top, table = helper.most_busy_users(df)
    col1, col2 = st.columns(2)
    with col1:
        bar_chart(top.index, top.values, "red")
    with col2:
        st.dataframe(table, hide_index=True)

# ---------- Words ----------
st.title("Wordcloud")
cloud = helper.create_wordcloud(selected_user, df)
if cloud is None:
    st.write("Not enough words to make a word cloud.")
else:
    st.image(cloud.to_array())

st.title("Most Common Words")
common = helper.most_common_words(selected_user, df)
if common.empty:
    st.write("No words found.")
else:
    st.bar_chart(common, x="word", y="count", horizontal=True, sort="-count")

# ---------- Emojis ----------
st.title("Emoji Analysis")
emoji_df = helper.emoji_helper(selected_user, df)
if emoji_df.empty:
    st.write("No emojis found.")
else:
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(emoji_df, hide_index=True)
    with col2:
        # Drawn by the browser, so emojis display properly (matplotlib shows boxes).
        st.bar_chart(emoji_df.head(10), x="emoji", y="count", sort="-count")

# ---------- Messages with 12-hour time ----------
st.title("Messages")
messages = helper.filter_user(selected_user, df)[["only_date", "time_12h", "user", "message"]]
messages.columns = ["Date", "Time", "User", "Message"]
st.dataframe(messages, hide_index=True)
