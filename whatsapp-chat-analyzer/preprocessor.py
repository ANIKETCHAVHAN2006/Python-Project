"""Turns the raw text of an exported WhatsApp chat into a pandas DataFrame."""
import re

import pandas as pd

# One pattern for the date and time that starts every message. It accepts:
#   Android: 29/12/26, 9:15 pm - Name: message
#   iPhone:  [29/12/26, 9:15:33 PM] Name: message
#   24-hour: 29/12/2026, 21:15 - Name: message
# re.MULTILINE with ^ means a date typed inside a message is not treated as a new one.
MESSAGE_START = re.compile(
    r"^\[?(\d{1,2}/\d{1,2}/\d{2,4}),?\s+"        # 1: date
    r"(\d{1,2}):(\d{2})(?::\d{2})?"              # 2: hour, 3: minute (seconds ignored)
    r"(?:\s*([AaPp])\.?\s?[Mm]\.?)?"             # 4: "a" or "p" from AM/PM, if present
    r"(?:\]\s*|\s+-\s+)",                        # end of the timestamp
    re.MULTILINE,
)

# The sender's name is the text before the first ": " on the first line.
SENDER = re.compile(r"^([^:\n]{1,60}?):\s")


def hour_label(hour):
    """Convert a 0-23 hour into 12-hour text, e.g. 0 -> '12 AM', 15 -> '3 PM'."""
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def period_label(hour):
    """One-hour slot used by the heatmap, e.g. 23 -> '11 PM - 12 AM'."""
    return f"{hour_label(hour)} - {hour_label((hour + 1) % 24)}"


def parse_dates(dates):
    """Convert date strings, working out whether the chat is day/month or month/day."""
    parts = pd.Series(dates, dtype="str").str.split("/", expand=True).astype(int)
    # A second number above 12 can only be a day, so the phone uses month/day.
    # Otherwise day/month is assumed (the usual format in India).
    month_first = (parts[1] > 12).any()
    day, month = (parts[1], parts[0]) if month_first else (parts[0], parts[1])
    year = parts[2].where(parts[2] >= 100, parts[2] + 2000)  # 26 -> 2026
    return pd.to_datetime(dict(year=year, month=month, day=day), errors="coerce")


def preprocess(data):
    """Return one row per message. An empty DataFrame means nothing was recognised."""
    # Newer exports contain invisible characters and special spaces before AM/PM.
    data = data.replace("\u200e", "").replace("\u202f", " ").replace("\xa0", " ")
    data = data.replace("\r\n", "\n")

    matches = list(MESSAGE_START.finditer(data))
    if not matches:
        return pd.DataFrame()

    dates, hours, minutes, users, messages = [], [], [], [], []
    for i, match in enumerate(matches):
        date, hour, minute, am_pm = match.groups()
        hour = int(hour)
        if am_pm:  # convert 12-hour to 0-23 for correct sorting and counting
            hour = hour % 12 + (12 if am_pm.lower() == "p" else 0)

        # The message runs until the next timestamp (it may span several lines).
        end = matches[i + 1].start() if i + 1 < len(matches) else len(data)
        body = data[match.end():end].strip()

        sender = SENDER.match(body)
        if sender:
            users.append(sender.group(1))
            messages.append(body[sender.end():].strip())
        else:  # lines such as "X added Y" have no sender
            users.append("group_notification")
            messages.append(body)

        dates.append(date)
        hours.append(hour)
        minutes.append(int(minute))

    df = pd.DataFrame({"user": users, "message": messages, "hour": hours, "minute": minutes})
    df["date"] = (parse_dates(dates)
                  + pd.to_timedelta(df["hour"], unit="h")
                  + pd.to_timedelta(df["minute"], unit="min"))
    df = df.dropna(subset=["date"]).reset_index(drop=True)  # skip impossible dates

    # Extra columns used by the charts.
    df["only_date"] = df["date"].dt.date
    df["year"] = df["date"].dt.year
    df["month_num"] = df["date"].dt.month
    df["month"] = df["date"].dt.month_name()
    df["day"] = df["date"].dt.day
    df["day_name"] = df["date"].dt.day_name()
    df["time_12h"] = df["date"].dt.strftime("%I:%M %p")  # e.g. 09:15 PM
    df["period"] = df["hour"].apply(period_label)
    return df
