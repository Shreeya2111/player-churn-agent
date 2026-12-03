# the features again, in plain python and one row at a time. slow on purpose and easy to read.
# the tests compare it with the SQL.
import pandas as pd

CITIES = {"Orgrimmar", "Undercity", "Thunder Bluff", "Silvermoon City", "Shattrath City", "Dalaran",
          "Ironforge", "Stormwind City", "The Exodar", "達納蘇斯"}
DAY = pd.Timedelta(days=1)


def last_guild(samples):
    g = samples.sort_values("ts").guild.iloc[-1]
    return None if pd.isna(g) else int(g)


def slow_row(mine, week):
    # mine: all samples of one character. returns the features that only need that character
    mine = mine.sort_values("ts").reset_index(drop=True)
    mine["week"] = mine.ts.dt.normalize() - pd.to_timedelta(mine.ts.dt.weekday, unit="D")
    now = mine[mine.week == week]
    week_end = week + 7 * DAY

    sessions = []
    for t in now.ts:
        if sessions and t - sessions[-1][1] <= pd.Timedelta(minutes=20):
            sessions[-1][1] = t
        else:
            sessions.append([t, t])
    gaps = [(b[0] - a[1]).total_seconds() / 3600 for a, b in zip(sessions, sessions[1:])]

    def in_weeks(first, last):  # samples from the week `first` weeks back to `last` weeks back
        return mine[(mine.week >= week - 7 * first * DAY) & (mine.week <= week - 7 * last * DAY)]

    def gained(w):
        this = mine[mine.week == w]
        before = mine[mine.week < w]
        start = before.level.iloc[-1] if len(before) else this.level.iloc[0]
        return max(int(this.level.iloc[-1]) - int(start), 0)

    changes = 0
    for i in range(1, len(mine)):
        a, b = mine.guild.iloc[i - 1], mine.guild.iloc[i]
        different = (pd.isna(a) != pd.isna(b)) or (not pd.isna(a) and a != b)
        changes += int(different and week - 21 * DAY <= mine.week.iloc[i] <= week)

    cap = 80 if week + 6 * DAY >= pd.Timestamp("2008-11-18") else 70 if week + 6 * DAY >= pd.Timestamp("2007-04-03") else 60
    zones = now.zone.dropna()
    prev4 = in_weeks(4, 1)
    return {
        "n_sessions": len(sessions),
        "minutes": 10 * len(now),
        "active_days": now.ts.dt.date.nunique(),
        "days_since_last_seen": (week_end - now.ts.max()) / DAY,
        "longest_gap_hours": max(gaps) if gaps else None,
        "minutes_4w": 10 * len(in_weeks(3, 0)),
        "minutes_trend": 10 * len(now) - 10 * len(prev4) / 4,
        "weeks_active_prev4": prev4.week.nunique(),
        "tenure_days": (week_end - mine.ts.min().normalize()).days,
        "evening_share": (now.ts.dt.hour >= 18).mean(),
        "night_share": (now.ts.dt.hour < 6).mean(),
        "level": int(now.level.max()),
        "levels_gained": gained(week),
        "levels_gained_4w": sum(gained(w) for w in in_weeks(3, 0).week.unique()),
        "at_max_level": int(now.level.max() >= cap),
        "in_guild": int(last_guild(now) is not None),
        "guild_changes_4w": changes,
        "n_zones": zones.nunique(),
        "city_share": zones.isin(CITIES).mean() if len(zones) else None,
        "week_of_year": week.isocalendar()[1],
        "wotlk_launch": int(week >= pd.Timestamp("2008-11-17")),
    }


def week_guilds(obs):
    # one row per (character, week): the guild at the last sample of that week
    o = obs.sort_values("ts").copy()
    o["week"] = o.ts.dt.normalize() - pd.to_timedelta(o.ts.dt.weekday, unit="D")
    last = o.drop_duplicates(["player_id", "week"], keep="last")
    return last[["player_id", "week", "guild"]]


def slow_guild(guilds, labels, guild, week):
    # guilds: output of week_guilds, labels: player_weeks_all. returns (guild_size, guild_churn_rate)
    if guild is None:
        return 0, None
    size = int(((guilds.week == week) & (guilds.guild == guild)).sum())
    closed = labels[labels.use_28 & (labels.week <= week - 35 * DAY)].merge(guilds, on=["player_id", "week"])
    if len(closed) == 0:
        return size, None
    overall = closed.churn_28.mean()
    own = closed[closed.guild == guild]
    return size, (own.churn_28.sum() + 20 * overall) / (len(own) + 20)
