import numpy as np
import pandas as pd


def clean_and_build(df, history_df, movies_df, alpha=10):
    """Очистка данных и построение признаков без утечки из будущего."""
    df = df.drop_duplicates(subset=['userId', 'movieId']).copy()
    df = df[df['rating'].between(0.5, 5.0)]
    df[['userId', 'movieId']] = df[['userId', 'movieId']].astype(int)

    history = history_df.sort_values('timestamp').copy()

    ts = history['timestamp'].to_numpy()
    ratings = history['rating'].to_numpy()
    sums = np.r_[0, ratings.cumsum()]

    user_stats = {}
    for key, group in history.groupby('userId'):
        user_stats[key] = (
            group['timestamp'].to_numpy(),
            np.r_[0, group['rating'].cumsum()]
        )

    movie_stats = {}
    for key, group in history.groupby('movieId'):
        movie_stats[key] = (
            group['timestamp'].to_numpy(),
            np.r_[0, group['rating'].cumsum()]
        )

    user_mean, user_count = [], []
    movie_mean, movie_count = [], []

    for row in df.itertuples(index=False):
        t = row.timestamp
        n = np.searchsorted(ts, t, side='left')
        global_mean = sums[n] / n if n else np.nan
        uts, usums = user_stats.get(
            row.userId, (np.array([]), np.array([0]))
        )
        u = np.searchsorted(uts, t, side='left')
        user_count.append(u)
        user_mean.append(usums[u] / u if u else np.nan)
        mts, msums = movie_stats.get(
            row.movieId, (np.array([]), np.array([0]))
        )
        m = np.searchsorted(mts, t, side='left')
        movie_count.append(m)
        movie_mean.append(
            (msums[m] + alpha * global_mean) / (m + alpha)
            if m and pd.notna(global_mean) else np.nan
        )

    df['user_mean_rating'] = user_mean
    df['user_rating_count'] = user_count
    df['movie_mean_smoothed'] = movie_mean
    df['movie_rating_count_log'] = np.log1p(movie_count)

    df['rating_quarter'] = pd.to_datetime(
        df['timestamp'], unit='s'
    ).dt.quarter.astype(str)

    genres = movies_df.set_index('movieId')['genres'].str.get_dummies(sep='|')
    return df.merge(genres, on='movieId', how='left')