import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.metrics import mean_squared_error, mean_absolute_error, ndcg_score

DB_PATH = Path("data/recsys.db")
MODEL_PATH = Path("models/model_v1.joblib")
RELEVANCE_THRESHOLD = 4.0

def clean_and_build(df, history_df, movies_df, alpha=10):
    df = df.drop_duplicates(subset=['userId', 'movieId']).copy()
    df = df[df['rating'].between(0.5, 5.0)]
    df[['userId', 'movieId']] = df[['userId', 'movieId']].astype(int)
    history = history_df.sort_values('timestamp').copy()
    ts = history['timestamp'].to_numpy()
    ratings = history['rating'].to_numpy()
    sums = np.r_[0, ratings.cumsum()]
    user_stats = {key: (g['timestamp'].to_numpy(), np.r_[0, g['rating'].cumsum()]) for key, g in history.groupby('userId')}
    movie_stats = {key: (g['timestamp'].to_numpy(), np.r_[0, g['rating'].cumsum()]) for key, g in history.groupby('movieId')}
    user_mean, user_count, movie_mean, movie_count = [], [], [], []
    for row in df.itertuples(index=False):
        t = row.timestamp
        n = np.searchsorted(ts, t, side='left')
        global_mean = sums[n] / n if n else np.nan
        uts, usums = user_stats.get(row.userId, (np.array([]), np.array([0])))
        u = np.searchsorted(uts, t, side='left')
        user_count.append(u)
        user_mean.append(usums[u] / u if u else np.nan)
        mts, msums = movie_stats.get(row.movieId, (np.array([]), np.array([0])))
        m = np.searchsorted(mts, t, side='left')
        movie_count.append(m)
        movie_mean.append((msums[m] + alpha * global_mean) / (m + alpha) if m and pd.notna(global_mean) else np.nan)
    df['user_mean_rating'] = user_mean
    df['user_rating_count'] = user_count
    df['movie_mean_smoothed'] = movie_mean
    df['movie_rating_count_log'] = np.log1p(movie_count)
    df['rating_quarter'] = pd.to_datetime(df['timestamp'], unit='s').dt.quarter.astype(str)
    genres = movies_df.set_index('movieId')['genres'].str.get_dummies(sep='|')
    return df.merge(genres, on='movieId', how='left')

def init_db(con):
    con.executescript("""
        CREATE TABLE IF NOT EXISTS predictions (batch TEXT, userId INTEGER, movieId INTEGER, pred_rating REAL, model_version TEXT, PRIMARY KEY (batch, userId, movieId));
        CREATE TABLE IF NOT EXISTS metrics_history (batch TEXT, metric TEXT, value REAL, PRIMARY KEY (batch, metric));
        CREATE TABLE IF NOT EXISTS runs (run_id INTEGER PRIMARY KEY AUTOINCREMENT, batch TEXT, started_at TEXT, status TEXT, rows INTEGER, model_version TEXT);
    """)

def eval_recs(df, preds, k=10):
    tmp = df[["userId", "movieId", "rating"]].copy()
    tmp["pred"] = preds
    ndcgs, recs = [], set()
    for _, grp in tmp.groupby("userId"):
        if len(grp) >= 2:
            rel = (grp["rating"].values >= RELEVANCE_THRESHOLD).astype(int)
            if rel.sum() > 0:
                ndcgs.append(ndcg_score([rel], [grp["pred"].values], k=k))
        recs.update(grp.sort_values("pred", ascending=False).head(k)["movieId"])
    return float(np.mean(ndcgs)) if ndcgs else 0.0, len(recs) / df["movieId"].nunique()

def process_batch(batch_path: str) -> dict:
    con = sqlite3.connect(DB_PATH)
    init_db(con)
    batch = Path(batch_path).stem
    artifact = joblib.load(MODEL_PATH)
    prep, model = artifact["preprocessor"], artifact["model"]
    version = artifact["metadata"]["version"]
    df = pd.read_csv(batch_path)
    history_df = pd.read_csv("data/raw/train_initial.csv")
    movies_df = pd.read_csv("data/raw/movies.csv")
    df_feat = clean_and_build(df, history_df, movies_df)
    X_batch = prep.transform(df_feat)
    y_batch = df_feat["rating"].values
    preds = np.clip(model.predict(X_batch), 0.5, 5.0)
    pred_df = pd.DataFrame({"batch": batch, "userId": df["userId"], "movieId": df["movieId"], "pred_rating": preds, "model_version": version})
    pred_df.to_sql("predictions", con, if_exists="append", index=False, chunksize=1000)
    rmse = float(np.sqrt(mean_squared_error(y_batch, preds)))
    mae = float(mean_absolute_error(y_batch, preds))
    ndcg, coverage = eval_recs(df, preds)
    metrics = {"rmse": round(rmse, 3), "mae": round(mae, 3), "ndcg@10": round(ndcg, 3), "coverage@10": round(coverage, 3), "rows": len(df)}
    for metric, value in metrics.items():
        con.execute("INSERT OR REPLACE INTO metrics_history (batch, metric, value) VALUES (?,?,?)", (batch, metric, value))
    con.execute("INSERT INTO runs (batch, started_at, status, rows, model_version) VALUES (?,?,?,?,?)", (batch, datetime.now().isoformat(), "ok", len(df), version))
    con.commit()
    con.close()
    return {"batch": batch, "status": "ok", **metrics}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/process_batch.py <path_to_batch.csv>")
        sys.exit(1)
    result = process_batch(sys.argv[1])
    print(json.dumps(result, ensure_ascii=False, indent=2))