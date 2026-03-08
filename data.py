
import pandas as pd
import numpy as np

def load_data(path):
    df = pd.read_csv(path)
    df = df.sort_values("timestamp")
    return df

def time_based_split(df, split_ratio=0.8):
    split_time = df["timestamp"].quantile(split_ratio)
    train = df[df["timestamp"] <= split_time]
    test = df[df["timestamp"] > split_time]
    return train, test

def build_sequences(df):
    sessions = df.groupby("session_id")["item_id"].apply(list)
    sequences = []
    for session in sessions:
        for i in range(1, len(session)):
            sequences.append((session[:i], session[i]))
    return sequences
