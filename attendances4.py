import os
import pandas as pd
from datetime import datetime
import numpy as np


label_map = np.load("label_map.npy", allow_pickle=True).item()
all_students = list(label_map.values())

attendance_file = "attendance_master.csv"
today_str = datetime.now().strftime("%Y-%m-%d")

if not os.path.exists(attendance_file):
    df = pd.DataFrame({"Name": all_students})
else:
    df = pd.read_csv(attendance_file)

if today_str not in df.columns
    df[today_str] = "Absent"

def mark_attendance(name):
    global df
    current_time = datetime.now().strftime("%H:%M:%S")

    if name in df["Name"].values:
        index = df[df["Name"] == name].index[0]

        if df.at[index, today_str] == "Absent":
            df.at[index, today_str] = f"Present ({current_time})"

    df.to_csv(attendance_file, index=False)