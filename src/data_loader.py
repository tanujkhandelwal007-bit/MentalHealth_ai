import pandas as pd
import os

def load_data():

    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, "../dataset/student_data.csv")

    data = pd.read_csv(data_path)

    return data