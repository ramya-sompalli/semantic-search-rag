import numpy as np
import pickle
import os

DATA_DIR = "data"

def save_numpy(array, filename):
    path = os.path.join(DATA_DIR, filename)
    np.save(path, array)

def load_numpy(filename):
    path = os.path.join(DATA_DIR, filename)
    return np.load(path)

def save_pickle(obj, filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "rb") as f:
        return pickle.load(f)