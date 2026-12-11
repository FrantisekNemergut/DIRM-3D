"""
run_measurement.py — Load Wilson loop data from CSV files
"""
import csv, numpy as np

def load_wilson_loops(path):
    R, T, W, err = [], [], [], []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            R.append(int(row['R']))
            T.append(int(row['T']))
            W.append(float(row['W_mean']))
            err.append(float(row['W_err']))
    return np.array(R), np.array(T), np.array(W), np.array(err)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python run_measurement.py <datafile.csv>")
        sys.exit(1)
    R, T, W, err = load_wilson_loops(sys.argv[1])
    print(f"Loaded {len(R)} Wilson loops from {sys.argv[1]}")
    print(f"R range: {min(R)} – {max(R)}")
