from sklearn.datasets import make_classification
import pandas as pd

X, y = make_classification(n_samples=1000, n_features=10)

df = pd.DataFrame(X)
df["target"] = y
df.to_csv("data/data.csv", index=False)