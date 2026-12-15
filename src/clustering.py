import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/mitbih_train.csv", header=None)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
X_scaled = StandardScaler().fit_transform(X)
print(X_scaled.shape)