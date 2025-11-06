from pathlib import Path
import pandas as pd
import os
from sklearn.linear_model import Lasso
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
import numpy as np


CURRENT = Path(os.getcwd()).resolve()
train_csv = CURRENT / "data/train.csv"
test_csv = CURRENT / "data/test.csv"
train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

imp = SimpleImputer()
columns = [*train_df.columns]

to_remove = []
for column in columns:
    if train_df[column].isna().sum() > 600:
        to_remove.append(column)
        print("DFFDFDF")



train_df = train_df.drop(to_remove, axis=1)

train_df = train_df.select_dtypes(exclude=['object'])
columns = train_df.drop("SalePrice", axis=1).columns
X_train = train_df.drop("SalePrice", axis=1).values
y_train = train_df["SalePrice"].values
y_new = y_train.reshape(-1, 1)

y_final = imp.fit_transform(y_new)
X_final = imp.fit_transform(X_train)
print(type(y_final))
print(type(X_final))

lasso = Lasso(alpha = 0.1)
lasso_coef = lasso.fit(X_final, y_final).coef_

plt.bar(columns, lasso_coef)
plt.xticks(rotation=45)
plt.show()



