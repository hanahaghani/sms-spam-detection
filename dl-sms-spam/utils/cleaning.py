import pandas as pd

data=pd.read_csv('data/spam.csv',encoding="latin-1")

data.info()

#drop unnamed helper columns regardless of how many the raw file contains
data=data.loc[:, ~data.columns.str.startswith("Unnamed")]

data.info()

data.to_csv("data/processed-spam.csv",index=False)
