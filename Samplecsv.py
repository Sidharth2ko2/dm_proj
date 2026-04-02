#here i am making a sample of 10000 rows to check how does csv looks like since i can't extract the entire csv in the single go 
import pandas as pd

df_sample = pd.read_csv("2019-Dec.csv.gz", nrows=10000)
df_sample.to_csv("december_preview.csv", index=False)

print(df_sample.head())
print(df_sample.info())
