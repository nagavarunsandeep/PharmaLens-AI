import os, sqlite3
import numpy as np
import pandas as pd

os.makedirs("artifacts", exist_ok=True)
conn = sqlite3.connect("artifacts/pharmalens_kb.db")

med_df = pd.read_csv("data/Medicine_Details.csv")
se_df = pd.read_csv("data/drugs_side_effects_drugs_com.csv")
gen_df = pd.read_csv("data/Drug finder db w_o brands - deepseek_csv_20250915_dff2b8.csv")

med_df.to_sql("medicine_details", conn, if_exists="replace", index=False)
se_df.to_sql("drugs_side_effects", conn, if_exists="replace", index=False)
gen_df.to_sql("generic_drugs", conn, if_exists="replace", index=False)

cond_df = pd.read_csv("data/drugsComTrain_raw.csv")
cond_df = cond_df.dropna(subset=["condition", "drugName", "rating"])
cond_df = cond_df[~cond_df["condition"].str.contains("users found this comment", case=False, na=False)]

agg = (
    cond_df.groupby(["condition", "drugName"])
    .agg(avg_rating=("rating", "mean"), reviews=("rating", "count"), useful=("usefulCount", "sum"))
    .reset_index()
)
agg["score"] = agg["avg_rating"] * np.log1p(agg["reviews"] + agg["useful"])
top_drugs = agg.sort_values(["condition", "score"], ascending=[True, False]).groupby("condition").head(5)
top_drugs.to_sql("condition_top_drugs", conn, if_exists="replace", index=False)

conn.execute('CREATE INDEX IF NOT EXISTS idx_med ON medicine_details("Medicine Name")')
conn.execute('CREATE INDEX IF NOT EXISTS idx_se ON drugs_side_effects("drug_name")')
conn.execute('CREATE INDEX IF NOT EXISTS idx_gen ON generic_drugs("Generic Name")')
conn.execute('CREATE INDEX IF NOT EXISTS idx_cond ON condition_top_drugs("condition")')
conn.close()
print("Knowledge base built: artifacts/pharmalens_kb.db")
