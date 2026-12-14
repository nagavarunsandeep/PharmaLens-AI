import html
import os
import re
import sqlite3
import pandas as pd

os.makedirs("artifacts", exist_ok=True)
DB_PATH = "artifacts/pharmalens_kb.db"


def clean_text(val):
    if pd.isna(val):
        return ""
    s = html.unescape(str(val))
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_knowledge_base():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    try:
        # 1. Indian Medicine Details (11,825 rows)
        med = pd.read_csv("extracted_data/Medicine_Details.csv")
        med.to_sql("medicine_details", conn, index=False)

        # 2. Generic Drugs + Contraindications (434 rows)
        gen = pd.read_csv("extracted_data/Generic_Drugs_List_Clean.csv")
        gen.to_sql("generic_drugs", conn, index=False)

        # 3. Side Effects, Pregnancy, Alcohol, Rx/OTC (2,931 rows)
        se = pd.read_csv("extracted_data/drugs_side_effects_drugs_com.csv")
        se.to_sql("drugs_side_effects", conn, index=False)

        # 4. Top Recommended Drugs per Condition (from UCI/Drugs.com Reviews)
        rev = pd.read_csv("extracted_data/drugsComTrain_raw.csv")
        rev = rev.dropna(subset=["condition", "drugName", "rating"]).copy()
        rev["condition"] = rev["condition"].map(clean_text)
        rev["drugName"] = rev["drugName"].map(clean_text)
        rev = rev[~rev["condition"].str.contains("users found this comment helpful", case=False, na=False)]
        rev = rev[rev["condition"] != ""]

        top_drugs = (
            rev.groupby(["condition", "drugName"], as_index=False)
            .agg(avg_rating=("rating", "mean"), reviews=("rating", "count"))
        )
        top_drugs["score"] = top_drugs["avg_rating"] * (1 + top_drugs["reviews"].clip(upper=50) / 50.0)
        top_drugs.to_sql("condition_top_drugs", conn, index=False)

        # Create indexes for fast API lookup
        conn.execute('CREATE INDEX idx_med_name ON medicine_details("Medicine Name")')
        conn.execute('CREATE INDEX idx_gen_name ON generic_drugs("Generic Name")')
        conn.execute('CREATE INDEX idx_cond ON condition_top_drugs("condition")')
        conn.commit()
    finally:
        conn.close()

    print(f"SQLite Knowledge Base built successfully at {DB_PATH}")


if __name__ == "__main__":
    build_knowledge_base()