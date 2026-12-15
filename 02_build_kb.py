import glob
import html
import json
import os
import re
import shutil
import sqlite3
import pandas as pd

os.makedirs("artifacts", exist_ok=True)
DB_PATH = "artifacts/pharmalens_kb.db"
TMP_DB_PATH = "artifacts/pharmalens_kb_new.db"
DATA_DIR = "extracted_data"


def clean_text(val):
    if pd.isna(val):
        return ""
    s = html.unescape(str(val))
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _read_existing_table(table_name: str):
    """Fallback: read existing table from current pharmalens_kb.db if base CSVs are not in extracted_data/."""
    if not os.path.exists(DB_PATH):
        return None
    try:
        with sqlite3.connect(DB_PATH) as old_conn:
            exists = old_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
            ).fetchone()
            if exists:
                df = pd.read_sql_query(f'SELECT * FROM "{table_name}"', old_conn)
                print(f"  * Preserved {len(df):,} existing rows from {table_name} (current KB)")
                return df
    except Exception as exc:
        print(f"  ! Could not read existing {table_name}: {exc}")
    return None


def _find_files(pattern: str):
    """Recursively find files matching pattern inside extracted_data/ (handles subfolders like archive (3)/)."""
    return sorted(glob.glob(os.path.join(DATA_DIR, "**", pattern), recursive=True))


def _load_extra_indian_medicines(base_med_df: pd.DataFrame) -> pd.DataFrame:
    """
    Recursively auto-detects and merges:
      1. indian_medicine_data.csv / A_Z_medicines_dataset_of_India.csv (250K+ Indian brands)
      2. archive (3)/medicine_dataset.csv (Kaggle 250K Usage, Side Effects & Substitutes)
      3. drug-ndc-0001-of-0001.json (openFDA NDC Directory)
    """
    extra_frames = []

    # Pattern A: GitHub junioralive/Indian-Medicine-Dataset or Kaggle A-Z Medicine Dataset of India
    seen_paths = set()
    for pattern in ("*indian_medicine*.csv", "*A_Z_medicines*.csv", "*az_medicine*.csv"):
        for path in _find_files(pattern):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            try:
                df = pd.read_csv(path, low_memory=False)
                cols_lower = {c.lower().strip(): c for c in df.columns}
                if "name" not in cols_lower:
                    continue
                comp1 = df[cols_lower["short_composition1"]].fillna("") if "short_composition1" in cols_lower else pd.Series([""] * len(df))
                comp2 = df[cols_lower["short_composition2"]].fillna("") if "short_composition2" in cols_lower else pd.Series([""] * len(df))
                composition = (comp1.astype(str).str.strip() + " + " + comp2.astype(str).str.strip()).str.strip(" +")
                mfg = df[cols_lower["manufacturer_name"]].fillna("") if "manufacturer_name" in cols_lower else pd.Series([""] * len(df))
                price_col = next((c for k, c in cols_lower.items() if "price" in k), None)
                pack_col = cols_lower.get("pack_size_label")

                if price_col and pack_col:
                    uses_col = "MRP: ₹" + df[price_col].fillna("").astype(str) + " • " + df[pack_col].fillna("").astype(str)
                elif price_col:
                    uses_col = "MRP: ₹" + df[price_col].fillna("").astype(str)
                else:
                    uses_col = ""

                norm = pd.DataFrame({
                    "Medicine Name": df[cols_lower["name"]].fillna("").astype(str).str.strip(),
                    "Composition": composition,
                    "Uses": uses_col,
                    "Side_effects": "",
                    "Manufacturer": mfg.astype(str).str.strip(),
                })
                norm = norm[norm["Medicine Name"] != ""]
                extra_frames.append(norm)
                print(f"  + Merged {len(norm):,} Indian brands from {os.path.relpath(path, DATA_DIR)}")
            except Exception as exc:
                print(f"  ! Skipped {os.path.basename(path)}: {exc}")

    # Pattern B: Kaggle 250k Medicines Usage, Side Effects and Substitutes (including inside archive (3)/)
    for pattern in ("*medicine_dataset*.csv", "*250k*substitutes*.csv"):
        for path in _find_files(pattern):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            try:
                df = pd.read_csv(path, low_memory=False)
                cols_lower = {c.lower().strip(): c for c in df.columns}
                if "name" not in cols_lower:
                    continue
                use_cols = [c for k, c in cols_lower.items() if k.startswith("use")]
                se_cols = [c for k, c in cols_lower.items() if k.startswith("sideeffect")]
                sub_cols = [c for k, c in cols_lower.items() if k.startswith("substitute")]
                cls_col = cols_lower.get("therapeutic class") or cols_lower.get("chemical class")

                def join_cols(frame, col_list, limit=6):
                    if not col_list:
                        return pd.Series([""] * len(frame))
                    sub = frame[col_list[:limit]].fillna("").astype(str)
                    return sub.apply(lambda r: ", ".join([x.strip() for x in r if x.strip()]), axis=1)

                uses = join_cols(df, use_cols, limit=5)
                side_effects = join_cols(df, se_cols, limit=8)
                subs = join_cols(df, sub_cols, limit=5)
                t_class = df[cls_col].fillna("").astype(str) if cls_col else ""

                norm = pd.DataFrame({
                    "Medicine Name": df[cols_lower["name"]].fillna("").astype(str).str.strip(),
                    "Composition": t_class,
                    "Uses": uses,
                    "Side_effects": side_effects,
                    "Manufacturer": subs.apply(lambda s: f"Substitutes: {s}" if s else ""),
                })
                norm = norm[norm["Medicine Name"] != ""]
                extra_frames.append(norm)
                print(f"  + Merged {len(norm):,} usage/substitute rows from {os.path.relpath(path, DATA_DIR)}")
            except Exception as exc:
                print(f"  ! Skipped {os.path.basename(path)}: {exc}")

    # Pattern C: openFDA NDC Directory JSON (drug-ndc-*.json inside subfolder or root)
    for path in _find_files("drug-ndc*.json"):
        if os.path.isdir(path) or path in seen_paths:
            continue
        seen_paths.add(path)
        try:
            with open(path, "r", encoding="utf-8") as jf:
                payload = json.load(jf)
            records = payload.get("results", []) if isinstance(payload, dict) else []
            fda_rows = []
            seen_fda = set()
            for rec in records:
                brand = (rec.get("brand_name") or rec.get("generic_name") or "").strip()
                if not brand:
                    continue
                bkey = brand.lower()
                if bkey in seen_fda:
                    continue
                seen_fda.add(bkey)
                ings = rec.get("active_ingredients") or []
                comp = " + ".join(
                    f"{i.get('name', '').strip()} ({i.get('strength', '').strip()})".strip()
                    for i in ings if i.get("name")
                )
                p_class = ", ".join((rec.get("pharm_class") or [])[:2])
                form = (rec.get("dosage_form") or "").strip()
                uses_txt = f"{p_class} ({form})".strip(" ()") if (p_class or form) else "FDA NDC Registered Drug"
                fda_rows.append({
                    "Medicine Name": brand,
                    "Composition": comp or (rec.get("generic_name") or ""),
                    "Uses": uses_txt,
                    "Side_effects": "",
                    "Manufacturer": (rec.get("labeler_name") or "FDA NDC").strip(),
                })
            if fda_rows:
                fda_df = pd.DataFrame(fda_rows)
                extra_frames.append(fda_df)
                print(f"  + Merged {len(fda_df):,} unique FDA NDC drugs from {os.path.relpath(path, DATA_DIR)}")
        except Exception as exc:
            print(f"  ! Skipped {os.path.basename(path)}: {exc}")

    frames = []
    if base_med_df is not None and not base_med_df.empty:
        frames.append(base_med_df)
    frames.extend(extra_frames)
    if not frames:
        return pd.DataFrame(columns=["Medicine Name", "Composition", "Uses", "Side_effects", "Manufacturer"])

    combined = pd.concat(frames, ignore_index=True)
    combined["_key"] = combined["Medicine Name"].astype(str).str.strip().str.lower()
    # Keep richest non-empty Uses/Side_effects when deduplicating by medicine name
    combined["_richness"] = (
        combined["Uses"].fillna("").astype(str).str.len()
        + combined["Side_effects"].fillna("").astype(str).str.len()
        + combined["Composition"].fillna("").astype(str).str.len()
    )
    combined = (
        combined.sort_values("_richness", ascending=False)
        .drop_duplicates(subset=["_key"], keep="first")
        .drop(columns=["_key", "_richness"])
    )
    return combined


def _load_ddinter_tables(conn: sqlite3.Connection):
    """Recursively loads all DDInter CSV files (ddinter_downloads_code_*.csv) into ddinter_interactions."""
    ddi_files = _find_files("ddinter*.csv")
    if not ddi_files:
        return
    frames = []
    for path in ddi_files:
        try:
            df = pd.read_csv(path, low_memory=False)
            cols_lower = {c.lower().strip(): c for c in df.columns}
            da = cols_lower.get("drug_a")
            db = cols_lower.get("drug_b")
            lv = cols_lower.get("level")
            if da and db and lv:
                sub = df[[da, db, lv]].dropna().copy()
                sub.columns = ["drug_a", "drug_b", "level"]
                sub["drug_a"] = sub["drug_a"].astype(str).str.strip().str.lower()
                sub["drug_b"] = sub["drug_b"].astype(str).str.strip().str.lower()
                sub = sub[sub["level"].isin(["Major", "Moderate"])]
                frames.append(sub)
        except Exception as exc:
            print(f"  ! Skipped {os.path.basename(path)}: {exc}")
    if frames:
        ddi_all = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["drug_a", "drug_b"])
        ddi_all.to_sql("ddinter_interactions", conn, index=False)
        conn.execute('CREATE INDEX idx_ddi_a ON ddinter_interactions("drug_a")')
        conn.execute('CREATE INDEX idx_ddi_b ON ddinter_interactions("drug_b")')
        print(f"  + Loaded {len(ddi_all):,} Major/Moderate DDI pairs from {len(ddi_files)} DDInter CSVs!")


def build_knowledge_base():
    print("Building upgraded PharmaLens AI SQLite Knowledge Base...")
    if os.path.exists(TMP_DB_PATH):
        os.remove(TMP_DB_PATH)

    # Read base CSVs if present; otherwise safely preserve existing tables from current pharmalens_kb.db
    med_csv = os.path.join(DATA_DIR, "Medicine_Details.csv")
    gen_csv = os.path.join(DATA_DIR, "Generic_Drugs_List_Clean.csv")
    se_csv = os.path.join(DATA_DIR, "drugs_side_effects_drugs_com.csv")
    rev_csv = os.path.join(DATA_DIR, "drugsComTrain_raw.csv")

    base_med = pd.read_csv(med_csv) if os.path.exists(med_csv) else _read_existing_table("medicine_details")
    gen_df = pd.read_csv(gen_csv) if os.path.exists(gen_csv) else _read_existing_table("generic_drugs")
    se_df = pd.read_csv(se_csv) if os.path.exists(se_csv) else _read_existing_table("drugs_side_effects")

    if os.path.exists(rev_csv):
        rev = pd.read_csv(rev_csv)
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
    else:
        top_drugs = _read_existing_table("condition_top_drugs")

    conn = sqlite3.connect(TMP_DB_PATH)
    try:
        # 1. Unified Medicine Details (Base + 250K Indian + 250K Substitutes + openFDA NDC)
        med = _load_extra_indian_medicines(base_med)
        med.to_sql("medicine_details", conn, index=False)
        print(f"Total unique medicine_details rows: {len(med):,}")

        # 2. Generic Drugs
        if gen_df is not None:
            gen_df.to_sql("generic_drugs", conn, index=False)
        else:
            pd.DataFrame(columns=["Generic Name", "Drug Class", "Indications", "Side Effects", "Contraindications"]).to_sql("generic_drugs", conn, index=False)

        # 3. Side Effects, Pregnancy, Alcohol, Rx/OTC
        if se_df is not None:
            se_df.to_sql("drugs_side_effects", conn, index=False)
        else:
            pd.DataFrame(columns=["drug_name", "rx_otc", "pregnancy_category", "alcohol", "side_effects"]).to_sql("drugs_side_effects", conn, index=False)

        # 4. Top Recommended Drugs per Condition
        if top_drugs is not None:
            top_drugs.to_sql("condition_top_drugs", conn, index=False)
        else:
            pd.DataFrame(columns=["condition", "drugName", "avg_rating", "reviews", "score"]).to_sql("condition_top_drugs", conn, index=False)

        # 5. DDInter Clinical DDI Table (auto-loaded from all ddinter_downloads_code_*.csv)
        _load_ddinter_tables(conn)

        # Indexes for sub-millisecond lookups at 250,000+ scale
        conn.execute('CREATE INDEX idx_med_name ON medicine_details("Medicine Name")')
        conn.execute('CREATE INDEX idx_med_name_lower ON medicine_details(lower("Medicine Name"))')
        conn.execute('CREATE INDEX idx_gen_name ON generic_drugs("Generic Name")')
        conn.execute('CREATE INDEX idx_se_name ON drugs_side_effects("drug_name")')
        conn.execute('CREATE INDEX idx_cond ON condition_top_drugs("condition")')
        conn.commit()
        conn.execute("VACUUM")
    finally:
        conn.close()

    shutil.move(TMP_DB_PATH, DB_PATH)
    size_mb = os.path.getsize(DB_PATH) / (1024 * 1024)
    print(f"SQLite Knowledge Base built successfully at {DB_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    build_knowledge_base()