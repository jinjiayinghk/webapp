# data_cleaner_student2.py
import streamlit as st
import pandas as pd
import numpy as np
import json
import io
from charset_normalizer import from_bytes

st.set_page_config(page_title="Data Cleaner Pro", layout="centered")
st.title("🧹 Simple & Smart Data Cleaner")

# ====== Helper Functions ======
def detect_encoding_and_decode(raw: bytes):
    """Try common encodings, fallback to charset-normalizer."""
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    best = from_bytes(raw).best()
    return str(best) if best else raw.decode("utf-8", errors="replace")

def load_dataframe(file, filename: str) -> pd.DataFrame:
    content = detect_encoding_and_decode(file.getvalue())
    if filename.endswith(".csv"):
        return pd.read_csv(io.StringIO(content))
    elif filename.endswith(".json"):
        data = json.loads(content)
        return pd.json_normalize(data) if isinstance(data, list) else pd.json_normalize([data])
    else:
        raise ValueError("Only .csv and .json files are supported.")

def clean_data(df: pd.DataFrame, options: dict, selected_cols: list) -> pd.DataFrame:
    df = df.copy()
    
    # Only operate on selected columns
    cols = [c for c in selected_cols if c in df.columns]
    if not cols:
        cols = df.columns.tolist()

    # Drop duplicates (entire row)
    if options["drop_dup"]:
        df = df.drop_duplicates()

    # Drop rows where ANY selected column is NA
    if options["drop_na"]:
        df = df.dropna(subset=cols)

    # Fill missing values
    fill_method = options["fill_method"]
    if fill_method == "mean":
        for col in cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].mean(), inplace=True)
    elif fill_method == "median":
        for col in cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].median(), inplace=True)
    elif fill_method == "empty_str":
        for col in cols:
            df[col].fillna("", inplace=True)

    # Clip outliers using IQR (only numeric cols)
    if options["clip_iqr"]:
        for col in cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    df[col] = df[col].clip(lower=lower, upper=upper)

    # Text cleaning
    if options["text_clean"]:
        for col in cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].astype(str).str.strip().str.lower()

    return df

def highlight_missing(val):
    """Highlight missing values in preview."""
    color = "background-color: #ffebee" if pd.isna(val) else ""
    return color

# ====== Main App ======
uploaded = st.file_uploader("📤 Upload your data (CSV or JSON)", type=["csv", "json"])

if uploaded:
    try:
        original_df = load_dataframe(uploaded, uploaded.name)
        st.success(f"✅ Loaded {original_df.shape[0]} rows × {original_df.shape[1]} columns")
    except Exception as e:
        st.error(f"❌ Failed to load file: {e}")
        st.stop()

    # Show original with missing highlighted
    st.subheader("🔍 Original Data (missing cells in pink)")
    st.dataframe(original_df.head(30).style.applymap(highlight_missing))

    # Column selector
    all_columns = original_df.columns.tolist()
    selected_cols = st.multiselect(
        "🔧 Select columns to clean (leave empty for all)",
        options=all_columns,
        default=all_columns
    )

    # Cleaning options
    st.subheader("⚙️ Choose Cleaning Actions")
    col1, col2 = st.columns(2)
    
    with col1:
        drop_dup = st.checkbox("Remove duplicate rows")
        drop_na = st.checkbox("Remove rows with missing values")
    
    with col2:
        fill_method = st.selectbox(
            "Fill missing values with:",
            options=["None", "Mean (numeric only)", "Median (numeric only)", "Empty string"],
            index=0
        )
        clip_iqr = st.checkbox("Clip numeric outliers (IQR method)")
        text_clean = st.checkbox("Clean text: strip + lowercase")

    # Map UI to options dict
    clean_opts = {
        "drop_dup": drop_dup,
        "drop_na": drop_na,
        "fill_method": {
            "None": None,
            "Mean (numeric only)": "mean",
            "Median (numeric only)": "median",
            "Empty string": "empty_str"
        }[fill_method],
        "clip_iqr": clip_iqr,
        "text_clean": text_clean
    }

    if st.button("✨ Clean My Data!"):
        try:
            cleaned_df = clean_data(original_df, clean_opts, selected_cols)
            st.session_state["result"] = cleaned_df
            st.session_state["filename"] = uploaded.name
            st.success("✅ Cleaning completed!")
        except Exception as e:
            st.error(f"💥 Error during cleaning: {e}")

    # Show result and download
    if "result" in st.session_state:
        st.subheader("✅ Cleaned Data")
        st.dataframe(st.session_state["result"].head(30).style.applymap(highlight_missing))

        # Download
        csv_data = st.session_state["result"].to_csv(index=False).encode("utf-8")
        base_name = st.session_state["filename"].rsplit(".", 1)[0]
        st.download_button(
            label="📥 Download Cleaned CSV",
            data=csv_data,
            file_name=f"{base_name}_cleaned.csv",
            mime="text/csv"
        )
else:
    st.info("👆 Please upload a CSV or JSON file to start cleaning.")