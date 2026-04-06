import io
import os

import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ─── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ReBAC Policy ML",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "http://localhost:8000"))


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔐 ReBAC Policy ML")
    st.caption("Relationship-Based Access Control via Machine Learning")
    st.divider()

    st.markdown("**Backend**")
    try:
        r = requests.get(f"{API_URL}/", timeout=3)
        if r.status_code == 200:
            st.success("API connected")
        else:
            st.error("API unreachable")
    except Exception:
        st.error("API unreachable")

    st.divider()
    st.markdown(
        "**How it works**\n"
        "1. Upload a CSV with binary feature columns and an `Access` (Yes/No) label\n"
        "2. Train — compares Decision Tree vs Random Forest automatically\n"
        "3. Explore extracted rules, feature importance, and anomalies\n"
        "4. Simulate access for any new combination"
    )
    st.divider()
    st.caption("Built by Ruthik Chitti · FastAPI + Streamlit")


# ─── Tabs ────────────────────────────────────────────────────────────────────
tab_upload, tab_train, tab_rules, tab_analysis, tab_simulate, tab_anomalies = st.tabs([
    "📂 Upload & Preview",
    "🚀 Train & Compare",
    "📜 Policy Rules",
    "📊 Analysis",
    "🔍 Simulate Access",
    "🚨 Anomalies",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload & Preview
# ═══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.header("Upload ReBAC Dataset")
    st.markdown(
        "Upload a CSV where each row is an access event. "
        "All feature columns should be **binary (0/1)**. "
        "The label column must be named **`Access`** with values `Yes` or `No`."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state["uploaded_file"] = uploaded_file
        st.session_state["df_preview"] = df

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", len(df))
        col2.metric("Features", len(df.columns) - 1)

        if 'Access' in df.columns:
            allow = (df['Access'].str.lower() == 'yes').sum()
            deny  = len(df) - allow
            col3.metric("Allow", int(allow))
            col4.metric("Deny",  int(deny))

        st.subheader("Data Preview")
        st.dataframe(df.head(20), use_container_width=True)

        if 'Access' in df.columns:
            st.subheader("Class Distribution")
            fig, ax = plt.subplots(figsize=(4, 3))
            counts = df['Access'].value_counts()
            colors = ["#2ecc71" if v == "Yes" else "#e74c3c" for v in counts.index]
            ax.bar(counts.index, counts.values, color=colors)
            ax.set_ylabel("Count")
            ax.set_title("Access Label Distribution")
            st.pyplot(fig)
            plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Train & Compare
# ═══════════════════════════════════════════════════════════════════════════════
with tab_train:
    st.header("Train & Compare Models")

    uploaded_file = st.session_state.get("uploaded_file")

    if not uploaded_file:
        st.info("Go to **Upload & Preview** first and upload a CSV.")
    else:
        if st.button("🚀 Train Both Models & Compare", type="primary"):
            uploaded_file.seek(0)
            with st.spinner("Training Decision Tree and Random Forest... this may take ~30 seconds"):
                resp = requests.post(
                    f"{API_URL}/train",
                    files={"file": (uploaded_file.name, uploaded_file, "text/csv")},
                )

            if resp.status_code == 200:
                data = resp.json()
                st.session_state["train_result"] = data
                st.success(f"✅ Best model: **{data['best_model']}** · ROC-AUC: **{data['roc_auc']}**")
            else:
                st.error(f"Training failed: {resp.json().get('detail', resp.text)}")

        result = st.session_state.get("train_result")
        if result:
            st.subheader("Model Comparison")
            comparison = result.get("comparison", {})

            rows = []
            for model_name, metrics in comparison.items():
                rows.append({
                    "Model":     model_name,
                    "ROC-AUC":   metrics["roc_auc"],
                    "Accuracy":  metrics["accuracy"],
                    "Precision": metrics["precision"],
                    "Recall":    metrics["recall"],
                    "F1 Score":  metrics["f1"],
                })

            cmp_df = pd.DataFrame(rows).set_index("Model")
            st.dataframe(
                cmp_df.style.highlight_max(axis=0, color="#d4efdf"),
                use_container_width=True
            )

            st.subheader("Metric Comparison Chart")
            metrics_list = ["ROC-AUC", "Accuracy", "Precision", "Recall", "F1 Score"]
            x = np.arange(len(metrics_list))
            width = 0.35

            fig, ax = plt.subplots(figsize=(9, 4))
            model_names = list(cmp_df.index)
            colors = ["#3498db", "#e67e22"]
            for i, (name, color) in enumerate(zip(model_names, colors)):
                vals = [cmp_df.loc[name, m] for m in metrics_list]
                ax.bar(x + i * width, vals, width, label=name, color=color)

            ax.set_xticks(x + width / 2)
            ax.set_xticklabels(metrics_list)
            ax.set_ylim(0, 1.15)
            ax.set_ylabel("Score")
            ax.set_title("Decision Tree vs Random Forest")
            ax.legend()
            ax.grid(axis='y', alpha=0.4)
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Dataset Info")
            info = result.get("dataset_info", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Rows", info.get("rows", "—"))
            c2.metric("Allow Records", info.get("allow_count", "—"))
            c3.metric("Deny Records",  info.get("deny_count", "—"))


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Policy Rules
# ═══════════════════════════════════════════════════════════════════════════════
with tab_rules:
    st.header("Extracted Policy Rules")

    col_refresh, col_filter = st.columns([1, 2])
    with col_refresh:
        load_rules = st.button("🔄 Load Rules")
    with col_filter:
        filter_decision = st.selectbox("Filter by Decision", ["All", "ALLOW", "DENY"])

    if load_rules:
        resp = requests.get(f"{API_URL}/rules")
        if resp.status_code == 200:
            st.session_state["rules_data"] = resp.json()
        elif resp.status_code == 404:
            st.warning("No trained model yet. Train first.")
        else:
            st.error(resp.json().get("detail", "Error loading rules"))

    rules_data = st.session_state.get("rules_data")
    if rules_data:
        rules = rules_data.get("rules", [])
        formatted = rules_data.get("formatted", [])

        if filter_decision != "All":
            filtered = [(r, f) for r, f in zip(rules, formatted) if r["decision"] == filter_decision]
        else:
            filtered = list(zip(rules, formatted))

        st.markdown(f"**{len(filtered)} rules** (sorted by confidence)")

        for rule, text in filtered:
            color = "#d4efdf" if rule["decision"] == "ALLOW" else "#fadbd8"
            st.markdown(
                f"<div style='background:{color};padding:8px 12px;border-radius:6px;"
                f"margin-bottom:6px;font-family:monospace;font-size:13px'>{text}</div>",
                unsafe_allow_html=True,
            )

        st.divider()
        st.subheader("Export Rules")
        export_text = "\n".join(formatted)
        st.download_button(
            "⬇️ Download as .txt",
            data=export_text,
            file_name="rebac_rules.txt",
            mime="text/plain",
        )

        rules_df = pd.DataFrame(rules_data["rules"])[
            ["decision", "confidence", "samples", "allow_count", "deny_count"]
        ]
        csv_bytes = rules_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download as .csv",
            data=csv_bytes,
            file_name="rebac_rules.csv",
            mime="text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Analysis
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analysis:
    st.header("Model Analysis")

    if st.button("📊 Load Analysis"):
        fi_resp  = requests.get(f"{API_URL}/feature_importance")
        met_resp = requests.get(f"{API_URL}/metrics")
        if fi_resp.status_code == 200:
            st.session_state["fi_data"] = fi_resp.json()
        if met_resp.status_code == 200:
            st.session_state["metrics_data"] = met_resp.json()

    fi_data      = st.session_state.get("fi_data")
    metrics_data = st.session_state.get("metrics_data")

    if fi_data:
        st.subheader("Feature Importance")
        fi_list = fi_data.get("feature_importance", [])
        if fi_list:
            fi_df = pd.DataFrame(fi_list)
            fig, ax = plt.subplots(figsize=(8, max(3, len(fi_df) * 0.4)))
            colors = plt.cm.RdYlGn([x / fi_df['importance'].max() for x in fi_df['importance']])
            bars = ax.barh(fi_df['feature'][::-1], fi_df['importance'][::-1], color=colors[::-1])
            ax.set_xlabel("Importance Score")
            ax.set_title("Feature Importance (Best Model)")
            ax.grid(axis='x', alpha=0.4)
            for bar, val in zip(bars, fi_df['importance'][::-1]):
                ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                        f"{val:.3f}", va='center', fontsize=9)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Feature importance not available for this model type.")

    if metrics_data:
        st.subheader("Confusion Matrices")
        comparison = metrics_data.get("comparison", {})
        cols = st.columns(len(comparison))
        for col, (model_name, m) in zip(cols, comparison.items()):
            with col:
                st.markdown(f"**{model_name}**")
                cm = np.array(m["confusion_matrix"])
                fig, ax = plt.subplots(figsize=(3.5, 3))
                im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
                ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
                ax.set_xticklabels(['DENY', 'ALLOW']); ax.set_yticklabels(['DENY', 'ALLOW'])
                ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
                ax.set_title(f"Confusion Matrix")
                for i in range(2):
                    for j in range(2):
                        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                                color='white' if cm[i, j] > cm.max() / 2 else 'black',
                                fontsize=14, fontweight='bold')
                plt.colorbar(im, ax=ax)
                st.pyplot(fig)
                plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Simulate Access
# ═══════════════════════════════════════════════════════════════════════════════
with tab_simulate:
    st.header("Simulate Access Decision")
    st.markdown(
        "Enter feature values (0 or 1) to predict whether access should be **ALLOWED** or **DENIED**."
    )

    met_resp = requests.get(f"{API_URL}/metrics")
    if met_resp.status_code == 200:
        features = met_resp.json().get("features", [])
        if features:
            st.markdown(f"**Model features:** {', '.join(features)}")
            st.divider()

            input_vals = {}
            cols_per_row = 4
            for i in range(0, len(features), cols_per_row):
                row_features = features[i:i + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, feat in zip(cols, row_features):
                    input_vals[feat] = col.selectbox(feat, [0, 1], key=f"sim_{feat}")

            if st.button("🔍 Predict Access", type="primary"):
                resp = requests.post(
                    f"{API_URL}/simulate",
                    json={"features": input_vals},
                )
                if resp.status_code == 200:
                    result = resp.json()
                    decision = result["decision"]
                    if decision == "ALLOW":
                        st.success(f"✅ **ACCESS ALLOWED** — confidence: {result['allow_probability']*100:.1f}%")
                    else:
                        st.error(f"🚫 **ACCESS DENIED** — confidence: {result['deny_probability']*100:.1f}%")

                    c1, c2 = st.columns(2)
                    c1.metric("Allow Probability", f"{result['allow_probability']*100:.1f}%")
                    c2.metric("Deny Probability",  f"{result['deny_probability']*100:.1f}%")
                else:
                    st.error(resp.json().get("detail", "Prediction failed"))
        else:
            st.info("No features found. Train a model first.")
    elif met_resp.status_code == 404:
        st.info("Train a model first to enable simulation.")
    else:
        st.error("Could not reach API.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Anomalies
# ═══════════════════════════════════════════════════════════════════════════════
with tab_anomalies:
    st.header("Anomaly Detection")
    st.markdown(
        "**False Positives** — Model predicts ALLOW but actual is DENY → **security risk**\n\n"
        "**False Negatives** — Model predicts DENY but actual is ALLOW → **access blocked incorrectly**"
    )

    if st.button("🚨 Detect Anomalies"):
        resp = requests.get(f"{API_URL}/anomalies")
        if resp.status_code == 200:
            st.session_state["anomalies_data"] = resp.json()
        elif resp.status_code == 404:
            st.warning(resp.json().get("detail", "Train a model first."))
        else:
            st.error(resp.json().get("detail", "Error"))

    anomalies_data = st.session_state.get("anomalies_data")
    if anomalies_data:
        fp_count = anomalies_data.get("fp_count", 0)
        fn_count = anomalies_data.get("fn_count", 0)

        c1, c2 = st.columns(2)
        c1.metric("🔴 False Positives (Security Risk)", fp_count)
        c2.metric("🟡 False Negatives (Wrongly Denied)", fn_count)

        if fp_count == 0 and fn_count == 0:
            st.success("✅ No anomalies detected — perfect predictions on training data!")

        fps = anomalies_data.get("false_positives", [])
        fns = anomalies_data.get("false_negatives", [])

        if fps:
            st.subheader("🔴 False Positives — Should be DENIED but predicted ALLOW")
            fp_df = pd.DataFrame(fps)
            st.dataframe(fp_df.style.applymap(
                lambda v: "background-color: #fadbd8" if v == "ALLOW" else "",
                subset=["Predicted"]
            ), use_container_width=True)
            st.download_button(
                "⬇️ Export False Positives",
                data=fp_df.to_csv(index=False).encode(),
                file_name="false_positives.csv",
                mime="text/csv",
            )

        if fns:
            st.subheader("🟡 False Negatives — Should be ALLOWED but predicted DENY")
            fn_df = pd.DataFrame(fns)
            st.dataframe(fn_df.style.applymap(
                lambda v: "background-color: #fef9e7" if v == "DENY" else "",
                subset=["Predicted"]
            ), use_container_width=True)
            st.download_button(
                "⬇️ Export False Negatives",
                data=fn_df.to_csv(index=False).encode(),
                file_name="false_negatives.csv",
                mime="text/csv",
            )
