import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
import json

# ========================= Page Config =========================
st.set_page_config(
    page_title="Loan Approval Dashboard",
    layout="wide",
    page_icon="🏦"
)

# ========================= Load Assets =========================
@st.cache_resource
def load_assets():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    m_path   = os.path.join(BASE_DIR, "saved_models")

    models = {
        "Logistic Regression": joblib.load(os.path.join(m_path, "logistic_regression.pkl")),
        "KNN":                 joblib.load(os.path.join(m_path, "knn_model.pkl")),
        "Decision Tree":       joblib.load(os.path.join(m_path, "decision_tree.pkl")),
    }
    preprocessors = {
        "imputer":       joblib.load(os.path.join(m_path, "imputer.pkl")),
        "onehot":        joblib.load(os.path.join(m_path, "onehot_encoder.pkl")),
        "scaler":        joblib.load(os.path.join(m_path, "standard_scaler.pkl")),
        "label_encoder": joblib.load(os.path.join(m_path, "label_encoder.pkl")),
    }
    with open(os.path.join(m_path, "results.json"), "r") as f:
        results = json.load(f)

    return models, preprocessors, results

@st.cache_data
def load_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    return pd.read_csv(os.path.join(BASE_DIR, "Loan_approval.csv"))

try:
    models, preprocessors, results = load_assets()
    assets_ok = True
except Exception as e:
    st.error(f"⚠️ Error loading models: {e}")
    assets_ok = False

try:
    df_raw = load_data()
    data_ok = True
except Exception:
    data_ok = False

# ========================= Sidebar =========================
with st.sidebar:
    st.title("🏦 Loan Approval")
    st.caption("ML Classification Project")
    st.divider()
    menu = st.radio("Navigation", ["🏠 Home", "📊 Analytics", "🔮 Prediction"])


# ========================= HOME PAGE =========================
if menu == "🏠 Home":
    st.title("🏦 Loan Approval Prediction Dashboard")
    st.caption("Helping predict loan decisions using machine learning — so banks can approve faster and fairer.")
    st.divider()

    # --- Metrics ---
    lr_acc  = results["logistic_regression"]["accuracy"]
    dt_acc  = results["decision_tree"]["accuracy"]
    knn_acc = results["knn"]["accuracy"]
    avg_acc = round((lr_acc + dt_acc + knn_acc) / 3, 4)

    acc_map    = {"Logistic Regression": lr_acc, "Decision Tree": dt_acc, "KNN": knn_acc}
    best_model = max(acc_map, key=acc_map.get)

    if data_ok:
        df          = df_raw.copy()
        total_apps  = len(df)
        approved_df = df[df['loan_decision'].str.lower() == 'approved']
        avg_loan    = round(approved_df['loan_amount'].mean(), 0) if len(approved_df) > 0 else 0
    else:
        total_apps = "N/A"
        avg_loan   = "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏦 Total Applications", f"{total_apps:,}" if isinstance(total_apps, int) else total_apps)
    c2.metric("📊 Avg Model Accuracy",  f"{avg_acc:.1%}")
    c3.metric("🏆 Best Model",          best_model)
    c4.metric("💰 Avg Approved Loan",   f"${avg_loan:,.0f}" if isinstance(avg_loan, float) else avg_loan)

    st.divider()

    # --- Accuracy Bar ---
    st.subheader("Model Accuracy Comparison")
    df_perf = pd.DataFrame({
        "Model":    ["Logistic Regression", "KNN", "Decision Tree"],
        "Accuracy": [lr_acc, knn_acc, dt_acc]
    })
    fig_bar = px.bar(
        df_perf, x="Model", y="Accuracy",
        color="Model", text="Accuracy",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_bar.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    fig_bar.update_layout(
        showlegend=False,
        yaxis=dict(tickformat=".0%", range=[0, 1.1]),
        xaxis_title="", yaxis_title="Accuracy",
        margin=dict(t=40, b=20)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # --- Model Results Tabs ---
    st.subheader("📈 Model Results")
    tab_lr, tab_dt, tab_knn = st.tabs(["Logistic Regression", "Decision Tree", "KNN"])

    # ---- Logistic Regression ----
    with tab_lr:
        st.metric("Accuracy", f"{lr_acc:.1%}")
        st.divider()

        st.markdown("**Confusion Matrix** — shows correct vs incorrect predictions for each class.")
        cm = np.array(results["logistic_regression"]["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual"),
            x=["Approved", "Rejected"],
            y=["Approved", "Rejected"]
        )
        fig_cm.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("**ROC Curve** — measures the model's ability to distinguish between Approved and Rejected.")
        fpr = results["logistic_regression"]["fpr"]
        tpr = results["logistic_regression"]["tpr"]
        auc = results["logistic_regression"]["roc_auc"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC = {auc:.2f}", line=dict(color="#2ecc71", width=2)))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="gray"), name="Random"
        ))
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(t=10, b=10)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # ---- Decision Tree ----
    with tab_dt:
        st.metric("Accuracy", f"{dt_acc:.1%}")
        st.divider()

        st.markdown("**Confusion Matrix** — shows correct vs incorrect predictions for each class.")
        cm = np.array(results["decision_tree"]["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True,
            color_continuous_scale="Oranges",
            labels=dict(x="Predicted", y="Actual"),
            x=["Approved", "Rejected"],
            y=["Approved", "Rejected"]
        )
        fig_cm.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("**Decision Tree Visualization** — shows the decision rules the model uses to classify applicants.")
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        tree_img_path = os.path.join(BASE_DIR, "decision_tree.png")
        if os.path.exists(tree_img_path):
            st.image(tree_img_path, use_container_width=True, caption="Decision Tree (max_depth=5)")
        else:
            st.warning("⚠️ decision_tree.png not found — run main.py first to generate it.")

    # ---- KNN ----
    with tab_knn:
        st.metric("Accuracy", f"{knn_acc:.1%}")
        st.divider()

        st.markdown("**Confusion Matrix** — shows correct vs incorrect predictions for each class.")
        cm = np.array(results["knn"]["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True,
            color_continuous_scale="Greens",
            labels=dict(x="Predicted", y="Actual"),
            x=["Approved", "Rejected"],
            y=["Approved", "Rejected"]
        )
        fig_cm.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("**Best K Value Chart** — shows how accuracy changes with different K values to find the optimal K.")
        fig_k = px.line(
            x=results["knn"]["k_values"],
            y=results["knn"]["k_accuracies"],
            markers=True,
            labels={"x": "K Value", "y": "Accuracy"}
        )
        fig_k.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_k, use_container_width=True)


# ========================= ANALYTICS PAGE =========================
elif menu == "📊 Analytics":
    st.title("📊 Analytics")
    st.caption("Explore the dataset through EDA and preprocessing insights.")
    st.divider()

    if not data_ok:
        st.warning("⚠️ Loan_approval.csv not found in the project folder.")
    else:
        df = df_raw.copy()
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        # 1. Loan Decision Distribution
        st.subheader("1. Loan Decision Distribution")
        st.caption("How many applicants were Approved vs Rejected.")
        counts = df['loan_decision'].value_counts().reset_index()
        counts.columns = ['Decision', 'Count']
        fig_pie = px.pie(
            counts, names='Decision', values='Count',
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.5
        )
        fig_pie.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

        st.divider()

        # 2. Feature Distribution (Histogram)
        st.subheader("2. Feature Distribution")
        st.caption("Distribution of each numeric feature split by loan decision.")
        hist_col = st.selectbox(
            "Select Feature",
            ['age', 'monthly_income', 'credit_score', 'loan_amount', 'debt_to_income', 'bank_account_years'],
            key="hist_sel"
        )
        fig_hist = px.histogram(
            df, x=hist_col, color='loan_decision',
            barmode='group', opacity=0.85,
            color_discrete_map={"Approved": "#2ecc71", "Rejected": "#e74c3c"},
            nbins=30
        )
        fig_hist.update_layout(
            margin=dict(t=10, b=10),
            xaxis_title=hist_col.replace('_', ' ').title(),
            bargap=0.1
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        st.divider()

        # 3. Scatter Plot
        st.subheader("3. Credit Score vs Monthly Income")
        st.caption("Relationship between credit score and income — colored by loan decision.")
        fig_scatter = px.scatter(
            df, x='credit_score', y='monthly_income',
            color='loan_decision',
            color_discrete_map={"Approved": "#2ecc71", "Rejected": "#e74c3c"},
            opacity=0.65
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.divider()

        # 4. Boxplot
        st.subheader("4. Feature Comparison by Loan Decision")
        st.caption("Shows how each feature differs between Approved and Rejected applicants.")
        col_sel = st.selectbox(
            "Select Feature",
            ['credit_score', 'monthly_income', 'age', 'debt_to_income', 'loan_amount'],
            key="box_sel"
        )
        fig_box = px.box(
            df, x='loan_decision', y=col_sel,
            color='loan_decision',
            color_discrete_map={"Approved": "#2ecc71", "Rejected": "#e74c3c"}
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

        st.divider()

        # 5. Correlation Heatmap
        st.subheader("5. Correlation Heatmap")
        st.caption("Strength of relationship between numeric features — closer to 1 or -1 means stronger correlation.")
        num_df   = df.select_dtypes(include='number')
        corr     = num_df.corr().round(2)
        fig_heat = px.imshow(
            corr, text_auto=True,
            color_continuous_scale='RdBu_r',
            aspect='auto'
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.divider()

        # 6. Outlier Detection
        st.subheader("6. Outlier Detection")
        st.caption("IQR method — outliers are clipped to reduce their effect on the model without removing rows.")
        outlier_features = ['credit_score', 'monthly_income', 'age', 'debt_to_income', 'loan_amount', 'bank_account_years']
        selected_outlier = st.selectbox("Select Feature to Inspect", outlier_features, key="outlier_sel")

        Q1  = df[selected_outlier].quantile(0.25)
        Q3  = df[selected_outlier].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers_count = len(df[(df[selected_outlier] < lower) | (df[selected_outlier] > upper)])

        fig_out = px.box(df, y=selected_outlier, color_discrete_sequence=['#636EFA'])
        fig_out.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_out, use_container_width=True)
        st.info(f"**{outliers_count}** outlier(s) detected in **{selected_outlier}** — clipped to IQR fence values.")

        st.divider()

        # 7. SMOTE
        st.subheader("7. Class Balancing — SMOTE")
        st.caption("SMOTE generates synthetic samples for the minority class to balance training data.")
        decision_counts = df['loan_decision'].value_counts()
        approved_count  = decision_counts.get('Approved', decision_counts.get('approved', 0))
        rejected_count  = decision_counts.get('Rejected', decision_counts.get('rejected', 0))
        majority = max(approved_count, rejected_count)

        smote_df = pd.DataFrame({
            'Class':  ['Approved', 'Rejected', 'Approved', 'Rejected'],
            'Count':  [approved_count, rejected_count, majority, majority],
            'Stage':  ['Before SMOTE', 'Before SMOTE', 'After SMOTE', 'After SMOTE']
        })
        fig_smote = px.bar(
            smote_df, x='Class', y='Count', color='Stage',
            barmode='group',
            color_discrete_sequence=['#EF553B', '#00CC96']
        )
        fig_smote.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_smote, use_container_width=True)

        st.divider()

        # 8. PCA
        st.subheader("8. PCA — Dimensionality Reduction")
        st.caption("All features reduced to 2 components for visualization. Well-separated points mean the model can distinguish between classes.")
        pca_path = os.path.join(BASE_DIR, "pca_scatter.png")
        if os.path.exists(pca_path):
            st.image(pca_path, use_container_width=True, caption="PCA Scatter Plot (PC1 vs PC2) — colored by Loan Decision")
        else:
            st.warning("⚠️ pca_scatter.png not found. Run main.py to generate it.")

        st.divider()

        # 9. Raw Data
        st.subheader("9. Raw Data Preview")
        st.caption("First 20 rows of the original dataset.")
        st.dataframe(df.head(20), use_container_width=True)


# ========================= PREDICTION PAGE =========================
elif menu == "🔮 Prediction":
    st.title("🔮 Make a Prediction")
    st.caption("Enter applicant details and choose a model to predict loan approval.")
    st.divider()

    if not assets_ok:
        st.error("⚠️ Models not loaded. Please run main.py first to generate the saved_models folder.")
        st.stop()

    st.subheader("Choose Model")
    selected_model = st.selectbox("", list(models.keys()), label_visibility="collapsed")
    st.divider()

    st.subheader("Applicant Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        age        = st.number_input("Age", 18, 70, 30)
        gender     = st.selectbox("Gender", ["male", "female"])
        employment = st.selectbox("Employment Status", ["Employed", "Unemployed", "Self-employed"])
        income     = st.number_input("Monthly Income", 0, 100000, 5000)
        amount     = st.number_input("Loan Amount", 0, 500000, 10000)

    with col2:
        score   = st.number_input("Credit Score", 300, 850, 650)
        dti     = st.number_input("Debt to Income", 0.0, 1.0, 0.3, step=0.01)
        edu     = st.selectbox("Education", ["high school", "bachelor", "master", "phd", "unknown"])
        marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        deps    = st.number_input("Num Dependents", 0, 10, 0)

    with col3:
        default = st.selectbox("Previous Default", ["no", "yes"])
        city    = st.text_input("City", "Cairo")
        years   = st.number_input("Bank Account Years", 0, 50, 5)

    st.divider()

    if st.button("🔮 Predict Now"):
        num_cols = ['age', 'monthly_income', 'loan_amount',
                    'credit_score', 'debt_to_income',
                    'num_dependents', 'bank_account_years']
        cat_cols = ['gender', 'employment_status', 'education',
                    'marital_status', 'previous_default', 'city']

        input_data = pd.DataFrame(
            [[age, income, amount, score, dti, deps, years,
              gender, employment, edu, marital, default, city]],
            columns=num_cols + cat_cols
        )

        try:
            imputer_obj, n_cols, c_cols = preprocessors["imputer"]

            # Reorder input to match imputer column order
            input_reordered = input_data[n_cols + c_cols]
            imputed    = imputer_obj.transform(input_reordered)
            imputed_df = pd.DataFrame(imputed, columns=n_cols + c_cols)

            encoded = preprocessors["onehot"].transform(imputed_df)
            scaled  = preprocessors["scaler"].transform(encoded)

            model = models[selected_model]
            pred  = model.predict(scaled)[0]
            label = preprocessors["label_encoder"].inverse_transform([pred])[0]

            st.divider()
            st.subheader("Prediction Result")

            if label.lower() == "approved":
                st.success(f"✅ **Approved** — Model: {selected_model}")
            else:
                st.error(f"❌ **Rejected** — Model: {selected_model}")

            # Show input summary
            with st.expander("📋 Input Summary"):
                st.dataframe(input_data, use_container_width=True)

        except Exception as e:
            st.error(f"⚠️ Prediction error: {e}")
            st.info("Make sure you ran main.py in the same Python environment as this dashboard.")