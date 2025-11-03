# streamlit_xai_sales_dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, confusion_matrix
import joblib
import os
import shap
import matplotlib.pyplot as plt
from io import StringIO

# --- Configuration ---
st.set_page_config(
    page_title="Sales XAI Dashboard",
    page_icon="📊",
    layout="wide"
)

# --- Constants ---
DATA_STORE_PATH = "data_store.csv"
MODEL_STORE_PATH = "model.pkl"

# --- Helper functions ---

def load_data(uploaded_file):
    try:
        return pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def process_data(df):
    if df is None or df.empty:
        return pd.DataFrame()

    # Basic cleanup
    df = df.copy().drop_duplicates().reset_index(drop=True)

    # Ensure an id column
    col_lower = [c.lower() for c in df.columns]
    if 'id' not in col_lower:
        df.insert(0, 'id', range(1, len(df) + 1))

    # Try to parse dates and numeric columns
    for col in df.columns:
        if df[col].dtype == 'object':
            # Try datetime
            try:
                parsed = pd.to_datetime(df[col], errors='raise')
                df[col] = parsed
                st.info(f"Column '{col}' parsed as datetime.")
                continue
            except Exception:
                pass
            # Try numeric
            try:
                df[col] = pd.to_numeric(df[col], errors='raise')
                st.info(f"Column '{col}' converted to numeric.")
            except Exception:
                pass

    # Fill missing values (simple strategy)
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "", inplace=True)

    return df

def save_to_disk(df, model):
    if df is not None and not df.empty:
        df.to_csv(DATA_STORE_PATH, index=False)
    if model is not None:
        joblib.dump(model, MODEL_STORE_PATH)

def load_from_disk():
    df = None
    model = None
    if os.path.exists(DATA_STORE_PATH):
        df = pd.read_csv(DATA_STORE_PATH, parse_dates=True, infer_datetime_format=True)
    if os.path.exists(MODEL_STORE_PATH):
        try:
            model = joblib.load(MODEL_STORE_PATH)
        except Exception:
            model = None
    return df, model

def calculate_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).reset_index(drop=True)
        return importance_df
    return None

@st.cache_resource(show_spinner=False)
def train_model_cached(model_type, X_train, y_train, n_estimators=100):
    if model_type == "Classification":
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    return model

def generate_shap_explainer_and_values(model, X_train, X_sample, model_type):
    """Return explainer object and shap_values in normalized np array (n_samples, n_features)."""
    try:
        # Preferred modern API
        try:
            explainer = shap.Explainer(model, X_train, feature_names=X_train.columns.tolist())
            shap_out = explainer(X_sample)  # shap_values object-like
            # shap_out.values can be (n_samples, n_features) or (n_samples, n_classes, n_features)
            values = shap_out.values
            base_values = shap_out.base_values
            return explainer, values, base_values
        except Exception:
            # fallback to TreeExplainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            base_values = explainer.expected_value
            return explainer, shap_values, base_values
    except Exception as e:
        st.error(f"SHAP generation failed: {e}")
        return None, None, None

def select_sales_target(df):
    """Try to auto-detect a sales/revenue target column, fallback to numeric selection by user."""
    candidates = [c for c in df.columns if any(x in c.lower() for x in ['sales','revenue','target','amount','income','turnover'])]
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if candidates:
        # prefer numeric candidate
        for c in candidates:
            if c in numeric_cols:
                return c
        return candidates[0]
    # fallback: let user select if more than 1 numeric
    if numeric_cols:
        # heuristics: choose the last numeric column if no clear candidate
        return None  # indicates user selection required
    return None

def aggregate_periods_and_detect_change(df, time_col, target_col, recent_fraction=0.2):
    """
    If time_col exists, sort by time and compare mean target in recent_fraction vs previous same-length window.
    Otherwise split by index (last recent_fraction of rows vs previous).
    Returns: (recent_df, prev_df, change_value (recent_mean - prev_mean))
    """
    if df.empty or target_col not in df.columns:
        return None, None, 0.0
    df_local = df.copy().sort_values(time_col) if time_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[time_col]) else df.copy()
    n = len(df_local)
    if n < 4:
        return df_local, pd.DataFrame(), 0.0
    k = max(1, int(np.ceil(n * recent_fraction)))
    recent = df_local.iloc[-k:]
    prev = df_local.iloc[-2*k:-k] if n >= 2*k else df_local.iloc[:n-k]
    recent_mean = recent[target_col].mean()
    prev_mean = prev[target_col].mean() if not prev.empty else 0.0
    change = recent_mean - prev_mean
    return recent, prev, change

def explain_aggregate_change_using_shap(shap_values, X_sample, feature_names, direction="down", top_k=5):
    """
    Summarize mean absolute and signed SHAP contributions and return top positive/negative drivers.
    shap_values should be a numpy array (n_samples, n_features) or list for multiclass.
    direction is 'down' or 'up' to tailor messages.
    """
    # If shap_values is multiclass (list or array with shape[1] == n_classes), try to collapse by taking class 1 or mean
    if isinstance(shap_values, list):
        # choose the class with max mean absolute impact
        arrs = [np.abs(s).mean(axis=0) for s in shap_values]
        idx = np.argmax([a.sum() for a in arrs])
        sv = shap_values[idx]
    else:
        # If shap_values shape is (n_samples, n_features) -> use directly
        if shap_values.ndim == 3:
            # (n_samples, n_classes, n_features) -> pick class with largest mean abs
            mean_per_class = np.abs(shap_values).mean(axis=0).sum(axis=1) # shape n_classes
            class_idx = np.argmax(mean_per_class)
            sv = shap_values[:, class_idx, :]
        else:
            sv = shap_values

    mean_signed = np.mean(sv, axis=0)
    mean_abs = np.mean(np.abs(sv), axis=0)
    df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_SHAP': mean_signed,
        'Mean_ABS_SHAP': mean_abs
    }).sort_values('Mean_ABS_SHAP', ascending=False).reset_index(drop=True)

    # Top positive (increasing prediction) and negative (decreasing)
    top_pos = df[df['Mean_SHAP'] > 0].head(top_k)
    top_neg = df[df['Mean_SHAP'] < 0].head(top_k)

    return df, top_pos, top_neg

def generate_suggestion_for_feature(feature_name, mean_shap):
    """
    Produce a template suggestion for a feature depending on impact sign.
    These are high-level prompts; domain-specific changes should be done manually.
    """
    if mean_shap > 0:
        return f"Feature '{feature_name}' tends to push SALES UP in the recent period. Consider investing more or scaling whatever activity this feature represents (e.g., promotions, ad spend, availability)."
    elif mean_shap < 0:
        return f"Feature '{feature_name}' tends to push SALES DOWN. Investigate this feature for issues: pricing increases, stockouts, poor conversion, or channel problems could be causes."
    else:
        return f"Feature '{feature_name}' has minimal net effect; monitor it but focus on higher-impact features."

# --- Session state initialization ---
if 'df' not in st.session_state:
    st.session_state.df, st.session_state.model = load_from_disk()
    if st.session_state.df is None:
        st.session_state.df = pd.DataFrame()
        st.session_state.model = None
    st.session_state.metrics = None
    st.session_state.predictions = None
    st.session_state.feature_importance = None
    st.session_state.shap_data = None
    st.session_state.feature_names = None
    st.session_state.X_train = None
    st.session_state.X_test = None

# --- Sidebar ---
with st.sidebar:
    st.header("Controls")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        new_data = load_data(uploaded_file)
        if new_data is not None:
            st.session_state.df = process_data(new_data)
            st.success("Data loaded and processed successfully!")
            # clear model info on new data
            st.session_state.model = None
            st.session_state.metrics = None
            st.session_state.predictions = None
            st.session_state.feature_importance = None
            st.session_state.shap_data = None
            st.session_state.feature_names = None
            st.session_state.X_train = None
            st.session_state.X_test = None

    if not st.session_state.df.empty:
        if st.button("Clear All Data"):
            st.session_state.df = pd.DataFrame()
            st.session_state.model = None
            st.session_state.metrics = None
            st.session_state.predictions = None
            st.session_state.feature_importance = None
            st.session_state.shap_data = None
            st.session_state.feature_names = None
            st.session_state.X_train = None
            st.session_state.X_test = None
            if os.path.exists(DATA_STORE_PATH):
                os.remove(DATA_STORE_PATH)
            if os.path.exists(MODEL_STORE_PATH):
                os.remove(MODEL_STORE_PATH)
            st.experimental_rerun()

        st.markdown("---")
        st.header("Predictive Analysis")
        numeric_cols = st.session_state.df.select_dtypes(include=np.number).columns.tolist()

        # Attempt to auto-detect a target (sales-like) column
        proposed_target = None
        candidates = [c for c in st.session_state.df.columns if any(x in c.lower() for x in ['sales','revenue','target','amount','income','turnover'])]
        if candidates:
            proposed_target = [c for c in candidates if c in numeric_cols]
            if proposed_target:
                proposed_target = proposed_target[0]
            else:
                proposed_target = candidates[0]

        if proposed_target:
            st.markdown(f"**Auto-detected target candidate:** `{proposed_target}` — change below if incorrect.")
        if len(numeric_cols) > 1:
            target_variable = st.selectbox("Select Target Variable", options=numeric_cols, index=numeric_cols.index(proposed_target) if proposed_target in numeric_cols else 0)
            if st.button("Train Model & Generate XAI"):
                with st.spinner("Training model and generating explanations..."):
                    df_ml = st.session_state.df.copy()
                    # features = all numeric except target
                    X = df_ml.select_dtypes(include=np.number).drop(columns=[target_variable])
                    y = df_ml[target_variable]
                    st.session_state.feature_names = X.columns.tolist()

                    # classification heuristic
                    is_classification = len(y.unique()) < 20 and y.nunique() <= 20 and y.dtype in [np.int64, np.int32] and y.nunique() <= 10

                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test

                    model_type = "Classification" if is_classification else "Regression"
                    model = train_model_cached(model_type, X_train, y_train, n_estimators=100)
                    # predictions & metrics
                    if is_classification:
                        preds = model.predict(X_test)
                        acc = accuracy_score(y_test, preds)
                        cm = confusion_matrix(y_test, preds)
                        st.session_state.metrics = {"type": "Classification", "accuracy": acc, "confusion_matrix": cm}
                        st.session_state.predictions = pd.DataFrame({'Actual': y_test.reset_index(drop=True), 'Predicted': preds})
                    else:
                        preds = model.predict(X_test)
                        r2 = r2_score(y_test, preds)
                        rmse = np.sqrt(mean_squared_error(y_test, preds))
                        st.session_state.metrics = {"type": "Regression", "r2_score": r2, "rmse": rmse}
                        st.session_state.predictions = pd.DataFrame({'Actual': y_test.reset_index(drop=True), 'Predicted': preds})

                    st.session_state.model = model
                    # feature importance
                    st.session_state.feature_importance = calculate_feature_importance(model, st.session_state.feature_names)

                    # SHAP: use a representative sample from X_test to compute values
                    sample_size = min(len(X_test), 200)
                    X_sample = X_test.sample(sample_size, random_state=42)
                    explainer, vals, base_vals = generate_shap_explainer_and_values(model, X_train, X_sample, model_type)
                    if explainer is not None:
                        st.session_state.shap_data = {
                            'explainer': explainer,
                            'shap_values': vals,
                            'base_values': base_vals,
                            'X_sample': X_sample
                        }
                    st.success("Model trained and SHAP explanations generated!")

        else:
            st.warning("Not enough numeric columns for prediction. Please upload a dataset with numeric features and a numeric target (e.g., sales, revenue).")

        st.markdown("---")
        st.header("Alerts & Thresholds")
        numeric_cols = st.session_state.df.select_dtypes(include=np.number).columns.tolist()
        alert_col = st.selectbox("Select Metric to Monitor", options=numeric_cols)
        alert_agg = st.selectbox("Aggregation", ["Mean", "Sum", "Max", "Min"])
        threshold = st.number_input("Set Threshold", value=float(st.session_state.df[alert_col].mean() if alert_col else 0.0))
        condition = st.selectbox("Condition", ["Greater Than", "Less Than"])

# --- Main page ---
st.title("📊 Sales Explainability Dashboard (XAI)")

if st.session_state.df.empty:
    st.info("Upload a CSV on the left to get started. Prefer datasets with a date/time column and a numeric 'sales'/'revenue' target.")
else:
    df = st.session_state.df.copy()
    st.header("Dashboard Overview")

    # KPI + Alert
    if 'alert_col' in locals() and alert_col:
        agg_func = {
            "Mean": df[alert_col].mean,
            "Sum": df[alert_col].sum,
            "Max": df[alert_col].max,
            "Min": df[alert_col].min
        }[alert_agg]
        metric_value = agg_func()
        is_alert = (condition == "Greater Than" and metric_value > threshold) or (condition == "Less Than" and metric_value < threshold)
        delta_text = f"ALERT" if is_alert else "OK"
        st.metric(label=f"{alert_agg} of {alert_col}", value=f"{metric_value:,.2f}", delta=delta_text)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(df))
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing cells", int(df.isnull().sum().sum()))

    # Visualizations
    st.header("Visualizations")
    datetime_cols = df.select_dtypes(include=['datetime64[ns]', 'datetime64']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if datetime_cols and numeric_cols:
        st.subheader("Time-series")
        time_col = st.selectbox("Time column", options=datetime_cols)
        value_col = st.selectbox("Value column", options=numeric_cols, index=0)
        if time_col and value_col:
            fig = px.line(df.sort_values(time_col), x=time_col, y=value_col, title=f"{value_col} over time")
            st.plotly_chart(fig, use_container_width=True)
    else:
        time_col = None

    if categorical_cols and numeric_cols:
        st.subheader("Category comparisons")
        cat_col = st.selectbox("Categorical for comparison", options=categorical_cols)
        num_col = st.selectbox("Numeric for comparison", options=numeric_cols)
        if cat_col and num_col:
            fig = px.box(df, x=cat_col, y=num_col, title=f"{num_col} by {cat_col}")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Numeric distribution")
    if numeric_cols:
        dist_col = st.selectbox("Distribution column", options=numeric_cols)
        if dist_col:
            fig = px.histogram(df, x=dist_col, title=f"Distribution of {dist_col}")
            st.plotly_chart(fig, use_container_width=True)

    # Predictive results
    if st.session_state.metrics:
        st.header("Predictive Analysis Results")
        metrics = st.session_state.metrics
        if metrics["type"] == "Regression":
            st.metric("Model Type", "Regression")
            st.metric("R² Score", f"{metrics['r2_score']:.4f}")
            st.metric("RMSE", f"{metrics['rmse']:.4f}")
            if st.session_state.predictions is not None:
                fig = px.scatter(st.session_state.predictions, x='Actual', y='Predicted', title='Actual vs Predicted')
                fig.add_trace(go.Scatter(x=[st.session_state.predictions['Actual'].min(), st.session_state.predictions['Actual'].max()],
                                         y=[st.session_state.predictions['Actual'].min(), st.session_state.predictions['Actual'].max()],
                                         mode='lines', name='Ideal Fit', line=dict(dash='dash')))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.metric("Model Type", "Classification")
            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            if 'confusion_matrix' in metrics:
                fig = px.imshow(metrics['confusion_matrix'], text_auto=True, title='Confusion Matrix')
                st.plotly_chart(fig, use_container_width=True)

    # Explainable AI section
    if st.session_state.feature_importance is not None:
        st.header("🔍 Explainable AI - Feature Impact")

        # Feature Importance bar
        fi = st.session_state.feature_importance.copy()
        st.subheader("Feature Importance (global)")
        fi_fig = px.bar(fi.sort_values('Importance', ascending=True), x='Importance', y='Feature', orientation='h', title='Feature importance (Random Forest)')
        st.plotly_chart(fi_fig, use_container_width=True)

        # SHAP analyses
        shap_data = st.session_state.shap_data
        if shap_data is not None and shap_data.get('shap_values') is not None:
            st.subheader("SHAP explanations")
            shap_vals = shap_data['shap_values']
            X_sample = shap_data['X_sample']
            explainer = shap_data['explainer']
            base_vals = shap_data.get('base_values', None)

            # Normalize shap_vals to 2D (n_samples, n_features) for many plots
            # SHAP output may be: array (n_samples, n_features) OR (n_samples, n_classes, n_features) OR list
            # We will compute a mean-abs ranking and plot the summary/dot plots using shap API where possible.

            # SHAP summary dot plot
            st.markdown("**SHAP summary (dot)**")
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                # shap.summary_plot supports several formats; call and capture
                if isinstance(shap_vals, list):
                    # pick class with largest mean abs
                    idx = np.argmax([np.abs(v).mean() for v in shap_vals])
                    shap.summary_plot(shap_vals[idx], X_sample, plot_type="dot", show=False)
                else:
                    if getattr(shap_vals, 'shape', None) and shap_vals.ndim == 3:
                        # pick class with max mean abs
                        mean_per_class = np.abs(shap_vals).mean(axis=0).sum(axis=1)
                        class_idx = np.argmax(mean_per_class)
                        shap.summary_plot(shap_vals[:, class_idx, :], X_sample, plot_type="dot", show=False)
                    else:
                        shap.summary_plot(shap_vals, X_sample, plot_type="dot", show=False)
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.write("Could not draw SHAP summary plot:", e)

            # SHAP mean absolute bar
            st.markdown("**Mean absolute SHAP (global importance)**")
            try:
                fig, ax = plt.subplots(figsize=(8, 6))
                if isinstance(shap_vals, list):
                    idx = np.argmax([np.abs(v).mean() for v in shap_vals])
                    shap.summary_plot(shap_vals[idx], X_sample, plot_type="bar", show=False)
                else:
                    if shap_vals.ndim == 3:
                        class_idx = np.argmax(np.abs(shap_vals).mean(axis=0).sum(axis=1))
                        shap.summary_plot(shap_vals[:, class_idx, :], X_sample, plot_type="bar", show=False)
                    else:
                        shap.summary_plot(shap_vals, X_sample, plot_type="bar", show=False)
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.write("Could not draw SHAP bar plot:", e)

            # Individual feature dependence
            st.subheader("Feature drill-down")
            if st.session_state.feature_names:
                sel_feat = st.selectbox("Feature to analyze", options=st.session_state.feature_names)
                if sel_feat:
                    feat_idx = st.session_state.feature_names.index(sel_feat)
                    try:
                        fig, ax = plt.subplots(figsize=(10, 4))
                        # shap.dependence_plot accepts either name or index
                        shap.dependence_plot(sel_feat, shap_vals, X_sample, show=False, interaction_index=None)
                        st.pyplot(fig)
                        plt.close()
                    except Exception as e:
                        st.write("Could not draw dependence plot:", e)

            # Single-sample waterfall
            st.subheader("Explain single sample (waterfall)")
            sample_idx = st.slider("Sample index (from X_sample)", min_value=0, max_value=max(0, len(X_sample)-1), value=0)
            if len(X_sample) > 0:
                # prepare appropriate arrays for waterfall
                try:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    # shap.Explanation compatibility
                    if isinstance(shap_vals, list):
                        # pick class index
                        idx = 0 if len(shap_vals) == 1 else 1 if len(shap_vals) > 1 else 0
                        values = shap_vals[idx][sample_idx]
                    else:
                        if shap_vals.ndim == 3:
                            class_idx = np.argmax(np.abs(shap_vals).mean(axis=0).sum(axis=1))
                            values = shap_vals[sample_idx, class_idx, :]
                        else:
                            values = shap_vals[sample_idx]
                    # base value extraction
                    try:
                        base_value = shap_data['explainer'].base_values if hasattr(shap_data['explainer'], 'base_values') else base_vals
                        # for shap.Explainer objects base_values might be array
                        if isinstance(base_value, np.ndarray):
                            base_value_display = base_value[0] if base_value.size > 1 else base_value
                        else:
                            base_value_display = base_value
                    except Exception:
                        base_value_display = None

                    # shap.waterfall_plot expects an Explanation or shap values object
                    try:
                        shap.waterfall_plot(shap.Explanation(values=values,
                                                            base_values=base_value_display,
                                                            data=X_sample.iloc[sample_idx],
                                                            feature_names=st.session_state.feature_names), show=False)
                        st.pyplot(plt.gcf())
                        plt.close()
                    except Exception:
                        # fallback: show top contributors table
                        contrib_df = pd.DataFrame({
                            'Feature': st.session_state.feature_names,
                            'SHAP': values
                        }).sort_values('SHAP', key=lambda x: -np.abs(x))
                        st.dataframe(contrib_df.head(15))
                except Exception as e:
                    st.write("Could not render waterfall:", e)

            # Aggregate change explanation (sales up/down)
            st.header("Why did SALES change? (Aggregate explanation)")
            # heuristics to pick a target
            sales_candidates = [c for c in df.columns if any(x in c.lower() for x in ['sales','revenue','amount','income','turnover'])]
            target_col = sales_candidates[0] if sales_candidates else (numeric_cols[0] if numeric_cols else None)
            if not target_col:
                st.info("No numeric target column detected to explain sales change. Upload a dataset with a 'sales' or 'revenue' column, or select a numeric target in the sidebar.")
            else:
                recent_df, prev_df, change = aggregate_periods_and_detect_change(df, time_col, target_col)
                if recent_df is None:
                    st.info("Not enough data to compute aggregate change.")
                else:
                    change_pct = (change / (prev_df[target_col].mean() if not prev_df.empty else 1.0)) * 100 if prev_df is not None and not prev_df.empty else np.nan
                    sign = "increase" if change > 0 else "decrease" if change < 0 else "no change"
                    st.metric(label=f"Recent vs previous mean ({target_col})", value=f"{change:+.2f}", delta=f"{change_pct:+.2f}% ({sign})")

                    # Find which features contributed most to this aggregate change using SHAP:
                    # We'll compute SHAP for recent samples and previous samples (if available) and compare mean SHAP per feature.
                    if shap_vals is not None:
                        # get sample indices corresponding to recent_df (if X_sample rows are from X_test, we need to map—approximate by evaluating explainer on recent & prev feature sets)
                        # Build features for recent and prev based on st.session_state.feature_names
                        features = st.session_state.feature_names
                        if features:
                            X_recent = recent_df[features].copy().reset_index(drop=True)
                            X_prev = prev_df[features].copy().reset_index(drop=True) if not prev_df.empty else pd.DataFrame(columns=features)
                            # sample if too big
                            try:
                                r_sample = X_recent.sample(min(len(X_recent), 200), random_state=42) if not X_recent.empty else X_recent
                                p_sample = X_prev.sample(min(len(X_prev), 200), random_state=42) if not X_prev.empty else X_prev
                            except Exception:
                                r_sample = X_recent
                                p_sample = X_prev

                            try:
                                # compute shap on recent and prev using stored explainer (prefer the same explainer)
                                expl = shap_data['explainer']
                                r_vals_obj = expl(r_sample) if hasattr(expl, '__call__') else None
                                p_vals_obj = expl(p_sample) if (not p_sample.empty and hasattr(expl, '__call__')) else None

                                def extract_values(obj):
                                    if obj is None:
                                        return None
                                    v = obj.values if hasattr(obj, 'values') else obj
                                    return v

                                r_vals = extract_values(r_vals_obj)
                                p_vals = extract_values(p_vals_obj)

                                # produce comparative dataframes
                                if r_vals is not None:
                                    rdf, r_top_pos, r_top_neg = explain_aggregate_change_using_shap(r_vals, r_sample, features, direction="up")
                                else:
                                    rdf = pd.DataFrame()
                                    r_top_pos = pd.DataFrame()
                                    r_top_neg = pd.DataFrame()

                                if p_vals is not None and not p_sample.empty:
                                    pdf, p_top_pos, p_top_neg = explain_aggregate_change_using_shap(p_vals, p_sample, features, direction="down")
                                else:
                                    pdf = pd.DataFrame()
                                    p_top_pos = pd.DataFrame()
                                    p_top_neg = pd.DataFrame()

                                # Compare mean signed differences: recent_mean - prev_mean
                                if not rdf.empty and not pdf.empty:
                                    merged = rdf[['Feature','Mean_SHAP']].merge(pdf[['Feature','Mean_SHAP']], on='Feature', suffixes=('_recent','_prev'))
                                    merged['delta_mean_shap'] = merged['Mean_SHAP_recent'] - merged['Mean_SHAP_prev']
                                    merged = merged.sort_values('delta_mean_shap', key=lambda x: -np.abs(x)).reset_index(drop=True)
                                    st.markdown("**Top features that changed contribution between recent and previous periods**")
                                    st.dataframe(merged.head(10))
                                    # provide suggestions for top changed features
                                    st.markdown("**Suggested actions (high-level)**")
                                    for _, row in merged.head(6).iterrows():
                                        feat = row['Feature']
                                        delta = row['delta_mean_shap']
                                        st.write(f"- **{feat}** changed SHAP contribution by {delta:.4f}. {generate_suggestion_for_feature(feat, delta)}")

                                    # plot delta importance
                                    fig = px.bar(merged.head(10), x='delta_mean_shap', y='Feature', orientation='h', title='Change in mean SHAP contribution (recent - previous)')
                                    st.plotly_chart(fig, use_container_width=True)
                                else:
                                    # If we don't have both sets, show the recent mean impacts
                                    if not rdf.empty:
                                        st.markdown("**Recent period mean SHAP impacts**")
                                        st.dataframe(rdf.head(10))
                                        st.markdown("Suggested actions based on recent period:")
                                        for _, row in r_top_neg.head(5).iterrows():
                                            st.write(f"- {generate_suggestion_for_feature(row['Feature'], row['Mean_SHAP'])}")
                                        for _, row in r_top_pos.head(5).iterrows():
                                            st.write(f"- {generate_suggestion_for_feature(row['Feature'], row['Mean_SHAP'])}")
                                    else:
                                        st.write("Not enough SHAP data to create aggregate explanations.")
                            except Exception as e:
                                st.write("Error during aggregate SHAP comparison:", e)
                        else:
                            st.write("No features detected for SHAP aggregate analysis.")
                    else:
                        st.write("No SHAP data available; train the model with the 'Train Model & Generate XAI' button to enable explanations.")

    # Save state (persist)
    if not st.session_state.df.empty:
        save_to_disk(st.session_state.df, st.session_state.get('model'))
from flask import Flask, render_template, request, redirect, url_for, flash
import random

app = Flask(__name__)
app.secret_key = "your_secret_key"

# 🧪 Dummy prediction logic ()
def fake_ai_prediction(age, symptom):
    # You can make this more complex if you want
    if int(age) > 50 or "pain" in symptom.lower():
        return "High Risk"
    else:
        return random.choice(["Low Risk", "Moderate Risk"])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

# 🆕 NEW ROUTE for fake AI prediction
@app.route('/predict', methods=['POST'])
def predict():
    age = request.form.get('age')
    symptom = request.form.get('symptom')
    result = fake_ai_prediction(age, symptom)
    flash(f"Fake AI Prediction: {result}")
    return redirect(url_for('dashboard'))

if __name__ == '__main__':
    app.run(debug=False, use_reloader=False)

