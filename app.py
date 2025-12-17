import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime, timedelta
import joblib
import warnings
warnings.filterwarnings('ignore')

from utils.feature_store import get_feature_store
from utils.data_fetcher import AQIDataFetcher

st.set_page_config(
    page_title="AQI Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .aqi-good { background-color: #4CAF50; color: white; padding: 5px 10px; border-radius: 5px; }
    .aqi-moderate { background-color: #FFEB3B; color: black; padding: 5px 10px; border-radius: 5px; }
    .aqi-unhealthy-sensitive { background-color: #FF9800; color: white; padding: 5px 10px; border-radius: 5px; }
    .aqi-unhealthy { background-color: #F44336; color: white; padding: 5px 10px; border-radius: 5px; }
    .aqi-very-unhealthy { background-color: #9C27B0; color: white; padding: 5px 10px; border-radius: 5px; }
    .aqi-hazardous { background-color: #7B1FA2; color: white; padding: 5px 10px; border-radius: 5px; }
</style>
""", unsafe_allow_html=True)


def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "#4CAF50"
    elif aqi <= 100:
        return "Moderate", "#FFEB3B"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "#FF9800"
    elif aqi <= 200:
        return "Unhealthy", "#F44336"
    elif aqi <= 300:
        return "Very Unhealthy", "#9C27B0"
    else:
        return "Hazardous", "#7B1FA2"


@st.cache_data(ttl=300)
def load_data():
    try:
        fs = get_feature_store()
        fg = fs.get_feature_group("aqi_features_new_york")
        if fg is not None:
            df = fg.read()
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df
    except Exception as e:
        st.warning(f"Could not load data from feature store: {e}")
    return None


def train_models_on_startup(df):
    """Train models on startup if saved models fail to load (numpy version mismatch)"""
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    
    models = {}
    df = df.copy()
    
    exclude_cols = ['timestamp', 'aqi', 'location', 'category', 'aqi_category']
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude_cols]
    
    if not feature_cols or len(feature_cols) < 2:
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
        df['month'] = pd.to_datetime(df['timestamp']).dt.month
        df['day'] = pd.to_datetime(df['timestamp']).dt.day
        feature_cols = ['hour', 'day_of_week', 'month', 'day']
    
    X = df[feature_cols].fillna(0)
    y = df['aqi'].fillna(df['aqi'].mean())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    models['scaler'] = scaler
    models['feature_cols'] = feature_cols
    
    rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y)
    models['random_forest'] = rf
    
    gb = GradientBoostingRegressor(n_estimators=50, max_depth=5, random_state=42)
    gb.fit(X_scaled, y)
    models['gradient_boosting'] = gb
    
    xgb_model = xgb.XGBRegressor(n_estimators=50, max_depth=5, random_state=42)
    xgb_model.fit(X_scaled, y)
    models['xgboost'] = xgb_model
    
    return models

@st.cache_resource
def load_models():
    models = {}
    load_failed = False
    try:
        if os.path.exists("models/random_forest_model.joblib"):
            models['random_forest'] = joblib.load("models/random_forest_model.joblib")
        if os.path.exists("models/xgboost_model.joblib"):
            models['xgboost'] = joblib.load("models/xgboost_model.joblib")
        if os.path.exists("models/lightgbm_model.joblib"):
            models['lightgbm'] = joblib.load("models/lightgbm_model.joblib")
        if os.path.exists("models/gradient_boosting_model.joblib"):
            models['gradient_boosting'] = joblib.load("models/gradient_boosting_model.joblib")
        if os.path.exists("models/scaler.joblib"):
            models['scaler'] = joblib.load("models/scaler.joblib")
    except Exception as e:
        load_failed = True
        st.info(f"Retraining models due to version mismatch...")
    
    if load_failed or not models:
        try:
            fs = get_feature_store()
            fg = fs.get_feature_group("aqi_features_new_york")
            if fg is not None:
                df = fg.read()
                if not df.empty:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    models = train_models_on_startup(df)
                    st.success("Models retrained successfully!")
        except Exception as e:
            st.warning(f"Could not retrain models: {e}")
    
    return models


@st.cache_data(ttl=300)
def load_training_results():
    try:
        if os.path.exists("models/training_results.json"):
            with open("models/training_results.json", 'r') as f:
                return json.load(f)
    except:
        pass
    return None


def prediction_tab():
    st.header("AQI Prediction")
    
    df = load_data()
    models = load_models()
    
    if df is None or df.empty:
        st.warning("No historical data found. Please run the backfill script first.")
        st.code("python backfill.py --months 3", language="bash")
        return
    
    if not models:
        st.warning("No trained models found. Please train the models first.")
        st.code("python train_models.py", language="bash")
        return
    
    col1, col2, col3 = st.columns(3)
    
    available_models = [k for k in models.keys() if k not in ['scaler', 'feature_cols']]
    
    with col1:
        selected_model = st.selectbox(
            "Select Model",
            available_models if available_models else ["random_forest"],
            format_func=lambda x: x.replace("_", " ").title()
        )
    
    with col2:
        prediction_hours = st.slider("Prediction Horizon (hours)", 1, 24, 6)
    
    with col3:
        st.metric("Data Points", len(df))
    
    latest = df.iloc[-1]
    current_aqi = int(latest.get('aqi', 0))
    category, color = get_aqi_category(current_aqi)
    
    st.subheader("Current Conditions")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current AQI", current_aqi)
    with col2:
        st.markdown(f"**Category:** <span style='background-color:{color};padding:5px 10px;border-radius:5px;color:white;'>{category}</span>", unsafe_allow_html=True)
    with col3:
        st.metric("PM2.5", f"{latest.get('pm2_5', 0):.1f} μg/m³")
    with col4:
        st.metric("PM10", f"{latest.get('pm10', 0):.1f} μg/m³")
    
    st.subheader("AQI Predictions")
    
    if selected_model in models:
        model = models[selected_model]
        
        feature_cols = [
            'pm2_5', 'pm10', 'o3', 'no2', 'so2', 'co', 'no', 'nh3',
            'hour', 'day_of_week', 'month', 'is_weekend', 'is_rush_hour',
            'pm2_5_lag_1h', 'pm2_5_lag_24h', 'pm2_5_rolling_mean_6h', 'pm2_5_rolling_mean_24h',
            'pm10_lag_1h', 'o3_lag_1h', 'no2_lag_1h',
            'aqi_lag_1h', 'aqi_lag_24h', 'aqi_rolling_mean_6h', 'aqi_rolling_mean_24h'
        ]
        
        available_features = [col for col in feature_cols if col in df.columns]
        
        predictions = []
        prediction_times = []
        
        current_time = latest['timestamp']
        current_features = df[available_features].iloc[-1:].copy()
        
        for i in range(prediction_hours):
            pred_time = current_time + timedelta(hours=i+1)
            prediction_times.append(pred_time)
            
            features = current_features.copy()
            features['hour'] = pred_time.hour
            features['day_of_week'] = pred_time.weekday()
            features['is_weekend'] = 1 if pred_time.weekday() >= 5 else 0
            features['is_rush_hour'] = 1 if pred_time.hour in [7, 8, 9, 17, 18, 19] else 0
            
            features = features.fillna(features.mean())
            
            try:
                pred = model.predict(features)[0]
                predictions.append(max(0, pred))
            except:
                predictions.append(current_aqi)
        
        pred_df = pd.DataFrame({
            'Time': prediction_times,
            'Predicted AQI': predictions
        })
        
        fig = go.Figure()
        
        historical = df.tail(48)
        fig.add_trace(go.Scatter(
            x=historical['timestamp'],
            y=historical['aqi'],
            mode='lines',
            name='Historical AQI',
            line=dict(color='blue')
        ))
        
        fig.add_trace(go.Scatter(
            x=pred_df['Time'],
            y=pred_df['Predicted AQI'],
            mode='lines+markers',
            name='Predicted AQI',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title=f"AQI Forecast ({selected_model.replace('_', ' ').title()})",
            xaxis_title="Time",
            yaxis_title="AQI",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Prediction Details")
        pred_df['Category'] = pred_df['Predicted AQI'].apply(lambda x: get_aqi_category(x)[0])
        st.dataframe(pred_df, use_container_width=True)
    else:
        st.error(f"Model '{selected_model}' not found. Please train models first.")


def eda_tab():
    st.header("Exploratory Data Analysis")
    
    df = load_data()
    
    if df is None or df.empty:
        st.warning("No data available for analysis. Please run backfill.py first.")
        return
    
    st.subheader("Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        st.metric("Date Range", f"{(df['timestamp'].max() - df['timestamp'].min()).days} days")
    with col3:
        st.metric("Average AQI", f"{df['aqi'].mean():.1f}")
    with col4:
        st.metric("Max AQI", f"{df['aqi'].max():.0f}")
    
    st.subheader("AQI Time Series")
    
    fig = px.line(df, x='timestamp', y='aqi', title='AQI Over Time')
    fig.update_layout(xaxis_title="Date", yaxis_title="AQI")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Pollutant Concentrations")
    
    pollutants = ['pm2_5', 'pm10', 'o3', 'no2', 'so2', 'co']
    available_pollutants = [p for p in pollutants if p in df.columns]
    
    fig = make_subplots(rows=2, cols=3, subplot_titles=[p.upper() for p in available_pollutants])
    
    for i, pollutant in enumerate(available_pollutants):
        row = i // 3 + 1
        col = i % 3 + 1
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df[pollutant], mode='lines', name=pollutant),
            row=row, col=col
        )
    
    fig.update_layout(height=500, showlegend=False, title_text="Pollutant Trends Over Time")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("AQI Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(df, x='aqi', nbins=50, title='AQI Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'aqi_category' in df.columns:
            category_counts = df['aqi_category'].value_counts()
            fig = px.pie(values=category_counts.values, names=category_counts.index, 
                        title='AQI Category Distribution')
            st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Temporal Patterns")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'hour' in df.columns:
            hourly_avg = df.groupby('hour')['aqi'].mean().reset_index()
            fig = px.bar(hourly_avg, x='hour', y='aqi', title='Average AQI by Hour')
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'day_of_week' in df.columns:
            daily_avg = df.groupby('day_of_week')['aqi'].mean().reset_index()
            daily_avg['day_name'] = daily_avg['day_of_week'].map({
                0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'
            })
            fig = px.bar(daily_avg, x='day_name', y='aqi', title='Average AQI by Day of Week')
            st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Correlation Heatmap")
    
    numeric_cols = ['aqi', 'pm2_5', 'pm10', 'o3', 'no2', 'so2', 'co']
    available_numeric = [c for c in numeric_cols if c in df.columns]
    
    if len(available_numeric) > 1:
        corr_matrix = df[available_numeric].corr()
        fig = px.imshow(corr_matrix, text_auto=True, aspect='auto',
                       title='Correlation Matrix', color_continuous_scale='RdBu_r')
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Raw Data Sample")
    st.dataframe(df.tail(100), use_container_width=True)


def model_performance_tab():
    st.header("Model Performance")
    
    results = load_training_results()
    
    if results is None:
        st.warning("No training results found. Please train the models first.")
        st.code("python train_models.py", language="bash")
        return
    
    st.info(f"Models trained at: {results.get('trained_at', 'Unknown')}")
    st.success(f"Best performing model: **{results.get('best_model', 'Unknown').replace('_', ' ').title()}**")
    
    st.subheader("Model Comparison")
    
    metrics = results.get('metrics', {})
    
    if metrics:
        metrics_df = pd.DataFrame(metrics).T
        metrics_df.index.name = 'Model'
        metrics_df = metrics_df.reset_index()
        metrics_df['Model'] = metrics_df['Model'].str.replace('_', ' ').str.title()
        
        st.dataframe(metrics_df.style.highlight_min(subset=['rmse', 'mae', 'mape'], color='lightgreen')
                    .highlight_max(subset=['r2'], color='lightgreen'), use_container_width=True)
        
        fig = make_subplots(rows=2, cols=2, subplot_titles=['RMSE', 'MAE', 'R² Score', 'MAPE (%)'])
        
        models = list(metrics.keys())
        model_names = [m.replace('_', ' ').title() for m in models]
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        fig.add_trace(go.Bar(x=model_names, y=[metrics[m]['rmse'] for m in models], 
                            marker_color=colors, name='RMSE'), row=1, col=1)
        fig.add_trace(go.Bar(x=model_names, y=[metrics[m]['mae'] for m in models], 
                            marker_color=colors, name='MAE'), row=1, col=2)
        fig.add_trace(go.Bar(x=model_names, y=[metrics[m]['r2'] for m in models], 
                            marker_color=colors, name='R²'), row=2, col=1)
        fig.add_trace(go.Bar(x=model_names, y=[metrics[m].get('mape', 0) for m in models], 
                            marker_color=colors, name='MAPE'), row=2, col=2)
        
        fig.update_layout(height=600, showlegend=False, title_text="Model Performance Metrics")
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Model Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Features Used:**")
        features = results.get('feature_names', [])
        st.write(", ".join(features[:15]) + ("..." if len(features) > 15 else ""))
        st.metric("Total Features", len(features))
    
    with col2:
        st.write("**Model Files:**")
        model_files = [f for f in os.listdir("models") if f.endswith(('.joblib', '.json'))] if os.path.exists("models") else []
        for f in model_files:
            st.write(f"- {f}")


def explainability_tab():
    st.header("Model Explainability")
    
    results = load_training_results()
    
    if results is None:
        st.warning("No training results found. Please train the models first.")
        return
    
    feature_importance = results.get('feature_importance', {})
    feature_names = results.get('feature_names', [])
    
    if not feature_importance:
        st.warning("No feature importance data available.")
        return
    
    st.subheader("Feature Importance Analysis")
    
    st.markdown("""
    Understanding which features contribute most to AQI predictions helps interpret model decisions.
    We use two methods:
    - **Built-in Importance**: How often a feature is used in tree splits (tree-based models)
    - **Permutation Importance**: How much model performance degrades when a feature is shuffled
    """)
    
    available_models = [m for m in feature_importance.keys() if m != 'prophet']
    
    if not available_models:
        st.warning("No feature importance data for ML models.")
        return
    
    selected_model = st.selectbox(
        "Select Model for Analysis",
        available_models,
        format_func=lambda x: x.replace('_', ' ').title()
    )
    
    model_fi = feature_importance.get(selected_model, {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Built-in Feature Importance")
        if 'builtin' in model_fi:
            fi_builtin = model_fi['builtin']
            fi_df = pd.DataFrame({
                'Feature': list(fi_builtin.keys()),
                'Importance': list(fi_builtin.values())
            }).sort_values('Importance', ascending=True).tail(15)
            
            fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                        title=f'Top 15 Features ({selected_model.replace("_", " ").title()})')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Built-in importance not available for this model.")
    
    with col2:
        st.subheader("Permutation Importance")
        if 'permutation' in model_fi:
            fi_perm = model_fi['permutation']
            fi_df = pd.DataFrame({
                'Feature': list(fi_perm.keys()),
                'Importance': list(fi_perm.values())
            }).sort_values('Importance', ascending=True).tail(15)
            
            fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                        title='Permutation Importance (Top 15)',
                        color='Importance', color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Permutation importance not available.")
    
    st.subheader("Feature Importance Comparison Across Models")
    
    all_fi = {}
    for model_name in available_models:
        if 'builtin' in feature_importance.get(model_name, {}):
            all_fi[model_name] = feature_importance[model_name]['builtin']
    
    if len(all_fi) > 1:
        top_features = set()
        for model_fi in all_fi.values():
            sorted_features = sorted(model_fi.items(), key=lambda x: x[1], reverse=True)[:10]
            top_features.update([f[0] for f in sorted_features])
        
        comparison_data = []
        for feature in top_features:
            row = {'Feature': feature}
            for model_name, fi in all_fi.items():
                row[model_name.replace('_', ' ').title()] = fi.get(feature, 0)
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('Feature')
        
        fig = px.imshow(comparison_df.T, text_auto=True, aspect='auto',
                       title='Feature Importance Heatmap Across Models',
                       color_continuous_scale='YlOrRd')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Interpretation Guide")
    
    st.markdown("""
    **Key Insights:**
    
    - **PM2.5 and PM10** are typically the most important features, as they directly contribute to AQI calculation
    - **Lag features** (previous hour/day values) capture temporal dependencies in air quality
    - **Rolling means** help smooth out short-term fluctuations
    - **Time features** (hour, day of week) capture regular patterns like rush hour pollution
    
    **How to use this information:**
    
    1. **Focus monitoring** on top features for early warning systems
    2. **Identify patterns** - if hour/day features are important, pollution follows regular patterns
    3. **Validate models** - importance should align with domain knowledge
    """)


def setup_tab():
    st.header("Setup & Automation")
    
    st.subheader("Quick Start Guide")
    
    st.markdown("""
    ### Step 1: Run Initial Data Backfill
    Fetch historical AQI data (last 3 months):
    """)
    st.code("python backfill.py --months 3 --location new_york", language="bash")
    
    st.markdown("""
    ### Step 2: Train ML Models
    Train Random Forest, XGBoost, Gradient Boosting, and Prophet models:
    """)
    st.code("python train_models.py --location new_york", language="bash")
    
    st.markdown("""
    ### Step 3: Test Feature Pipeline
    Run single feature ingestion:
    """)
    st.code("python feature_pipeline.py --location new_york", language="bash")
    
    st.subheader("API Keys Required")
    
    st.markdown("""
    For real data (optional - synthetic data is used if not provided):
    
    | Service | Environment Variable | Purpose |
    |---------|---------------------|---------|
    | OpenWeatherMap | `AQI_API_KEY` | Historical & current AQI data |
    | OpenWeatherMap | `OPENWEATHER_API_KEY` | Weather data |
    | Hopsworks | `HOPSWORKS_API_KEY` | Feature store (optional) |
    """)
    
    st.subheader("GitHub Actions Automation")
    
    st.markdown("""
    Two workflow files are provided in `.github/workflows/`:
    
    1. **feature_ingestion.yml** - Runs hourly to fetch new AQI data
    2. **model_training.yml** - Runs daily to retrain models
    
    To set up:
    1. Push this code to a GitHub repository
    2. Add secrets in GitHub (Settings → Secrets → Actions):
       - `AQI_API_KEY`
       - `HOPSWORKS_API_KEY` (optional)
    3. Enable GitHub Actions
    """)
    
    st.subheader("Hugging Face Deployment")
    
    st.markdown("""
    ### Deploy to Hugging Face Spaces
    
    1. Create a new Space on [Hugging Face](https://huggingface.co/spaces)
    2. Select **Streamlit** as the SDK
    3. Upload these files:
       - `app.py`
       - `requirements.txt`
       - `utils/` folder
       - `models/` folder (trained models)
       - `data/` folder (feature store data)
    
    Or use Git:
    ```bash
    git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE
    cp -r . YOUR_SPACE/
    cd YOUR_SPACE
    git add .
    git commit -m "Add AQI predictor"
    git push
    ```
    """)
    
    st.subheader("API Endpoint")
    
    st.markdown("""
    A REST API is available for external integrations:
    
    ```bash
    # Run the API server
    python api.py --port 8080
    
    # Example: Get predictions
    curl "http://localhost:8080/api/predict?model=random_forest&hours=6"
    
    # Example: List available models
    curl "http://localhost:8080/api/models"
    
    # Example: Get current conditions
    curl "http://localhost:8080/api/current"
    ```
    
    **Available Endpoints:**
    - `/api/predict?model=<name>&hours=<n>` - Get AQI predictions
    - `/api/models` - List available trained models
    - `/api/current` - Get current AQI conditions
    - `/api/health` - Health check
    """)
    
    st.subheader("Model Versioning")
    
    st.markdown("""
    Experiments are tracked in the `experiments/` directory with MLflow-compatible format:
    
    ```python
    from utils.model_versioning import ExperimentTracker
    
    tracker = ExperimentTracker()
    
    # Get best model
    best = tracker.get_best_run("aqi_training", metric="rmse")
    
    # Export to MLflow format
    tracker.export_to_mlflow_format("aqi_training")
    ```
    """)
    
    st.subheader("Current Status")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        data_exists = os.path.exists("data/feature_store")
        st.metric("Feature Store", "Ready" if data_exists else "Not Initialized")
    
    with col2:
        models_exist = os.path.exists("models/training_results.json")
        st.metric("Trained Models", "Ready" if models_exist else "Not Trained")
    
    with col3:
        actions_exist = os.path.exists(".github/workflows")
        st.metric("GitHub Actions", "Configured" if actions_exist else "Not Set Up")
    
    with col4:
        experiments_exist = os.path.exists("experiments")
        st.metric("Experiment Tracking", "Active" if experiments_exist else "Not Started")


def main():
    st.markdown('<p class="main-header">AQI Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;color:gray;">Air Quality Index Prediction with Machine Learning</p>', unsafe_allow_html=True)
    
    tabs = st.tabs([
        "Predictions",
        "Data Analysis (EDA)",
        "Model Performance",
        "Explainability",
        "Setup & Automation"
    ])
    
    with tabs[0]:
        prediction_tab()
    
    with tabs[1]:
        eda_tab()
    
    with tabs[2]:
        model_performance_tab()
    
    with tabs[3]:
        explainability_tab()
    
    with tabs[4]:
        setup_tab()
    
    st.sidebar.title("About")
    st.sidebar.info("""
    **AQI Predictor** uses machine learning to forecast Air Quality Index.
    
    **Models:**
    - Random Forest
    - XGBoost
    - Gradient Boosting
    
    **Features:**
    - Real-time predictions
    - Historical analysis
    - Model explainability
    """)
    
    if st.sidebar.button("Refresh Data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


if __name__ == "__main__":
    main()
