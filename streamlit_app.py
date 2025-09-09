import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
import shap
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Heart Failure Risk Prediction Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .high-risk {
        background-color: #ffebee;
        border-left-color: #f44336;
    }
    .medium-risk {
        background-color: #fff3e0;
        border-left-color: #ff9800;
    }
    .low-risk {
        background-color: #e8f5e8;
        border-left-color: #4caf50;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and preprocess the heart failure dataset"""
    # Generate synthetic data similar to the provided dataset
    np.random.seed(42)
    n_patients = 5000
    
    data = {
        'patient_id': [f'HF{str(i+1).zfill(3)}' for i in range(n_patients)],
        'age': np.random.normal(70, 12, n_patients).astype(int),
        'gender': np.random.choice(['M', 'F'], n_patients),
        'ejection_fraction': np.random.normal(35, 10, n_patients),
        'systolic_bp': np.random.normal(130, 20, n_patients),
        'diastolic_bp': np.random.normal(80, 15, n_patients),
        'heart_rate': np.random.normal(75, 15, n_patients),
        'creatinine_mg_dl': np.random.normal(1.2, 0.4, n_patients),
        'sodium_mg_avg_30d': np.random.normal(2300, 400, n_patients),
        'potassium_mmol_l': np.random.normal(4.2, 0.6, n_patients),
        'hemoglobin_g_dl': np.random.normal(12.5, 2, n_patients),
        'bmi': np.random.normal(28, 5, n_patients),
        'medication_adherence': np.random.uniform(0.6, 1.0, n_patients),
        'sleep_hrs_avg_30d': np.random.normal(7, 1.5, n_patients),
        'exercise_mins_week': np.random.normal(150, 80, n_patients),
        'smoking_status': np.random.choice([0, 1], n_patients, p=[0.8, 0.2]),
        'diabetes': np.random.choice([0, 1], n_patients, p=[0.7, 0.3]),
        'hypertension': np.random.choice([0, 1], n_patients, p=[0.4, 0.6]),
    }
    
    df = pd.DataFrame(data)
    
    # Create deterioration target with realistic correlations
    risk_score = (
        (df['age'] - 70) * 0.02 +
        (df['ejection_fraction'] < 30) * 0.3 +
        (df['creatinine_mg_dl'] > 1.5) * 0.2 +
        (df['medication_adherence'] < 0.8) * 0.15 +
        (df['sodium_mg_avg_30d'] > 2500) * 0.1 +
        df['diabetes'] * 0.1 +
        df['smoking_status'] * 0.1 +
        np.random.normal(0, 0.1, n_patients)
    )
    
    # Convert to probability and create binary outcome
    prob_deterioration = 1 / (1 + np.exp(-risk_score))
    df['deterioration_90d'] = np.random.binomial(1, prob_deterioration * 0.05)  # 2% base rate
    
    return df

@st.cache_resource
def train_model(df):
    """Train the risk prediction model"""
    # Prepare features
    feature_cols = [
        'age', 'ejection_fraction', 'systolic_bp', 'diastolic_bp', 'heart_rate',
        'creatinine_mg_dl', 'sodium_mg_avg_30d', 'potassium_mmol_l', 'hemoglobin_g_dl',
        'bmi', 'medication_adherence', 'sleep_hrs_avg_30d', 'exercise_mins_week',
        'smoking_status', 'diabetes', 'hypertension'
    ]
    
    # Add gender encoding
    df_model = df.copy()
    df_model['gender_encoded'] = (df_model['gender'] == 'M').astype(int)
    feature_cols.append('gender_encoded')
    
    X = df_model[feature_cols]
    y = df_model['deterioration_90d']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    metrics = {
        'auroc': roc_auc_score(y_test, y_pred_proba),
        'auprc': average_precision_score(y_test, y_pred_proba),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    return model, scaler, X_test_scaled, y_test, y_pred_proba, metrics, feature_cols

def create_risk_categories(risk_scores):
    """Categorize risk scores into low, medium, high"""
    categories = []
    for score in risk_scores:
        if score < 0.1:
            categories.append('Low')
        elif score < 0.3:
            categories.append('Medium')
        else:
            categories.append('High')
    return categories

def plot_model_performance(metrics, y_test, y_pred_proba):
    """Create model performance visualizations"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('ROC Curve', 'Precision-Recall Curve', 'Calibration Plot', 'Confusion Matrix'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, name=f'ROC (AUC = {metrics["auroc"]:.3f})', line=dict(color='blue')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name='Random', line=dict(dash='dash', color='gray')),
        row=1, col=1
    )
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    fig.add_trace(
        go.Scatter(x=recall, y=precision, name=f'PR (AUC = {metrics["auprc"]:.3f})', line=dict(color='red')),
        row=1, col=2
    )
    
    # Calibration Plot
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_pred_proba, n_bins=10)
    fig.add_trace(
        go.Scatter(x=mean_predicted_value, y=fraction_of_positives, name='Calibration', 
                  mode='markers+lines', line=dict(color='green')),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name='Perfect Calibration', line=dict(dash='dash', color='gray')),
        row=2, col=1
    )
    
    # Confusion Matrix
    cm = metrics['confusion_matrix']
    fig.add_trace(
        go.Heatmap(z=cm, x=['Predicted No', 'Predicted Yes'], y=['Actual No', 'Actual Yes'],
                  colorscale='Blues', showscale=False, text=cm, texttemplate="%{text}"),
        row=2, col=2
    )
    
    fig.update_layout(height=800, showlegend=True, title_text="Model Performance Metrics")
    return fig

def create_feature_importance_plot(model, feature_cols):
    """Create feature importance visualization"""
    importance = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=True)
    
    fig = px.bar(feature_importance_df, x='importance', y='feature', orientation='h',
                title='Feature Importance (Global Explainability)',
                labels={'importance': 'Importance Score', 'feature': 'Features'})
    fig.update_layout(height=600)
    return fig

def main():
    st.markdown('<h1 class="main-header">Heart Failure Risk Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data and train model
    with st.spinner('Loading data and training model...'):
        df = load_data()
        model, scaler, X_test, y_test, y_pred_proba, metrics, feature_cols = train_model(df)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a view", ["Patient Detail View","Cohort View", "Model Performance"])
    
    if page == "Cohort View":
        st.header("Patient Cohort Risk Overview")
        
        # Generate predictions for all patients
        df_display = df.copy()
        df_display['gender_encoded'] = (df_display['gender'] == 'M').astype(int)
        X_all = scaler.transform(df_display[feature_cols])
        risk_scores = model.predict_proba(X_all)[:, 1]
        df_display['risk_score'] = risk_scores
        df_display['risk_category'] = create_risk_categories(risk_scores)
        
        # Risk distribution
        col1, col2, col3 = st.columns(3)
        risk_counts = df_display['risk_category'].value_counts()
        
        with col1:
            st.markdown('<div class="metric-card low-risk">', unsafe_allow_html=True)
            st.metric("Low Risk Patients", risk_counts.get('Low', 0))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card medium-risk">', unsafe_allow_html=True)
            st.metric("Medium Risk Patients", risk_counts.get('Medium', 0))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card high-risk">', unsafe_allow_html=True)
            st.metric("High Risk Patients", risk_counts.get('High', 0))
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Risk distribution visualization
        fig_dist = px.histogram(df_display, x='risk_score', nbins=50, 
                               title='Distribution of Risk Scores Across Cohort',
                               labels={'risk_score': 'Risk Score', 'count': 'Number of Patients'})
        fig_dist.add_vline(x=0.1, line_dash="dash", line_color="green", annotation_text="Low/Medium Threshold")
        fig_dist.add_vline(x=0.3, line_dash="dash", line_color="orange", annotation_text="Medium/High Threshold")
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Patient table with filters
        st.subheader("Patient List")
        risk_filter = st.selectbox("Filter by Risk Category", ["All", "High", "Medium", "Low"])
        
        if risk_filter != "All":
            filtered_df = df_display[df_display['risk_category'] == risk_filter]
        else:
            filtered_df = df_display
        
        # Display patient table
        display_cols = ['patient_id', 'age', 'gender', 'ejection_fraction', 'risk_score', 'risk_category']
        st.dataframe(
            filtered_df[display_cols].sort_values('risk_score', ascending=False),
            use_container_width=True
        )
    
    elif page == "Patient Detail View":
        st.header("Individual Patient Analysis")
        
        # Patient selection
        df_display = df.copy()
        df_display['gender_encoded'] = (df_display['gender'] == 'M').astype(int)
        X_all = scaler.transform(df_display[feature_cols])
        risk_scores = model.predict_proba(X_all)[:, 1]
        df_display['risk_score'] = risk_scores
        df_display['risk_category'] = create_risk_categories(risk_scores)
        
        selected_patient = st.selectbox("Select Patient", df_display['patient_id'].tolist())
        patient_data = df_display[df_display['patient_id'] == selected_patient].iloc[0]
        
        # Patient overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Age", f"{patient_data['age']} years")
        with col2:
            st.metric("Gender", patient_data['gender'])
        with col3:
            risk_score = patient_data['risk_score']
            st.metric("Risk Score", f"{risk_score:.3f}")
        with col4:
            category = patient_data['risk_category']
            color = "🔴" if category == "High" else "🟡" if category == "Medium" else "🟢"
            st.metric("Risk Category", f"{color} {category}")
        
        # Patient vitals and metrics
        st.subheader("Patient Vitals & Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Cardiovascular Metrics**")
            st.write(f"• Ejection Fraction: {patient_data['ejection_fraction']:.1f}%")
            st.write(f"• Systolic BP: {patient_data['systolic_bp']:.0f} mmHg")
            st.write(f"• Diastolic BP: {patient_data['diastolic_bp']:.0f} mmHg")
            st.write(f"• Heart Rate: {patient_data['heart_rate']:.0f} bpm")
            
            st.write("**Laboratory Values**")
            st.write(f"• Creatinine: {patient_data['creatinine_mg_dl']:.2f} mg/dL")
            st.write(f"• Sodium (30d avg): {patient_data['sodium_mg_avg_30d']:.0f} mg")
            st.write(f"• Potassium: {patient_data['potassium_mmol_l']:.1f} mmol/L")
            st.write(f"• Hemoglobin: {patient_data['hemoglobin_g_dl']:.1f} g/dL")
        
        with col2:
            st.write("**Lifestyle & Adherence**")
            st.write(f"• BMI: {patient_data['bmi']:.1f}")
            st.write(f"• Medication Adherence: {patient_data['medication_adherence']:.1%}")
            st.write(f"• Sleep (30d avg): {patient_data['sleep_hrs_avg_30d']:.1f} hours")
            st.write(f"• Exercise: {patient_data['exercise_mins_week']:.0f} min/week")
            
            st.write("**Risk Factors**")
            st.write(f"• Smoking: {'Yes' if patient_data['smoking_status'] else 'No'}")
            st.write(f"• Diabetes: {'Yes' if patient_data['diabetes'] else 'No'}")
            st.write(f"• Hypertension: {'Yes' if patient_data['hypertension'] else 'No'}")
        
        # Clinical recommendations
        st.subheader("Clinical Recommendations")
        
        recommendations = []
        if patient_data['ejection_fraction'] < 30:
            recommendations.append("⚠️ **Critical**: EF <30% - Consider ACE inhibitor optimization and cardiology referral")
        if patient_data['medication_adherence'] < 0.8:
            recommendations.append("**Important**: Poor medication adherence - Patient education and adherence support needed")
        if patient_data['creatinine_mg_dl'] > 1.5:
            recommendations.append("**Monitor**: Elevated creatinine - Monitor kidney function closely")
        if patient_data['sodium_mg_avg_30d'] > 2500:
            recommendations.append("**Lifestyle**: High sodium intake - Dietary counseling recommended")
        if patient_data['exercise_mins_week'] < 100:
            recommendations.append("**Lifestyle**: Low exercise - Cardiac rehabilitation referral")
        
        if not recommendations:
            recommendations.append("✅ **Good**: Patient parameters within acceptable ranges - Continue current management")
        
        for rec in recommendations:
            st.write(rec)
        
        # Risk factor contribution (simplified SHAP-like explanation)
        st.subheader("Risk Factor Contributions")
        
        # Calculate feature contributions (simplified)
        patient_features = patient_data[feature_cols].values.reshape(1, -1)
        patient_features_scaled = scaler.transform(patient_features)
        
        # Get feature importances and patient values
        importances = model.feature_importances_
        feature_contributions = []
        
        for i, feature in enumerate(feature_cols):
            if feature == 'gender_encoded':
                display_name = 'Gender (Male)'
                value = 'Yes' if patient_data[feature] else 'No'
            else:
                display_name = feature.replace('_', ' ').title()
                value = f"{patient_data[feature]:.2f}"
            
            contribution = importances[i] * abs(patient_features_scaled[0][i])
            feature_contributions.append({
                'Feature': display_name,
                'Value': value,
                'Contribution': contribution
            })
        
        contrib_df = pd.DataFrame(feature_contributions).sort_values('Contribution', ascending=False)
        
        fig_contrib = px.bar(contrib_df.head(10), x='Contribution', y='Feature', orientation='h',
                           title='Top 10 Risk Factor Contributions for This Patient',
                           labels={'Contribution': 'Relative Contribution to Risk'})
        st.plotly_chart(fig_contrib, use_container_width=True)
    
    if page == "Model Performance":
        st.header("Model Performance & Evaluation")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("AUROC", f"{metrics['auroc']:.3f}")
        with col2:
            st.metric("AUPRC", f"{metrics['auprc']:.3f}")
        with col3:
            st.metric("Accuracy", f"{metrics['classification_report']['accuracy']:.3f}")
        with col4:
            st.metric("F1-Score", f"{metrics['classification_report']['1']['f1-score']:.3f}")
        
        # Performance plots
        fig_performance = plot_model_performance(metrics, y_test, y_pred_proba)
        st.plotly_chart(fig_performance, use_container_width=True)
        
        # Feature importance
        fig_importance = create_feature_importance_plot(model, feature_cols)
        st.plotly_chart(fig_importance, use_container_width=True)
        
        # Model interpretation
        st.subheader("Model Interpretation")
        st.write("""
        **Key Risk Factors Identified:**
        - **Ejection Fraction**: Lower values indicate worse heart function
        - **Age**: Older patients have higher risk
        - **Creatinine**: Higher levels suggest kidney dysfunction
        - **Medication Adherence**: Poor adherence increases risk
        - **Comorbidities**: Diabetes and hypertension contribute to risk
        """)

if __name__ == "__main__":
    main()
