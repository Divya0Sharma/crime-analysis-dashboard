import pandas as pd
import numpy as np
import json
import os
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# Global variables to store data and models
df = None
df_model = None
models = {}
results = {}

def parse_time_occ(x):
    try:
        x = int(x)
        hh = x // 100
        mm = x % 100
        if hh >= 24:
            hh = hh % 24
        return hh + mm/60.0
    except Exception:
        return np.nan

@app.route('/upload', methods=['POST'])
def upload_file():
    global df, df_model, results
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Load dataset
        df = pd.read_csv(file)
        
        # Basic cleaning
        df['Date Rptd'] = pd.to_datetime(df['Date Rptd'], errors='coerce')
        df['DATE OCC'] = pd.to_datetime(df['DATE OCC'], errors='coerce')
        df['TIME_HOUR'] = df['TIME OCC'].apply(parse_time_occ)
        
        # Create binary target
        df['Is_Adult_Arrest'] = (
            (df['Status'].fillna('').str.upper() == 'AA') |
            df['Status Desc'].fillna('').str.contains('Adult', case=False, na=False)
        ).astype(int)
        
        # Keep relevant columns
        keep = [
            'TIME_HOUR', 'AREA', 'AREA NAME', 'Rpt Dist No',
            'Crm Cd', 'Crm Cd Desc',
            'Vict Age', 'Vict Sex',
            'Premis Desc',
            'Status',
            'LAT', 'LON',
            'Is_Adult_Arrest'
        ]
        
        df_model = df[keep].copy()
        df_model['Vict Age'] = pd.to_numeric(df_model['Vict Age'], errors='coerce')
        df_model['Vict Age'] = df_model['Vict Age'].fillna(df_model['Vict Age'].median())
        
        # Perform analysis
        results = perform_complete_analysis()
        
        return jsonify({
            'message': 'File uploaded and analyzed successfully',
            'rows': len(df),
            'columns': df.shape[1],
            'summary': get_basic_summary()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def get_basic_summary():
    if df is None or df_model is None:
        return {}
    
    summary = {
        'total_records': len(df),
        'columns': df.shape[1],
        'missing_values': df_model.isnull().sum().to_dict(),
        'crime_types': df_model['Crm Cd Desc'].value_counts().head(10).to_dict(),
        'status_counts': df_model['Status'].value_counts().to_dict(),
        'areas': df_model['AREA NAME'].value_counts().to_dict(),
        'victim_age_stats': {
            'mean': df_model['Vict Age'].mean(),
            'median': df_model['Vict Age'].median(),
            'min': df_model['Vict Age'].min(),
            'max': df_model['Vict Age'].max(),
            'std': df_model['Vict Age'].std()
        },
        'time_stats': {
            'mean': df_model['TIME_HOUR'].mean(),
            'median': df_model['TIME_HOUR'].median(),
            'min': df_model['TIME_HOUR'].min(),
            'max': df_model['TIME_HOUR'].max()
        }
    }
    return summary

def perform_complete_analysis():
    if df_model is None:
        return {}
    
    results = {}
    
    # 1. Regression Analysis
    results['regression'] = perform_regression_analysis()
    
    # 2. Classification Analysis
    results['classification'] = perform_classification_analysis()
    
    # 3. Clustering Analysis
    results['clustering'] = perform_clustering_analysis()
    
    # 4. PCA Analysis
    results['pca'] = perform_pca_analysis()
    
    # 5. Create visualizations
    results['visualizations'] = create_visualizations()
    
    # 6. Cross-validation scores
    results['cross_validation'] = perform_cross_validation()
    
    return results

def perform_regression_analysis():
    # Predict TIME_HOUR
    reg_df = df_model[['TIME_HOUR', 'LAT', 'LON', 'Vict Age', 'Rpt Dist No']].dropna()
    X_reg = reg_df[['LAT', 'LON', 'Vict Age', 'Rpt Dist No']]
    y_reg = reg_df['TIME_HOUR']
    
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.25, random_state=42
    )
    
    # Models
    pipe_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LinearRegression())
    ])
    
    pipe_rf = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    pipe_lr.fit(X_train_r, y_train_r)
    pipe_rf.fit(X_train_r, y_train_r)
    
    pred_lr = pipe_lr.predict(X_test_r)
    pred_rf = pipe_rf.predict(X_test_r)
    
    # Store models
    models['linear_regression'] = pipe_lr
    models['random_forest_regressor'] = pipe_rf
    
    return {
        'linear_regression': {
            'mae': mean_absolute_error(y_test_r, pred_lr),
            'mse': mean_squared_error(y_test_r, pred_lr),
            'rmse': np.sqrt(mean_squared_error(y_test_r, pred_lr)),
            'r2': r2_score(y_test_r, pred_lr)
        },
        'random_forest': {
            'mae': mean_absolute_error(y_test_r, pred_rf),
            'mse': mean_squared_error(y_test_r, pred_rf),
            'rmse': np.sqrt(mean_squared_error(y_test_r, pred_rf)),
            'r2': r2_score(y_test_r, pred_rf)
        },
        'test_samples': len(X_test_r),
        'actual_vs_predicted': {
            'actual': y_test_r.tolist()[:100],
            'pred_lr': pred_lr.tolist()[:100],
            'pred_rf': pred_rf.tolist()[:100]
        }
    }

def perform_classification_analysis():
    clf_df = df_model[['Is_Adult_Arrest', 'AREA NAME', 'Crm Cd Desc', 
                       'Vict Age', 'Vict Sex', 'LAT', 'LON']].copy()
    clf_df = clf_df.dropna()
    
    # Encode categorical columns
    clf_df['AREA_NAME_enc'] = LabelEncoder().fit_transform(clf_df['AREA NAME'].astype(str))
    clf_df['Crm_Cd_Desc_enc'] = LabelEncoder().fit_transform(clf_df['Crm Cd Desc'].astype(str))
    clf_df['Vict_Sex_enc'] = LabelEncoder().fit_transform(clf_df['Vict Sex'].astype(str))
    
    X_clf = clf_df[['Crm_Cd_Desc_enc', 'AREA_NAME_enc', 'Vict Age', 
                    'Vict_Sex_enc', 'LAT', 'LON']]
    y_clf = clf_df['Is_Adult_Arrest']
    
    if len(np.unique(y_clf)) <= 1:
        return {'error': 'Only one class in target variable'}
    
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_clf, y_clf, test_size=0.25, random_state=42, stratify=y_clf
    )
    
    clf_log = LogisticRegression(max_iter=500, random_state=42)
    clf_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    clf_log.fit(X_train_c, y_train_c)
    clf_rf.fit(X_train_c, y_train_c)
    
    pred_log = clf_log.predict(X_test_c)
    pred_rf = clf_rf.predict(X_test_c)
    prob_rf = clf_rf.predict_proba(X_test_c)[:, 1]
    
    # Feature importance
    feature_importance = {
        'features': X_clf.columns.tolist(),
        'importance': clf_rf.feature_importances_.tolist()
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_test_c, pred_rf)
    
    models['logistic_regression'] = clf_log
    models['random_forest_classifier'] = clf_rf
    
    return {
        'logistic_regression': {
            'accuracy': accuracy_score(y_test_c, pred_log),
            'precision': precision_score(y_test_c, pred_log, zero_division=0),
            'recall': recall_score(y_test_c, pred_log, zero_division=0),
            'f1': f1_score(y_test_c, pred_log, zero_division=0)
        },
        'random_forest': {
            'accuracy': accuracy_score(y_test_c, pred_rf),
            'precision': precision_score(y_test_c, pred_rf, zero_division=0),
            'recall': recall_score(y_test_c, pred_rf, zero_division=0),
            'f1': f1_score(y_test_c, pred_rf, zero_division=0),
            'auc': roc_auc_score(y_test_c, prob_rf) if len(np.unique(y_test_c)) > 1 else 0
        },
        'confusion_matrix': cm.tolist(),
        'feature_importance': feature_importance,
        'class_distribution': {
            'class_0': np.sum(y_clf == 0),
            'class_1': np.sum(y_clf == 1)
        }
    }

def perform_clustering_analysis():
    coords = df_model[['LAT', 'LON']].dropna()
    
    if len(coords) < 3:
        return {'error': 'Not enough points for clustering'}
    
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(coords)
    
    return {
        'n_clusters': 5,
        'cluster_centers': kmeans.cluster_centers_.tolist(),
        'cluster_sizes': np.bincount(clusters).tolist(),
        'inertia': kmeans.inertia_,
        'coordinates': {
            'lat': coords['LAT'].tolist()[:1000],
            'lon': coords['LON'].tolist()[:1000],
            'cluster': clusters.tolist()[:1000]
        }
    }

def perform_pca_analysis():
    num_feats = ['Vict Age', 'LAT', 'LON']
    X_num = df_model[num_feats].fillna(df_model[num_feats].median())
    
    scaler = StandardScaler()
    X_num_s = scaler.fit_transform(X_num)
    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_num_s)
    
    # MLP Classification
    if 'y_clf' in locals():
        X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
            X_pca, y_clf, test_size=0.25, random_state=42
        )
        mlp = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=42)
        mlp.fit(X_train_c, y_train_c)
        mlp_acc = accuracy_score(y_test_c, mlp.predict(X_test_c))
    else:
        mlp_acc = None
    
    return {
        'explained_variance': pca.explained_variance_ratio_.tolist(),
        'components': pca.components_.tolist(),
        'pca_features': X_pca.tolist()[:500],
        'mlp_accuracy': mlp_acc
    }

def perform_cross_validation():
    if df_model is None:
        return {}
    
    # Cross-validation for Random Forest Regression
    reg_df = df_model[['TIME_HOUR', 'LAT', 'LON', 'Vict Age', 'Rpt Dist No']].dropna()
    X_reg = reg_df[['LAT', 'LON', 'Vict Age', 'Rpt Dist No']]
    y_reg = reg_df['TIME_HOUR']
    
    rf_reg = RandomForestRegressor(n_estimators=50, random_state=42)
    cv_scores_reg = cross_val_score(rf_reg, X_reg, y_reg, cv=5, scoring='r2')
    
    return {
        'random_forest_regression': {
            'cv_scores': cv_scores_reg.tolist(),
            'mean_score': np.mean(cv_scores_reg),
            'std_score': np.std(cv_scores_reg)
        }
    }

def create_visualizations():
    # Create matplotlib figures and convert to base64
    visualizations = {}
    
    try:
        # 1. Crime by Hour
        plt.figure(figsize=(10, 6))
        hourly_counts = df_model['TIME_HOUR'].apply(lambda x: int(x) if not pd.isna(x) else None).value_counts().sort_index()
        plt.bar(hourly_counts.index, hourly_counts.values, color='skyblue')
        plt.xlabel('Hour of Day')
        plt.ylabel('Number of Crimes')
        plt.title('Crime Distribution by Hour')
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        visualizations['crime_by_hour'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()
        
        # 2. Crime by Area
        plt.figure(figsize=(12, 6))
        area_counts = df_model['AREA NAME'].value_counts().head(15)
        area_counts.plot(kind='bar', color='lightcoral')
        plt.xlabel('Area')
        plt.ylabel('Number of Crimes')
        plt.title('Top 15 Areas by Crime Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        visualizations['crime_by_area'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()
        
        # 3. Victim Age Distribution
        plt.figure(figsize=(10, 6))
        plt.hist(df_model['Vict Age'].dropna(), bins=30, color='lightgreen', edgecolor='black')
        plt.xlabel('Victim Age')
        plt.ylabel('Frequency')
        plt.title('Victim Age Distribution')
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        visualizations['victim_age_dist'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()
        
        # 4. Crime Status Distribution
        plt.figure(figsize=(10, 6))
        status_counts = df_model['Status'].value_counts().head(10)
        plt.pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%')
        plt.title('Top 10 Crime Status Distribution')
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        visualizations['crime_status'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()
        
    except Exception as e:
        print(f"Error creating visualizations: {e}")
    
    return visualizations

@app.route('/summary', methods=['GET'])
def get_summary():
    if df_model is None:
        return jsonify({'error': 'No data loaded'}), 400
    
    return jsonify(get_basic_summary())

@app.route('/analysis', methods=['GET'])
def get_analysis():
    if not results:
        return jsonify({'error': 'No analysis performed yet'}), 400
    
    return jsonify(results)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        model_type = data.get('model_type')
        
        if model_type == 'regression':
            features = np.array([[
                data['lat'],
                data['lon'],
                data['victim_age'],
                data['district']
            ]])
            
            if 'linear_regression' in models:
                pred = models['linear_regression'].predict(features)[0]
                return jsonify({'prediction': pred, 'model': 'Linear Regression'})
        
        elif model_type == 'classification':
            # Need to encode features properly for classification
            pass
            
        return jsonify({'error': 'Invalid model type'}), 400
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/report', methods=['GET'])
def download_report():
    if not results:
        return jsonify({'error': 'No analysis to download'}), 400
    
    # Create a summary report
    report = {
        'summary': get_basic_summary(),
        'analysis': results
    }
    
    return jsonify(report)

@app.route('/download/data', methods=['GET'])
def download_data():
    if df_model is None:
        return jsonify({'error': 'No data available'}), 400
    
    # Create CSV in memory
    csv_buffer = BytesIO()
    df_model.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)
    
    return send_file(
        csv_buffer,
        mimetype='text/csv',
        as_attachment=True,
        download_name='processed_crime_data.csv'
    )

if __name__ == '__main__':
    app.run(debug=True, port=5000)