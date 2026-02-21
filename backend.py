"""
ClaimWatch AI — Python Backend
Insurance Fraud Detection Platform
Run: python backend.py
Requires: pip install flask flask-cors scikit-learn pandas numpy xgboost
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import json
import random
import datetime

app = Flask(__name__)
CORS(app)

# =============================================
# SYNTHETIC TRAINING DATA GENERATION
# =============================================
def generate_training_data(n=5000):
    np.random.seed(42)
    data = []
    for _ in range(n):
        fraud = random.random() < 0.15  # 15% fraud rate
        claim_type = random.choice(['auto', 'health', 'property', 'life', 'travel'])
        policy_age = np.random.exponential(24) if not fraud else np.random.exponential(6)
        policy_age = min(int(policy_age), 120)
        amount = (np.random.lognormal(9, 1.5) if fraud else np.random.lognormal(8, 1.2))
        prior_claims = (np.random.poisson(3) if fraud else np.random.poisson(0.3))
        cust_age = np.random.randint(18, 75)
        docs = random.choices(['none', 'partial', 'full'], weights=[0.4, 0.35, 0.25] if fraud else [0.05, 0.25, 0.70])[0]
        history = random.choices(['clean', 'minor', 'flagged'], weights=[0.3, 0.4, 0.3] if fraud else [0.8, 0.15, 0.05])[0]
        data.append({
            'claim_type': claim_type,
            'amount': round(amount, 2),
            'policy_age_months': policy_age,
            'prior_claims_12mo': prior_claims,
            'customer_age': cust_age,
            'documentation': docs,
            'claimant_history': history,
            'is_fraud': int(fraud)
        })
    return pd.DataFrame(data)

# =============================================
# MODEL TRAINING
# =============================================
print("🔧 Generating training data...")
df = generate_training_data(5000)

# Encode categoricals
le_type = LabelEncoder()
le_docs = LabelEncoder()
le_hist = LabelEncoder()

df['claim_type_enc'] = le_type.fit_transform(df['claim_type'])
df['docs_enc'] = le_docs.fit_transform(df['documentation'])
df['hist_enc'] = le_hist.fit_transform(df['claimant_history'])

features = ['claim_type_enc', 'amount', 'policy_age_months', 'prior_claims_12mo',
            'customer_age', 'docs_enc', 'hist_enc']

X = df[features]
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train XGBoost
print("🤖 Training XGBoost model...")
xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=5,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)
xgb_model.fit(X_train, y_train)

# Train Random Forest
print("🌲 Training Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight='balanced',
    random_state=42
)
rf_model.fit(X_train, y_train)

# Evaluate ensemble
xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
rf_proba = rf_model.predict_proba(X_test)[:, 1]
ensemble_proba = (0.6 * xgb_proba + 0.4 * rf_proba)
ensemble_pred = (ensemble_proba >= 0.5).astype(int)

metrics = {
    'accuracy': round(accuracy_score(y_test, ensemble_pred), 4),
    'precision': round(precision_score(y_test, ensemble_pred), 4),
    'recall': round(recall_score(y_test, ensemble_pred), 4),
    'f1': round(f1_score(y_test, ensemble_pred), 4),
    'auc_roc': round(roc_auc_score(y_test, ensemble_proba), 4),
}
print(f"✅ Model trained! Metrics: {metrics}")

# Feature importance from XGBoost
fi = dict(zip(features, xgb_model.feature_importances_))

# =============================================
# IN-MEMORY CLAIM STORE
# =============================================
claim_store = []

# =============================================
# API ROUTES
# =============================================

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'online', 'model': 'XGBoost+RF Ensemble', 'version': '2.1'})


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Main fraud detection endpoint."""
    body = request.get_json()

    # Encode inputs
    try:
        claim_type_enc = le_type.transform([body.get('claim_type', 'auto')])[0]
    except:
        claim_type_enc = 0

    try:
        docs_enc = le_docs.transform([body.get('documentation', 'partial')])[0]
    except:
        docs_enc = 1

    try:
        hist_enc = le_hist.transform([body.get('claimant_history', 'clean')])[0]
    except:
        hist_enc = 0

    X_input = np.array([[
        claim_type_enc,
        float(body.get('amount', 0)),
        int(body.get('policy_age_months', 12)),
        int(body.get('prior_claims_12mo', 0)),
        int(body.get('customer_age', 35)),
        docs_enc,
        hist_enc
    ]])

    xgb_p = xgb_model.predict_proba(X_input)[0][1]
    rf_p = rf_model.predict_proba(X_input)[0][1]
    ensemble_p = 0.6 * xgb_p + 0.4 * rf_p
    risk_score = int(round(ensemble_p * 100))

    verdict = 'high' if risk_score >= 70 else 'suspicious' if risk_score >= 40 else 'low'

    # Factor contributions (SHAP-like approximation)
    base_factors = {
        'Claim Amount Risk': min(float(body.get('amount', 0)) / 200000, 1.0) * 0.89,
        'Policy Age Factor': max(0, (12 - int(body.get('policy_age_months', 12))) / 12) * 0.82,
        'Prior Claims Frequency': min(int(body.get('prior_claims_12mo', 0)) / 5, 1.0) * 0.76,
        'Documentation Gap': {'none': 1.0, 'partial': 0.5, 'full': 0.0}.get(body.get('documentation', 'full'), 0.5) * 0.68,
        'Claimant History': {'flagged': 1.0, 'minor': 0.5, 'clean': 0.0}.get(body.get('claimant_history', 'clean'), 0.0) * 0.71,
    }

    # Store claim
    claim_record = {
        'id': body.get('claim_id', f'CLM-{random.randint(10000,99999)}'),
        'type': body.get('claim_type', 'auto'),
        'amount': float(body.get('amount', 0)),
        'risk_score': risk_score,
        'verdict': verdict,
        'timestamp': datetime.datetime.utcnow().isoformat(),
        'xgb_score': round(xgb_p * 100, 1),
        'rf_score': round(rf_p * 100, 1),
    }
    claim_store.insert(0, claim_record)
    if len(claim_store) > 100:
        claim_store.pop()

    return jsonify({
        'claim_id': claim_record['id'],
        'risk_score': risk_score,
        'verdict': verdict,
        'xgb_probability': round(xgb_p, 4),
        'rf_probability': round(rf_p, 4),
        'ensemble_probability': round(ensemble_p, 4),
        'factors': {k: round(v, 3) for k, v in base_factors.items()},
        'model': 'XGBoost + Random Forest Ensemble',
    })


@app.route('/api/claims', methods=['GET'])
def get_claims():
    """Return recent claims."""
    limit = int(request.args.get('limit', 20))
    return jsonify({'claims': claim_store[:limit], 'total': len(claim_store)})


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Return model performance metrics."""
    return jsonify({
        'metrics': metrics,
        'feature_importance': {k: round(float(v), 4) for k, v in fi.items()},
        'model': 'XGBoost v2.1 + Random Forest Ensemble',
        'training_samples': len(df),
        'test_samples': len(X_test),
    })


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Dashboard stats."""
    if claim_store:
        high_risk = sum(1 for c in claim_store if c['verdict'] == 'high')
        suspicious = sum(1 for c in claim_store if c['verdict'] == 'suspicious')
        low_risk = sum(1 for c in claim_store if c['verdict'] == 'low')
        total = len(claim_store)
    else:
        high_risk, suspicious, low_risk, total = 0, 0, 0, 0

    return jsonify({
        'high_risk': high_risk,
        'suspicious': suspicious,
        'low_risk': low_risk,
        'total': total,
        'fraud_rate': round(high_risk / total * 100, 1) if total > 0 else 0,
    })


if __name__ == '__main__':
    print("\n🛡️  ClaimWatch AI Backend — Running on http://localhost:5000")
    print("📡 Endpoints:")
    print("   GET  /api/health")
    print("   POST /api/analyze    { claim_id, claim_type, amount, policy_age_months, ... }")
    print("   GET  /api/claims")
    print("   GET  /api/metrics")
    print("   GET  /api/stats\n")
    app.run(debug=True, port=5000)
