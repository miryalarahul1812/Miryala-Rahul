# ClaimWatch AI — Insurance Fraud Detection Platform

## Quick Start

### Frontend (works standalone)
Just open `claimwatch-ai.html` in any browser. No server needed — it uses the Anthropic API directly for AI explanations.

### Backend (Python ML server)
```bash
pip install flask flask-cors scikit-learn pandas numpy xgboost
python backend.py
# Server runs at http://localhost:5000
```

### API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/health | Model status |
| POST | /api/analyze | Fraud analysis |
| GET | /api/claims | Recent claims |
| GET | /api/metrics | Model performance |
| GET | /api/stats | Dashboard stats |

### POST /api/analyze payload
```json
{
  "claim_id": "CLM-2024-09312",
  "claim_type": "auto",
  "amount": 47500,
  "policy_age_months": 3,
  "prior_claims_12mo": 2,
  "customer_age": 34,
  "documentation": "none",
  "claimant_history": "minor"
}
```

## Tech Stack
- **Frontend**: HTML/CSS/JS (dark theme, live feed, animated charts)
- **AI Explanations**: Claude Sonnet via Anthropic API
- **ML Models**: XGBoost + Random Forest Ensemble (60/40 weighted)
- **Backend**: Flask (Python)
- **Features**: Fraud classification, risk scoring, pattern analysis, model metrics
