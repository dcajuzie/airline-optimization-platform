# Deployment Guide

## Local Development
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run src/or_planning_dashboard.py
```

## Docker Deployment
```bash
docker-compose up --build
```

## Cloud Deployment (AWS)
1. Create EC2 instance (t3.xlarge recommended)
2. Install dependencies
3. Configure S3 access
4. Run with systemd service

## Environment Variables
Required:
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_DEFAULT_REGION`

Optional:
- `ANTHROPIC_API_KEY`
- `GUROBI_LICENSE_FILE`
