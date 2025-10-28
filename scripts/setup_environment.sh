#!/bin/bash
echo "Setting up Airline OR Platform environment..."

python -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

mkdir -p data/{raw,processed,solutions,cache}
mkdir -p logs

echo "✅ Environment setup complete"
