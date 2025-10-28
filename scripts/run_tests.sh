#!/bin/bash
echo "Running test suite..."

pytest tests/ -v --cov=src --cov-report=html --cov-report=term

echo "✅ Tests complete. Coverage report: htmlcov/index.html"
