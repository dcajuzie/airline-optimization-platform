#!/bin/bash
echo "Generating documentation..."

pdoc --html src --output-dir docs/api --force

echo "✅ Docs generated: docs/api/index.html"
