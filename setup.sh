#!/usr/bin/env bash
set -e
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python generate_and_train.py
echo "Setup complete! Run 'python app.py' or press F5 in VS Code."
