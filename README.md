# AI Sales Failure Analyzer (VS Code Ready)

An end-to-end three-layer AI system that predicts B2B sales deal outcomes, explains predictions with feature-level attribution (SHAP + LIME), and generates personalized five-section sales coaching reports using Anthropic Claude.

## How to Open & Run in VS Code

1. Extract this ZIP folder anywhere on your computer.
2. Open VS Code -> **File > Open Folder...** -> select `sales_failure_analyzer`.
3. Open the VS Code Terminal (`Ctrl + ~`) and run:
   - **Windows:** `setup.bat`
   - **Mac / Linux:** `bash setup.sh`
4. Start the web server:
   - Run `python app.py` in the terminal (or press `F5` and choose **2. Run Flask Web App**).
5. Open **http://127.0.0.1:5000** in your browser.
