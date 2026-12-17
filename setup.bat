@echo off
echo Creating Python virtual environment...
python -m venv venv
if errorlevel 1 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
)

call venv\Scripts\activate
echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing Python 3.15 compatible dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Package installation failed. Check the message above.
    pause
    exit /b 1
)

echo Generating synthetic dataset and training models...
python generate_and_train.py
if errorlevel 1 (
    echo Training script encountered an error.
    pause
    exit /b 1
)

echo Setup complete! Run "python app.py" or press F5 in VS Code.
pause
