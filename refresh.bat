@echo off
REM Double-click to refresh the leaderboard and publish it.
cd /d "%~dp0"
echo Getting the latest code...
git pull --rebase
cd /d "%~dp0backend"

if not exist venv (
  echo First run: setting up Python environment...
  py -m venv venv 2>nul || python -m venv venv
)
call venv\Scripts\activate
pip install -q -r requirements.txt

if not exist .env (
  echo Missing backend\.env - copy .env.example to .env and add your keys.
  pause
  exit /b 1
)

python tracker.py
if errorlevel 1 (
  echo Tracker failed - nothing was published. Copy the error above.
  pause
  exit /b 1
)

cd /d "%~dp0"
git pull --rebase
git add frontend/leaderboard_data.json backend/cache
git commit -m "Refresh leaderboard data"
git push
echo.
echo Done. The live site updates in about a minute.
pause
