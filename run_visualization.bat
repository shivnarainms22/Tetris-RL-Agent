@echo off
cd /d "%~dp0"
echo Starting Tetris V3 Agent Visualization...
echo Model: Trained Model/tetris_dqn_improved_v3_20251210_084823
echo.
venv\Scripts\python.exe "Final Models\test_agent_custom.py"
pause
