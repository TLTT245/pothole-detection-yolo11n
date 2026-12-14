@echo off
rem Mo cua so ung dung phat hien o ga (nhay dup file nay)
cd /d "%~dp0"
python -m app.gui
if errorlevel 1 pause
