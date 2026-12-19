@echo off
cd /d %~dp0
python gen_gate.py
python node_aware.py
echo ROUND 3 FINISHED
pause
