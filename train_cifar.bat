@echo off
REM 使用 diffusion 环境的 Python 运行训练脚本
C:\Users\qdc78\Anaconda\envs\diffusion\python.exe scripts\run_cifar.py train --exp_name %1 --total_bs %2
pause
