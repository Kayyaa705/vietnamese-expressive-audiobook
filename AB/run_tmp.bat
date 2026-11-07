@echo off
chcp 65001 > nul
C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe -NoProfile -Command "& 'C:\Users\TAN DUC\anaconda3\python.exe' '%~dp0tmp_check.py'"

