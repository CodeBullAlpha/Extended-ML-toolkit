@echo off
cd /d "%~dp0"
if not exist build\CppAutoMLStudio.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
set "PATH=C:\msys64\ucrt64\bin;%PATH%"
start "" build\CppAutoMLStudio.exe
