@echo off
cd /d "%~dp0"
if exist C:\msys64\usr\bin\bash.exe goto packages
winget install -e --id MSYS2.MSYS2 --accept-package-agreements --accept-source-agreements
if not exist C:\msys64\usr\bin\bash.exe goto fail
:packages
C:\msys64\usr\bin\bash.exe -lc "pacman -Syu --noconfirm"
C:\msys64\usr\bin\bash.exe -lc "pacman -S --needed --noconfirm mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-qt6-base"
if errorlevel 1 goto fail
set "PATH=C:\msys64\ucrt64\bin;%PATH%"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 goto fail
cmake --build build
if errorlevel 1 goto fail
ctest --test-dir build --output-on-failure
if errorlevel 1 goto fail
echo Setup complete. Now double-click run.bat
pause
exit /b 0
:fail
echo Setup failed. Read the messages above, then run setup.bat again.
pause
exit /b 1
