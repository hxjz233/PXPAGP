@echo off
setlocal

for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
cd /d "%REPO_ROOT%" || exit /b 1

git config --local core.hooksPath .githooks
if errorlevel 1 exit /b %errorlevel%

echo Installed AGP repository hooks from .githooks
exit /b 0
