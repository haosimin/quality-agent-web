@echo off
REM Save this file as ANSI if you edit it in Notepad; or use ASCII only (this file is ASCII).
setlocal
cd /d "%~dp0"
title push quality-agent-web to GitHub

echo === start %date% %time% ===> push_github_log.txt

set "GITEXE="
git --version >>push_github_log.txt 2>&1
if not errorlevel 1 set "GITEXE=git"

if not defined GITEXE if exist "%LocalAppData%\Programs\Git\cmd\git.exe" (
  set "GITEXE=%LocalAppData%\Programs\Git\cmd\git.exe"
)
if not defined GITEXE if exist "C:\Program Files\Git\cmd\git.exe" (
  set "GITEXE=C:\Program Files\Git\cmd\git.exe"
)
if not defined GITEXE if exist "C:\Program Files (x86)\Git\cmd\git.exe" (
  set "GITEXE=C:\Program Files (x86)\Git\cmd\git.exe"
)

if not defined GITEXE (
  echo.
  echo ERROR: git.exe not found. Install Git for Windows and enable "Add to PATH".
  echo Or open Git Bash here and run the git commands manually.
  echo ERROR git not found>>push_github_log.txt
  goto END
)

echo Using: %GITEXE%
echo.

if not exist ".git" (
  "%GITEXE%" init
)

REM Git needs name+email to commit. This sets LOCAL config for THIS folder only.
REM Change if you want your real name (still use a real email or GitHub noreply).
"%GITEXE%" config --local user.name "haosimin"
"%GITEXE%" config --local user.email "haosimin@users.noreply.github.com"

"%GITEXE%" add .
"%GITEXE%" status
echo.

"%GITEXE%" commit -m "Initial deploy: quality agent web"
if errorlevel 1 (
  echo.
  echo FAILED: git commit did not run. Fix the error above, then run this script again.
  goto END
)

"%GITEXE%" branch -M main 2>nul
"%GITEXE%" remote remove origin 2>nul
"%GITEXE%" remote add origin https://github.com/haosimin/quality-agent-web.git

echo.
echo Pushing... If a browser login appears, complete it there.
"%GITEXE%" push -u origin main
if errorlevel 1 (
  echo.
  echo FAILED: see messages above. Log: push_github_log.txt
  goto END
)

echo.
echo OK: https://github.com/haosimin/quality-agent-web
echo Next: https://render.com - New Web Service - pick this repo.

:END
echo.
echo Log file: %cd%\push_github_log.txt
echo Press any key to close...
pause >nul
endlocal
