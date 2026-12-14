@echo off
REM Runs every .inp file in this folder with Mplus (Windows).
REM Edit MPLUS if Mplus is installed somewhere else.
set MPLUS="C:\Program Files\Mplus\Mplus.exe"
cd /d "%~dp0"
for %%f in (*.inp) do (
  echo Running %%f
  %MPLUS% "%%f"
)
echo All runs finished.
pause