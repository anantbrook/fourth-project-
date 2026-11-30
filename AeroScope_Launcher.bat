@echo off
setlocal EnableExtensions
cd /d "%~dp0" || goto :failed

set "PACK_DIR=%~dp0output\project_explanation"

:menu
cls
echo AeroScope Capstone Launcher
echo ===========================
echo.
echo 1. Run training, evaluation, comparison, and Streamlit
echo 2. Run the workflow with optional YOLO detector training
echo 3. Play the narrated 10-minute explanation video
echo 4. Open the detailed PDF report
echo 5. Open the report and play the video
echo 6. Open the speaking script
echo 7. Exit
echo.
choice /c 1234567 /n /m "Select an option: "
if errorlevel 7 goto :done
if errorlevel 6 goto :script
if errorlevel 5 goto :report_video
if errorlevel 4 goto :report
if errorlevel 3 goto :video
if errorlevel 2 goto :project_yolo
if errorlevel 1 goto :project
goto :menu

:project
call "%~dp0run_all.bat"
goto :menu

:project_yolo
call "%~dp0run_all.bat" --with-yolo
goto :menu

:video
if not exist "%PACK_DIR%\AeroScope_10_Minute_Project_Explanation.mp4" goto :missing_video
start "" "%PACK_DIR%\AeroScope_10_Minute_Project_Explanation.mp4"
goto :menu

:report
if not exist "%PACK_DIR%\AeroScope_Project_Explanation_Report.pdf" goto :missing_report
start "" "%PACK_DIR%\AeroScope_Project_Explanation_Report.pdf"
goto :menu

:report_video
if not exist "%PACK_DIR%\AeroScope_Project_Explanation_Report.pdf" goto :missing_report
if not exist "%PACK_DIR%\AeroScope_10_Minute_Project_Explanation.mp4" goto :missing_video
start "" "%PACK_DIR%\AeroScope_Project_Explanation_Report.pdf"
start "" "%PACK_DIR%\AeroScope_10_Minute_Project_Explanation.mp4"
goto :menu

:script
if not exist "%PACK_DIR%\AeroScope_10_Minute_Speaking_Script.md" goto :missing_script
start "" "%PACK_DIR%\AeroScope_10_Minute_Speaking_Script.md"
goto :menu

:missing_video
echo Video file was not found: %PACK_DIR%\AeroScope_10_Minute_Project_Explanation.mp4
pause
goto :menu

:missing_report
echo Report file was not found: %PACK_DIR%\AeroScope_Project_Explanation_Report.pdf
pause
goto :menu

:missing_script
echo Speaking script was not found: %PACK_DIR%\AeroScope_10_Minute_Speaking_Script.md
pause
goto :menu

:failed
echo Could not switch to the project folder.
pause
exit /b 1

:done
endlocal
exit /b 0
