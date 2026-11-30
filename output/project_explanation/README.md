# AeroScope explanation pack

This folder contains the capstone report and spoken project presentation.

## Files

- `AeroScope_Project_Explanation_Report.docx` - editable, detailed report.
- `AeroScope_Project_Explanation_Report.pdf` - print-ready version of the report.
- `AeroScope_10_Minute_Project_Explanation.mp4` - 1920 by 1080 video with English narration and a selectable caption track.
- `AeroScope_10_Minute_Speaking_Script.md` - exact narration text with measured slide timings.
- `AeroScope_10_Minute_Subtitles.srt` - separate subtitle file for players that do not read the embedded track.
- `build_explanation_pack.py` - source used to generate the report, slides, audio timing, and video.

## Project status represented in these materials

The classification split counts are labeled as references from `Project Title.docx`. The local classifier folders, trained classifier checkpoints, and measured classifier scores are not available in this workspace. The local YOLO export is counted separately: 3,476 images, 3,400 paired label files, and 76 training images that need label review. The report and video do not assign a score or winner to an untrained model.

## Rebuild on Windows

From the project root, use Python with `python-docx`, Pillow, and ReportLab, Windows PowerShell with the `Microsoft David Desktop` speech voice, and FFmpeg on `PATH`:

```powershell
py -3 output/project_explanation/build_explanation_pack.py prepare
powershell.exe -NoProfile -File tmp/project-explainer/audio/render_speech.ps1
py -3 output/project_explanation/build_explanation_pack.py finalize
```

The build reads the project brief and the app preview from the repository. It writes temporary slide frames and voice files under `tmp/project-explainer/`.
