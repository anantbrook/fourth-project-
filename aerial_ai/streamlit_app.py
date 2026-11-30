"""A polished Streamlit workspace for aerial bird/drone analysis."""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for import_path in (PROJECT_ROOT, APP_DIR):
    import_path_string = str(import_path)
    if import_path_string not in sys.path:
        # Streamlit Cloud may put aerial_ai/ rather than the repository root
        # first on sys.path, depending on how the app was launched.
        sys.path.insert(0, import_path_string)

try:
    from aerial_ai.dataset_profile import (
        is_valid_detection_profile,
        scan_detection_dataset as scan_local_detection_dataset,
    )
except ModuleNotFoundError as exc:
    # Keep the app runnable when Streamlit executes this file as a script and
    # the package root is not importable; the helper lives beside this file.
    if exc.name not in {"aerial_ai", "aerial_ai.dataset_profile"}:
        raise
    from dataset_profile import (
        is_valid_detection_profile,
        scan_detection_dataset as scan_local_detection_dataset,
    )

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_small": "MobileNetV3-Small",
}
BRIEF_CLASSIFICATION_COUNTS = {
    "Train": {"Bird": 1414, "drone": 1248},
    "Validation": {"Bird": 217, "drone": 225},
    "Test": {"Bird": 121, "drone": 94},
}
DEFAULT_DETECTOR = Path("models/bird_drone_yolov8n.pt")
DETECTOR_FALLBACKS = (Path("yolo_runs/bird_drone/weights/best.pt"),)


CSS = """
<style>
:root {
  --ink: #16352f;
  --muted: #667a73;
  --line: #e1e9e3;
  --paper: #f4f7f3;
  --white: #ffffff;
  --green: #2e6c5a;
  --lime: #d4f17c;
  --amber: #9c6927;
}
html, body, [class*="css"] { font-family: 'Aptos', 'Segoe UI Variable', 'Segoe UI', sans-serif; }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse at 90% 0%, rgba(215, 236, 215, .45), transparent 34rem),
    var(--paper);
  color: var(--ink);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1370px; padding-left: 3.1rem; padding-right: 3.1rem; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
h1, h2, h3, h4 { color: var(--ink); font-family: 'Aptos Display', 'Segoe UI Variable Display', 'Segoe UI', sans-serif; letter-spacing: -.035em; }
p, li, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
a { color: var(--green); }
.aero-topbar { display:flex; align-items:center; justify-content:space-between; padding: .3rem .05rem 1.15rem; margin-bottom: .25rem; }
.aero-brand { display:flex; align-items:center; gap:.75rem; color:var(--ink); }
.aero-mark { width:2.55rem; height:2.55rem; border-radius:13px; display:grid; place-items:center; background:#173c34; box-shadow:0 8px 22px rgba(29,68,58,.14); }
.aero-mark svg { width:1.45rem; height:1.45rem; }
.aero-wordmark { font:800 1rem/1.1 'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; letter-spacing:.13em; }
.aero-submark { display:block; margin-top:.3rem; color:#74867f; font:600 .59rem/1 'Aptos','Segoe UI Variable','Segoe UI',sans-serif; letter-spacing:.19em; }
.top-status { display:flex; align-items:center; gap:.52rem; border:1px solid #dce7dd; border-radius:999px; background:rgba(255,255,255,.72); padding:.55rem .85rem; color:#587168; font-size:.72rem; font-weight:700; letter-spacing:.06em; }
.top-status-label { white-space:nowrap; }
.status-dot { width:.46rem; height:.46rem; border-radius:50%; background:#d19a49; box-shadow:0 0 0 4px rgba(209,154,73,.12); }
.hero { position:relative; overflow:hidden; display:grid; grid-template-columns:1.08fr .92fr; gap:1rem; min-height:270px; border:1px solid #dce8dd; border-radius:28px; padding:1.9rem 2.35rem; background:linear-gradient(116deg,#fff 0%,#f8fbf6 52%,#e9f2e8 100%); box-shadow:0 18px 45px rgba(27,61,51,.055); }
.hero:after { content:''; position:absolute; width:26rem; height:26rem; right:-8rem; top:-16rem; border-radius:50%; background:rgba(212,241,124,.23); filter:blur(2px); pointer-events:none; }
.hero-copy { position:relative; z-index:1; align-self:center; max-width:610px; }
.eyebrow { display:flex; align-items:center; gap:.55rem; margin-bottom:1rem; color:#4c7567; font-size:.68rem; font-weight:800; letter-spacing:.17em; text-transform:uppercase; }
.eyebrow-mark { display:inline-block; width:1.65rem; height:1px; background:#8db19d; }
.hero h1 { max-width:620px; margin:0; color:#183b32; font:800 clamp(2.25rem,3.8vw,3.55rem)/1.02 'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; letter-spacing:-.065em; }
.hero h1 span { color:#5b8c69; }
.hero-copy p { max-width:500px; margin:1rem 0 1.3rem; color:#667a73; font-size:1rem; line-height:1.7; }
.hero-tags { display:flex; flex-wrap:wrap; gap:.5rem; }
.hero-tag { border:1px solid #dce7dd; border-radius:999px; padding:.42rem .7rem; color:#547066; background:rgba(255,255,255,.73); font-size:.68rem; font-weight:700; letter-spacing:.04em; }
.hero-art { position:relative; z-index:1; min-height:245px; display:grid; place-items:center; }
.radar-wrap { position:relative; width:min(100%,370px); aspect-ratio:1.45; display:grid; place-items:center; }
.radar-svg { width:100%; height:100%; overflow:visible; }
.radar-ring { fill:none; stroke:#a9c5b4; stroke-width:1; stroke-dasharray:3 6; opacity:.9; }
.radar-ring.solid { stroke:#8daf9b; stroke-dasharray:none; opacity:.48; }
.radar-axis { stroke:#bfd3c4; stroke-width:1; stroke-dasharray:3 5; }
.radar-sweep { transform-origin:190px 136px; animation:radar-turn 16s linear infinite; }
.radar-sweep path { fill:url(#sweepGradient); }
.radar-route { fill:none; stroke:#80a893; stroke-width:1.5; stroke-dasharray:3 6; }
.radar-point { fill:#d4f17c; stroke:#244c3e; stroke-width:2; }
.radar-label { fill:#577569; font:700 9px 'Aptos','Segoe UI Variable','Segoe UI',sans-serif; letter-spacing:1.2px; }
.signal-pill { position:absolute; display:flex; align-items:center; gap:.5rem; border:1px solid rgba(218,231,218,.95); border-radius:12px; padding:.55rem .7rem; color:#466258; background:rgba(255,255,255,.87); box-shadow:0 8px 22px rgba(34,70,57,.08); font-size:.62rem; font-weight:800; letter-spacing:.08em; }
.signal-pill.one { top:13%; right:0; }
.signal-pill.two { left:0; bottom:14%; }
.signal-square { width:.52rem; height:.52rem; border:1.5px solid #6b9a7d; border-radius:2px; }
.signal-circle { width:.52rem; height:.52rem; border:1.5px solid #b58c59; border-radius:50%; }
@keyframes radar-turn { to { transform:rotate(360deg); } }
.stat-strip { display:grid; grid-template-columns:repeat(3,1fr); gap:.9rem; margin:1rem 0 1.65rem; }
.stat-card { display:flex; align-items:center; justify-content:space-between; gap:1rem; min-height:78px; border:1px solid var(--line); border-radius:18px; padding:.92rem 1.1rem; background:rgba(255,255,255,.82); box-shadow:0 6px 18px rgba(27,61,51,.025); }
.stat-label { color:#7a8b84; font-size:.65rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
.stat-value { margin-top:.28rem; color:var(--ink); font:700 1rem 'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; }
.stat-note { color:#788981; font-size:.7rem; text-align:right; }
.stat-icon { width:2.4rem; height:2.4rem; flex:none; border-radius:12px; display:grid; place-items:center; color:#447761; background:#edf5e9; font-size:1rem; }
div[data-baseweb="tab-list"] { gap:.45rem; border-bottom:1px solid #dce5dd; }
button[data-baseweb="tab"] { min-height:3.1rem; padding:0 1rem; color:#73847c; font-size:.83rem; font-weight:700; }
button[data-baseweb="tab"][aria-selected="true"] { color:#245844; }
button[data-baseweb="tab"]::after { height:2px; background:#4e8c69; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#e0e8e1; border-radius:20px; background:rgba(255,255,255,.89); box-shadow:0 10px 30px rgba(27,61,51,.035); }
div[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius:20px; }
.panel-kicker { margin:0 0 .35rem; color:#719080; font-size:.64rem; font-weight:800; letter-spacing:.17em; text-transform:uppercase; }
.panel-title { margin:0 0 .35rem; color:#1c4036; font:700 1.14rem 'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; letter-spacing:-.03em; }
.panel-copy { margin:0 0 .9rem; color:#718179; font-size:.82rem; line-height:1.6; }
.model-state { display:flex; align-items:flex-start; gap:.75rem; border:1px solid #e4ebe4; border-radius:15px; padding:.82rem; background:#f8faf7; }
.model-state-icon { flex:none; width:2rem; height:2rem; display:grid; place-items:center; border-radius:10px; color:#85632e; background:#f8f0df; font-weight:800; }
.model-state-title { color:#314f43; font-size:.81rem; font-weight:800; }
.model-state-copy { margin-top:.22rem; color:#78867f; font-size:.72rem; line-height:1.45; }
.pill { display:inline-flex; align-items:center; gap:.35rem; border-radius:999px; padding:.28rem .55rem; font-size:.62rem; font-weight:800; letter-spacing:.07em; text-transform:uppercase; }
.pill.good { color:#2a6d52; background:#e8f5e9; }
.pill.wait { color:#946528; background:#fbf1dc; }
.pill.neutral { color:#65766e; background:#edf1ed; }
div[data-testid="stFileUploaderDropzone"] { min-height:180px; border:1.5px dashed #a9c3ad; border-radius:17px; background:linear-gradient(135deg,#f8fbf6,#f2f7ef); transition:border-color .18s ease, background .18s ease; }
div[data-testid="stFileUploaderDropzone"]:hover { border-color:#5d9874; background:#f2f8ed; }
div[data-testid="stFileUploaderDropzone"] button, [data-testid="stBaseButton-secondary"] { border:1px solid #d6e2d7; border-radius:11px; color:#315e4d; background:#fff; font-weight:700; }
[data-testid="stBaseButton-primary"] { border:0; border-radius:12px; color:#183b32; background:var(--lime); font-weight:800; }
[data-testid="stBaseButton-primary"]:hover { color:#183b32; background:#c8e86b; }
div[data-testid="stImage"] img { border:1px solid #e4ebe4; border-radius:16px; }
div[data-testid="stMetric"] { border:1px solid #e7ede7; border-radius:15px; padding:.75rem .85rem; background:#fafbf9; }
div[data-testid="stMetricLabel"] p { color:#798981; font-size:.69rem; font-weight:700; text-transform:uppercase; letter-spacing:.09em; }
div[data-testid="stMetricValue"] { color:#1d4437; font-family:'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; font-size:1.5rem; }
div[data-testid="stProgressBar"] > div { border-radius:99px; background:#e6eee5; }
div[data-testid="stProgressBar"] > div > div { border-radius:99px; background:#5a9271; }
div[data-testid="stAlert"] { border-radius:14px; }
div[data-testid="stExpander"] { border-color:#e1e9e3; border-radius:14px; background:#fbfcfa; }
div[data-testid="stTextInput"] input, div[data-testid="stSelectbox"] [data-baseweb="select"] > div { border-radius:11px; border-color:#dce6dc; background:#fff; }
.split-card { border:1px solid #e4ebe4; border-radius:15px; padding:.9rem; background:#fbfcfa; }
.split-label { color:#73867d; font-size:.63rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
.split-value { margin:.3rem 0 .1rem; color:#1c4036; font:700 1.35rem 'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; }
.split-note { color:#75847d; font-size:.68rem; }
.health-row { display:flex; justify-content:space-between; gap:1rem; align-items:center; padding:.68rem 0; border-bottom:1px solid #edf1ed; color:#536c60; font-size:.8rem; }
.health-row:last-child { border-bottom:0; }
.health-value { color:#294b3e; font-weight:800; text-align:right; }
.workflow-step { min-height:118px; border:1px solid #e1e9e3; border-radius:17px; padding:1rem; background:#fbfcfa; }
.workflow-number { color:#70917d; font-size:.65rem; font-weight:800; letter-spacing:.12em; }
.workflow-title { margin:.5rem 0 .3rem; color:#294a3d; font:700 .91rem 'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; }
.workflow-copy { color:#78867f; font-size:.72rem; line-height:1.5; }
.result-banner { border:1px solid #dfe9df; border-radius:15px; padding:.85rem 1rem; background:linear-gradient(110deg,#f4f8ef,#fff); }
.result-label { color:#71877a; font-size:.62rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }
.result-name { margin-top:.23rem; color:#1a4335; font:800 1.65rem 'Aptos Display','Segoe UI Variable Display','Segoe UI',sans-serif; }
.footnote { margin-top:1.1rem; color:#87948d; font-size:.68rem; line-height:1.5; }
@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"] { padding-left:1.15rem; padding-right:1.15rem; }
  .hero { grid-template-columns:1fr; padding:1.7rem 1.55rem; }
  .hero-art { min-height:195px; }
  .radar-wrap { width:min(100%,330px); }
  .stat-strip { grid-template-columns:1fr; gap:.55rem; }
  .stat-card { min-height:68px; }
}
@media (max-width: 520px) {
  .aero-topbar { gap:.55rem; }
  .aero-brand { min-width:0; gap:.5rem; }
  .aero-mark { width:2.2rem; height:2.2rem; border-radius:11px; }
  .top-status { flex:none; gap:.3rem; padding:.34rem .4rem; font-size:.56rem; }
  .top-status-label { display:none; }
  .aero-wordmark { font-size:.78rem; letter-spacing:.09em; white-space:nowrap; }
  .aero-submark { font-size:.45rem; letter-spacing:.08em; white-space:nowrap; }
  .pill { padding:.22rem .38rem; font-size:.53rem; letter-spacing:.035em; }
}
@media (max-width: 360px) {
  .aero-submark { display:none; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior:auto !important; animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; }
}
</style>
"""


@st.cache_resource(max_entries=4)
def cached_classifier(checkpoint_path: str, checkpoint_revision: str):
    try:
        from aerial_ai.runtime import load_model_bundle
    except ModuleNotFoundError as exc:
        if exc.name not in {"aerial_ai", "aerial_ai.runtime"}:
            raise
        from runtime import load_model_bundle

    return load_model_bundle(checkpoint_path)


@st.cache_resource(max_entries=2)
def cached_yolo(weights_path: str, weights_revision: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


def _artifact_revision(path: Path) -> str:
    """Include the on-disk version in cache keys so replaced weights are reloaded."""
    try:
        resolved = path.resolve()
        stat = resolved.stat()
        return f"{resolved}:{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        return str(path.resolve(strict=False))


def _classifier_result(checkpoint_path: Path, image: Image.Image, image_digest: str) -> dict:
    revision = _artifact_revision(checkpoint_path)
    signature = f"{image_digest}|{revision}"
    cached = st.session_state.get("aeroscope_classifier_result")
    if cached and cached.get("signature") == signature:
        return cached

    model, checkpoint, device = cached_classifier(str(checkpoint_path), revision)
    try:
        from aerial_ai.runtime import predict_pil
    except ModuleNotFoundError as exc:
        if exc.name not in {"aerial_ai", "aerial_ai.runtime"}:
            raise
        from runtime import predict_pil

    result = {
        "signature": signature,
        "scores": predict_pil(model, image, checkpoint["image_size"], device),
        "class_names": checkpoint["class_names"],
        "model_name": checkpoint["model_name"],
        "device": str(device),
    }
    st.session_state["aeroscope_classifier_result"] = result
    return result


def _detector_result(weights_path: Path, image: Image.Image, image_digest: str) -> dict:
    revision = _artifact_revision(weights_path)
    signature = f"{image_digest}|{revision}"
    cached = st.session_state.get("aeroscope_detector_result")
    if cached and cached.get("signature") == signature:
        return cached

    detector = cached_yolo(str(weights_path.resolve()), revision)
    result = detector.predict(source=image, verbose=False)[0]
    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0
    confidence_values = boxes.conf.detach().cpu().tolist() if count else []
    class_counts: dict[str, int] = {}
    if count:
        class_ids = boxes.cls.detach().cpu().tolist()
        for class_id in class_ids:
            index = int(class_id)
            names = result.names
            label = names.get(index, str(index)) if isinstance(names, dict) else names[index]
            class_counts[str(label)] = class_counts.get(str(label), 0) + 1
    rendered = result.plot()
    overlay = io.BytesIO()
    Image.fromarray(rendered[:, :, ::-1]).save(overlay, format="PNG")
    summary = {
        "signature": signature,
        "count": count,
        "class_counts": class_counts,
        "average_confidence": sum(confidence_values) / len(confidence_values) if confidence_values else None,
        "overlay": overlay.getvalue(),
    }
    st.session_state["aeroscope_detector_result"] = summary
    return summary


@st.cache_data(ttl=90, show_spinner=False)
def scan_detection_dataset(project_root: str) -> dict:
    """Use the local export when available, otherwise use the committed aggregate profile."""
    root = Path(project_root)
    live_profile = scan_local_detection_dataset(root)
    if live_profile["total_images"]:
        live_profile["display_source"] = "Live scan from this project folder"
        return live_profile

    profile_path = root / "reports" / "dataset_profile.json"
    if profile_path.is_file():
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            if is_valid_detection_profile(profile):
                profile["display_source"] = "Committed aggregate profile; raw dataset is not hosted"
                profile["config_exists"] = False
                profile["config_paths_valid"] = None
                return profile
        except (OSError, json.JSONDecodeError):
            pass

    live_profile["display_source"] = "No local YOLO dataset or committed aggregate profile found"
    return live_profile


def _resolve_split(root: Path, names: tuple[str, ...]) -> Path | None:
    for split_name in names:
        candidate = root / split_name
        if candidate.is_dir():
            return candidate
    try:
        children = {child.name.casefold(): child for child in root.iterdir() if child.is_dir()}
    except OSError:
        return None
    return next((children[name.casefold()] for name in names if name.casefold() in children), None)


def scan_classification_dataset(project_root: str) -> dict:
    root = Path(project_root) / "datasets" / "classification_dataset"
    split_names = {"train": ("train", "training"), "valid": ("valid", "val", "validation"), "test": ("test", "testing")}
    result = {"root": str(root), "exists": root.is_dir(), "splits": {}, "ready": False}
    if not root.is_dir():
        return result

    complete = True
    for split_name, aliases in split_names.items():
        split_dir = _resolve_split(root, aliases)
        class_counts: dict[str, int] = {}
        for class_name in ("bird", "drone"):
            class_dir = None
            if split_dir is not None:
                try:
                    class_dir = next(
                        (path for path in split_dir.iterdir() if path.is_dir() and path.name.casefold() == class_name),
                        None,
                    )
                except OSError:
                    class_dir = None
            try:
                count = (
                    sum(
                        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                        for path in class_dir.rglob("*")
                    )
                    if class_dir is not None
                    else 0
                )
            except OSError:
                count = 0
            class_counts[class_name] = count
            complete = complete and count > 0
        result["splits"][split_name] = class_counts
        complete = complete and split_dir is not None
    result["ready"] = complete
    return result


@st.cache_data(ttl=60, show_spinner=False)
def load_project_state(project_root: str) -> dict:
    root = Path(project_root)
    artifacts = root / "artifacts"
    checkpoints = sorted(artifacts.glob("*/best.pt")) if artifacts.is_dir() else []
    evaluations: list[dict] = []
    training_histories: dict[str, list[dict[str, int | float]]] = {}
    if artifacts.is_dir():
        for path in sorted(artifacts.glob("*/evaluation.json")):
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                entry["_model_dir"] = path.parent.name
                summary_path = path.parent / "training_summary.json"
                if summary_path.is_file():
                    try:
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                        entry["_best_validation_macro_f1"] = summary.get("best_validation_macro_f1")
                        entry["_training_seconds"] = summary.get("training_seconds")
                    except (OSError, json.JSONDecodeError):
                        entry["_best_validation_macro_f1"] = None
                        entry["_training_seconds"] = None
                evaluations.append(entry)
            except (OSError, json.JSONDecodeError):
                continue
        for path in sorted(artifacts.glob("*/history.csv")):
            try:
                with path.open("r", newline="", encoding="utf-8-sig") as stream:
                    records = []
                    for row in csv.DictReader(stream):
                        record = {}
                        for key, value in row.items():
                            if not key or value in (None, ""):
                                continue
                            number = float(value)
                            record[key] = int(number) if key == "epoch" else number
                        if "epoch" in record:
                            records.append(record)
                if records:
                    training_histories[path.parent.name] = records
            except (OSError, csv.Error, ValueError):
                continue
    detector_candidates = [root / DEFAULT_DETECTOR, *(root / path for path in DETECTOR_FALLBACKS)]
    detector_path = next((path for path in detector_candidates if path.is_file()), detector_candidates[0])
    detection_evaluation = None
    detection_report_path = root / "reports" / "yolo_detection_evaluation.json"
    if detection_report_path.is_file():
        try:
            candidate = json.loads(detection_report_path.read_text(encoding="utf-8"))
            metric_names = ("precision", "recall", "f1_score", "map_50", "map_50_95")
            if (
                candidate.get("schema_version") == 1
                and candidate.get("task") == "object_detection"
                and all(
                    isinstance(candidate.get(name), (int, float))
                    and 0 <= candidate[name] <= 1
                    for name in metric_names
                )
            ):
                detection_evaluation = candidate
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "checkpoints": checkpoints,
        "evaluations": evaluations,
        "training_histories": training_histories,
        "detection_evaluation": detection_evaluation,
        "classification": scan_classification_dataset(project_root),
        "detection": scan_detection_dataset(project_root),
        "detector_path": detector_path,
        "detector_available": detector_path.is_file(),
    }


def _render_brand(state: dict) -> None:
    if state["detector_available"] and not state["checkpoints"]:
        status_label = "BIRD / DRONE DETECTOR READY"
        status_style = "good"
    elif state["checkpoints"]:
        status_label = "CLASSIFIER AVAILABLE"
        status_style = "good"
    elif state["classification"]["ready"]:
        status_label = "READY TO TRAIN"
        status_style = "wait"
    else:
        status_label = "CLASSIFIER DATA NEEDED"
        status_style = "wait"
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="aero-topbar">
          <div class="aero-brand">
            <div class="aero-mark" aria-hidden="true">
              <svg viewBox="0 0 32 32" fill="none">
                <path d="M5 20.5 15.7 7l3.2 8.1 8.1 3.2L13.5 27 16 19l-11 1.5Z" stroke="#D4F17C" stroke-width="1.8" stroke-linejoin="round"/>
                <circle cx="16" cy="16" r="2.2" fill="#fff"/>
              </svg>
            </div>
            <div><span class="aero-wordmark">AEROSCOPE</span><span class="aero-submark">AERIAL IMAGE INTELLIGENCE</span></div>
          </div>
          <div class="top-status"><span class="status-dot"></span><span class="top-status-label">WORKSPACE&nbsp; / &nbsp;</span>"""
        + f"<span class='pill {status_style}'>{status_label}</span></div></div>",
        unsafe_allow_html=True,
    )


def _render_hero(state: dict) -> None:
    st.markdown(
        """
        <section class="hero">
          <div class="hero-copy">
            <div class="eyebrow"><span class="eyebrow-mark"></span> BIRD &amp; DRONE ANALYSIS</div>
            <h1>Know what <br>flies <span>overhead.</span></h1>
            <p>Upload an aerial image to see bird and drone object detections. Add a trained image classifier when you need a whole-image probability score.</p>
            <div class="hero-tags"><span class="hero-tag">BIRD / DRONE DETECTION</span><span class="hero-tag">WHOLE-IMAGE CLASSIFIER OPTIONAL</span></div>
          </div>
          <div class="hero-art" aria-hidden="true">
            <div class="radar-wrap">
              <svg class="radar-svg" viewBox="0 0 380 270" role="presentation">
                <defs>
                  <linearGradient id="sweepGradient" x1="0" y1="1" x2="1" y2="0">
                    <stop offset="0" stop-color="#93be8d" stop-opacity="0"/>
                    <stop offset="1" stop-color="#93be8d" stop-opacity=".35"/>
                  </linearGradient>
                </defs>
                <circle class="radar-ring" cx="190" cy="136" r="104"/>
                <circle class="radar-ring solid" cx="190" cy="136" r="77"/>
                <circle class="radar-ring" cx="190" cy="136" r="49"/>
                <path class="radar-axis" d="M86 136h208M190 32v208M116 62l148 148M264 62 116 210"/>
                <g class="radar-sweep"><path d="M190 136 190 32A104 104 0 0 1 286 96Z"/></g>
                <path class="radar-route" d="M89 179c40-37 64-27 97-44 33-18 54-51 105-34"/>
                <circle class="radar-point" cx="191" cy="135" r="4.5"/>
                <circle class="radar-point" cx="281" cy="101" r="4"/>
                <circle cx="113" cy="164" r="3" fill="#B58C59"/>
                <text class="radar-label" x="91" y="45">FIELD 07 / NORTH</text>
                <text class="radar-label" x="223" y="234">SENSOR ARRAY</text>
              </svg>
              <div class="signal-pill one"><span class="signal-square"></span> CLASSIFIER</div>
              <div class="signal-pill two"><span class="signal-circle"></span> OBJECT DETECTOR</div>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    detection = state["detection"]
    total_images = detection["total_images"]
    if state["checkpoints"]:
        model_value = f"{len(state['checkpoints'])} ready"
    elif state["detector_available"]:
        model_value = "Detector ready"
    elif state["classification"]["ready"]:
        model_value = "Training needed"
    else:
        model_value = "Data needed"
    data_value = f"{total_images:,}" if total_images else "Not found"
    evaluation_value = f"{len(state['evaluations'])} reports" if state["evaluations"] else "Pending"
    model_stat_label = "CLASSIFIER MODELS" if state["checkpoints"] else "MODEL STATUS"
    st.markdown(
        f"""
        <div class="stat-strip">
          <div class="stat-card"><div><div class="stat-label">{html.escape(model_stat_label)}</div><div class="stat-value">{html.escape(model_value)}</div></div><div class="stat-icon">◉</div></div>
          <div class="stat-card"><div><div class="stat-label">DETECTION IMAGE FILES</div><div class="stat-value">{html.escape(data_value)}</div></div><div class="stat-icon">⌁</div></div>
          <div class="stat-card"><div><div class="stat-label">CLASSIFIER EVALUATION</div><div class="stat-value">{html.escape(evaluation_value)}</div></div><div class="stat-icon">↗</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_status_line(label: str, value: str, style: str = "neutral") -> None:
    st.markdown(
        f'<div class="health-row"><span>{html.escape(label)}</span><span class="pill {style}">{html.escape(value)}</span></div>',
        unsafe_allow_html=True,
    )


def _resolve_user_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _render_image_desk(state: dict) -> None:
    st.markdown(
        '<div style="padding:.35rem 0 1rem"><div class="panel-kicker">ANALYSIS DESK</div><div class="panel-title">One image, a clearer read.</div><p class="panel-copy">Upload a photo for bird/drone object boxes and confidence. A separate classifier can add one whole-image score.</p></div>',
        unsafe_allow_html=True,
    )
    upload_column, control_column = st.columns([1.48, 1], gap="large")
    uploaded = None
    selected_checkpoint: Path | None = None
    run_detection = False
    image: Image.Image | None = None
    image_bytes: bytes | None = None
    detector_path = state["detector_path"]

    with upload_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">01 / IMAGE INPUT</div><div class="panel-title">Add an image to analyze</div><p class="panel-copy">JPG, PNG, WEBP, BMP or TIFF · Your image stays in this local app session.</p>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Drop an image here or browse your files",
                type=("jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"),
                key="aeroscope_image",
            )
            if uploaded is not None:
                try:
                    image_bytes = uploaded.getvalue()
                    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    st.image(
                        image,
                        caption=uploaded.name,
                        width="stretch",
                        alt="Preview of the uploaded aerial image.",
                    )
                except Exception as exc:
                    image = None
                    st.error("This file could not be opened as an image.", icon=":material/broken_image:")
                    with st.expander("Technical details"):
                        st.code(str(exc))
            else:
                image = None
                st.caption("Add one image to preview it here and see available analysis below.")

    with control_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">02 / MODEL CONTROLS</div><div class="panel-title">Choose your analysis</div><p class="panel-copy">The included bird/drone detector runs on each uploaded image. A separate image classifier can be added after training.</p>', unsafe_allow_html=True)
            if state["checkpoints"]:
                checkpoint_labels = {
                    str(path): f"{MODEL_LABELS.get(path.parent.name, path.parent.name)}  ·  {path.parent.name}"
                    for path in state["checkpoints"]
                }
                selected = st.selectbox(
                    "Classification model",
                    options=list(checkpoint_labels),
                    format_func=lambda value: checkpoint_labels[value],
                    label_visibility="visible",
                )
                selected_checkpoint = Path(selected)
                st.markdown('<div class="model-state"><div class="model-state-icon" style="color:#327056;background:#e8f5e9">✓</div><div><div class="model-state-title">Classifier ready</div><div class="model-state-copy">Upload an image and the selected checkpoint will return per-class probabilities.</div></div></div>', unsafe_allow_html=True)
            else:
                if state["classification"]["ready"]:
                    st.markdown('<div class="model-state"><div class="model-state-icon">!</div><div><div class="model-state-title">Classifier not trained yet</div><div class="model-state-copy">The class folders are ready. Train a classifier to enable image predictions.</div></div></div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="model-state"><div class="model-state-icon">!</div><div><div class="model-state-title">Classifier data not found</div><div class="model-state-copy">The available root dataset is for YOLO detection. Classification needs separate bird/drone folders.</div></div></div>', unsafe_allow_html=True)
                    st.caption("Inside datasets/classification_dataset/:")
                    st.code("train/{bird,drone}\nvalid/{bird,drone}\ntest/{bird,drone}", language="text")

            with st.expander("Bird/drone object detection", expanded=state["detector_available"]):
                st.caption("YOLOv8 locates and labels birds and drones in the uploaded image.")
                detector_value = st.text_input(
                    "Detector checkpoint path",
                    value=str(state["detector_path"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    key="aeroscope_yolo_path",
                )
                detector_path = _resolve_user_path(detector_value)
                run_detection = st.checkbox(
                    "Run detections on this image",
                    value=state["detector_available"],
                    disabled=not detector_path.is_file(),
                    key="aeroscope_run_yolo",
                )
                if detector_path.is_file():
                    st.markdown('<span class="pill good">BIRD / DRONE DETECTOR READY</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="pill neutral">NO DETECTOR WEIGHTS</span>', unsafe_allow_html=True)
                    st.caption("Choose a compatible YOLO weights file to enable object detection.")

    if uploaded is None or image is None or image_bytes is None:
        return
    image_digest = hashlib.sha256(image_bytes).hexdigest()

    st.markdown('<div style="height:.8rem"></div><div class="panel-kicker">03 / RESULTS</div><div class="panel-title">Analysis output</div>', unsafe_allow_html=True)
    classifier_column, detector_column = st.columns(2, gap="large")

    with classifier_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">IMAGE CLASSIFICATION</div>', unsafe_allow_html=True)
            if selected_checkpoint is None:
                next_step = (
                    "The included YOLO detector can identify bird/drone objects. Train a separate classifier to get one whole-image score."
                    if state["detector_available"]
                    else "Your class folders are ready. Train one of the project models to see bird/drone scores here."
                    if state["classification"]["ready"]
                    else "The image is ready. Add the separate class-folder dataset and train a model to see bird/drone scores here."
                )
                state_title = "No whole-image classifier" if state["detector_available"] else "Waiting for a trained classifier"
                state_icon = "i" if state["detector_available"] else "—"
                st.markdown(
                    '<div class="model-state"><div class="model-state-icon">'
                    + state_icon
                    + '</div><div><div class="model-state-title">'
                    + html.escape(state_title)
                    + '</div><div class="model-state-copy">'
                    + html.escape(next_step)
                    + "</div></div></div>",
                    unsafe_allow_html=True,
                )
                detection_evaluation = state.get("detection_evaluation")
                if detection_evaluation:
                    st.markdown('<div style="height:.55rem"></div><div class="panel-kicker">DETECTOR · HELD-OUT TEST</div>', unsafe_allow_html=True)
                    precision_column, recall_column, f1_column = st.columns(3)
                    precision_column.metric("Precision", f"{detection_evaluation['precision']:.3f}")
                    recall_column.metric("Recall", f"{detection_evaluation['recall']:.3f}")
                    f1_column.metric("F1-score", f"{detection_evaluation['f1_score']:.3f}")
                    st.caption(
                        f"Object-detection results on {detection_evaluation.get('images', 0):,} held-out images. "
                        "These box-level scores are separate from whole-image classifier metrics."
                    )
                    model_card_path = PROJECT_ROOT / "models" / "MODEL_CARD.md"
                    if model_card_path.is_file():
                        st.download_button(
                            "Download detector model card",
                            data=model_card_path.read_bytes(),
                            file_name="AeroScope_Detector_Model_Card.md",
                            mime="text/markdown",
                            width="stretch",
                        )
            else:
                try:
                    with st.spinner("Reading the image with your classifier…"):
                        result = _classifier_result(selected_checkpoint, image, image_digest)
                    scores = result["scores"]
                    best_index = max(range(len(scores)), key=scores.__getitem__)
                    class_names = result["class_names"]
                    prediction = html.escape(str(class_names[best_index]).title())
                    st.markdown(f'<div class="result-banner"><div class="result-label">MOST LIKELY</div><div class="result-name">{prediction}</div></div>', unsafe_allow_html=True)
                    st.metric("Confidence", f"{scores[best_index]:.1%}")
                    for name, score in zip(class_names, scores):
                        st.progress(float(score), text=f"{str(name).title()} · {score:.1%}")
                    st.caption(f"Model: {MODEL_LABELS.get(result['model_name'], result['model_name'])} · Device: {result['device']}")
                except Exception as exc:
                    st.error("The classifier could not analyze this image.", icon=":material/error:")
                    with st.expander("Technical details"):
                        st.code(str(exc))

    with detector_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">OBJECT DETECTION</div>', unsafe_allow_html=True)
            if not run_detection:
                st.markdown('<div class="model-state"><div class="model-state-icon">⌖</div><div><div class="model-state-title">Detection is paused</div><div class="model-state-copy">Turn on “Run detections on this image” in Model controls to see labeled boxes.</div></div></div>', unsafe_allow_html=True)
            else:
                try:
                    with st.spinner("Locating objects in the image…"):
                        result = _detector_result(detector_path, image, image_digest)
                    count = result["count"]
                    if count:
                        st.metric("Objects found", count)
                        st.caption(f"Average detection confidence · {result['average_confidence']:.1%}")
                        count_columns = st.columns(max(1, min(2, len(result["class_counts"]))))
                        for column, (class_name, class_count) in zip(count_columns, result["class_counts"].items()):
                            column.metric(f"{class_name} objects", class_count)
                    else:
                        st.info("No bird or drone was found above the detector confidence threshold. Try a clearer image with the object larger in frame.")
                    st.image(
                        result["overlay"],
                        caption="YOLOv8 detection overlay",
                        width="stretch",
                        alt="Uploaded aerial image with YOLOv8 detection boxes and labels.",
                    )
                except ImportError:
                    st.error("The detector runtime is missing. Install the project dependencies with `python -m pip install -r requirements.txt`, then restart the app.")
                except Exception as exc:
                    st.error("YOLOv8 could not analyze this image.", icon=":material/error:")
                    with st.expander("Technical details"):
                        st.code(str(exc))


def _render_dataset_charts(detection: dict, classification: dict) -> None:
    st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-kicker">DATASET SIGNALS</div><div class="panel-title">A dashboard of the available evidence.</div><p class="panel-copy">The detection charts use the local scan when this folder contains the export, otherwise the committed aggregate profile. Classifier reference counts remain visibly labeled.</p>',
        unsafe_allow_html=True,
    )
    st.caption(detection.get("display_source", "Dataset source unavailable."))
    dataset_view = st.segmented_control(
        "Dataset view",
        options=["YOLO detection", "Bird/Drone classification"],
        default="YOLO detection",
        key="dataset_signal_view",
    )
    if dataset_view == "Bird/Drone classification":
        _render_classification_dataset_charts(classification)
        return

    class_counts = detection.get("total_objects", {})
    distribution = pd.DataFrame(
        [
            {"Class": name, "Annotations": int(class_counts.get(name, 0))}
            for name in ("Bird", "drone")
            if int(class_counts.get(name, 0)) > 0
        ]
    )
    split_profile = pd.DataFrame(
        [
            {
                "Split": name,
                "Paired labels": int(detection["splits"][name]["paired"]),
                "Images without label": int(detection["splits"][name]["unpaired"]),
            }
            for name in ("Train", "Validation", "Test")
        ]
    )
    overview_columns = st.columns(2, gap="large")
    with overview_columns[0]:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">ANNOTATION MIX</div><div class="panel-title">Bird and drone boxes</div>', unsafe_allow_html=True)
            if not distribution.empty:
                pie_chart = (
                    alt.Chart(distribution)
                    .mark_arc(innerRadius=64, outerRadius=108, stroke="#ffffff", strokeWidth=3)
                    .encode(
                        theta=alt.Theta(field="Annotations", type="quantitative", stack=True),
                        color=alt.Color(
                            field="Class",
                            type="nominal",
                            scale=alt.Scale(domain=["Bird", "drone"], range=["#4e8c69", "#d3a04f"]),
                            legend=alt.Legend(title=None, orient="bottom"),
                        ),
                        tooltip=[
                            alt.Tooltip(field="Class", type="nominal", title="Class"),
                            alt.Tooltip(field="Annotations", type="quantitative", title="Bounding boxes", format=","),
                        ],
                    )
                    .properties(height=270)
                )
                st.altair_chart(
                    pie_chart,
                    width="stretch",
                    alt="Pie chart showing Bird and drone bounding box annotation counts in the local YOLO dataset.",
                )
                total_annotations = int(distribution["Annotations"].sum())
                st.caption(f"{total_annotations:,} labeled objects across the local detection splits.")
            else:
                st.info("Class distribution appears after YOLO label files are available.")

    with overview_columns[1]:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">LABEL COVERAGE</div><div class="panel-title">Which images are ready for detection</div>', unsafe_allow_html=True)
            coverage = split_profile.melt(id_vars="Split", var_name="Status", value_name="Images")
            if int(coverage["Images"].sum()) > 0:
                coverage_chart = (
                    alt.Chart(coverage)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Images:Q", stack="zero", title="Image files"),
                        y=alt.Y("Split:N", sort=["Train", "Validation", "Test"], title=None),
                        color=alt.Color(
                            "Status:N",
                            scale=alt.Scale(domain=["Paired labels", "Images without label"], range=["#4e8c69", "#d3a04f"]),
                            legend=alt.Legend(title=None, orient="bottom"),
                        ),
                        tooltip=[
                            alt.Tooltip("Split:N", title="Split"),
                            alt.Tooltip("Status:N", title="Status"),
                            alt.Tooltip("Images:Q", title="Images", format=","),
                        ],
                    )
                    .properties(height=270)
                )
                st.altair_chart(
                    coverage_chart,
                    width="stretch",
                    alt="Paired labels and unpaired images by detection split, with 76 unpaired images in training.",
                )
                st.caption(f"{detection['total_paired']:,} of {detection['total_images']:,} image files have matching labels.")
            else:
                st.info("Split sizes appear after image folders are added.")

    distributions = detection.get("distributions", {})
    class_by_split = pd.DataFrame(distributions.get("class_by_split", []))
    geometry_columns = st.columns(2, gap="large")
    with geometry_columns[0]:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">CLASS DISTRIBUTION</div><div class="panel-title">Boxes by split</div>', unsafe_allow_html=True)
            if not class_by_split.empty and int(class_by_split["Annotations"].sum()) > 0:
                class_chart = (
                    alt.Chart(class_by_split)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Split:N", sort=["Train", "Validation", "Test"], title=None),
                        y=alt.Y("Annotations:Q", stack="zero", title="Bounding boxes"),
                        color=alt.Color(
                            "Class:N",
                            scale=alt.Scale(domain=["Bird", "drone"], range=["#4e8c69", "#d3a04f"]),
                            legend=alt.Legend(title=None, orient="bottom"),
                        ),
                        tooltip=["Split:N", "Class:N", alt.Tooltip("Annotations:Q", format=",")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(class_chart, width="stretch", alt="Bird and drone box annotations across the train, validation, and test splits.")
            else:
                st.info("Class-by-split distribution appears after labels are profiled.")

    with geometry_columns[1]:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">OBJECT SCALE</div><div class="panel-title">Bounding-box area</div>', unsafe_allow_html=True)
            area = pd.DataFrame(distributions.get("box_area", []))
            if not area.empty and int(area["Annotations"].sum()) > 0:
                area_chart = (
                    alt.Chart(area)
                    .mark_bar(color="#5b8c69", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Bin:N", sort=list(area["Bin"]), title="Box area as image share"),
                        y=alt.Y("Annotations:Q", title="Bounding boxes"),
                        tooltip=[alt.Tooltip("Bin:N", title="Box area"), alt.Tooltip("Annotations:Q", format=",")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(area_chart, width="stretch", alt="Distribution of normalized bounding-box area in the detection dataset.")
            else:
                st.info("Bounding-box size distribution appears after labels are profiled.")

    center_data = pd.DataFrame(distributions.get("box_centers", []))
    location_columns = st.columns(2, gap="large")
    with location_columns[0]:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">OBJECT LOCATION</div><div class="panel-title">Where objects appear in the frame</div>', unsafe_allow_html=True)
            if not center_data.empty and int(center_data["Annotations"].sum()) > 0:
                center_chart = (
                    alt.Chart(center_data)
                    .mark_rect(cornerRadius=4)
                    .encode(
                        x=alt.X("X:N", sort=["0–25%", "25–50%", "50–75%", "75–100%"], title="Horizontal position"),
                        y=alt.Y("Y:N", sort=["75–100%", "50–75%", "25–50%", "0–25%"], title="Vertical position"),
                        color=alt.Color("Annotations:Q", scale=alt.Scale(scheme="yellowgreen"), title="Boxes"),
                        tooltip=[alt.Tooltip("X:N", title="Horizontal"), alt.Tooltip("Y:N", title="Vertical"), alt.Tooltip("Annotations:Q", format=",")],
                    )
                    .properties(height=260)
                )
                st.altair_chart(center_chart, width="stretch", alt="Heatmap of bounding-box center positions across the aerial image frame.")
            else:
                st.info("Object-location heatmap appears after labels are profiled.")

    with location_columns[1]:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">OBJECT SHAPE</div><div class="panel-title">Bounding-box aspect ratio</div>', unsafe_allow_html=True)
            aspect = pd.DataFrame(distributions.get("box_aspect_ratio", []))
            if not aspect.empty and int(aspect["Annotations"].sum()) > 0:
                aspect_chart = (
                    alt.Chart(aspect)
                    .mark_bar(color="#d3a04f", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Bin:N", sort=list(aspect["Bin"]), title="Width ÷ height"),
                        y=alt.Y("Annotations:Q", title="Bounding boxes"),
                        tooltip=[alt.Tooltip("Bin:N", title="Aspect ratio"), alt.Tooltip("Annotations:Q", format=",")],
                    )
                    .properties(height=260)
                )
                st.altair_chart(aspect_chart, width="stretch", alt="Distribution of bounding-box width-to-height ratios in the detection dataset.")
            else:
                st.info("Bounding-box shape distribution appears after labels are profiled.")


def _render_classification_dataset_charts(classification: dict) -> None:
    split_labels = ("Train", "Validation", "Test")
    actual_splits = classification.get("splits", {})
    has_local_images = any(
        sum(int(value) for value in actual_splits.get(key, {}).values()) > 0
        for key in ("train", "valid", "test")
    )

    if has_local_images:
        profile_rows = [
            {
                "Split": label,
                "Bird": int(actual_splits.get(key, {}).get("bird", 0)),
                "drone": int(actual_splits.get(key, {}).get("drone", 0)),
            }
            for key, label in zip(("train", "valid", "test"), split_labels)
        ]
        source_note = (
            "Counts are from the current classification folders."
            if classification.get("ready")
            else "Partial local scan: add both classes to train, validation, and test before training."
        )
        pie_source = "measured local training split"
    else:
        profile_rows = [
            {"Split": label, **BRIEF_CLASSIFICATION_COUNTS[label]}
            for label in split_labels
        ]
        source_note = "Reference counts from Project Title.docx; the local classifier folders are not available."
        pie_source = "Project Title.docx reference only"

    st.caption(source_note)
    profile = pd.DataFrame(profile_rows)
    chart_columns = st.columns([1.05, 1], gap="large")

    with chart_columns[0]:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">TRAINING CLASS MIX</div><div class="panel-title">Bird and drone images</div>',
                unsafe_allow_html=True,
            )
            train_row = profile.loc[profile["Split"] == "Train"].iloc[0]
            distribution = pd.DataFrame(
                [
                    {"Class": "Bird", "Images": int(train_row["Bird"])},
                    {"Class": "drone", "Images": int(train_row["drone"])},
                ]
            )
            pie_chart = (
                alt.Chart(distribution)
                .mark_arc(outerRadius=96, stroke="#ffffff", strokeWidth=3)
                .encode(
                    theta=alt.Theta(field="Images", type="quantitative", stack=True),
                    color=alt.Color(
                        field="Class",
                        type="nominal",
                        scale=alt.Scale(domain=["Bird", "drone"], range=["#4e8c69", "#d3a04f"]),
                        legend=alt.Legend(title=None, orient="bottom"),
                    ),
                    tooltip=[
                        alt.Tooltip("Class:N", title="Class"),
                        alt.Tooltip("Images:Q", title="Training images", format=","),
                    ],
                )
                .properties(height=270)
            )
            st.altair_chart(
                pie_chart,
                width="stretch",
                alt=f"Pie chart of Bird and drone training images from {pie_source}.",
            )
            total = int(distribution["Images"].sum())
            st.caption(f"{total:,} training images · {pie_source}.")

    with chart_columns[1]:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">CLASSIFIER SPLIT PROFILE</div><div class="panel-title">Images by class and split</div>',
                unsafe_allow_html=True,
            )
            line_profile = profile.melt(
                id_vars="Split", value_vars=["Bird", "drone"], var_name="Class", value_name="Images"
            )
            split_chart = (
                alt.Chart(line_profile)
                .mark_line(point=True, strokeWidth=3)
                .encode(
                    x=alt.X("Split:N", sort=list(split_labels), axis=alt.Axis(labelAngle=0), title="Split"),
                    y=alt.Y("Images:Q", scale=alt.Scale(zero=True), title="Image files"),
                    color=alt.Color(
                        "Class:N",
                        scale=alt.Scale(domain=["Bird", "drone"], range=["#4e8c69", "#d3a04f"]),
                        legend=alt.Legend(title=None, orient="bottom"),
                    ),
                    tooltip=[
                        alt.Tooltip("Split:N", title="Split"),
                        alt.Tooltip("Class:N", title="Class"),
                        alt.Tooltip("Images:Q", title="Images", format=","),
                    ],
                )
                .properties(height=270)
            )
            st.altair_chart(
                split_chart,
                width="stretch",
                alt=f"Line chart of Bird and drone image counts across classifier splits from {pie_source}.",
            )
            st.caption(f"{int(profile['Bird'].sum() + profile['drone'].sum()):,} images across three splits.")


def _render_dataset_overview(state: dict) -> None:
    detection = state["detection"]
    classification = state["classification"]
    _render_dataset_charts(detection, classification)
    if st.button("Refresh project scan", type="secondary", icon=":material/refresh:"):
        scan_detection_dataset.clear()
        load_project_state.clear()
        st.rerun()

    with st.expander("Project purpose and field applications", expanded=False):
        st.markdown(
            "The capstone analyzes aerial images of birds and drones with YOLOv8 object detection and a separate whole-image classification workflow. These are proposed application areas from the project brief, not measured operational outcomes."
        )
        use_cases = (
            ("01", "Wildlife protection", "Review bird activity near wind farms and airports."),
            ("02", "Airspace security", "Identify drones in restricted airspace for timely review."),
            ("03", "Bird-strike prevention", "Monitor bird activity around runway zones."),
            ("04", "Environmental research", "Track bird populations from aerial footage."),
        )
        for start in (0, 2):
            use_case_columns = st.columns(2, gap="medium")
            for column, (number, title, description) in zip(use_case_columns, use_cases[start : start + 2]):
                with column:
                    st.markdown(
                        f'<div class="workflow-step"><div class="workflow-number">FIELD APPLICATION {number}</div><div class="workflow-title">{html.escape(title)}</div><div class="workflow-copy">{html.escape(description)}</div></div>',
                        unsafe_allow_html=True,
                    )

    data_column, health_column = st.columns([1.35, 1], gap="large")
    with data_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">OBJECT DETECTION DATASET</div><div class="panel-title">Birds &amp; drones · YOLO format</div>', unsafe_allow_html=True)
            st.markdown(
                '<p class="panel-copy">Roboflow Universe dataset · version 1 · <a href="https://universe.roboflow.com/new-workspace-x00wt/drones-and-birds-0muie/dataset/1" target="_blank" rel="noopener noreferrer">CC BY 4.0 source</a></p>',
                unsafe_allow_html=True,
            )
            st.caption(f"{detection.get('display_source', 'Dataset source unavailable.')} The project brief lists historical split sizes.")
            split_columns = st.columns(3, gap="small")
            for column, name in zip(split_columns, ("Train", "Validation", "Test")):
                row = detection["splits"][name]
                with column:
                    st.markdown(
                        f'<div class="split-card"><div class="split-label">{name}</div><div class="split-value">{row["images"]:,}</div><div class="split-note">images · {row["labels"]:,} label files</div></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown("<div style='height:.45rem'></div>", unsafe_allow_html=True)
            total_boxes = sum(detection["total_objects"].values())
            st.metric("Bounding box annotations", f"{total_boxes:,}", help="Counts class IDs 0 and 1 from YOLO text labels.")
            if total_boxes:
                for class_name, count in detection["total_objects"].items():
                    st.progress(count / total_boxes, text=f"{class_name} · {count:,} boxes · {count / total_boxes:.0%}")
            if detection["total_unpaired"]:
                st.warning(
                    f"{detection['total_unpaired']:,} training image(s) have no matching label file. Review those files before training a detector.",
                    icon="⚠️",
                )
            if detection["invalid_rows"]:
                st.warning(f"{detection['invalid_rows']:,} annotation row(s) do not match the expected normalized YOLO format.")
            if detection["total_orphan_labels"]:
                st.warning(f"{detection['total_orphan_labels']:,} label file(s) do not have a matching image.")
            if detection["total_images"] == 0:
                st.info("No YOLO image splits were found at the project root.")

    with health_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">MODEL &amp; CONFIG HEALTH</div><div class="panel-title">Workspace readiness</div>', unsafe_allow_html=True)
            _render_status_line("Classification folders", "Ready" if classification["ready"] else "Not found", "good" if classification["ready"] else "wait")
            _render_status_line("Classifier checkpoints", f"{len(state['checkpoints'])} available" if state["checkpoints"] else "None trained", "good" if state["checkpoints"] else "wait")
            _render_status_line("YOLO detector weights", "Available" if state["detector_available"] else "Not trained", "good" if state["detector_available"] else "neutral")
            config_ready = detection["config_paths_valid"]
            if config_ready is None:
                _render_status_line("YOLO data.yaml paths", "Not hosted", "neutral")
            else:
                _render_status_line("YOLO data.yaml paths", "Valid" if config_ready else "Needs attention", "good" if config_ready else "wait")
            evaluation_labels = []
            if state["evaluations"]:
                evaluation_labels.append(f"{len(state['evaluations'])} classifier")
            if state.get("detection_evaluation"):
                evaluation_labels.append("1 detector")
            evaluation_summary = " / ".join(evaluation_labels) if evaluation_labels else "None yet"
            _render_status_line("Evaluation reports", evaluation_summary, "good" if evaluation_labels else "neutral")
            if config_ready is False and detection["config_exists"]:
                st.caption("The current YAML points to folders that do not resolve from its location. Regenerate it after reviewing the unpaired images.")
            if config_ready is False and not detection["config_exists"]:
                st.caption("No data.yaml was found. The project includes a helper to build one from supported split layouts.")

    st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">CLASSIFICATION WORKFLOW</div><div class="panel-title">Train a bird/drone classifier</div>', unsafe_allow_html=True)
            if classification["ready"]:
                st.markdown('<p class="panel-copy">The expected train, validation and test class folders are present. Start a baseline run with:</p>', unsafe_allow_html=True)
                st.code("python -m aerial_ai.train --data-dir datasets/classification_dataset --model custom_cnn", language="powershell")
            else:
                st.markdown('<p class="panel-copy">The folder currently contains the object-detection export, not the class-folder dataset used by the classifier trainer. Add bird/drone folders at this path:</p>', unsafe_allow_html=True)
                st.code("datasets/classification_dataset/{train,valid,test}/{bird,drone}", language="text")
                st.caption("After adding those images, train a baseline model with:")
                st.code("python -m aerial_ai.train --data-dir datasets/classification_dataset --model custom_cnn", language="powershell")
                st.caption("Supported training choices: Custom CNN, ResNet-50, EfficientNet-B0 and MobileNetV3-Small.")

            notebook_path = PROJECT_ROOT / "output" / "jupyter-notebook" / "bird_drone_model_comparison.ipynb"
            if notebook_path.is_file():
                st.download_button(
                    "Download the four-model notebook",
                    data=notebook_path.read_bytes(),
                    file_name=notebook_path.name,
                    mime="application/x-ipynb+json",
                    width="stretch",
                    help="The notebook trains the four classifiers and writes the measured reports shown in this overview.",
                )
                st.caption("Open it from the project root in JupyterLab or VS Code. After evaluation, use Refresh project scan to load the new metrics and charts.")

    with right:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">DETECTION WORKFLOW</div><div class="panel-title">Use or retrain YOLOv8</div>', unsafe_allow_html=True)
            st.markdown('<p class="panel-copy">The bundled detector is ready for image uploads. To retrain it, review unlabeled images and rebuild the dataset paths first.</p>', unsafe_allow_html=True)
            st.code("python prepare_yolo.py --data-dir . --class-names Bird drone", language="powershell")
            st.caption("Then train with: python train_yolo.py --data data.yaml --epochs 50. Retraining uses Ultralytics and may take a while.")

    if state["evaluations"]:
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">MEASURED RESULTS</div><div class="panel-title">Compare classifier metrics</div>', unsafe_allow_html=True)
            st.caption("Macro averages weight bird and drone equally. Use validation macro F1 for model selection and the test scores as held-out evidence.")

            comparison_rows = []
            runtime_rows = []
            per_class_rows = []
            for report in state["evaluations"]:
                raw_model_name = report.get("model_name", report.get("_model_dir", "model"))
                model_name = MODEL_LABELS.get(raw_model_name, raw_model_name)
                validation_f1 = report.get("_best_validation_macro_f1")
                test_f1 = report.get("macro_f1")
                comparison_rows.append(
                    {
                        "Model": model_name,
                        "Macro precision": report.get("macro_precision"),
                        "Macro recall": report.get("macro_recall"),
                        "Macro F1": report.get("macro_f1"),
                        "Accuracy": report.get("accuracy"),
                        "Validation macro F1": report.get("_best_validation_macro_f1"),
                        "Test images": report.get("samples"),
                    }
                )
                runtime_rows.append(
                    {
                        "Model": model_name,
                        "Training time (s)": report.get("_training_seconds"),
                        "Test inference time (s)": report.get("inference_seconds"),
                        "Validation-test F1 gap": (
                            abs(float(validation_f1) - float(test_f1))
                            if isinstance(validation_f1, (int, float))
                            and isinstance(test_f1, (int, float))
                            else None
                        ),
                    }
                )
                for class_name, scores in report.get("per_class", {}).items():
                    per_class_rows.append(
                        {
                            "Model": model_name,
                            "Class": class_name.title(),
                            "Precision": scores.get("precision"),
                            "Recall": scores.get("recall"),
                            "F1-score": scores.get("f1_score"),
                            "Support": scores.get("support"),
                        }
                    )

            comparison = pd.DataFrame(comparison_rows).sort_values(
                "Validation macro F1", ascending=False, na_position="last"
            )
            runtime = pd.DataFrame(runtime_rows).set_index("Model").reindex(comparison["Model"]).reset_index()
            st.dataframe(
                comparison,
                hide_index=True,
                width="stretch",
                alt="Classifier comparison with validation macro F1 and held-out test metrics.",
                column_config={
                    "Macro precision": st.column_config.NumberColumn(format="%.3f"),
                    "Macro recall": st.column_config.NumberColumn(format="%.3f"),
                    "Macro F1": st.column_config.NumberColumn(format="%.3f"),
                    "Accuracy": st.column_config.NumberColumn(format="%.3f"),
                    "Validation macro F1": st.column_config.NumberColumn(format="%.3f"),
                    "Test images": st.column_config.NumberColumn(format="%d"),
                },
            )
            metric_columns = ["Macro precision", "Macro recall", "Macro F1"]
            chart_data = comparison.set_index("Model")[metric_columns]
            chart_columns = st.columns(2, gap="large")
            with chart_columns[0]:
                st.markdown('<div class="panel-kicker">HELD-OUT TEST SCORES</div><div class="panel-title">Metric comparison</div>', unsafe_allow_html=True)
                st.bar_chart(
                    chart_data,
                    height=300,
                    alt="Macro Precision, Recall, and F1 for each model on held-out test images.",
                )
            with chart_columns[1]:
                st.markdown('<div class="panel-kicker">MODEL PROFILE</div><div class="panel-title">Scores by validation rank</div>', unsafe_allow_html=True)
                st.caption("Models are ordered by validation macro F1. The connected points compare models; they do not represent training epochs.")
                st.line_chart(
                    chart_data,
                    height=300,
                    alt="Line chart comparing held-out macro Precision, Recall, and F1 across models ranked by validation macro F1.",
                )

            histories = state.get("training_histories", {})
            if histories:
                history_names = [name for name in MODEL_LABELS if name in histories]
                history_names.extend(name for name in histories if name not in history_names)
                with st.container(border=True):
                    st.markdown('<div class="panel-kicker">TRAINING JOURNEY</div><div class="panel-title">Follow learning across epochs</div>', unsafe_allow_html=True)
                    selected_history = st.segmented_control(
                        "Training run",
                        options=history_names,
                        format_func=lambda name: MODEL_LABELS.get(name, name),
                        key="training_history_model",
                    )
                    if selected_history is None and history_names:
                        selected_history = history_names[0]
                    history_frame = pd.DataFrame(histories[selected_history]).sort_values("epoch")
                    loss_columns = [name for name in ("train_loss", "valid_loss") if name in history_frame]
                    f1_columns = [name for name in ("valid_macro_f1",) if name in history_frame]
                    curve_columns = st.columns(2, gap="large")
                    with curve_columns[0]:
                        st.caption("Training and validation loss")
                        if loss_columns:
                            st.line_chart(
                                history_frame.set_index("epoch")[loss_columns].rename(
                                    columns={"train_loss": "Training loss", "valid_loss": "Validation loss"}
                                ),
                                height=250,
                                alt="Training and validation loss across epochs for the selected classifier.",
                            )
                    with curve_columns[1]:
                        st.caption("Validation macro F1")
                        if f1_columns:
                            st.line_chart(
                                history_frame.set_index("epoch")[f1_columns].rename(
                                    columns={"valid_macro_f1": "Validation macro F1"}
                                ),
                                height=250,
                                alt="Validation macro F1 across training epochs for the selected classifier.",
                            )
            with st.expander("Runtime and generalization details", expanded=False):
                st.caption("Runtime measurements depend on device, batch size, and the current machine. The F1 gap is the absolute difference between validation and held-out test macro F1.")
                st.dataframe(
                    runtime,
                    hide_index=True,
                    width="stretch",
                    alt="Training time, inference time, and validation-to-test F1 gap by classifier.",
                    column_config={
                        "Training time (s)": st.column_config.NumberColumn(format="%.1f"),
                        "Test inference time (s)": st.column_config.NumberColumn(format="%.2f"),
                        "Validation-test F1 gap": st.column_config.NumberColumn(format="%.3f"),
                    },
                )
            st.download_button(
                "Download model metrics CSV",
                data=comparison.to_csv(index=False).encode("utf-8"),
                file_name="model_comparison.csv",
                mime="text/csv",
                key="download_model_comparison",
            )
            if per_class_rows:
                with st.expander("Per-class Precision, Recall, and F1", expanded=False):
                    per_class = pd.DataFrame(per_class_rows).sort_values(["Class", "Model"])
                    st.dataframe(
                        per_class,
                        hide_index=True,
                        width="stretch",
                        alt="Precision, Recall, F1, and support for each bird and drone class by model.",
                        column_config={
                            "Precision": st.column_config.NumberColumn(format="%.3f"),
                            "Recall": st.column_config.NumberColumn(format="%.3f"),
                            "F1-score": st.column_config.NumberColumn(format="%.3f"),
                            "Support": st.column_config.NumberColumn(format="%d"),
                        },
                    )
    else:
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">MODEL COMPARISON</div><div class="panel-title">Precision, Recall, and F1 will appear here</div>', unsafe_allow_html=True)
            st.markdown('<p class="panel-copy">Add the classification folders, download the notebook from the workflow card above, then train and evaluate the four project classifiers. The measured reports will appear here after a project scan refresh.</p>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="AeroScope · Aerial Image Intelligence",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    state = load_project_state(str(PROJECT_ROOT))
    _render_brand(state)

    overview_tab, image_tab = st.tabs(["Project overview", "Image desk"])
    with overview_tab:
        _render_dataset_overview(state)
    with image_tab:
        _render_hero(state)
        _render_image_desk(state)

    st.markdown(
        '<div class="footnote">AeroScope · The bundled YOLO model detects bird/drone objects. Whole-image classification and its Precision, Recall, and F1 scores need the separate class-folder dataset and trained checkpoints.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
