"""
YouTube Video Performance Analysis
===================================
Analyzed 4 YouTube videos (2 high-performing, 2 low-performing) in the
AI coding tools niche to identify signals that differentiate performance.

Signals extracted:
1. Scene Change Frequency (visual dynamism)
2. Motion Intensity (average frame-to-frame pixel change)
3. Audio Loudness Variance (energy variation)
4. Silence / Dead-Air Ratio (% of quiet segments)
5. Audio Energy Tempo (pace of loudness changes)
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import cv2
import librosa
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import subprocess
from pathlib import Path

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

VIDEOS = {
    "Video A (High)": {
        "file": "videos/Claude Code Debacle： OpenCode, AI Coding.mp4",
        "url": "https://www.youtube.com/watch?v=LOjwfOf39mg",
        "label": "High",
        "views": 89000,
        "likes": 1800,
        "comments": 112,
        "published": "2026-01-19",
        "title": "Claude Code Debacle: OpenCode, AI Coding"
    },
    "Video B (High)": {
        "file": "videos/Claude Code is all you need in 2026.mp4",
        "url": "https://www.youtube.com/watch?v=0hdFJA-ho3c",
        "label": "High",
        "views": 74000,
        "likes": 1800,
        "comments": 189,
        "published": "2026-01-14",
        "title": "Claude Code is all you need in 2026"
    },
    "Video C (Low)": {
        "file": "videos/The easiest Claude Code workflow you'll ever see....mp4",
        "url": "https://www.youtube.com/watch?v=wc2ErOtTWyQ",
        "label": "Low",
        "views": 3500,
        "likes": 97,
        "comments": 23,
        "published": "2026-01-20",
        "title": "The easiest Claude Code workflow you'll ever see..."
    },
    "Video D (Low)": {
        "file": "videos/Cursor vs. Claude Code vs. Gemini CLI vs. Antigravity： The ULTIMATE CODING BRAWL!.mp4",
        "url": "https://www.youtube.com/watch?v=LU0LwOOvbnI",
        "label": "Low",
        "views": 1000,
        "likes": 20,
        "comments": 6,
        "published": "2026-01-13",
        "title": "Cursor vs. Claude Code vs. Gemini CLI vs. Antigravity"
    }
}

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HELPER: Extract audio from video using ffmpeg
# ============================================================

def extract_audio(video_path, audio_path):
    """Extract audio track from video file as WAV."""
    if os.path.exists(audio_path):
        print(f"  Audio already extracted: {audio_path}")
        return True
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1",
        audio_path, "-y", "-loglevel", "error"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR extracting audio: {result.stderr}")
        return False
    return True


# ============================================================
# SIGNAL 1: Scene Change Frequency
# ============================================================

def compute_scene_changes(video_path, threshold=30.0, sample_fps=2):
    """
    Detect scene changes by measuring frame-to-frame histogram differences.
    A high scene-change rate indicates more visual dynamism (cuts, transitions,
    new visuals) which correlates with viewer retention.

    Args:
        threshold: histogram difference threshold to count as a scene change
        sample_fps: frames per second to sample (reduces processing time)
    Returns:
        scene_changes_per_minute (float)
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0
    duration_min = duration_sec / 60.0

    frame_interval = max(1, int(fps / sample_fps))
    prev_hist = None
    scene_changes = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if diff > 0.3:  # Bhattacharyya distance threshold
                    scene_changes += 1
            prev_hist = hist
        frame_idx += 1

    cap.release()
    scene_changes_per_min = scene_changes / duration_min if duration_min > 0 else 0
    return scene_changes_per_min, scene_changes, duration_sec


# ============================================================
# SIGNAL 2: Motion Intensity
# ============================================================

def compute_motion_intensity(video_path, sample_fps=2):
    """
    Measure average frame-to-frame pixel change (motion).
    Higher motion indicates more dynamic visuals — zooms, camera movement,
    on-screen action, transitions — keeping viewer attention.

    Returns:
        mean_motion (float): average absolute pixel difference between frames
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(fps / sample_fps))

    prev_gray = None
    diffs = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (320, 180))  # Resize for speed
            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, small)
                diffs.append(np.mean(diff))
            prev_gray = small
        frame_idx += 1

    cap.release()
    return float(np.mean(diffs)) if diffs else 0.0, diffs


# ============================================================
# SIGNAL 3: Audio Loudness Variance
# ============================================================

def compute_loudness_variance(audio_path):
    """
    Measure the variance of RMS loudness over time.
    High variance = dynamic audio (voice modulation, effects, music changes).
    Low variance = monotone delivery, which can lose viewer interest.

    Returns:
        loudness_std (float): standard deviation of RMS energy
    """
    y, sr = librosa.load(audio_path, sr=22050)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    return float(np.std(rms)), rms


# ============================================================
# SIGNAL 4: Silence / Dead-Air Ratio
# ============================================================

def compute_silence_ratio(audio_path, silence_threshold_db=-40):
    """
    Calculate the percentage of the audio that is effectively silent.
    Too much dead air = boring. Top creators fill pauses with music,
    effects, or keep talking with minimal gaps.

    Returns:
        silence_ratio (float): 0-1, fraction of frames below threshold
    """
    y, sr = librosa.load(audio_path, sr=22050)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)
    silent_frames = np.sum(rms_db < silence_threshold_db)
    total_frames = len(rms_db)
    silence_ratio = silent_frames / total_frames if total_frames > 0 else 0
    return float(silence_ratio), rms_db


# ============================================================
# SIGNAL 5: Audio Energy Tempo (pace of changes)
# ============================================================

def compute_audio_energy_tempo(audio_path):
    """
    Measure how frequently the audio energy changes direction (peaks).
    More peaks = faster-paced delivery, more variation in speech/effects.
    This is a proxy for 'pacing' — how often the audio dynamics shift.

    Returns:
        peaks_per_minute (float)
    """
    y, sr = librosa.load(audio_path, sr=22050)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]

    # Smooth RMS to avoid micro-fluctuations
    from scipy.ndimage import uniform_filter1d
    smoothed = uniform_filter1d(rms, size=20)

    # Count zero-crossings of the derivative (direction changes)
    diff = np.diff(smoothed)
    sign_changes = np.sum(np.diff(np.sign(diff)) != 0)

    duration_sec = len(y) / sr
    duration_min = duration_sec / 60.0
    peaks_per_min = sign_changes / duration_min if duration_min > 0 else 0
    return float(peaks_per_min), smoothed


# ============================================================
# MAIN ANALYSIS
# ============================================================

def analyze_all_videos():
    print("=" * 60)
    print("YouTube Video Performance Analysis")
    print("Niche: AI Coding Tools (Claude Code, Cursor, etc.)")
    print("=" * 60)

    os.makedirs("audio", exist_ok=True)
    results = []

    for name, info in VIDEOS.items():
        print(f"\n{'─' * 50}")
        print(f"Processing: {name}")
        print(f"  Title: {info['title']}")
        print(f"  Views: {info['views']:,} | Likes: {info['likes']:,} | Comments: {info['comments']}")

        video_path = info["file"]
        if not os.path.exists(video_path):
            print(f"  WARNING: Video file not found: {video_path}")
            print(f"  Skipping this video.")
            continue

        # Extract audio
        audio_path = f"audio/{name.replace(' ', '_').replace('(', '').replace(')', '')}.wav"
        if not extract_audio(video_path, audio_path):
            print(f"  Skipping audio analysis for {name}")
            continue

        # Compute signals
        print("  Computing scene changes...")
        scene_per_min, scene_total, duration = compute_scene_changes(video_path)

        print("  Computing motion intensity...")
        motion_mean, motion_series = compute_motion_intensity(video_path)

        print("  Computing loudness variance...")
        loudness_std, rms_series = compute_loudness_variance(audio_path)

        print("  Computing silence ratio...")
        silence_ratio, rms_db = compute_silence_ratio(audio_path)

        print("  Computing audio energy tempo...")
        energy_tempo, energy_smooth = compute_audio_energy_tempo(audio_path)

        row = {
            "Video": name,
            "Label": info["label"],
            "Views": info["views"],
            "Likes": info["likes"],
            "Comments": info["comments"],
            "Duration (s)": round(duration, 1),
            "Scene Changes/min": round(scene_per_min, 2),
            "Motion Intensity": round(motion_mean, 2),
            "Loudness Std": round(loudness_std, 5),
            "Silence Ratio": round(silence_ratio, 3),
            "Energy Tempo (peaks/min)": round(energy_tempo, 1),
        }
        results.append(row)
        print(f"  Done — Duration: {duration:.0f}s, Scenes/min: {scene_per_min:.1f}")

    return pd.DataFrame(results)


# ============================================================
# VISUALIZATION
# ============================================================

def create_visualizations(df):
    """Create comparison charts for high vs low performing videos."""
    print("\n\nGenerating visualizations...")

    signals = [
        ("Scene Changes/min", "Scene Changes per Minute", "Higher = more visual dynamism"),
        ("Motion Intensity", "Motion Intensity (avg pixel diff)", "Higher = more on-screen movement"),
        ("Loudness Std", "Audio Loudness Variance (RMS Std)", "Higher = more dynamic audio"),
        ("Silence Ratio", "Silence / Dead-Air Ratio", "Lower is generally better"),
        ("Energy Tempo (peaks/min)", "Audio Energy Tempo (peaks/min)", "Higher = faster-paced audio"),
    ]

    colors = {"High": "#2ecc71", "Low": "#e74c3c"}

    # --- Figure 1: Bar chart comparison ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Signal Comparison: High vs Low Performing Videos\n(AI Coding Tools Niche)",
                 fontsize=14, fontweight='bold', y=1.02)

    for idx, (col, title, subtitle) in enumerate(signals):
        ax = axes[idx // 3][idx % 3]
        bars = ax.bar(
            df["Video"].str.replace(r" \(.*\)", "", regex=True),
            df[col],
            color=[colors[l] for l in df["Label"]],
            edgecolor='white', linewidth=0.5
        )
        ax.set_title(f"{title}\n({subtitle})", fontsize=10)
        ax.set_ylabel(col)
        ax.tick_params(axis='x', rotation=30, labelsize=8)
        # Add value labels on bars
        for bar, val in zip(bars, df[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{val:.3f}' if val < 1 else f'{val:.1f}',
                    ha='center', va='bottom', fontsize=8)

    # Remove empty subplot
    axes[1][2].axis('off')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2ecc71', label='High Performing'),
                       Patch(facecolor='#e74c3c', label='Low Performing')]
    axes[1][2].legend(handles=legend_elements, loc='center', fontsize=12)

    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/signal_comparison.png", dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/signal_comparison.png")

    # --- Figure 2: Grouped summary (High avg vs Low avg) ---
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    signal_cols = [s[0] for s in signals]
    high_avg = df[df["Label"] == "High"][signal_cols].mean()
    low_avg = df[df["Label"] == "Low"][signal_cols].mean()

    # Normalize for radar-style bar comparison
    max_vals = df[signal_cols].max()
    high_norm = (high_avg / max_vals * 100).values
    low_norm = (low_avg / max_vals * 100).values

    x = np.arange(len(signal_cols))
    width = 0.35

    bars1 = ax2.bar(x - width/2, high_norm, width, label='High Performers (avg)',
                    color='#2ecc71', edgecolor='white')
    bars2 = ax2.bar(x + width/2, low_norm, width, label='Low Performers (avg)',
                    color='#e74c3c', edgecolor='white')

    ax2.set_ylabel("Normalized Score (% of max)")
    ax2.set_title("High vs Low Performers — Normalized Signal Comparison", fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in signals], rotation=20, ha='right', fontsize=9)
    ax2.legend()
    ax2.set_ylim(0, 120)

    # Add value labels
    for bar in bars1:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{bar.get_height():.0f}%', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{bar.get_height():.0f}%', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    fig2.savefig(f"{OUTPUT_DIR}/high_vs_low_summary.png", dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/high_vs_low_summary.png")

    # --- Figure 3: Engagement metrics context ---
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    metrics = ["Views", "Likes", "Comments"]
    for _, row in df.iterrows():
        color = colors[row["Label"]]
        ax3.scatter(row["Views"], row["Likes"], s=row["Comments"]*5 + 50,
                    c=color, alpha=0.7, edgecolors='black', linewidth=0.5)
        ax3.annotate(row["Video"].split("(")[0].strip(),
                     (row["Views"], row["Likes"]),
                     textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax3.set_xlabel("Views")
    ax3.set_ylabel("Likes")
    ax3.set_title("Engagement Overview (bubble size = comment count)", fontweight='bold')
    legend_elements = [Patch(facecolor='#2ecc71', label='High'),
                       Patch(facecolor='#e74c3c', label='Low')]
    ax3.legend(handles=legend_elements)
    plt.tight_layout()
    fig3.savefig(f"{OUTPUT_DIR}/engagement_overview.png", dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/engagement_overview.png")

    plt.close('all')


# ============================================================
# SIMPLE SCORING MODEL
# ============================================================

def build_simple_scorer(df):
    """
    Build a simple scoring system based on extracted signals.
    Weights are derived from observed differences between high/low groups.
    """
    print("\n\nBuilding simple scoring model...")

    signal_cols = ["Scene Changes/min", "Motion Intensity", "Loudness Std",
                   "Silence Ratio", "Energy Tempo (peaks/min)"]

    # Normalize each signal to 0-100
    scores_df = df[["Video", "Label"]].copy()
    for col in signal_cols:
        min_val = df[col].min()
        max_val = df[col].max()
        if col == "Silence Ratio":
            # Invert: lower silence is better
            scores_df[col + " Score"] = ((max_val - df[col]) / (max_val - min_val) * 100) if max_val != min_val else 50
        else:
            scores_df[col + " Score"] = ((df[col] - min_val) / (max_val - min_val) * 100) if max_val != min_val else 50

    # Weighted composite score
    weights = {
        "Scene Changes/min Score": 0.25,
        "Motion Intensity Score": 0.20,
        "Loudness Std Score": 0.20,
        "Silence Ratio Score": 0.15,
        "Energy Tempo (peaks/min) Score": 0.20,
    }

    scores_df["Composite Score"] = sum(
        scores_df[col] * w for col, w in weights.items()
    )

    scores_df = scores_df.round(1)
    print("\nPerformance Scores:")
    print(scores_df[["Video", "Label", "Composite Score"]].to_string(index=False))

    scores_df.to_csv(f"{OUTPUT_DIR}/scores.csv", index=False)
    print(f"\n  Saved: {OUTPUT_DIR}/scores.csv")

    return scores_df


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    # Step 1: Analyze all videos
    df = analyze_all_videos()

    if df.empty:
        print("\nERROR: No videos could be analyzed. Check file paths.")
        sys.exit(1)

    # Save raw results
    df.to_csv(f"{OUTPUT_DIR}/signal_data.csv", index=False)
    print(f"\n  Saved raw data: {OUTPUT_DIR}/signal_data.csv")

    # Print summary table
    print("\n\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(df.to_string(index=False))

    # Step 2: Visualizations
    create_visualizations(df)

    # Step 3: Simple scoring model (Bonus)
    scores = build_simple_scorer(df)

    # Step 4: Print group averages
    print("\n\n" + "=" * 60)
    print("GROUP AVERAGES")
    print("=" * 60)
    signal_cols = ["Scene Changes/min", "Motion Intensity", "Loudness Std",
                   "Silence Ratio", "Energy Tempo (peaks/min)"]
    grouped = df.groupby("Label")[signal_cols].mean()
    print(grouped.to_string())

    print("\n\n✅ Analysis complete! Check the 'output/' folder for results.")
    print("   - signal_data.csv: raw extracted signals")
    print("   - signal_comparison.png: per-video bar charts")
    print("   - high_vs_low_summary.png: normalized group comparison")
    print("   - engagement_overview.png: views/likes/comments scatter")
    print("   - scores.csv: composite performance scores")