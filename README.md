# YouTube Video Performance Analysis

## Overview

This project analyzes 4 YouTube videos (2 high-performing, 2 low-performing) from the **AI coding tools** niche to identify signals that differentiate successful content from underperforming content.

## Video Selection

| Video | Title | Views | Likes | Comments | Label |
|-------|-------|-------|-------|----------|-------|
| A | Claude Code Debacle: OpenCode, AI Coding | 89,000 | 1,800 | 112 | **High** |
| B | Claude Code is all you need in 2026 | 74,000 | 1,800 | 189 | **High** |
| C | The easiest Claude Code workflow you'll ever see... | 3,500 | 97 | 23 | **Low** |
| D | Cursor vs. Claude Code vs. Gemini CLI vs. Antigravity | 1,000 | 20 | 6 | **Low** |

**Why these classifications?**
- **High performers**: 74K–89K views, ~1,800 likes each, 100+ comments — strong engagement for the niche
- **Low performers**: 1K–3.5K views, 20–97 likes, 6–23 comments — significantly lower reach and engagement
- All published within the same week (Jan 13–20, 2026), same niche, eliminating timing and topic bias

## Signals Extracted

| # | Signal | Why It Matters |
|---|--------|---------------|
| 1 | **Scene Change Frequency** | More visual cuts = higher dynamism, keeps viewer attention |
| 2 | **Motion Intensity** | On-screen movement (zooms, transitions, demos) correlates with retention |
| 3 | **Audio Loudness Variance** | Dynamic voice modulation and audio effects keep ears engaged |
| 4 | **Silence / Dead-Air Ratio** | Excessive silence loses viewers; top creators minimize dead air |
| 5 | **Audio Energy Tempo** | How often audio energy shifts — a proxy for pacing and delivery speed |

## How to Run

### Prerequisites
- Python 3.9+
- ffmpeg installed and in PATH

### Setup

```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate it
# Windows:
.\.venv\Scripts\Activate
# Mac/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Download Videos

```bash
yt-dlp -f mp4 -o "videos/%(title)s.%(ext)s" https://www.youtube.com/watch?v=LOjwfOf39mg
yt-dlp -f mp4 -o "videos/%(title)s.%(ext)s" https://www.youtube.com/watch?v=0hdFJA-ho3c
yt-dlp -f mp4 -o "videos/%(title)s.%(ext)s" https://www.youtube.com/watch?v=wc2ErOtTWyQ
yt-dlp -f mp4 -o "videos/%(title)s.%(ext)s" https://www.youtube.com/watch?v=LU0LwOOvbnI
```

### Run Analysis

```bash
python analysis.py
```

Results will be saved to the `output/` folder.

### Output Files

| File | Description |
|------|-------------|
| `output/signal_data.csv` | Raw extracted signal values for all 4 videos |
| `output/signal_comparison.png` | Per-video bar charts for each signal |
| `output/high_vs_low_summary.png` | Normalized high vs low group comparison |
| `output/engagement_overview.png` | Views/likes/comments scatter plot |
| `output/scores.csv` | Composite performance scores (bonus) |

## Key Assumptions

1. **Niche consistency**: All 4 videos cover AI coding tools (Claude Code, Cursor, etc.), published within the same week, reducing confounding variables.
2. **Performance proxy**: Views, likes, and comments are used as performance indicators. We acknowledge that YouTube's algorithm, channel size, and thumbnail/title quality also play major roles.
3. **Sampling**: Video frames are sampled at 2 FPS to reduce processing time. This is sufficient for detecting scene changes and motion at the macro level.
4. **Silence threshold**: Audio below -40 dB (relative to peak) is classified as silence. This threshold works well for speech-heavy content.
5. **Low resolution**: Videos were downloaded as pre-merged MP4 (360p) for faster download. Visual signals still hold at this resolution.

## Limitations

- **Small sample size**: Only 4 videos — results are indicative, not statistically significant.
- **No causal claims**: Correlation between signals and performance doesn't prove causation. Titles, thumbnails, channel authority, and algorithm timing are major factors not measured here.
- **Audio quality**: Low-resolution downloads may slightly affect audio fidelity, though librosa handles this well.
- **No transcript analysis**: We don't analyze what's being said — only how it sounds. Topic relevance, keywords, and narrative structure are unaccounted for.
- **Channel size bias**: High-performing videos may come from larger channels, inflating view counts regardless of content quality.

## Project Structure

```
assessment/
├── analysis.py           # Main analysis script
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── insights.md           # 1-page insight summary
├── videos/               # Downloaded video files
├── audio/                # Extracted audio (auto-generated)
└── output/               # Charts, CSVs, scores (auto-generated)
```
