# Immich Content Scanner

GPU-accelerated sensitive content detection for [Immich](https://immich.app/) photo libraries. Uses multiple local AI models for high-accuracy scanning — all processing runs locally, no data is sent externally.

## How It Works

Images and videos from your Immich library are downloaded locally, scanned by multiple AI models, and flagged content is automatically organized into a dedicated album for review.

### Detection Models

| Model | Role |
|-------|------|
| **Marqo/nsfw-image-detection-384** | Fast ViT-tiny NSFW classifier (98.56% accuracy, 20x smaller) |
| **NudeNet** | Body part detection with per-class confidence thresholds |
| **ShieldGemma 2** (4B) | Google's purpose-built image safety classifier |

Consensus voting across models reduces false positives.

## Two Scanner Variants

### `immich_content_scanner.py` (Recommended)

Optimized for large libraries with batch processing and parallel downloads.

| Mode | Description |
|------|-------------|
| Default | Marqo + NudeNet on all images — balanced speed/accuracy |
| `--fast` | Two-pass: Marqo filters first, NudeNet only on candidates |
| `--deep` | All 3 models (Marqo + NudeNet + ShieldGemma 2) — most thorough |

```bash
# Default mode
python immich_content_scanner.py --api-key YOUR_KEY

# Fast mode for large libraries
python immich_content_scanner.py --api-key YOUR_KEY --fast

# Deep scan with all 3 models
python immich_content_scanner.py --api-key YOUR_KEY --deep

# Dry run (preview without making changes)
python immich_content_scanner.py --api-key YOUR_KEY --dry-run
```

### `immich_content_organizer.py`

Per-image scanning with configurable consensus modes and individual model toggles.

```bash
# Default weighted consensus
python immich_content_organizer.py --api-key YOUR_KEY

# Require all models to agree (fewer false positives)
python immich_content_organizer.py --api-key YOUR_KEY --consensus all

# Use thumbnails for faster scanning
python immich_content_organizer.py --api-key YOUR_KEY --use-thumbnails
```

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (CPU fallback available but slow)
- Running Immich instance with API access

## Installation

```bash
git clone https://github.com/pwnmeow/immich-content-scanner.git
cd immich-content-scanner

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

1. Get your Immich API key from **Immich > User Settings > API Keys**
2. Run a scan:

```bash
python immich_content_scanner.py --url http://your-immich-server:2283 --api-key YOUR_API_KEY
```

Flagged content is added to a **Sensitive-Content** album in Immich for review.

### Common Options

| Flag | Description |
|------|-------------|
| `--url` | Immich server URL (default: `http://localhost:2283`) |
| `--api-key` | Immich API key (required) |
| `--album-name` | Album name for flagged content (default: `Sensitive-Content`) |
| `--skip-videos` | Skip video processing |
| `--dry-run` | Preview detections without making changes |
| `--fresh` | Ignore previous progress and rescan everything |
| `--batch-size` | Batch size for processing (default: 16) |

## Progress Tracking

Scans save progress to a JSON file so you can resume interrupted scans. Use `--fresh` to start over.

## License

MIT
