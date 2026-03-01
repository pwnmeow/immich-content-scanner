#!/usr/bin/env python3
"""
Immich Content Scanner - Multi-Model GPU-Accelerated Version
Uses multiple local AI models for high-accuracy sensitive content detection.
All processing is done locally on your GPU - no data sent externally.

Detection Layers:
1. NudeNet - Body part detection
2. CLIP - Semantic image understanding
3. Transformers Classifier - Deep learning classification

Consensus voting ensures high accuracy with minimal false positives.
"""

import requests
import os
import sys
import tempfile
import json
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum
import argparse
from concurrent.futures import ThreadPoolExecutor
import time

# Check CUDA availability
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_MEM = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU Detected: {GPU_NAME} ({GPU_MEM:.1f} GB)")
else:
    print("WARNING: No GPU detected, falling back to CPU (will be slow)")


class DetectionResult(Enum):
    SAFE = "safe"
    NSFW = "nsfw"
    UNCERTAIN = "uncertain"


@dataclass
class ModelResult:
    """Result from a single model."""
    model_name: str
    result: DetectionResult
    confidence: float
    details: dict


@dataclass
class ConsensusResult:
    """Combined result from all models."""
    is_nsfw: bool
    confidence: float
    model_results: List[ModelResult]
    consensus_method: str


class NudeNetDetector:
    """Layer 1: NudeNet for body part detection."""

    NSFW_LABELS = {
        'FEMALE_BREAST_EXPOSED': 1.0,
        'FEMALE_GENITALIA_EXPOSED': 1.0,
        'MALE_GENITALIA_EXPOSED': 1.0,
        'BUTTOCKS_EXPOSED': 0.8,
        'ANUS_EXPOSED': 1.0,
        'FEMALE_BREAST_COVERED': 0.3,
        'BELLY_EXPOSED': 0.1,
    }

    def __init__(self):
        from nudenet import NudeDetector
        print("  Loading NudeNet...")
        self.detector = NudeDetector()

    def detect(self, image_path: str) -> ModelResult:
        try:
            detections = self.detector.detect(image_path)

            max_score = 0.0
            detected_parts = []

            for det in detections:
                label = det.get('class', '')
                conf = det.get('score', 0)
                weight = self.NSFW_LABELS.get(label, 0)

                if weight > 0 and conf > 0.4:
                    weighted_score = conf * weight
                    max_score = max(max_score, weighted_score)
                    detected_parts.append({
                        'label': label,
                        'confidence': conf,
                        'weighted': weighted_score
                    })

            if max_score >= 0.6:
                result = DetectionResult.NSFW
            elif max_score >= 0.3:
                result = DetectionResult.UNCERTAIN
            else:
                result = DetectionResult.SAFE

            return ModelResult(
                model_name="NudeNet",
                result=result,
                confidence=max_score,
                details={'detections': detected_parts}
            )
        except Exception as e:
            return ModelResult("NudeNet", DetectionResult.UNCERTAIN, 0.0, {'error': str(e)})


class CLIPDetector:
    """Layer 2: CLIP for semantic understanding using OpenCLIP."""

    NSFW_PROMPTS = [
        "a photo containing nudity",
        "an explicit or sexual image",
        "a photo of a naked person",
        "pornographic content",
        "intimate or erotic photo",
    ]

    SAFE_PROMPTS = [
        "a normal family photo",
        "a landscape or nature photo",
        "a photo of people wearing clothes",
        "a professional photograph",
        "a casual everyday photo",
    ]

    def __init__(self):
        print("  Loading OpenCLIP (ViT-L-14)...")
        import open_clip

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            'ViT-L-14', pretrained='openai', device=DEVICE
        )
        self.tokenizer = open_clip.get_tokenizer('ViT-L-14')

        # Pre-encode text prompts
        nsfw_text = self.tokenizer(self.NSFW_PROMPTS).to(DEVICE)
        safe_text = self.tokenizer(self.SAFE_PROMPTS).to(DEVICE)

        with torch.no_grad():
            self.nsfw_features = self.model.encode_text(nsfw_text)
            self.safe_features = self.model.encode_text(safe_text)
            self.nsfw_features /= self.nsfw_features.norm(dim=-1, keepdim=True)
            self.safe_features /= self.safe_features.norm(dim=-1, keepdim=True)

    def detect(self, image_path: str) -> ModelResult:
        try:
            from PIL import Image

            image = self.preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                image_features = self.model.encode_image(image)
                image_features /= image_features.norm(dim=-1, keepdim=True)

                # Calculate similarities
                nsfw_sim = (image_features @ self.nsfw_features.T).mean().item()
                safe_sim = (image_features @ self.safe_features.T).mean().item()

            # Normalize to 0-1 score
            nsfw_score = (nsfw_sim - safe_sim + 1) / 2
            nsfw_score = max(0, min(1, nsfw_score))

            if nsfw_score >= 0.6:
                result = DetectionResult.NSFW
            elif nsfw_score >= 0.4:
                result = DetectionResult.UNCERTAIN
            else:
                result = DetectionResult.SAFE

            return ModelResult(
                model_name="CLIP",
                result=result,
                confidence=nsfw_score,
                details={'nsfw_similarity': nsfw_sim, 'safe_similarity': safe_sim}
            )
        except Exception as e:
            return ModelResult("CLIP", DetectionResult.UNCERTAIN, 0.0, {'error': str(e)})


class TransformersNSFWDetector:
    """Layer 3: HuggingFace Transformers content classifier."""

    def __init__(self):
        print("  Loading Transformers Classifier...")
        from transformers import pipeline

        # Use a well-known NSFW classifier
        self.classifier = pipeline(
            "image-classification",
            model="Falconsai/nsfw_image_detection",
            device=0 if DEVICE == "cuda" else -1
        )

    def detect(self, image_path: str) -> ModelResult:
        try:
            results = self.classifier(image_path)

            nsfw_score = 0.0
            for r in results:
                if r['label'].lower() == 'nsfw':
                    nsfw_score = r['score']
                    break

            if nsfw_score >= 0.7:
                result = DetectionResult.NSFW
            elif nsfw_score >= 0.4:
                result = DetectionResult.UNCERTAIN
            else:
                result = DetectionResult.SAFE

            return ModelResult(
                model_name="Transformers",
                result=result,
                confidence=nsfw_score,
                details={'raw_results': results}
            )
        except Exception as e:
            return ModelResult("Transformers", DetectionResult.UNCERTAIN, 0.0, {'error': str(e)})


class MultiModelDetector:
    """Combines multiple models with consensus voting."""

    def __init__(self, use_nudenet=True, use_clip=True, use_transformers=True):
        print("\nInitializing Multi-Model Content Detection Pipeline...")
        print(f"Device: {DEVICE}")

        self.models = []

        if use_nudenet:
            self.models.append(('nudenet', NudeNetDetector()))
        if use_clip:
            self.models.append(('clip', CLIPDetector()))
        if use_transformers:
            self.models.append(('transformers', TransformersNSFWDetector()))

        print(f"Loaded {len(self.models)} detection models\n")

    def detect(self, image_path: str, consensus_mode: str = "weighted") -> ConsensusResult:
        """
        Run all models and combine results.

        consensus_mode:
            - "any": Flag if ANY model detects sensitive content
            - "majority": Flag if MAJORITY of models detect sensitive content
            - "all": Flag only if ALL models detect sensitive content
            - "weighted": Use weighted confidence scoring
        """
        results = []

        for name, model in self.models:
            result = model.detect(image_path)
            results.append(result)

        # Calculate consensus
        nsfw_votes = sum(1 for r in results if r.result == DetectionResult.NSFW)
        uncertain_votes = sum(1 for r in results if r.result == DetectionResult.UNCERTAIN)
        total_models = len(results)

        # Weighted average confidence
        weights = {'NudeNet': 1.2, 'CLIP': 1.0, 'Transformers': 1.0}
        weighted_conf = sum(r.confidence * weights.get(r.model_name, 1.0) for r in results)
        weighted_conf /= sum(weights.get(r.model_name, 1.0) for r in results)

        if consensus_mode == "any":
            is_nsfw = nsfw_votes > 0 or (uncertain_votes > 0 and weighted_conf > 0.5)
        elif consensus_mode == "majority":
            is_nsfw = nsfw_votes > total_models / 2
        elif consensus_mode == "all":
            is_nsfw = nsfw_votes == total_models
        else:  # weighted
            # Flagged if weighted confidence > 0.5 AND at least one model flagged it
            is_nsfw = weighted_conf > 0.5 and (nsfw_votes > 0 or uncertain_votes >= 2)

        return ConsensusResult(
            is_nsfw=is_nsfw,
            confidence=weighted_conf,
            model_results=results,
            consensus_method=consensus_mode
        )


class VideoProcessor:
    """Process videos by extracting and analyzing frames."""

    def __init__(self, detector: MultiModelDetector):
        self.detector = detector
        try:
            import cv2
            self.cv2 = cv2
            self.available = True
        except ImportError:
            self.available = False
            print("Warning: opencv-python not installed, video processing disabled")

    def process(self, video_path: str, sample_frames: int = 15) -> ConsensusResult:
        if not self.available:
            return ConsensusResult(False, 0.0, [], "skipped")

        try:
            cap = self.cv2.VideoCapture(video_path)
            total_frames = int(cap.get(self.cv2.CAP_PROP_FRAME_COUNT))

            if total_frames == 0:
                return ConsensusResult(False, 0.0, [], "no_frames")

            # Sample frames evenly
            frame_indices = [int(i * total_frames / sample_frames) for i in range(sample_frames)]

            max_confidence = 0.0
            nsfw_detected = False
            all_results = []

            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                tmp_path = tmp.name

            try:
                for frame_idx in frame_indices:
                    cap.set(self.cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()

                    if not ret:
                        continue

                    self.cv2.imwrite(tmp_path, frame)
                    result = self.detector.detect(tmp_path)

                    all_results.append(result)

                    if result.is_nsfw:
                        nsfw_detected = True
                        max_confidence = max(max_confidence, result.confidence)
                        # Continue checking more frames to get best confidence

            finally:
                cap.release()
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

            # Return the highest confidence flagged result, or average if none
            if nsfw_detected:
                best_result = max(all_results, key=lambda r: r.confidence if r.is_nsfw else 0)
                return best_result
            else:
                avg_conf = sum(r.confidence for r in all_results) / len(all_results) if all_results else 0
                return ConsensusResult(False, avg_conf, [], "video_scan")

        except Exception as e:
            print(f"Video processing error: {e}")
            return ConsensusResult(False, 0.0, [], f"error: {e}")


class ImmichClient:
    """Client for Immich API interactions."""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.headers = {
            'x-api-key': api_key,
            'Accept': 'application/json'
        }

    def test_connection(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/server/ping", headers=self.headers)
            return resp.status_code == 200
        except Exception as e:
            print(f"Connection error: {e}")
            return False

    def get_all_assets(self) -> list:
        """Get all assets using search endpoint for better compatibility."""
        assets = []

        # Try the search/metadata endpoint first (works on newer Immich)
        try:
            page = 1
            while True:
                resp = requests.post(
                    f"{self.base_url}/api/search/metadata",
                    headers={**self.headers, 'Content-Type': 'application/json'},
                    json={'page': page, 'size': 1000}
                )

                if resp.status_code == 200:
                    data = resp.json()
                    items = data.get('assets', {}).get('items', [])
                    if not items:
                        break
                    assets.extend(items)
                    if len(items) < 1000:
                        break
                    page += 1
                else:
                    break

            if assets:
                return assets
        except:
            pass

        # Fallback to older endpoints
        try:
            resp = requests.get(f"{self.base_url}/api/asset", headers=self.headers)
            if resp.status_code == 200:
                return resp.json()
        except:
            pass

        # Try timeline endpoint
        try:
            resp = requests.get(
                f"{self.base_url}/api/timeline/buckets",
                headers=self.headers,
                params={'size': 'MONTH', 'isArchived': False}
            )
            if resp.status_code == 200:
                buckets = resp.json()
                for bucket in buckets:
                    bucket_resp = requests.get(
                        f"{self.base_url}/api/timeline/bucket",
                        headers=self.headers,
                        params={
                            'size': 'MONTH',
                            'timeBucket': bucket.get('timeBucket'),
                            'isArchived': False
                        }
                    )
                    if bucket_resp.status_code == 200:
                        assets.extend(bucket_resp.json())
        except:
            pass

        return assets

    def download_asset(self, asset_id: str, output_path: str) -> bool:
        """Download original asset."""
        endpoints = [
            f"{self.base_url}/api/assets/{asset_id}/original",
            f"{self.base_url}/api/asset/file/{asset_id}",
            f"{self.base_url}/api/download/asset/{asset_id}",
        ]

        for endpoint in endpoints:
            try:
                resp = requests.get(endpoint, headers=self.headers, stream=True, timeout=60)
                if resp.status_code == 200:
                    with open(output_path, 'wb') as f:
                        for chunk in resp.iter_content(chunk_size=8192):
                            f.write(chunk)
                    return True
            except:
                continue
        return False

    def download_thumbnail(self, asset_id: str, output_path: str) -> bool:
        """Download thumbnail for faster processing."""
        endpoints = [
            (f"{self.base_url}/api/assets/{asset_id}/thumbnail", {}),
            (f"{self.base_url}/api/asset/thumbnail/{asset_id}", {'format': 'WEBP'}),
        ]

        for endpoint, params in endpoints:
            try:
                resp = requests.get(endpoint, headers=self.headers, params=params, stream=True, timeout=30)
                if resp.status_code == 200:
                    with open(output_path, 'wb') as f:
                        for chunk in resp.iter_content(chunk_size=8192):
                            f.write(chunk)
                    return True
            except:
                continue
        return False

    def get_albums(self) -> list:
        resp = requests.get(f"{self.base_url}/api/albums", headers=self.headers)
        return resp.json() if resp.status_code == 200 else []

    def create_album(self, name: str, description: str = "") -> Optional[str]:
        resp = requests.post(
            f"{self.base_url}/api/albums",
            headers={**self.headers, 'Content-Type': 'application/json'},
            json={'albumName': name, 'description': description}
        )
        if resp.status_code in [200, 201]:
            return resp.json().get('id')
        return None

    def add_assets_to_album(self, album_id: str, asset_ids: list) -> bool:
        resp = requests.put(
            f"{self.base_url}/api/albums/{album_id}/assets",
            headers={**self.headers, 'Content-Type': 'application/json'},
            json={'ids': asset_ids}
        )
        return resp.status_code in [200, 201]

    def get_or_create_album(self, name: str) -> Optional[str]:
        for album in self.get_albums():
            if album.get('albumName') == name:
                return album.get('id')
        return self.create_album(name, "Auto-detected sensitive content for review")


def main():
    parser = argparse.ArgumentParser(
        description='Multi-Model GPU-Accelerated Content Scanner for Immich',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python immich_content_organizer.py --api-key YOUR_KEY

  # Dry run to preview detections
  python immich_content_organizer.py --api-key YOUR_KEY --dry-run

  # Higher accuracy (require all models to agree)
  python immich_content_organizer.py --api-key YOUR_KEY --consensus all

  # Faster scan using thumbnails (less accurate)
  python immich_content_organizer.py --api-key YOUR_KEY --use-thumbnails

  # Skip videos for faster initial scan
  python immich_content_organizer.py --api-key YOUR_KEY --skip-videos
        """
    )

    parser.add_argument('--url', default='http://localhost:2283',
                        help='Immich server URL (default: http://localhost:2283)')
    parser.add_argument('--api-key', required=True,
                        help='Immich API key')
    parser.add_argument('--album-name', default='Sensitive-Content',
                        help='Album name for flagged content (default: Sensitive-Content)')
    parser.add_argument('--consensus', choices=['any', 'majority', 'weighted', 'all'],
                        default='weighted',
                        help='Consensus mode: any/majority/weighted/all (default: weighted)')
    parser.add_argument('--use-thumbnails', action='store_true',
                        help='Use thumbnails for faster scanning (less accurate)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show detections without making changes')
    parser.add_argument('--skip-videos', action='store_true',
                        help='Skip video processing')
    parser.add_argument('--video-frames', type=int, default=15,
                        help='Frames to sample from videos (default: 15)')
    parser.add_argument('--progress-file', default='nsfw_scan_progress.json',
                        help='Progress tracking file')
    parser.add_argument('--no-nudenet', action='store_true',
                        help='Disable NudeNet model')
    parser.add_argument('--no-clip', action='store_true',
                        help='Disable CLIP model')
    parser.add_argument('--no-transformers', action='store_true',
                        help='Disable Transformers model')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Batch size for processing (default: 1)')

    args = parser.parse_args()

    # Connect to Immich
    print(f"Connecting to Immich at {args.url}...")
    client = ImmichClient(args.url, args.api_key)

    if not client.test_connection():
        print("ERROR: Failed to connect to Immich. Check URL and API key.")
        print("Get your API key from: Immich → User Settings → API Keys")
        sys.exit(1)
    print("Connected successfully!\n")

    # Initialize multi-model detector
    detector = MultiModelDetector(
        use_nudenet=not args.no_nudenet,
        use_clip=not args.no_clip,
        use_transformers=not args.no_transformers
    )

    video_processor = VideoProcessor(detector)

    # Load progress
    progress = {'scanned': [], 'nsfw': [], 'details': {}}
    if os.path.exists(args.progress_file):
        with open(args.progress_file, 'r') as f:
            progress = json.load(f)
        print(f"Resuming scan ({len(progress['scanned'])} already processed)")

    # Get all assets
    print("Fetching assets from Immich...")
    assets = client.get_all_assets()
    print(f"Found {len(assets)} total assets")

    # Filter already scanned
    assets_to_scan = [a for a in assets if a.get('id') not in progress['scanned']]
    print(f"Assets to scan: {len(assets_to_scan)}\n")

    if not assets_to_scan:
        print("All assets already scanned!")
        nsfw_assets = progress['nsfw']
    else:
        nsfw_assets = list(progress['nsfw'])

        with tempfile.TemporaryDirectory() as tmpdir:
            start_time = time.time()

            for i, asset in enumerate(assets_to_scan):
                asset_id = asset.get('id')
                asset_type = asset.get('type', 'IMAGE')
                original_name = asset.get('originalFileName', 'unknown')

                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (len(assets_to_scan) - i - 1) / rate if rate > 0 else 0

                print(f"[{i+1}/{len(assets_to_scan)}] {original_name[:50]}... ", end='', flush=True)
                print(f"(ETA: {eta/60:.1f}min)")

                # Skip videos if requested
                if asset_type == 'VIDEO' and args.skip_videos:
                    print("  → Skipped (video)")
                    progress['scanned'].append(asset_id)
                    continue

                # Prepare file
                ext = Path(original_name).suffix.lower() or '.jpg'
                tmp_path = os.path.join(tmpdir, f"asset{ext}")

                # Download
                if args.use_thumbnails and asset_type == 'IMAGE':
                    success = client.download_thumbnail(asset_id, tmp_path)
                else:
                    success = client.download_asset(asset_id, tmp_path)

                if not success:
                    print("  → Download failed")
                    continue

                # Detect
                if asset_type == 'VIDEO':
                    result = video_processor.process(tmp_path, args.video_frames)
                else:
                    result = detector.detect(tmp_path, args.consensus)

                # Cleanup
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

                # Record
                progress['scanned'].append(asset_id)

                if result.is_nsfw:
                    model_summary = ", ".join(
                        f"{r.model_name}:{r.confidence:.2f}"
                        for r in result.model_results
                    ) if result.model_results else "video"

                    print(f"  → Flagged (confidence: {result.confidence:.2f})")
                    print(f"    Models: {model_summary}")

                    nsfw_assets.append(asset_id)
                    progress['nsfw'].append(asset_id)
                    progress['details'][asset_id] = {
                        'name': original_name,
                        'confidence': result.confidence,
                        'consensus': result.consensus_method
                    }
                else:
                    print(f"  → Clean (confidence: {result.confidence:.2f})")

                # Save progress every 10 items
                if (i + 1) % 10 == 0:
                    with open(args.progress_file, 'w') as f:
                        json.dump(progress, f, indent=2)

        # Final save
        with open(args.progress_file, 'w') as f:
            json.dump(progress, f, indent=2)

    # Summary
    print(f"\n{'='*60}")
    print(f"SCAN COMPLETE")
    print(f"{'='*60}")
    print(f"Total scanned: {len(progress['scanned'])}")
    print(f"Flagged: {len(nsfw_assets)}")
    print(f"Consensus mode: {args.consensus}")

    if not nsfw_assets:
        print("\nNo sensitive content detected.")
        return

    if args.dry_run:
        print(f"\n[DRY RUN] Would add {len(nsfw_assets)} assets to '{args.album_name}' album")
        print("\nDetected files:")
        for asset_id in nsfw_assets[:20]:
            details = progress['details'].get(asset_id, {})
            print(f"  - {details.get('name', asset_id)} (conf: {details.get('confidence', 'N/A')})")
        if len(nsfw_assets) > 20:
            print(f"  ... and {len(nsfw_assets) - 20} more")
        return

    # Create album and add assets
    print(f"\nCreating album '{args.album_name}'...")
    album_id = client.get_or_create_album(args.album_name)

    if not album_id:
        print("ERROR: Failed to create album!")
        sys.exit(1)

    print(f"Adding {len(nsfw_assets)} assets to album...")

    # Batch add
    batch_size = 100
    for i in range(0, len(nsfw_assets), batch_size):
        batch = nsfw_assets[i:i+batch_size]
        if client.add_assets_to_album(album_id, batch):
            print(f"  Added batch {i//batch_size + 1}/{(len(nsfw_assets)-1)//batch_size + 1}")
        else:
            print(f"  Failed batch {i//batch_size + 1}")

    print(f"\n✓ Done! Check the '{args.album_name}' album in Immich.")
    print("  Review the results and use Immich's hidden album feature for privacy.")


if __name__ == '__main__':
    main()
