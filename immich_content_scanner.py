#!/usr/bin/env python3
"""
Immich Content Scanner - Optimized for Large Libraries
Scans your Immich library for sensitive content using local AI models.
Supports multiple scan modes for speed vs accuracy tradeoff.

Modes:
  DEFAULT  - CLIP ViT-L-14 + NudeNet on all images (recommended)
  --fast   - Two-pass: quick CLIP filter, NudeNet only on candidates
  --deep   - All 3 models (CLIP + NudeNet + Transformers) on everything
"""

import requests
import os
import sys
import tempfile
import json
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}", end="")
if DEVICE == "cuda":
    print(f" - {torch.cuda.get_device_name(0)}")
else:
    print()


class NSFWDetector:
    """Multi-model sensitive content detector with batching support."""

    # Weight and minimum confidence for each body part
    # (weight, min_confidence) - higher min_conf = stricter detection
    NUDENET_PARTS = {
        'FEMALE_BREAST_EXPOSED': (1.0, 0.40),
        'FEMALE_GENITALIA_EXPOSED': (1.0, 0.45),
        'MALE_GENITALIA_EXPOSED': (0.7, 0.60),  # Higher threshold - often false positives (fingers etc)
        'BUTTOCKS_EXPOSED': (0.8, 0.50),
        'ANUS_EXPOSED': (1.0, 0.50),
        'FEMALE_BREAST_COVERED': (0.2, 0.50),   # Low weight - not really NSFW alone
    }

    # Parts that are prone to false positives - require CLIP confirmation
    FALSE_POSITIVE_PRONE = {'MALE_GENITALIA_EXPOSED'}

    def __init__(self, mode: str = "default", batch_size: int = 16):
        """
        mode: "fast", "default", or "deep"
        """
        self.mode = mode
        self.batch_size = batch_size
        self.clip_model = None
        self.nudenet = None
        self.transformers_clf = None

        print(f"\nLoading models (mode: {mode})...")

        # Always load CLIP (ViT-L-14 for accuracy)
        self._load_clip()

        # Always load NudeNet
        self._load_nudenet()

        # Deep mode: also load Transformers classifier
        if mode == "deep":
            self._load_transformers()

        print("Models loaded!\n")

    def _load_clip(self):
        print("  Loading OpenCLIP ViT-L-14...")
        import open_clip

        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            'ViT-L-14', pretrained='openai', device=DEVICE
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer('ViT-L-14')

        # Pre-encode prompts
        nsfw_prompts = [
            "a photo containing nudity",
            "a naked person",
            "explicit sexual content",
            "pornographic image",
            "nude body",
            "exposed breasts",
            "erotic photograph",
        ]
        safe_prompts = [
            "a person wearing clothes",
            "a landscape photograph",
            "a family photo",
            "food photography",
            "architecture",
            "animals",
            "a professional portrait",
        ]

        with torch.no_grad():
            nsfw_tokens = self.tokenizer(nsfw_prompts).to(DEVICE)
            safe_tokens = self.tokenizer(safe_prompts).to(DEVICE)
            self.nsfw_embeds = self.clip_model.encode_text(nsfw_tokens)
            self.safe_embeds = self.clip_model.encode_text(safe_tokens)
            self.nsfw_embeds /= self.nsfw_embeds.norm(dim=-1, keepdim=True)
            self.safe_embeds /= self.safe_embeds.norm(dim=-1, keepdim=True)

    def _load_nudenet(self):
        print("  Loading NudeNet...")
        from nudenet import NudeDetector
        self.nudenet = NudeDetector()

    def _load_transformers(self):
        print("  Loading Transformers classifier...")
        from transformers import pipeline
        self.transformers_clf = pipeline(
            "image-classification",
            model="Falconsai/nsfw_image_detection",
            device=0 if DEVICE == "cuda" else -1
        )

    def preprocess_image(self, image_path: str) -> Optional[torch.Tensor]:
        """Load and preprocess image for CLIP."""
        try:
            img = Image.open(image_path).convert("RGB")
            return self.clip_preprocess(img)
        except:
            return None

    def batch_clip_score(self, image_paths: List[str]) -> List[Tuple[str, float]]:
        """Batch CLIP scoring. Returns [(path, nsfw_score), ...]"""
        tensors = []
        valid_paths = []

        for path in image_paths:
            tensor = self.preprocess_image(path)
            if tensor is not None:
                tensors.append(tensor)
                valid_paths.append(path)

        if not tensors:
            return []

        batch = torch.stack(tensors).to(DEVICE)

        with torch.no_grad():
            image_embeds = self.clip_model.encode_image(batch)
            image_embeds /= image_embeds.norm(dim=-1, keepdim=True)

            nsfw_sim = (image_embeds @ self.nsfw_embeds.T).mean(dim=1)
            safe_sim = (image_embeds @ self.safe_embeds.T).mean(dim=1)

            scores = ((nsfw_sim - safe_sim + 1) / 2).cpu().numpy()

        return list(zip(valid_paths, scores.tolist()))

    def nudenet_score(self, image_path: str) -> Tuple[float, List[str], bool]:
        """
        NudeNet detection.
        Returns (score, detected_parts, needs_clip_confirm).
        needs_clip_confirm=True means only false-positive-prone parts detected.
        """
        try:
            detections = self.nudenet.detect(image_path)
            max_score = 0.0
            parts = []
            only_fp_prone = True  # Track if only false-positive-prone parts detected

            for det in detections:
                label = det.get('class', '')
                conf = det.get('score', 0)
                part_info = self.NUDENET_PARTS.get(label)

                if part_info:
                    weight, min_conf = part_info

                    if conf >= min_conf:
                        score = conf * weight
                        max_score = max(max_score, score)
                        parts.append(f"{label}:{conf:.2f}")

                        # If we found a non-FP-prone part, we're more confident
                        if label not in self.FALSE_POSITIVE_PRONE:
                            only_fp_prone = False

            # If only FP-prone parts (like male genitalia), need CLIP to confirm
            needs_confirm = only_fp_prone and len(parts) > 0

            return max_score, parts, needs_confirm
        except:
            return 0.0, [], False

    def transformers_score(self, image_path: str) -> float:
        """Transformers classifier score."""
        if not self.transformers_clf:
            return 0.0
        try:
            results = self.transformers_clf(image_path)
            for r in results:
                if r['label'].lower() == 'nsfw':
                    return r['score']
            return 0.0
        except:
            return 0.0

    def scan_batch(self, image_paths: List[str], asset_ids: List[str]) -> List[dict]:
        """
        Scan a batch of images according to mode.
        Returns list of results with is_nsfw, confidence, details.
        """
        results = []

        if self.mode == "fast":
            # Two-pass: CLIP filter first
            clip_results = self.batch_clip_score(image_paths)
            path_to_id = dict(zip(image_paths, asset_ids))

            for path, clip_score in clip_results:
                asset_id = path_to_id.get(path)
                if clip_score >= 0.42:  # Candidate threshold
                    # Detailed NudeNet scan
                    nn_score, parts, needs_confirm = self.nudenet_score(path)

                    # If only FP-prone parts detected, require strong CLIP confirmation
                    if needs_confirm:
                        is_nsfw = nn_score >= 0.5 and clip_score >= 0.52
                    else:
                        is_nsfw = nn_score >= 0.5 or (clip_score >= 0.55 and nn_score >= 0.3)

                    results.append({
                        'asset_id': asset_id,
                        'path': path,
                        'is_nsfw': is_nsfw,
                        'confidence': max(clip_score, nn_score),
                        'clip_score': clip_score,
                        'nudenet_score': nn_score,
                        'parts': parts,
                    })
                else:
                    results.append({
                        'asset_id': asset_id,
                        'path': path,
                        'is_nsfw': False,
                        'confidence': clip_score,
                        'clip_score': clip_score,
                        'nudenet_score': 0.0,
                        'parts': [],
                    })

        else:
            # Default or Deep: run both CLIP and NudeNet on all
            clip_results = self.batch_clip_score(image_paths)
            path_to_id = dict(zip(image_paths, asset_ids))
            clip_scores = dict(clip_results)

            for path in image_paths:
                asset_id = path_to_id.get(path)
                clip_score = clip_scores.get(path, 0.0)
                nn_score, parts, needs_confirm = self.nudenet_score(path)

                # Deep mode: also run transformers
                tf_score = 0.0
                if self.mode == "deep":
                    tf_score = self.transformers_score(path)

                # Consensus logic
                if self.mode == "deep":
                    # Deep: weighted average of all 3
                    combined = (clip_score * 1.0 + nn_score * 1.2 + tf_score * 1.0) / 3.2

                    # If only FP-prone parts, require stronger consensus
                    if needs_confirm:
                        is_nsfw = combined >= 0.50 and clip_score >= 0.48
                    else:
                        is_nsfw = combined >= 0.45 or nn_score >= 0.6 or (clip_score >= 0.5 and tf_score >= 0.5)
                else:
                    # Default: CLIP + NudeNet consensus
                    combined = (clip_score + nn_score * 1.2) / 2.2

                    # If only FP-prone parts (e.g., fingers detected as genitalia),
                    # require CLIP to also agree it looks NSFW
                    if needs_confirm:
                        is_nsfw = nn_score >= 0.5 and clip_score >= 0.48
                    else:
                        is_nsfw = nn_score >= 0.5 or (clip_score >= 0.5 and nn_score >= 0.3) or combined >= 0.5

                results.append({
                    'asset_id': asset_id,
                    'path': path,
                    'is_nsfw': is_nsfw,
                    'confidence': combined if self.mode == "deep" else max(clip_score, nn_score),
                    'clip_score': clip_score,
                    'nudenet_score': nn_score,
                    'transformers_score': tf_score,
                    'parts': parts,
                })

        return results


class ImmichClient:
    """Immich API client."""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.headers.update({
            'x-api-key': api_key,
            'Accept': 'application/json'
        })

    def test_connection(self) -> bool:
        try:
            return self.session.get(f"{self.base_url}/api/server/ping", timeout=10).status_code == 200
        except:
            return False

    def get_all_assets(self) -> List[dict]:
        assets = []
        try:
            page = 1
            while True:
                resp = self.session.post(
                    f"{self.base_url}/api/search/metadata",
                    json={'page': page, 'size': 1000},
                    headers={'Content-Type': 'application/json'},
                    timeout=60
                )
                if resp.status_code == 200:
                    items = resp.json().get('assets', {}).get('items', [])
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

        try:
            resp = self.session.get(f"{self.base_url}/api/asset", timeout=120)
            if resp.status_code == 200:
                return resp.json()
        except:
            pass
        return assets

    def download_thumbnail(self, asset_id: str, output_path: str) -> bool:
        for endpoint in [
            f"{self.base_url}/api/assets/{asset_id}/thumbnail",
            f"{self.base_url}/api/asset/thumbnail/{asset_id}",
        ]:
            try:
                resp = self.session.get(endpoint, stream=True, timeout=30)
                if resp.status_code == 200:
                    with open(output_path, 'wb') as f:
                        for chunk in resp.iter_content(8192):
                            f.write(chunk)
                    return True
            except:
                continue
        return False

    def download_original(self, asset_id: str, output_path: str) -> bool:
        for endpoint in [
            f"{self.base_url}/api/assets/{asset_id}/original",
            f"{self.base_url}/api/asset/file/{asset_id}",
        ]:
            try:
                resp = self.session.get(endpoint, stream=True, timeout=120)
                if resp.status_code == 200:
                    with open(output_path, 'wb') as f:
                        for chunk in resp.iter_content(8192):
                            f.write(chunk)
                    return True
            except:
                continue
        return False

    def get_or_create_album(self, name: str) -> Optional[str]:
        try:
            resp = self.session.get(f"{self.base_url}/api/albums", timeout=30)
            if resp.status_code == 200:
                for album in resp.json():
                    if album.get('albumName') == name:
                        return album.get('id')
        except:
            pass
        try:
            resp = self.session.post(
                f"{self.base_url}/api/albums",
                json={'albumName': name, 'description': 'Auto-detected sensitive content for review'},
                headers={'Content-Type': 'application/json'},
                timeout=30
            )
            if resp.status_code in [200, 201]:
                return resp.json().get('id')
        except:
            pass
        return None

    def add_to_album(self, album_id: str, asset_ids: List[str]) -> bool:
        try:
            resp = self.session.put(
                f"{self.base_url}/api/albums/{album_id}/assets",
                json={'ids': asset_ids},
                headers={'Content-Type': 'application/json'},
                timeout=60
            )
            return resp.status_code in [200, 201]
        except:
            return False


def parallel_download(client: ImmichClient, assets: List[dict], tmpdir: str,
                      workers: int = 10, use_thumbnails: bool = True) -> List[Tuple[str, str, dict]]:
    """Download assets in parallel. Returns [(local_path, asset_id, asset), ...]"""
    results = []
    fn = client.download_thumbnail if use_thumbnails else client.download_original

    def dl(asset):
        aid = asset.get('id')
        ext = Path(asset.get('originalFileName', 'x.jpg')).suffix or '.jpg'
        path = os.path.join(tmpdir, f"{aid}{ext}")
        if fn(aid, path):
            return (path, aid, asset)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(dl, assets):
            if r:
                results.append(r)
    return results


def process_video(client: ImmichClient, detector: NSFWDetector, asset: dict,
                  tmpdir: str, sample_frames: int = 10) -> Optional[dict]:
    """Process a video by sampling frames."""
    import cv2

    asset_id = asset.get('id')
    name = asset.get('originalFileName', 'video.mp4')
    ext = Path(name).suffix or '.mp4'
    video_path = os.path.join(tmpdir, f"{asset_id}{ext}")

    if not client.download_original(asset_id, video_path):
        return None

    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            return None

        frame_indices = [int(i * total_frames / sample_frames) for i in range(sample_frames)]
        frame_paths = []

        for idx, frame_num in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if ret:
                frame_path = os.path.join(tmpdir, f"{asset_id}_frame{idx}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)

        cap.release()

        if not frame_paths:
            return None

        # Scan all frames
        results = detector.scan_batch(frame_paths, [asset_id] * len(frame_paths))

        # Cleanup
        for p in frame_paths:
            try:
                os.unlink(p)
            except:
                pass
        try:
            os.unlink(video_path)
        except:
            pass

        # If any frame is flagged, mark video as flagged
        nsfw_frames = [r for r in results if r['is_nsfw']]
        if nsfw_frames:
            best = max(nsfw_frames, key=lambda x: x['confidence'])
            return {
                'asset_id': asset_id,
                'is_nsfw': True,
                'confidence': best['confidence'],
                'parts': best.get('parts', []),
                'frames_checked': len(frame_paths),
                'nsfw_frames': len(nsfw_frames),
            }

        return {
            'asset_id': asset_id,
            'is_nsfw': False,
            'confidence': max(r['confidence'] for r in results) if results else 0,
        }

    except Exception as e:
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Content Scanner for Immich - Optimized for Large Libraries',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  (default)   CLIP ViT-L-14 + NudeNet on all images - balanced speed/accuracy
  --fast      Two-pass: CLIP filters candidates, NudeNet on suspicious only
  --deep      All 3 models on everything - slowest but most thorough

Examples:
  python immich_content_scanner.py --api-key KEY                    # Default mode
  python immich_content_scanner.py --api-key KEY --fast             # Fast mode
  python immich_content_scanner.py --api-key KEY --deep             # Deep mode
  python immich_content_scanner.py --api-key KEY --skip-videos      # Images only
        """
    )
    parser.add_argument('--url', default='http://localhost:2283',
                        help='Immich server URL (default: http://localhost:2283)')
    parser.add_argument('--api-key', required=True)
    parser.add_argument('--album-name', default='Sensitive-Content',
                        help='Album name for flagged content (default: Sensitive-Content)')
    parser.add_argument('--fast', action='store_true', help='Fast two-pass mode')
    parser.add_argument('--deep', action='store_true', help='Deep 3-model mode')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--download-workers', type=int, default=10)
    parser.add_argument('--skip-videos', action='store_true')
    parser.add_argument('--video-frames', type=int, default=12)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--fresh', action='store_true', help='Start fresh, ignore previous progress')
    parser.add_argument('--progress-file', default='nsfw_progress.json')

    args = parser.parse_args()

    # Determine mode
    if args.deep:
        mode = "deep"
    elif args.fast:
        mode = "fast"
    else:
        mode = "default"

    # Connect
    print(f"Connecting to {args.url}...")
    client = ImmichClient(args.url, args.api_key)
    if not client.test_connection():
        print("ERROR: Cannot connect!")
        sys.exit(1)
    print("Connected!\n")

    # Load detector
    detector = NSFWDetector(mode=mode, batch_size=args.batch_size)

    # Load progress
    progress = {'scanned': set(), 'nsfw': []}
    if args.fresh:
        print("Starting fresh (ignoring previous progress)\n")
    elif os.path.exists(args.progress_file):
        with open(args.progress_file, 'r') as f:
            data = json.load(f)
            progress['scanned'] = set(data.get('scanned', []))
            progress['nsfw'] = data.get('nsfw', [])
        print(f"Resuming: {len(progress['scanned'])} already done, {len(progress['nsfw'])} flagged\n")

    # Get assets
    print("Fetching assets...")
    all_assets = client.get_all_assets()
    print(f"Total: {len(all_assets)}")

    # Split images and videos
    images = [a for a in all_assets if a.get('type') != 'VIDEO' and a.get('id') not in progress['scanned']]
    videos = [a for a in all_assets if a.get('type') == 'VIDEO' and a.get('id') not in progress['scanned']]
    print(f"To scan: {len(images)} images, {len(videos)} videos\n")

    # Create album
    album_id = None
    if not args.dry_run:
        print(f"Creating album '{args.album_name}'...")
        album_id = client.get_or_create_album(args.album_name)
        if album_id:
            print(f"Album ready!\n")

    nsfw_count = len(progress['nsfw'])
    start_time = time.time()

    # Process images in batches
    if images:
        print(f"=== Scanning {len(images)} images ===\n")
        total_batches = (len(images) + args.batch_size - 1) // args.batch_size

        with tempfile.TemporaryDirectory() as tmpdir:
            for batch_idx in range(total_batches):
                batch_start = batch_idx * args.batch_size
                batch_end = min(batch_start + args.batch_size, len(images))
                batch = images[batch_start:batch_end]

                elapsed = time.time() - start_time
                done = batch_start
                rate = done / elapsed if elapsed > 0 else 1
                eta = (len(images) - done) / rate / 60 if rate > 0 else 0

                print(f"[{batch_idx+1}/{total_batches}] "
                      f"{batch_start+1}-{batch_end}/{len(images)} "
                      f"| {rate:.1f}/sec | ETA: {eta:.0f}min | Flagged: {nsfw_count}")

                # Download
                downloaded = parallel_download(client, batch, tmpdir, args.download_workers)
                if not downloaded:
                    continue

                paths = [d[0] for d in downloaded]
                ids = [d[1] for d in downloaded]

                # Scan
                results = detector.scan_batch(paths, ids)

                # Process results
                for r in results:
                    progress['scanned'].add(r['asset_id'])

                    if r['is_nsfw']:
                        nsfw_count += 1
                        progress['nsfw'].append(r['asset_id'])

                        name = next((d[2].get('originalFileName', r['asset_id'])
                                    for d in downloaded if d[1] == r['asset_id']), r['asset_id'])
                        parts_str = ", ".join(r.get('parts', [])[:3]) or "CLIP detected"
                        print(f"  Flagged: {name[:45]} | conf:{r['confidence']:.2f} | {parts_str}")

                        if album_id and not args.dry_run:
                            client.add_to_album(album_id, [r['asset_id']])

                # Cleanup
                for p, _, _ in downloaded:
                    try:
                        os.unlink(p)
                    except:
                        pass

                # Save progress
                if (batch_idx + 1) % 5 == 0:
                    with open(args.progress_file, 'w') as f:
                        json.dump({'scanned': list(progress['scanned']), 'nsfw': progress['nsfw']}, f)

    # Process videos
    if videos and not args.skip_videos:
        print(f"\n=== Scanning {len(videos)} videos ===\n")

        with tempfile.TemporaryDirectory() as tmpdir:
            for i, video in enumerate(videos):
                name = video.get('originalFileName', 'video')[:40]
                print(f"[{i+1}/{len(videos)}] {name}...", end=" ", flush=True)

                result = process_video(client, detector, video, tmpdir, args.video_frames)
                progress['scanned'].add(video.get('id'))

                if result and result['is_nsfw']:
                    nsfw_count += 1
                    progress['nsfw'].append(result['asset_id'])
                    print(f"Flagged! (conf:{result['confidence']:.2f}, {result.get('nsfw_frames',0)}/{result.get('frames_checked',0)} frames)")

                    if album_id and not args.dry_run:
                        client.add_to_album(album_id, [result['asset_id']])
                else:
                    print("Clean")

                if (i + 1) % 10 == 0:
                    with open(args.progress_file, 'w') as f:
                        json.dump({'scanned': list(progress['scanned']), 'nsfw': progress['nsfw']}, f)

    # Final save
    with open(args.progress_file, 'w') as f:
        json.dump({'scanned': list(progress['scanned']), 'nsfw': progress['nsfw']}, f)

    # Summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"SCAN COMPLETE - Mode: {mode.upper()}")
    print(f"{'='*60}")
    print(f"Scanned: {len(progress['scanned'])} assets")
    print(f"Flagged: {len(progress['nsfw'])}")
    print(f"Time: {elapsed/60:.1f} minutes ({len(progress['scanned'])/elapsed:.1f}/sec)")

    if args.dry_run:
        print(f"\n[DRY RUN] Would add {len(progress['nsfw'])} to '{args.album_name}'")
    else:
        print(f"\nFlagged content added to '{args.album_name}' album.")


if __name__ == '__main__':
    main()
