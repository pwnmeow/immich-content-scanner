#!/usr/bin/env python3
"""
Immich Content Scanner - Optimized for Large Libraries
Scans your Immich library for sensitive content using local AI models.
Supports multiple scan modes for speed vs accuracy tradeoff.

Models:
  Marqo/nsfw-image-detection-384  - Fast ViT-tiny classifier (98.56% accuracy)
  NudeNet                         - Body part localization detector
  ShieldGemma 2 (4B)              - Google's purpose-built safety classifier

Modes:
  DEFAULT  - Marqo + NudeNet on all images (recommended)
  --fast   - Two-pass: quick Marqo filter, NudeNet only on candidates
  --deep   - All 3 models (Marqo + NudeNet + ShieldGemma 2) on everything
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
    # (weight, min_confidence) - tuned to reduce false positives
    NUDENET_PARTS = {
        'FEMALE_BREAST_EXPOSED': (1.0, 0.50),
        'FEMALE_GENITALIA_EXPOSED': (1.0, 0.50),
        'MALE_GENITALIA_EXPOSED': (0.7, 0.60),   # High - fingers/thumbs trigger this constantly
        'BUTTOCKS_EXPOSED': (0.9, 0.55),
        'ANUS_EXPOSED': (1.0, 0.50),
        'FEMALE_BREAST_COVERED': (0.2, 0.60),    # Very low weight - not NSFW alone
    }

    # These parts get false positives - require a second model to confirm
    FALSE_POSITIVE_PRONE = {'MALE_GENITALIA_EXPOSED'}

    def __init__(self, mode: str = "default", batch_size: int = 16):
        """
        mode: "fast", "default", or "deep"
        """
        self.mode = mode
        self.batch_size = batch_size
        self.marqo_model = None
        self.nudenet = None
        self.shieldgemma_model = None

        print(f"\nLoading models (mode: {mode})...")

        # Always load all 3 models for maximum accuracy
        self._load_marqo()
        self._load_nudenet()
        self._load_shieldgemma()

        print("All 3 models loaded!\n")

    def _load_marqo(self):
        print("  Loading Marqo NSFW detector (ViT-tiny-384)...")
        import timm

        self.marqo_model = timm.create_model(
            "hf_hub:Marqo/nsfw-image-detection-384", pretrained=True
        )
        self.marqo_model = self.marqo_model.eval().to(DEVICE)

        data_config = timm.data.resolve_model_data_config(self.marqo_model)
        self.marqo_transform = timm.data.create_transform(**data_config, is_training=False)
        self.marqo_labels = self.marqo_model.pretrained_cfg.get("label_names", ["nsfw", "normal"])

        # Find NSFW class index
        self.marqo_nsfw_idx = 0
        for i, name in enumerate(self.marqo_labels):
            if name.lower() == "nsfw":
                self.marqo_nsfw_idx = i
                break

    def _load_nudenet(self):
        from nudenet import NudeDetector
        model_640 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "640m.onnx")
        if os.path.exists(model_640):
            print("  Loading NudeNet (YOLOv8-medium 640x640)...")
            self.nudenet = NudeDetector(model_path=model_640, inference_resolution=640)
        else:
            print("  Loading NudeNet (YOLOv8-nano 320x320)...")
            self.nudenet = NudeDetector()

    def _load_shieldgemma(self):
        print("  Loading ShieldGemma 2 (4B) safety classifier...")
        from transformers import AutoProcessor, ShieldGemma2ForImageClassification

        self.shieldgemma_model = ShieldGemma2ForImageClassification.from_pretrained(
            "google/shieldgemma-2-4b-it",
            device_map="auto",
            torch_dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32
        )
        # Fix: checkpoint uses tied embeddings (tie_word_embeddings=True) but the
        # wrapper class doesn't restore the tie, leaving lm_head randomly initialized.
        # Manually tie lm_head to embed_tokens so Yes/No logits are computed correctly.
        self.shieldgemma_model.model.lm_head.weight = (
            self.shieldgemma_model.model.model.language_model.embed_tokens.weight
        )
        self.shieldgemma_processor = AutoProcessor.from_pretrained("google/shieldgemma-2-4b-it")

    def batch_marqo_score(self, image_paths: List[str]) -> List[Tuple[str, float]]:
        """Batch Marqo NSFW scoring. Returns [(path, nsfw_score), ...]"""
        tensors = []
        valid_paths = []

        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                tensors.append(self.marqo_transform(img))
                valid_paths.append(path)
            except:
                continue

        if not tensors:
            return []

        batch = torch.stack(tensors).to(DEVICE)

        with torch.no_grad():
            output = self.marqo_model(batch).softmax(dim=-1).cpu()

        scores = output[:, self.marqo_nsfw_idx].numpy()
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

            # If only FP-prone parts (like male genitalia), need Marqo to confirm
            needs_confirm = only_fp_prone and len(parts) > 0

            return max_score, parts, needs_confirm
        except:
            return 0.0, [], False

    def shieldgemma_score(self, image_path: str) -> float:
        """ShieldGemma 2 safety classifier score (sexually_explicit violation probability)."""
        if not self.shieldgemma_model:
            return 0.0
        try:
            img = Image.open(image_path).convert("RGB")
            # Only query the "sexual" policy for focused scoring.
            # Without policies= it returns all 3 (dangerous, sexual, violence)
            # and index 0 would be "dangerous", NOT "sexual".
            inputs = self.shieldgemma_processor(
                images=[img], policies=["sexual"], return_tensors="pt"
            ).to(self.shieldgemma_model.device)
            with torch.no_grad():
                output = self.shieldgemma_model(**inputs)
            # probabilities shape: (1, 2) -> [P(Yes/violation), P(No/safe)]
            return output.probabilities[0, 0].item()
        except:
            return 0.0

    # High-confidence NudeNet parts that are strong NSFW signals on their own
    HIGH_WEIGHT_PARTS = {
        'FEMALE_BREAST_EXPOSED', 'FEMALE_GENITALIA_EXPOSED',
        'ANUS_EXPOSED', 'MALE_GENITALIA_EXPOSED',
    }

    def scan_batch(self, image_paths: List[str], asset_ids: List[str]) -> List[dict]:
        """
        Scan a batch of images with all 3 models.
        High recall: catches real nudity. Low FP: requires model agreement
        on ambiguous detections (e.g. fingers detected as genitalia).
        ShieldGemma veto: if the VLM strongly says safe, override simpler
        models to reduce FP on art/beach/baby photos.
        """
        results = []

        # Run Marqo on full batch (fast, tiny model)
        marqo_results = self.batch_marqo_score(image_paths)
        path_to_id = dict(zip(image_paths, asset_ids))
        marqo_scores = dict(marqo_results)

        for path in image_paths:
            asset_id = path_to_id.get(path)
            mq_score = marqo_scores.get(path, 0.0)
            nn_score, parts, needs_confirm = self.nudenet_score(path)
            sg_score = self.shieldgemma_score(path)

            # Check if NudeNet found high-weight explicit parts
            detected_labels = {p.split(':')[0] for p in parts}
            has_explicit_parts = bool(detected_labels & (self.HIGH_WEIGHT_PARTS - self.FALSE_POSITIVE_PRONE))

            # How many models are confident it's NSFW
            confident_models = (
                (1 if mq_score >= 0.65 else 0) +
                (1 if nn_score >= 0.55 else 0) +
                (1 if sg_score >= 0.65 else 0)
            )

            # ShieldGemma veto: if the VLM strongly says safe (<0.20) and no
            # clear explicit body parts from NudeNet, it's likely a false positive
            # (beach photo, art, baby, etc). Raise thresholds for simpler models.
            shieldgemma_veto = sg_score < 0.20 and not has_explicit_parts

            if needs_confirm:
                # FP-prone parts only (e.g. fingers as dick) — need a second model to strongly agree
                is_nsfw = nn_score >= 0.55 and (mq_score >= 0.60 or sg_score >= 0.60)
            elif shieldgemma_veto:
                # ShieldGemma strongly says safe — only flag if other models are very confident
                is_nsfw = mq_score >= 0.90 or nn_score >= 0.80
            else:
                is_nsfw = (
                    confident_models >= 2 or              # 2+ models confidently agree
                    mq_score >= 0.85 or                   # Marqo alone extremely confident
                    sg_score >= 0.85 or                   # ShieldGemma alone extremely confident
                    nn_score >= 0.70 or                   # NudeNet very clear detection
                    (nn_score >= 0.50 and mq_score >= 0.55) or   # NudeNet + Marqo both solid
                    (nn_score >= 0.50 and sg_score >= 0.55)      # NudeNet + ShieldGemma both solid
                )

            results.append({
                'asset_id': asset_id,
                'path': path,
                'is_nsfw': is_nsfw,
                'confidence': max(mq_score, nn_score, sg_score),
                'marqo_score': mq_score,
                'nudenet_score': nn_score,
                'shieldgemma_score': sg_score,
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
  (default)   Marqo + NudeNet on all images - balanced speed/accuracy
  --fast      Two-pass: Marqo filters candidates, NudeNet on suspicious only
  --deep      All 3 models (Marqo + NudeNet + ShieldGemma 2) - most thorough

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
                        parts_str = ", ".join(r.get('parts', [])[:3]) or "Marqo detected"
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
