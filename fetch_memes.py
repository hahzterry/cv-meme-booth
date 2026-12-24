#!/usr/bin/env python3
"""Fetch & catalog 21 memes: 15 pose/hand/cup + 6 facial-expression memes powered by EmotiEffLib + LibreFace AU."""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import requests

BASE_DIR = Path(__file__).resolve().parent
MEMES_DIR = BASE_DIR / "memes"
MEMES_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

# 15 high-accuracy memes driven by hands, body pose, or held cup (zero fragile face-only triggers!)
MEME_SOURCES = [
    {
        "id": "absolute_cinema",
        "guest_name": "Cinema Pose",
        "name": "Absolute Cinema",
        "category": "Two Hands",
        "pose_en": "Raise both hands near shoulder or head height, palms open and spread.",
        "cv_signals": ["hands_both_raised", "open_palms"],
        "urls": ["https://i.imgflip.com/8d30zh.jpg"],
        "crop_bottom_px": 24,
        "rank": "#26 Imgflip Top 100",
    },
    {
        "id": "shocked_black_guy",
        "guest_name": "Surprise Pose",
        "name": "Shocked Black Guy",
        "category": "Hands + Head",
        "pose_en": "Place both hands against the sides of your head; optionally open your mouth.",
        "cv_signals": ["hands_on_head"],
        "urls": ["https://i.imgflip.com/70zwl9.jpg"],
        "rank": "Viral Reaction",
    },
    {
        "id": "thinking_monkey",
        "guest_name": "Thinking Pose",
        "name": "Thinking Monkey",
        "category": "Hand + Face",
        "pose_en": "Rest your index finger diagonally against the corner of your mouth or chin.",
        "cv_signals": ["index_finger_near_mouth"],
        "urls": ["https://i.imgflip.com/9nbsq2.jpg"],
        "rank": "Viral TikTok / CV Filter",
    },
    {
        "id": "shushing",
        "guest_name": "Quiet Gesture",
        "name": "Shushing Face",
        "category": "Hand + Face",
        "pose_en": "Hold your index finger vertically against the center of your lips.",
        "cv_signals": ["shush_finger_on_lips"],
        "urls": ["https://i.imgflip.com/8e78zr.png"],
        "rank": "Viral Gesture Meme",
    },
    {
        "id": "roll_safe",
        "guest_name": "Creative Thinker",
        "name": "Roll Safe (Think About It)",
        "category": "Hand + Face",
        "pose_en": "Point your index finger at your temple.",
        "cv_signals": ["index_finger_at_temple"],
        "urls": ["https://i.imgflip.com/1h7in3.jpg"],
        "rank": "#45 Imgflip Top 100",
    },
    {
        "id": "thumbs_up_cat",
        "guest_name": "Thumbs Up",
        "name": "Thumbs Up Cat",
        "category": "One-Hand Gestures",
        "pose_en": "Give a thumbs-up.",
        "cv_signals": ["thumbs_up"],
        "urls": ["https://i.imgflip.com/5mk8ll.jpg"],
        "rank": "Viral Cat Reaction",
    },
    {
        "id": "peace_out",
        "guest_name": "Peace Sign",
        "name": "Peace Out (Vanishing Guy)",
        "category": "One-Hand Gestures",
        "pose_en": "Hold up your index and middle fingers in a peace sign.",
        "cv_signals": ["peace_sign"],
        "urls": ["https://i.imgflip.com/5k0n9q.jpg"],
        "rank": "Classic Gesture Meme",
    },
    {
        "id": "success_kid",
        "guest_name": "Victory Fist",
        "name": "Success Kid",
        "category": "One-Hand Gestures",
        "pose_en": "Raise a clenched fist in front of your chest.",
        "cv_signals": ["closed_fist_near_chest"],
        "urls": ["https://imgflip.com/s/meme/Success-Kid-Original.jpg"],
        "rank": "Classic Gesture Meme",
    },
    {
        "id": "leo_pointing",
        "guest_name": "Point Forward",
        "name": "Leonardo DiCaprio Pointing",
        "category": "One-Hand Gestures",
        "pose_en": "Point one index finger forward or to the side, away from your face.",
        "cv_signals": ["pointing_forward"],
        "urls": ["https://i.imgflip.com/3vtsmc.jpg"],
        "rank": "Classic Pose Meme",
    },
    {
        "id": "one_does_not_simply",
        "guest_name": "OK Sign",
        "name": "One Does Not Simply",
        "category": "One-Hand Gestures",
        "pose_en": "Touch your thumb and index finger into an OK sign.",
        "cv_signals": ["pinch_ok_gesture"],
        "urls": ["https://i.imgflip.com/1bij.jpg"],
        "rank": "#22 Imgflip Top 100",
    },
    {
        "id": "trade_offer",
        "guest_name": "Hands Together",
        "name": "Trade Offer",
        "category": "Two Hands",
        "pose_en": "Press your palms together in front of your chest.",
        "cv_signals": ["hands_clasped_together"],
        "urls": ["https://i.imgflip.com/54hjww.jpg"],
        "rank": "#19 Imgflip Top 100",
    },
    {
        "id": "khaby_lame",
        "guest_name": "Open Palms",
        "name": "Khaby Lame",
        "category": "Two Hands",
        "pose_en": "Open both palms below your chin, facing forward.",
        "cv_signals": ["both_palms_open_low"],
        "urls": ["https://i.imgflip.com/5ism8l.jpg"],
        "rank": "Viral TikTok Pose",
    },
    {
        "id": "six_seven_kid",
        "guest_name": "Alternating Palms",
        "name": "6-7 Kid",
        "category": "Two-Hand Motion",
        "pose_en": "Hold both palms up and alternate them up and down.",
        "cv_signals": ["two_open_palms_alternating"],
        "pages": ["https://imgflip.com/memetemplate/606564025/6-7-Kid"],
        "urls": ["https://i.imgflip.com/a14rsp.png"],
        "rank": "Viral 2025-2026",
    },
    {
        "id": "disappointed_fan",
        "guest_name": "Hands on Hips",
        "name": "Disappointed Cricket Fan",
        "category": "Full Body",
        "pose_en": "Place both hands on your hips, elbows out.",
        "cv_signals": ["hands_on_hips"],
        "urls": ["https://i.imgflip.com/3mnrho.jpg"],
        "rank": "Classic Pose Meme",
    },
    {
        "id": "hide_the_pain_harold",
        "guest_name": "Cheers",
        "name": "Hide the Pain Harold",
        "category": "Held Cup",
        "pose_en": "Hold a cup in front of the camera.",
        "cv_signals": ["holding_cup"],
        "urls": ["https://i.imgflip.com/gk5el.jpg"],
        "rank": "#43 Imgflip Top 100",
    },
    # --- 6 Facial Expression Memes (powered by EmotiEffLib ONNX + LibreFace FACS AU + Gaze + Speech Gate) ---
    {
        "id": "the_rock_eyebrow",
        "guest_name": "Eyebrow Raise",
        "name": "The Rock Eyebrow Raise",
        "category": "Facial Expressions",
        "pose_en": "Raise one eyebrow while keeping the other lowered or neutral.",
        "cv_signals": ["asymmetric_eyebrow_raise", "libreface_au1_au2"],
        "urls": ["https://i.imgflip.com/5xpmus.png"],
        "rank": "Viral Reaction",
    },
    {
        "id": "monkey_puppet",
        "guest_name": "Side Glance",
        "name": "Monkey Puppet (Side Eye)",
        "category": "Facial Expressions",
        "pose_en": "Keep your head straight and look sharply left or right.",
        "cv_signals": ["extreme_side_eye_gaze"],
        "urls": ["https://i.imgflip.com/2gnnjh.jpg"],
        "rank": "#18 Imgflip Top 100",
    },
    {
        "id": "surprised_pikachu",
        "guest_name": "Surprised Face",
        "name": "Surprised Pikachu",
        "category": "Facial Expressions",
        "pose_en": "Hold your mouth in an O shape, open your eyes wide and raise your eyebrows.",
        "cv_signals": ["emotion_surprise", "libreface_au5_au26"],
        "urls": ["https://i.imgflip.com/2kbn1e.jpg"],
        "rank": "#31 Imgflip Top 100",
    },
    {
        "id": "speed_trying_not_to_laugh",
        "guest_name": "Hold Back a Laugh",
        "name": "IShowSpeed (Holding Back Laughter)",
        "category": "Facial Expressions",
        "pose_en": "Squeeze your eyes shut and press your lips together as if holding back laughter.",
        "cv_signals": ["eyes_squint_shut", "libreface_au23_au24"],
        "urls": ["https://i.imgflip.com/a9zzjo.jpg"],
        "rank": "Viral TikTok / Stream",
    },
    {
        "id": "megamind_no_bitches",
        "guest_name": "Close-up Pose",
        "name": "Megamind Peeking",
        "category": "Facial Expressions",
        "pose_en": "Lean close to the camera, tilt your head slightly down and look up with raised eyebrows.",
        "cv_signals": ["close_face_zoom", "brow_raise_pitch_down"],
        "urls": ["https://i.imgflip.com/65939r.jpg"],
        "rank": "Viral Reaction",
    },
    {
        "id": "chill_guy",
        "guest_name": "Relaxed Smile",
        "name": "Just a Chill Guy",
        "category": "Facial Expressions",
        "pose_en": "Close your lips and hold a relaxed, subtle smile.",
        "cv_signals": ["closed_lip_smirk", "libreface_au12_calm"],
        "urls": ["https://i.imgflip.com/9axcnp.jpg"],
        "rank": "Viral 2024-2025",
    },
]


def extract_og_image(page_url: str, session: requests.Session) -> str | None:
    try:
        r = session.get(page_url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return None
        for pat in [
            r'<meta\s+property="og:image"\s+content="(https?://[^"]+)"',
            r'<meta\s+content="(https?://[^"]+)"\s+property="og:image"',
        ]:
            m = re.search(pat, r.text, re.IGNORECASE)
            if m:
                return m.group(1).replace("i.imgflip.com/2/", "i.imgflip.com/")
    except Exception:
        pass
    return None


def download_and_save(
    url: str,
    out_base: Path,
    session: requests.Session,
    crop_bottom_px: int = 0,
) -> tuple[Path, int, int] | None:
    try:
        r = session.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200 or len(r.content) < 2000:
            return None
        arr = np.frombuffer(r.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        if crop_bottom_px > 0 and img.shape[0] > crop_bottom_px + 50:
            img = img[:-crop_bottom_px, :]
            out_path = out_base.with_suffix(".jpg")
            cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
        else:
            ext = ".png" if url.lower().split("?")[0].endswith(".png") else ".jpg"
            out_path = out_base.with_suffix(ext)
            out_path.write_bytes(r.content)
        h, w = img.shape[:2]
        return out_path, w, h
    except Exception as e:
        print(f"  [warn] download error for {url}: {e}")
        return None


def build_contact_sheet(
    entries: list[dict],
    out_path: Path,
    start_num: int = 1,
    cols: int = 5,
    cell_w: int = 300,
    cell_h: int = 270,
):
    if not entries:
        return
    rows = (len(entries) + cols - 1) // cols
    label_h = 46
    canvas = np.full((rows * (cell_h + label_h), cols * cell_w, 3), 20, dtype=np.uint8)

    for idx, entry in enumerate(entries):
        num = start_num + idx
        r, c = divmod(idx, cols)
        img = cv2.imread(str(BASE_DIR / entry["file"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        scale = min((cell_w - 16) / iw, (cell_h - 16) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

        x0 = c * cell_w + (cell_w - nw) // 2
        y0 = r * (cell_h + label_h) + (cell_h - nh) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

        ly = r * (cell_h + label_h) + cell_h
        cv2.rectangle(canvas, (c * cell_w + 4, ly), ((c + 1) * cell_w - 4, ly + label_h - 4), (34, 38, 52), -1)
        title = f"#{num} {entry['name']}"[:30]
        sub = f"{entry['id']} | {entry['width']}x{entry['height']}"[:34]
        cv2.putText(canvas, title, (c * cell_w + 10, ly + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, sub, (c * cell_w + 10, ly + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 200, 110), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    # Keep cached images in memes/ across branches so switching branches never requires re-downloading
    session = requests.Session()
    catalog = []

    for item in MEME_SOURCES:
        mid = item["id"]
        existing = None
        for ext in (".png", ".jpg"):
            p = MEMES_DIR / f"{mid}{ext}"
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    existing = (p, img.shape[1], img.shape[0])
                    break

        if existing is not None:
            out_path, w, h = existing
            used_url = item.get("urls", [""])[0]
            print(f"Cached   [{mid}] -> {out_path.name} ({w}x{h})")
        else:
            print(f"Fetching [{mid}] {item['name']}...")
            candidate_urls = list(item.get("urls", []))
            for page in item.get("pages", []):
                u = extract_og_image(page, session)
                if u:
                    candidate_urls.append(u)
            result = None
            used_url = None
            for u in candidate_urls:
                res = download_and_save(u, MEMES_DIR / mid, session, crop_bottom_px=item.get("crop_bottom_px", 0))
                if res is not None:
                    result = res
                    used_url = u
                    break
            if result is None:
                print(f"  FAILED: {mid}")
                continue
            out_path, w, h = result
            print(f"  OK -> {out_path.name} ({w}x{h})")

        catalog.append(
            {
                "id": mid,
                "name": item["name"],
                "guest_name": item["guest_name"],
                "category": item["category"],
                "rank": item["rank"],
                "pose_en": item["pose_en"],
                "cv_signals": item["cv_signals"],
                "url": used_url,
                "file": str(out_path.relative_to(BASE_DIR)),
                "width": w,
                "height": h,
            }
        )

    catalog_path = BASE_DIR / "memes_catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal ready: {len(catalog)}/{len(MEME_SOURCES)} memes -> {catalog_path}")

    for old_sheet in BASE_DIR.glob("preview_sheet_*.jpg"):
        old_sheet.unlink()
    sheet_path = BASE_DIR / "preview_sheet_1.jpg"
    build_contact_sheet(catalog, sheet_path, start_num=1, cols=5)
    print(f"Saved preview sheet: {sheet_path}")


if __name__ == "__main__":
    main()
