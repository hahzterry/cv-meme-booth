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
        "name": "Absolute Cinema",
        "category": "2 Tay",
        "pose_vi": "Giơ 2 tay cao ngang vai/đầu, dang rộng, xòe lòng bàn tay",
        "cv_signals": ["hands_both_raised", "open_palms"],
        "urls": ["https://i.imgflip.com/8d30zh.jpg"],
        "crop_bottom_px": 24,
        "rank": "#26 Imgflip Top 100",
    },
    {
        "id": "shocked_black_guy",
        "name": "Shocked Black Guy",
        "category": "2 Tay + Đầu",
        "pose_vi": "Đưa 2 tay ôm sát 2 bên đầu (có thể há miệng thêm)",
        "cv_signals": ["hands_on_head"],
        "urls": ["https://i.imgflip.com/70zwl9.jpg"],
        "rank": "Viral Reaction",
    },
    {
        "id": "thinking_monkey",
        "name": "Thinking Monkey",
        "category": "1 Tay + Mặt",
        "pose_vi": "Đặt ngón trỏ nghiêng/ngang chạm khóe miệng hoặc cằm",
        "cv_signals": ["index_finger_near_mouth"],
        "urls": ["https://i.imgflip.com/9nbsq2.jpg"],
        "rank": "Viral TikTok / CV Filter",
    },
    {
        "id": "shushing",
        "name": "Shushing Face",
        "category": "1 Tay + Mặt",
        "pose_vi": "Đặt ngón trỏ dựng thẳng đứng ngay giữa môi (suỵt)",
        "cv_signals": ["shush_finger_on_lips"],
        "urls": ["https://i.imgflip.com/8e78zr.png"],
        "rank": "Viral Gesture Meme",
    },
    {
        "id": "roll_safe",
        "name": "Roll Safe (Think About It)",
        "category": "1 Tay + Mặt",
        "pose_vi": "Chỉ ngón trỏ chạm vào vùng thái dương",
        "cv_signals": ["index_finger_at_temple"],
        "urls": ["https://i.imgflip.com/1h7in3.jpg"],
        "rank": "#45 Imgflip Top 100",
    },
    {
        "id": "thumbs_up_cat",
        "name": "Thumbs Up Cat",
        "category": "Cử Chỉ 1 Tay",
        "pose_vi": "Giơ ngón cái hướng thẳng lên (Thumbs Up)",
        "cv_signals": ["thumbs_up"],
        "urls": ["https://i.imgflip.com/5mk8ll.jpg"],
        "rank": "Viral Cat Reaction",
    },
    {
        "id": "peace_out",
        "name": "Peace Out (Vanishing Guy)",
        "category": "Cử Chỉ 1 Tay",
        "pose_vi": "Giơ 2 ngón trỏ + giữa chữ V (Peace Sign)",
        "cv_signals": ["peace_sign"],
        "urls": ["https://i.imgflip.com/5k0n9q.jpg"],
        "rank": "Classic Gesture Meme",
    },
    {
        "id": "success_kid",
        "name": "Success Kid",
        "category": "Cử Chỉ 1 Tay",
        "pose_vi": "Nắm chặt nắm đấm (Fist Pump) giơ lên trước ngực",
        "cv_signals": ["closed_fist_near_chest"],
        "urls": ["https://imgflip.com/s/meme/Success-Kid-Original.jpg"],
        "rank": "Classic Gesture Meme",
    },
    {
        "id": "leo_pointing",
        "name": "Leonardo DiCaprio Pointing",
        "category": "Cử Chỉ 1 Tay",
        "pose_vi": "Chỉ 1 ngón trỏ ra xa mặt về phía trước / sang bên",
        "cv_signals": ["pointing_forward"],
        "urls": ["https://i.imgflip.com/3vtsmc.jpg"],
        "rank": "Classic Pose Meme",
    },
    {
        "id": "one_does_not_simply",
        "name": "One Does Not Simply",
        "category": "Cử Chỉ 1 Tay",
        "pose_vi": "Chụm đầu ngón cái + ngón trỏ thành vòng tròn (OK)",
        "cv_signals": ["pinch_ok_gesture"],
        "urls": ["https://i.imgflip.com/1bij.jpg"],
        "rank": "#22 Imgflip Top 100",
    },
    {
        "id": "trade_offer",
        "name": "Trade Offer",
        "category": "2 Tay",
        "pose_vi": "Chắp 2 bàn tay sát vào nhau trước ngực",
        "cv_signals": ["hands_clasped_together"],
        "urls": ["https://i.imgflip.com/54hjww.jpg"],
        "rank": "#19 Imgflip Top 100",
    },
    {
        "id": "khaby_lame",
        "name": "Khaby Lame",
        "category": "2 Tay",
        "pose_vi": "Xòe 2 lòng bàn tay thấp dưới cằm hướng về trước",
        "cv_signals": ["both_palms_open_low"],
        "urls": ["https://i.imgflip.com/5ism8l.jpg"],
        "rank": "Viral TikTok Pose",
    },
    {
        "id": "six_seven_kid",
        "name": "6-7 Kid",
        "category": "Chuyển Động 2 Tay",
        "pose_vi": "Giơ 2 lòng bàn tay ngửa nhấp lên–xuống luân phiên",
        "cv_signals": ["two_open_palms_alternating"],
        "pages": ["https://imgflip.com/memetemplate/606564025/6-7-Kid"],
        "urls": ["https://i.imgflip.com/a14rsp.png"],
        "rank": "Viral 2025-2026",
    },
    {
        "id": "disappointed_fan",
        "name": "Disappointed Cricket Fan",
        "category": "Dáng Toàn Thân",
        "pose_vi": "Chống 2 tay lên hông (khuỷu tay cong rộng ra 2 bên)",
        "cv_signals": ["hands_on_hips"],
        "urls": ["https://i.imgflip.com/3mnrho.jpg"],
        "rank": "Classic Pose Meme",
    },
    {
        "id": "hide_the_pain_harold",
        "name": "Hide the Pain Harold",
        "category": "Vật Thể (Cầm Ly)",
        "pose_vi": "Cầm ly / cốc nước giơ lên trước camera (YOLO bắt ly)",
        "cv_signals": ["holding_cup"],
        "urls": ["https://i.imgflip.com/gk5el.jpg"],
        "rank": "#43 Imgflip Top 100",
    },
    # --- 6 Facial Expression Memes (powered by EmotiEffLib ONNX + LibreFace FACS AU + Gaze + Speech Gate) ---
    {
        "id": "the_rock_eyebrow",
        "name": "The Rock Eyebrow Raise",
        "category": "Biểu Cảm Mặt",
        "pose_vi": "Nhướn cao 1 bên lông mày, bên kia hạ/giữ nguyên (AU1/AU2 lệch bên)",
        "cv_signals": ["asymmetric_eyebrow_raise", "libreface_au1_au2"],
        "urls": ["https://i.imgflip.com/5xpmus.png"],
        "rank": "Viral Reaction",
    },
    {
        "id": "monkey_puppet",
        "name": "Monkey Puppet (Side Eye)",
        "category": "Biểu Cảm Mặt",
        "pose_vi": "Giữ đầu thẳng nhưng liếc tròng mắt mạnh sang trái hoặc phải",
        "cv_signals": ["extreme_side_eye_gaze"],
        "urls": ["https://i.imgflip.com/2gnnjh.jpg"],
        "rank": "#18 Imgflip Top 100",
    },
    {
        "id": "surprised_pikachu",
        "name": "Surprised Pikachu",
        "category": "Biểu Cảm Mặt",
        "pose_vi": "Há miệng chữ O giữ yên + trợn mắt & nhướn mày (Surprise + AU5/AU26)",
        "cv_signals": ["emotion_surprise", "libreface_au5_au26"],
        "urls": ["https://i.imgflip.com/2kbn1e.jpg"],
        "rank": "#31 Imgflip Top 100",
    },
    {
        "id": "speed_trying_not_to_laugh",
        "name": "IShowSpeed (Nhịn Cười)",
        "category": "Biểu Cảm Mặt",
        "pose_vi": "Nhắm tịt / nheo chặt 2 mắt + bậm chặt môi nhịn cười (AU6/AU7 + AU23/AU24)",
        "cv_signals": ["eyes_squint_shut", "libreface_au23_au24"],
        "urls": ["https://i.imgflip.com/a9zzjo.jpg"],
        "rank": "Viral TikTok / Stream",
    },
    {
        "id": "megamind_no_bitches",
        "name": "Megamind Peeking",
        "category": "Biểu Cảm Mặt",
        "pose_vi": "Ghé sát mặt vào gần camera + cúi nhẹ đầu nhìn lên & nhướn mày (AU1/AU2)",
        "cv_signals": ["close_face_zoom", "brow_raise_pitch_down"],
        "urls": ["https://i.imgflip.com/65939r.jpg"],
        "rank": "Viral Reaction",
    },
    {
        "id": "chill_guy",
        "name": "Just a Chill Guy",
        "category": "Biểu Cảm Mặt",
        "pose_vi": "Khép kín môi và cười mỉm nhẹ bình thản (AU12 nhẹ, AU25=0, giữ yên)",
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
                "category": item["category"],
                "rank": item["rank"],
                "pose_vi": item["pose_vi"],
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
