# Meme Booth Studio — English Edition

A local, interactive photo booth built on Minh Tran’s CV Meme Booth project. The upgraded web studio combines computer-vision pose matching with a guest-ready photo workflow.

## Quick start on Mac (Intel or Apple Silicon)

1. Extract the ZIP into Downloads and open the extracted folder.
2. Open Terminal in that folder (or type `cd ` and drag the folder into Terminal).
3. Run:

   ```sh
   python3 run.py --setup-only
   python3 run.py
   ```

The launcher uses a project-local Python 3.12 environment if needed. Python 3.15 is not supported by this project's pinned dependencies; you do not need to downgrade your system Python. If no compatible Python/uv is installed, the launcher asks before running the official uv installer. You can instead install uv yourself from its official website (https://docs.astral.sh/uv/) before running the setup.

First-time setup downloads dependencies and eight AI model files, so internet access and disk space are required. No Node.js/npm or FFmpeg installation is required for this app. The 21 reference images and English catalog are bundled; setup does not download missing reference art.

Once launched, open **http://127.0.0.1:8765** if your browser does not open automatically. Allow camera access for Terminal or your Python app in **System Settings → Privacy & Security → Camera** if requested. Quit other applications using the webcam. Stop the booth in Terminal with Ctrl+C.

If a compatible dependency wheel is not available on your Mac, use the error output to troubleshoot rather than upgrading all Homebrew packages. The original project targets 64-bit Python 3.11–3.12; model/dependency availability varies by platform.

## How to use the studio

- Choose a webcam, camera resolution and detection engine at the top.
- Enter an optional event/company name. Meme reference demo is the default, displaying the full visual catalog. Guest portrait mode is an optional neutral-name view that hides reference artwork. Captured photos and cards exclude meme artwork in both modes.
- Pick a pose or expression; hold it briefly until matched. You can preview, train for two seconds, calibrate neutral posture, and filter or search the pose catalog.
- Select **Take photo**, wait for the three-second countdown, then download the original JPEG or a 750 × 1050 px trading-card PNG. The card uses the guest's actual portrait, neutral pose label and optional event name. A close-up card crop is intentional. Retake as needed.
- Photos are not automatically written by the web capture flow; the browser handles downloadable files. The desktop snapshot shortcut retains the original on-disk snapshot functionality.
- Guest mode applies to the web studio. The original native OpenCV desktop interface is a demo and can still show reference artwork.

## Phone camera

Choose Camera → Phone · QR, then use **Use phone camera**. Scan the local HTTPS QR code with your phone on the same trusted Wi-Fi network. Confirm that the address shown is the booth computer; the built-in local HTTPS certificate is self-signed. Allow camera access and tap Start streaming camera. Use Stop streaming before closing the page. Stop the phone server from the booth when finished. Never expose this server to the public internet or an untrusted network. macOS can also use Continuity Camera if available.

The Android USB/scrcpy option is Linux-only; it is not the required setup on Mac.

## Other commands

```sh
python3 run.py --help
python3 run.py --no-open
python3 run.py --app
python3 run.py --desktop
python3 run.py --port 8877
```

Live recognition is a Python camera/CV application. The web folder can be opened directly or served as a static preview, with all 21 bundled references, filters and offline preview dialogs; live camera controls require the local Python server. Do not expose live operator endpoints publicly.

## What's inside

- MediaPipe gesture, face and body landmarks
- YOLO cup detection, ONNX facial-expression models and personal pose training
- Hybrid / automatic / personal detection modes
- 21 English pose descriptions; search and category filters
- Three display layouts, responsive camera controls and phone-streaming interface
- Countdown capture, preview, retake and local JPEG / PNG downloads
- Local-only server default, snapshot freshness checks and basic cross-origin control protection

## Privacy, licensing and event readiness

The original code is MIT-licensed; see LICENSE. Its original author is Minh Tran. The bundled meme pictures are third-party reference material, not automatically licensed by the source code license. Use your own licensed artwork or guest portrait mode for event workflows; verify rights and permissions for the reference images and each downloaded AI model before commercial deployment. No permissions or commercial license are implied. Ask guests for consent before camera processing and provide a clear way to decline. Avoid storing personal pose profiles across guests; remove any saved profile files after an event if no longer needed.

The pose/confidence values are pattern matches, not measurements of actual thoughts or emotions. This is for entertainment only. A guest can take a photo without a successful match. The phone server is intended for trusted local networks, not multi-tenant or internet deployment.

The exported card is a digital image, not a printer driver. Verify the actual print size, bleed and material requirements in your production software. No automatic printer integration, cloud gallery, QR sharing or payment system has been added.

## Validation

See TESTING.md for the checks performed and real-device verification steps.

## Catalog-first changes

The curated catalog now appears before the live stage when the camera is offline, and below the working live stage when connected. web/catalog.js and web/memes are bundled copies generated from the original catalog and images; synchronize them if you modify the source catalog. Reference mode starts by default; only use reference images for authorized demonstrations.
