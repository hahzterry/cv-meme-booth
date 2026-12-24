# Validation and launch checklist

## Checks completed during this upgrade

- All Python source parsed / compiled successfully.
- Browser controller and phone JavaScript pass Node syntax checks; macOS/Linux shell launchers pass Bash syntax checks.
- English localization audit: no accented Vietnamese or identified transliterated Vietnamese launch messages remain in the distributed text/source files. Original filenames and model/reference names are preserved where required for compatibility.
- All 21 catalog entries verified against the bundled images and actual pixel dimensions. Required HTML element IDs checked against JavaScript references.
- Real local HTTP server exercised with a synthetic frame and a substitute JPEG encoder (OpenCV was unavailable here). Verified 21 entries; valid local commands; rejection of cross-origin and incorrectly typed control requests; rejection of missing, placeholder and stale camera frames; valid JPEG capture.
- Mock DOM-controller test passed for loading all entries, guest/reference views, search, facial-expression filtering, session state, countdown capture, preview, card-export handler and close.
- The browser executable available in this environment could not launch; visual layout, Safari compatibility, actual webcam and phone streaming, physical printing, detector accuracy and model download availability have not been tested on real devices.

## Verify on your Mac

```sh
python3 run.py --setup-only
python3 run.py
```

1. Check live video and pose detection with real lighting and at the intended event camera distance.
2. Test search, preview, neutral calibration and each pose category.
3. Take a photo without a match and another with an active match. Download JPG and card PNG; verify the latter is 750 × 1050 pixels and inspect cropping.
4. Shrink the browser to a narrow phone-size window. Check the camera selector, layout, buttons, filters and dialog.
5. Use a phone QR on a trusted local network. Start, flip and stop the camera; confirm that photos cannot be captured while disconnected.
6. Verify print margins and color on the actual hardware before accepting paid bookings.
7. Review applicable image/model licenses, consent and retention practices.

Optional local tests (after setup):

```sh
.venv/bin/python tests/test_studio_api.py
.venv/bin/python tests/test_detector.py
node tests/test_web_controller.cjs
```

The Node test uses mocked browser elements; it does not require Node at runtime. On an environment with Pillow/NumPy but without OpenCV, `python3 tests/test_studio_api.py --mock-encoder` exercises only the HTTP and JPEG pipeline with a substitute encoder.

## Catalog-first revision

- Validated all 21 static catalog entries and image bytes, including copies in the portable web folder.
- Node mock test verifies that all 21 appear immediately, preview works before connection, camera controls are disabled offline, guest/reference mode switches and filtering work, and disconnect preserves the catalog.
- Re-ran the synthetic-frame Python HTTP API test successfully. The original detector hardware and real-browser verification limits above remain.
