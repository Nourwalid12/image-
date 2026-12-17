"""
record_clip.py - record one of the 6 scenario clips from your webcam.

  python record_clip.py --scenario 1            (records ~25 s into clips/scenario_01_warmup.mp4)
  python record_clip.py --scenario 3 --seconds 30 --cam 1
  python record_clip.py --out clips/my_test.mp4 --seconds 20   (your own test clip, does NOT touch
                                                               the 6 scored clips)

Press SPACE to start the 3-second countdown, 'q' to stop early / quit.
"""
import argparse
import time

import cv2

from tracker import SCENARIOS, clip_paths, open_camera

HINTS = {1: "2 objects, good light, no overlap, steady pace",
         2: "2-3 objects/people in near-identical colors",
         3: "objects cross or briefly overlap each other",
         4: "toggle a lamp / move near a window mid-run",
         5: "one object leaves frame, a new one enters part-way",
         6: "fast motion: quick arm wave, fast walk-through"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, choices=SCENARIOS)
    ap.add_argument("--out", help="save to this file instead of a scenario clip")
    ap.add_argument("--seconds", type=int, default=25)
    ap.add_argument("--cam", type=int, default=0)
    a = ap.parse_args()
    if a.out:
        from pathlib import Path
        out_path = Path(a.out)
    elif a.scenario:
        out_path, _ = clip_paths(a.scenario)
    else:
        raise SystemExit("Give --scenario N or --out my_clip.mp4")
    out_path.parent.mkdir(exist_ok=True)

    cap = open_camera(a.cam)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try --cam 1, and close other apps using it.")
    title = f"Scenario {a.scenario}: {SCENARIOS[a.scenario]}" if a.scenario else f"Test clip: {out_path.name}"
    hint = HINTS[a.scenario] if a.scenario else "your own test: objects you want to check"
    print(title, "-", hint, "\nPress SPACE in the preview window to begin.")

    # --- preview until SPACE; also measure the real camera frame rate ---
    count, t0, fps = 0, time.time(), 30.0
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Camera returned no frames.")
        count += 1
        if time.time() - t0 > 1.0:
            fps, count, t0 = count / (time.time() - t0), 0, time.time()
        view = frame.copy()
        cv2.putText(view, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(view, hint, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(view, "SPACE = start   q = quit", (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("record", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            return
        if k == 32:
            break

    h, w = frame.shape[:2]
    fps = max(5.0, min(fps, 60.0))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # --- 3-second countdown (not recorded), then record ---
    t_end = time.time() + 3
    while time.time() < t_end:
        ok, frame = cap.read()
        cv2.putText(frame, f"Starting in {int(t_end - time.time()) + 1}", (200, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.imshow("record", frame)
        cv2.waitKey(1)

    t_start = time.time()
    while time.time() - t_start < a.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)                         # save the clean frame
        view = frame.copy()
        cv2.circle(view, (20, 20), 8, (0, 0, 255), -1)
        cv2.putText(view, f"REC {time.time() - t_start:4.1f}s", (35, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("record", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {out_path}  ({fps:.1f} fps)")


if __name__ == "__main__":
    main()
