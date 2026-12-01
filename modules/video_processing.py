"""Video frame processing with the same detector used for images."""
from __future__ import annotations

import cv2

from modules.detection import detect_objects, count_classes


def _fourcc(code: str):
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def process_video(in_path: str, out_path: str, conf: float = 0.25, stride: int = 5,
                  max_frames: int = 150, progress_cb=None,
                  weights=None, tiling=False, tile_size=640) -> dict:
    """Detect on every `stride`-th frame (boxes reused for skipped frames),
    write an annotated MP4. Returns summary dict. No simulated detections here."""
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        return {"status": "error", "message": "Could not open video file."}
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    writer = cv2.VideoWriter(out_path, _fourcc("mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        return {"status": "error", "message": "Could not create output video writer."}

    n = 0
    detected_frames = 0
    per_class_max: dict[str, int] = {}
    last_annot = None
    mode, message = "unavailable", ""
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if n % stride == 0:
            res = detect_objects(frame, conf=conf, allow_simulated=False, weights=weights, tiling=tiling, tile_size=tile_size)
            mode, message = res["mode"], res["message"]
            last_annot = res["annotated_bgr"]
            if res["detections"]:
                detected_frames += 1
            for k, v in count_classes(res["detections"]).items():
                per_class_max[k] = max(per_class_max.get(k, 0), v)
            writer.write(last_annot)
        else:
            writer.write(last_annot if last_annot is not None else frame)
        n += 1
        if progress_cb:
            progress_cb(min(1.0, n / max(1, min(total, max_frames))))
    cap.release()
    writer.release()
    return {"status": "ok" if mode == "yolo" else "no_model", "mode": mode, "message": message,
            "frames_processed": n, "frames_with_detections": detected_frames,
            "max_objects_per_class_in_a_frame": per_class_max, "output_path": out_path,
            "note": "Annotated with mp4v codec; some browsers cannot play it inline - use the download."}
