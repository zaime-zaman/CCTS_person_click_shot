import os
import sys
import subprocess
import cv2
import math
import threading
import numpy as np
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# detection & pose imports
from ultralytics import YOLO
import mediapipe as mp

# ----------------- CONFIG -----------------
VIDEO_PATH = "videos/scene.mp4"    # change to your file
WINDOW_NAME = "CCTS Video - Click to mark shot (q to quit)"
DISPLAY_SIZE = (1280, 720)         # window size for display

RESULTS_DIR = "results"
REPORTS_DIR = "reports"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

AUTO_PRINT = False   # set True to auto-print (Windows will use os.startfile)
# ------------------------------------------

# initialize models (YOLO for person, MediaPipe for pose)
yolo = YOLO("yolov8n.pt")  # lightweight, change if you prefer other weights
mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(static_image_mode=False,
                            model_complexity=1,
                            enable_segmentation=False,
                            min_detection_confidence=0.4,
                            min_tracking_confidence=0.4)

# shared state
click_event = None
click_lock = threading.Lock()
killed_log = []


def generate_pdf_report(entry_list):
    """Generate one combined PDF that contains all entries in entry_list."""
    # make sure reports folder exists
    os.makedirs(REPORTS_DIR, exist_ok=True)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pdf_path = os.path.join(REPORTS_DIR, f"report_{ts}.pdf")

    c = canvas.Canvas(pdf_path, pagesize=A4)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, 820, "CCTS Shot Report")

    c.setFont("Helvetica", 12)
    c.drawString(40, 800, f"Generated: {ts}")

    y = 780
    for e in entry_list:
        line = f"Frame {e['frame']} | Person {e['person_id']} | Part: {e['body_part']} | Killed: {e['killed']}"
        c.drawString(40, y, line)
        y -= 18

        # embed image for each entry (if exists)
        if 'image_path' in e and e['image_path'] and os.path.exists(e['image_path']):
            try:
                # place image and move y down
                # if not enough vertical space, start new page first
                if y - 200 < 60:
                    c.showPage()
                    y = 800
                c.drawImage(e['image_path'], 40, y - 200, width=400, height=200)
                y -= 210
            except Exception as ex:
                c.drawString(40, y, f"[Could not embed image: {ex}]")
                y -= 20

        # add a new page if space runs out for next entry
        if y < 120:
            c.showPage()
            y = 800

    c.save()
    print(f"[INFO] PDF saved: {pdf_path}")

    # optional printing
    if AUTO_PRINT:
        try:
            if sys.platform.startswith("win"):
                os.startfile(pdf_path, "print")
            else:
                subprocess.run(["lp", pdf_path], check=False)
        except Exception as e:
            print("[WARN] Print failed:", e)

    return pdf_path


def landmarks_to_pixels(landmarks, bbox_w, bbox_h, bbox_x, bbox_y):
    """
    Convert normalized landmark coords (0-1, relative to cropped ROI) to pixel coords in original frame.
    We supply bbox (x,y top-left) and bbox size to map back.
    """
    pts = {}
    for idx, lm in enumerate(landmarks.landmark):
        px = int(bbox_x + lm.x * bbox_w)
        py = int(bbox_y + lm.y * bbox_h)
        pts[idx] = (px, py)
    return pts


def point_distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def determine_body_part_and_lethality(full_frame, click_xy, person_bbox):
    """
    full_frame: original full-resolution frame (H,W,3)
    click_xy: (x_orig, y_orig) in original frame coords
    person_bbox: (x1,y1,x2,y2) in original frame coords
    Returns: dict with body_part, killed(bool), annotated_frame_path
    """
    x1, y1, x2, y2 = person_bbox
    w = x2 - x1
    h = y2 - y1
    # crop person region with padding
    pad = 10
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(full_frame.shape[1], x2 + pad)
    cy2 = min(full_frame.shape[0], y2 + pad)
    crop = full_frame[cy1:cy2, cx1:cx2].copy()
    if crop.size == 0:
        return {'body_part': 'unknown', 'killed': False, 'annot_path': None}

    # run mediapipe pose on the cropped person (convert color)
    image_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(image_rgb)

    # map click to original, then relative to crop
    click_x, click_y = click_xy
    rel_x = click_x - cx1
    rel_y = click_y - cy1

    if not results.pose_landmarks:
        # fallback: use bbox proportions: if click in upper 22% => head, upper 50% => upper torso, else lower
        rel_norm_y = rel_y / max(1, (cy2 - cy1))
        if rel_norm_y < 0.22:
            body_part = 'head'
            killed = True
        elif rel_norm_y < 0.5:
            body_part = 'upper_torso'
            killed = True
        elif rel_norm_y < 0.8:
            body_part = 'lower_torso'
            killed = False
        else:
            body_part = 'limb'
            killed = False
    else:
        # convert landmarks relative-to-crop to pixel coords in crop, then to full frame
        pts = landmarks_to_pixels(results.pose_landmarks, cx2 - cx1, cy2 - cy1, cx1, cy1)
        # HEAD detection: check nose/eyes/ears (MediaPipe indices)
        head_indices = [0, 1, 2, 3, 4, 5, 6]  # nose, eyes area
        HEAD_THRESHOLD = int(min(w, h) * 0.08)  # tuneable
        for idx in head_indices:
            if idx in pts:
                if point_distance(pts[idx], (click_x, click_y)) <= HEAD_THRESHOLD:
                    # annotate and return directly
                    color = (0, 0, 255)
                    annotated = full_frame.copy()
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
                    cv2.circle(annotated, (click_x, click_y), 12, color, -1)
                    cv2.putText(annotated, "head | KILLED", (click_x + 10, click_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    annot_path = os.path.join(RESULTS_DIR, f"annot_{ts}.jpg")
                    cv2.imwrite(annot_path, annotated)
                    return {'body_part': 'head', 'killed': True, 'annot_path': annot_path}

        # TORSO detection using shoulders and hips
        needed = [11, 12, 23, 24]  # left_shoulder, right_shoulder, left_hip, right_hip
        if all(i in pts for i in needed):
            left_sh = pts[11]; right_sh = pts[12]; left_hip = pts[23]; right_hip = pts[24]
            # simple rectangle check
            xs = [left_sh[0], right_sh[0], left_hip[0], right_hip[0]]
            ys = [left_sh[1], right_sh[1], left_hip[1], right_hip[1]]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            if xmin <= click_x <= xmax and ymin <= click_y <= ymax:
                # decide upper vs lower torso by y position
                mid_y = (left_sh[1] + right_sh[1]) / 2 + (left_hip[1] + right_hip[1]) / 4
                if click_y <= mid_y:
                    color = (0, 0, 255)
                    annotated = full_frame.copy()
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
                    cv2.circle(annotated, (click_x, click_y), 12, color, -1)
                    cv2.putText(annotated, "upper_torso | KILLED", (click_x + 10, click_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    annot_path = os.path.join(RESULTS_DIR, f"annot_{ts}.jpg")
                    cv2.imwrite(annot_path, annotated)
                    return {'body_part': 'upper_torso', 'killed': True, 'annot_path': annot_path}
                else:
                    color = (0, 255, 0)
                    annotated = full_frame.copy()
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
                    cv2.circle(annotated, (click_x, click_y), 12, color, -1)
                    cv2.putText(annotated, "lower_torso | HIT", (click_x + 10, click_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    annot_path = os.path.join(RESULTS_DIR, f"annot_{ts}.jpg")
                    cv2.imwrite(annot_path, annotated)
                    return {'body_part': 'lower_torso', 'killed': False, 'annot_path': annot_path}

        # otherwise limb or unknown
        body_part = 'limb_or_other'
        killed = False

    # annotate and save image for report (fallback)
    annotated = full_frame.copy()
    color = (0, 0, 255) if killed else (0, 255, 0)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
    cv2.circle(annotated, (click_x, click_y), 12, color, -1)
    cv2.putText(annotated, f"{body_part} | {'KILLED' if killed else 'HIT'}",
                (click_x + 10, click_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    annot_path = os.path.join(RESULTS_DIR, f"annot_{ts}.jpg")
    cv2.imwrite(annot_path, annotated)
    return {'body_part': body_part, 'killed': killed, 'annot_path': annot_path}


# Mouse callback: store click (display coords)
def on_mouse(event, x, y, flags, param):
    global click_event
    if event == cv2.EVENT_LBUTTONDOWN:
        with click_lock:
            click_event = {'x_disp': x, 'y_disp': y}
        print(f"[CLICK] display coords: {x},{y}")


def process_click_event(event_data, frame_orig, display_size, orig_size, detections, frame_no):
    """
    Map display click to original frame coords, find which person bbox contains it, run body part logic,
    append to killed_log (no per-event PDF generation).
    """
    # map display coords back to original frame coords
    disp_w, disp_h = display_size
    orig_w, orig_h = orig_size
    scale_x = orig_w / float(disp_w)
    scale_y = orig_h / float(disp_h)
    x_orig = int(event_data['x_disp'] * scale_x)
    y_orig = int(event_data['y_disp'] * scale_y)
    print(f"[INFO] mapped to original coords: {x_orig},{y_orig}")

    # detections: list of boxes (x1,y1,x2,y2)
    hit_person = None
    for pid, box in enumerate(detections, start=1):
        x1, y1, x2, y2 = map(int, box)
        if x1 <= x_orig <= x2 and y1 <= y_orig <= y2:
            hit_person = (pid, (x1, y1, x2, y2))
            break

    if not hit_person:
        print("[INFO] Click not inside any detected person bbox.")
        return

    pid, bbox = hit_person
    res = determine_body_part_and_lethality(frame_orig, (x_orig, y_orig), bbox)
    entry = {
        'frame': frame_no,
        'person_id': pid,
        'body_part': res.get('body_part', 'unknown'),
        'killed': res.get('killed', False),
        'image_path': res.get('annot_path')
    }
    killed_log.append(entry)
    print(f"[RESULT] Frame {frame_no} | Person {pid} | Part: {entry['body_part']} | Killed: {entry['killed']}")
    # NOTE: do NOT generate per-event PDF here; we generate one combined PDF at the end.


def main():
    global click_event, killed_log
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Could not open video:", VIDEO_PATH)
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("[INFO] Video resolution:", orig_w, orig_h)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_SIZE[0], DISPLAY_SIZE[1])
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    frame_no = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Video ended.")
            break
        frame_no += 1

        # run person detection on original frame (YOLO expects original)
        results = yolo(frame, imgsz=640, verbose=False)
        boxes = []
        if len(results) > 0:
            for box in results[0].boxes:
                cls = int(box.cls.cpu().numpy()) if hasattr(box, 'cls') else None
                if cls == 0 or cls is None:
                    xyxy = box.xyxy.cpu().numpy().flatten()[:4]
                    boxes.append(xyxy)

        # create display frame
        disp = cv2.resize(frame, DISPLAY_SIZE)
        # draw boxes on display (map box coords to display space)
        scale_x = DISPLAY_SIZE[0] / float(orig_w)
        scale_y = DISPLAY_SIZE[1] / float(orig_h)
        for i, b in enumerate(boxes, start=1):
            x1, y1, x2, y2 = map(int, b)
            dx1 = int(x1 * scale_x); dy1 = int(y1 * scale_y)
            dx2 = int(x2 * scale_x); dy2 = int(y2 * scale_y)
            cv2.rectangle(disp, (dx1, dy1), (dx2, dy2), (0, 255, 0), 2)
            cv2.putText(disp, f"P{i}", (dx1, max(12, dy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # show frame
        info_txt = f"Frame {frame_no}"
        cv2.putText(disp, info_txt, (10, DISPLAY_SIZE[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow(WINDOW_NAME, disp)
        key = cv2.waitKey(1) & 0xFF

        # process click if occurred
        with click_lock:
            if click_event:
                # copy and clear
                ev = click_event.copy()
                click_event = None
                # spawn thread to avoid blocking main loop
                t = threading.Thread(target=process_click_event, args=(ev, frame.copy(), DISPLAY_SIZE, (orig_w, orig_h), boxes, frame_no), daemon=True)
                t.start()

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    # close pose detector
    pose_detector.close()
    # generate final accumulated report if any shots were recorded
    if killed_log:
        print(f"[INFO] Generating final report with {len(killed_log)} shots...")
        generate_pdf_report(killed_log)
    else:
        print("[INFO] No shots recorded. Skipping report.")


if __name__ == "__main__":
    main()
