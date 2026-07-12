import cv2
import pandas as pd
import numpy as np
import math
import mediapipe as mp
from ultralytics import YOLO
import easyocr
import json
import os
import sys

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

VIDEO_IN      = 'Judge View Analysis/JoyceParker.mp4'
VIDEO_OUT     = 'Judge View Analysis/JoyceParker_overlay.mp4'
ROUND_MAP_OUT = 'Judge View Analysis/round_map.json'

FRAME_SKIP = 1    # process every Nth frame in main pass
YOLO_CONF  = 0.5
POSE_CONF  = 0.5

# ROI for round graphic — bottom-left corner
ROI_TOP    = 0.80
ROI_BOTTOM = 1.00
ROI_LEFT   = 0.00
ROI_RIGHT  = 0.30

# Pre-pass: how often to sample for OCR (every N frames)
# 25 = once per second at 25fps — fast enough to catch round starts/ends
OCR_SAMPLE_N = 25

# ─────────────────────────────────────────────────────────────────────────────
# MEDIAPIPE LANDMARK INDICES
# ─────────────────────────────────────────────────────────────────────────────

L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW,    R_ELBOW    = 13, 14
L_WRIST,    R_WRIST    = 15, 16
L_HIP,      R_HIP      = 23, 24

FIGHTER_COLOURS = [
    {
        'hull':     (0,   80,  255),
        'skeleton': (0,  130,  255),
        'wrist':    (0,   50,  200),
        'vector':   (0,  200,  255),
        'box':      (0,   60,  200),
        'label':    (255, 255, 255),
    },
    {
        'hull':     (255, 160,   0),
        'skeleton': (255, 200,   0),
        'wrist':    (200, 120,   0),
        'vector':   (100, 230,  50),
        'box':      (200, 140,   0),
        'label':    (255, 255, 255),
    },
]

C_OVERLAP = (0, 0, 255)
C_TEXT    = (255, 255, 255)
C_BG      = (0, 0, 0)

# ─────────────────────────────────────────────────────────────────────────────
# PRE-PASS: build round map
# ─────────────────────────────────────────────────────────────────────────────

def build_round_map(video_path, out_path):
    """
    Scans the video sampling every OCR_SAMPLE_N frames.
    Saves a JSON file mapping frame index -> is_active_round (bool).
    Frames between samples inherit the nearest sample's value.
    Only needs to run once per video — subsequent runs load the cached file.
    """
    if os.path.exists(out_path):
        print(f'Round map already exists at {out_path} — loading cached version.')
        print(f'Delete {out_path} to force a rescan.')
        with open(out_path) as f:
            data = json.load(f)
        # JSON keys are strings — convert back to int
        return {int(k): v for k, v in data.items()}

    print(f'\n── PRE-PASS: scanning for active rounds ──')
    print(f'Loading EasyOCR...')
    reader = easyocr.Reader(['en'], gpu=True, verbose=False)

    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)

    samples   = {}   # frame_idx -> True/False
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % OCR_SAMPLE_N == 0:
            h, w = frame.shape[:2]
            y1 = int(h * ROI_TOP);  y2 = int(h * ROI_BOTTOM)
            x1 = int(w * ROI_LEFT); x2 = int(w * ROI_RIGHT)
            roi = frame[y1:y2, x1:x2]
            roi_big = cv2.resize(roi, None, fx=2, fy=2,
                                 interpolation=cv2.INTER_CUBIC)

            results = reader.readtext(roi_big)
            text    = ' '.join([r[1].lower() for r in results])
            active  = 'round' in text or ' rd ' in text or text.startswith('rd')
            samples[frame_idx] = active

            if frame_idx % 500 == 0:
                mins = frame_idx / fps / 60
                print(f'  Scanned frame {frame_idx}/{total} '
                      f'({100*frame_idx//max(total,1)}%) '
                      f'[{mins:.1f} min] — '
                      f'{"ROUND" if active else "break"}')

        frame_idx += 1

    cap.release()

    # Interpolate: frames between samples inherit the sample value
    # (a round doesn't start/stop mid-second)
    round_map = {}
    sample_frames = sorted(samples.keys())
    for i, sf in enumerate(sample_frames):
        next_sf = sample_frames[i + 1] if i + 1 < len(sample_frames) else total
        for f in range(sf, next_sf):
            round_map[f] = samples[sf]

    # Save to disk
    with open(out_path, 'w') as fp:
        json.dump(round_map, fp)

    active_count = sum(round_map.values())
    print(f'\nPre-pass complete.')
    print(f'  Active round frames : {active_count} '
          f'({100*active_count//max(len(round_map),1)}%)')
    print(f'  Non-round frames    : {len(round_map) - active_count}')
    print(f'  Round map saved to  : {out_path}')

    return round_map

# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

def save_calibration_frame(video_path, out_path='round_roi_check.jpg',
                           sample_at_second=300):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * sample_at_second))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print('Could not read calibration frame')
        return
    h, w = frame.shape[:2]
    y1 = int(h * ROI_TOP);  y2 = int(h * ROI_BOTTOM)
    x1 = int(w * ROI_LEFT); x2 = int(w * ROI_RIGHT)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(frame, 'Round ROI', (x1 + 5, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(out_path, frame)
    print(f'Calibration frame saved to {out_path}')

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def draw_label(frame, text, pos, color=C_TEXT, bg=C_BG, scale=0.45, thickness=1):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(pos[0]), int(pos[1])
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 6, y + 2), bg, -1)
    cv2.putText(frame, text, (x + 3, y - 1),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def angle_between(a, b, c):
    ba = np.array(a, float) - np.array(b, float)
    bc = np.array(c, float) - np.array(b, float)
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return math.degrees(math.acos(np.clip(cos_a, -1, 1)))


def hull_iou(hull_a, hull_b, frame_shape):
    def bbox(h):
        x, y, bw, bh = cv2.boundingRect(h)
        return x, y, x + bw, y + bh
    ax1, ay1, ax2, ay2 = bbox(hull_a)
    bx1, by1, bx2, by2 = bbox(hull_b)
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / union if union > 0 else 0.0

# ─────────────────────────────────────────────────────────────────────────────
# CONTOUR LAYER
# ─────────────────────────────────────────────────────────────────────────────

def contour_layer(frame, grey, fighter_boxes, colours_list):
    hulls = []
    for i, (x1, y1, x2, y2) in enumerate(fighter_boxes):
        col      = colours_list[i]
        roi_grey = grey[y1:y2, x1:x2]
        if roi_grey.size == 0:
            hulls.append(None); continue

        blur   = cv2.GaussianBlur(roi_grey, (7, 7), 0)
        _, thr = cv2.threshold(blur, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thr    = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)
        cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            hulls.append(None); continue

        c    = max(cnts, key=cv2.contourArea)
        c   += np.array([[[x1, y1]]])
        hull = cv2.convexHull(c)
        hulls.append(hull)

        cv2.drawContours(frame, [c],    -1, col['hull'], 1)
        cv2.drawContours(frame, [hull], -1, col['hull'], 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col['box'], 1)

        M = cv2.moments(c)
        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            cv2.circle(frame, (cx, cy), 5, col['hull'], -1)
            draw_label(frame, f'F{i+1}', (cx+7, cy), color=col['label'])

    valid_hulls = [h for h in hulls if h is not None]
    if len(valid_hulls) == 2:
        score      = hull_iou(valid_hulls[0], valid_hulls[1], frame.shape)
        label_col  = C_OVERLAP if score > 0.25 else C_TEXT
        draw_label(frame, f'Clinch proxy: {score:.2f}',
                   (10, frame.shape[0] - 20), color=label_col)
    return hulls

# ─────────────────────────────────────────────────────────────────────────────
# POSE LAYER
# ─────────────────────────────────────────────────────────────────────────────

mp_pose = mp.solutions.pose

def pose_layer(frame, rgb, fighter_boxes, pose_instances, colours_list):
    geo_list = []
    for i, (x1, y1, x2, y2) in enumerate(fighter_boxes):
        col      = colours_list[i]
        pose     = pose_instances[i]
        crop_rgb = rgb[y1:y2, x1:x2]
        if crop_rgb.size == 0:
            geo_list.append({}); continue

        results = pose.process(crop_rgb)
        if not results.pose_landmarks:
            geo_list.append({}); continue

        lm = results.pose_landmarks.landmark
        cw = x2 - x1
        ch = y2 - y1

        def px(idx):
            l = lm[idx]
            return int(l.x * cw + x1), int(l.y * ch + y1)

        pts = {
            'ls': px(L_SHOULDER), 'rs': px(R_SHOULDER),
            'le': px(L_ELBOW),    're': px(R_ELBOW),
            'lw': px(L_WRIST),    'rw': px(R_WRIST),
            'lh': px(L_HIP),      'rh': px(R_HIP),
        }

        for a_key, b_key in [('ls','rs'),('ls','le'),('le','lw'),
                              ('rs','re'),('re','rw'),('ls','lh'),
                              ('rs','rh'),('lh','rh')]:
            cv2.line(frame, pts[a_key], pts[b_key], col['skeleton'], 2,
                     cv2.LINE_AA)
        for pt in pts.values():
            cv2.circle(frame, pt, 3, col['skeleton'], -1)

        mid_sh   = ((pts['ls'][0]+pts['rs'][0])//2,
                    (pts['ls'][1]+pts['rs'][1])//2)
        sh_vec   = (pts['rs'][0]-pts['ls'][0], pts['rs'][1]-pts['ls'][1])
        perp     = (-sh_vec[1], sh_vec[0])
        perp_len = math.hypot(*perp) + 1e-6
        facing   = (int(mid_sh[0] + 55*perp[0]/perp_len),
                    int(mid_sh[1] + 55*perp[1]/perp_len))
        cv2.arrowedLine(frame, mid_sh, facing, col['vector'], 2, tipLength=0.35)

        orient_deg = math.degrees(math.atan2(sh_vec[1], sh_vec[0]))

        for label, key in [('L','lw'),('R','rw')]:
            cv2.circle(frame, pts[key], 9,  col['wrist'], -1)
            cv2.circle(frame, pts[key], 13, col['wrist'],  2)
            draw_label(frame, f'{label} glove', (pts[key][0]+14, pts[key][1]))

        arm_geo = {}
        for side, s, e, w in [('L','ls','le','lw'),('R','rs','re','rw')]:
            ang          = angle_between(pts[s], pts[e], pts[w])
            arm_geo[f'{side}_ext'] = ang
            punch        = ang > 150
            draw_label(frame,
                       f'{side}:{ang:.0f}' + (' PUNCH?' if punch else ''),
                       (pts[e][0]+8, pts[e][1]),
                       color=C_OVERLAP if punch else C_TEXT)

        draw_label(frame, f'F{i+1} orient:{orient_deg:.0f}deg',
                   (x1, y1+14), color=col['label'])

        geo_list.append({
            'fighter':         i+1,
            'orient_deg':      orient_deg,
            'l_arm_ext':       arm_geo['L_ext'],
            'r_arm_ext':       arm_geo['R_ext'],
            'lw_px':           pts['lw'],
            'rw_px':           pts['rw'],
            'shoulder_mid_px': mid_sh,
        })
    return geo_list

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Step 1 — build or load the round map (OCR pre-pass)
    round_map = build_round_map(VIDEO_IN, ROUND_MAP_OUT)

    # Step 2 — load models
    print('\n── MAIN PASS: processing active round frames ──')
    print('Loading YOLO...')
    yolo = YOLO('yolov8n.pt')

    print('Loading MediaPipe (x2 instances)...')
    mp_pose_local = mp.solutions.pose
    pose_a = mp_pose_local.Pose(static_image_mode=False, model_complexity=1,
                                min_detection_confidence=POSE_CONF,
                                min_tracking_confidence=POSE_CONF)
    pose_b = mp_pose_local.Pose(static_image_mode=False, model_complexity=1,
                                min_detection_confidence=POSE_CONF,
                                min_tracking_confidence=POSE_CONF)
    pose_instances = [pose_a, pose_b]

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open: {VIDEO_IN}')

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(
        VIDEO_OUT,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps / max(FRAME_SKIP, 1),
        (width, height),
    )

    geo_records   = []
    skipped_count = 0
    frame_idx     = 0

    print(f'Processing {total} frames (round frames only)...')

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # ── Round gate — O(1) dict lookup, zero compute ───────────────────
        if not round_map.get(frame_idx, False):
            skipped_count += 1
            frame_idx += 1
            continue

        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_idx % FRAME_SKIP != 0:
            frame_idx += 1
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 1. YOLO
        yolo_results = yolo(frame, classes=[0], verbose=False)[0]
        boxes_raw    = yolo_results.boxes
        fighter_boxes = []
        if boxes_raw is not None and len(boxes_raw):
            conf_order = boxes_raw.conf.cpu().numpy().argsort()[::-1]
            for rank_idx in conf_order[:2]:
                x1, y1, x2, y2 = boxes_raw.xyxy[rank_idx].cpu().numpy().astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                fighter_boxes.append((x1, y1, x2, y2))
            fighter_boxes.sort(key=lambda b: b[0])

        colours = FIGHTER_COLOURS[:len(fighter_boxes)]

        # 2. Contours
        contour_layer(frame, grey, fighter_boxes, colours)

        # 3. Pose
        geo = pose_layer(frame, rgb, fighter_boxes,
                         pose_instances[:len(fighter_boxes)], colours)

        # 4. HUD
        draw_label(frame, f'Frame {frame_idx}', (width - 110, 18))
        draw_label(frame, 'ROUND ACTIVE', (width - 150, 38), color=(0, 255, 0))

        # 5. Write frame
        out.write(frame)

        # 6. Geometry record
        row = {'frame': frame_idx}
        for g in geo:
            f = g.get('fighter', '?')
            row[f'f{f}_orient_deg'] = g.get('orient_deg')
            row[f'f{f}_l_arm_ext']  = g.get('l_arm_ext')
            row[f'f{f}_r_arm_ext']  = g.get('r_arm_ext')
            row[f'f{f}_lw_x']       = g.get('lw_px', (None, None))[0]
            row[f'f{f}_lw_y']       = g.get('lw_px', (None, None))[1]
            row[f'f{f}_rw_x']       = g.get('rw_px', (None, None))[0]
            row[f'f{f}_rw_y']       = g.get('rw_px', (None, None))[1]
        geo_records.append(row)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f'  {frame_idx}/{total} ({100*frame_idx//max(total,1)}%) '
                  f'| skipped {skipped_count} non-round frames so far')

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Uncomment to test on first 500 frames only:
        if frame_idx > 500:
            break

    cap.release()
    out.release()
    pose_a.close()
    pose_b.close()
    cv2.destroyAllWindows()

    geo_df = pd.DataFrame(geo_records)

    print(f'\nDone.')
    print(f'  Overlay saved to  : {VIDEO_OUT}')
    print(f'  Frames processed  : {len(geo_df)}')
    print(f'  Frames skipped    : {skipped_count}')
    print(f'\nGeometry sample:')
    print(geo_df.head())

    return geo_df


if __name__ == '__main__':
    if '--calibrate' in sys.argv:
        save_calibration_frame(VIDEO_IN)
    else:
        geo_df = main()
