#The imports
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import math
# name all the 21 points for increased readabilty of code
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9,10,11,12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13,14,15,16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17,18,19,20

FINGER_LANDMARK_GROUPS = [
    [WRIST, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP],
    [WRIST, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP],
    [WRIST, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP],
    [WRIST, RING_MCP, RING_PIP, RING_DIP, RING_TIP],
    [WRIST, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP],
]

FINGER_COLORS = [
    (0,165,255),
    (0,255,0),
    (203,193,255),
    (0,255,255),
    (255,255,0)
]

FINGER_TIPS = [
    THUMB_TIP,
    INDEX_TIP,
    MIDDLE_TIP,
    RING_TIP,
    PINKY_TIP
]

def to_int_pt(pt):
    return int(pt[0]), int(pt[1])


def draw_hand(frame, smooth_pts):
    """Draw the color-coded 21-point hand skeleton onto frame."""
    for finger_idx, chain in enumerate(FINGER_LANDMARK_GROUPS):
        color = FINGER_COLORS[finger_idx]
        pts = [to_int_pt(smooth_pts[i]) for i in chain]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, color, 3, cv2.LINE_AA)
        for pt in pts[1:]:  # skip wrist repetition
            cv2.circle(frame, pt, 5, color, -1, cv2.LINE_AA)

    # Palm cross-connections in white
    for i, j in [(INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP), (RING_MCP, PINKY_MCP)]:
        cv2.line(frame, to_int_pt(smooth_pts[i]), to_int_pt(smooth_pts[j]), (255, 255, 255), 2, cv2.LINE_AA)

    # Wrist dot
    cv2.circle(frame, to_int_pt(smooth_pts[WRIST]), 7, (255, 255, 255), -1, cv2.LINE_AA)

    # Fingertip rings
    for tip_id, color in zip(FINGER_TIPS, FINGER_COLORS):
        cv2.circle(frame, to_int_pt(smooth_pts[tip_id]), 9, color, 2, cv2.LINE_AA)


class OneEuro:
    """Speed-adaptive 1€ low-pass filter for 21 (x, y) hand landmarks."""

    def __init__(self,min_cutoff = 1.0, beta = 0.01, d_cutoff = 1.0):
        self.smoothened_pts = None
        self.smoothened_vel = [(0.0, 0.0) for _ in range(21)]
        self.beta = beta
        self.min_cutoff = min_cutoff
        self.d_cutoff = d_cutoff


    def update(self, raw_pts, te):
        if self.smoothened_pts is None:
            self.smoothened_pts = [tuple(pt) for pt in raw_pts] # python passes lists by refrence therefore, it is better to make a copy 
            return self.smoothened_pts

        updated_vel = []
        updated_coord = []

        for (rx, ry) , (sx, sy), (svx, svy)in zip(raw_pts, self.smoothened_pts, self.smoothened_vel):
            rvx,rvy = (rx - sx)/te ,(ry - sy)/te
            alpha_d = 1.0/(1.0 + 1.0/(2.0 * math.pi * self.d_cutoff * te))

            nvx = alpha_d * rvx + (1.0 - alpha_d) * svx
            nvy = alpha_d * rvy + (1.0 - alpha_d) * svy

            fc = self.min_cutoff + self.beta * math.hypot(nvx, nvy)

            alpha = 1.0/(1.0 + 1.0/(2.0 * math.pi * fc * te))

            nx = alpha * rx + (1.0 - alpha) * sx
            ny = alpha * ry + (1.0 - alpha) * sy

            updated_vel.append((nvx,nvy))
            updated_coord.append((nx, ny))

        self.smoothened_vel = updated_vel
        self.smoothened_pts = updated_coord

        return self.smoothened_pts

    def reset(self):
        self.smoothened_pts = None
        self.smoothened_vel = [(0.0,0.0) for _ in range(21)]


class HandTracker:
    """Wraps MediaPipe HandLandmarker + per-hand 1€ smoothing and nearest-wrist matching."""

    def __init__(
        self,
        model_path="hand_landmarker.task",
        num_hands=2,
        min_cutoff=1.0,
        beta=0.001,
        d_cutoff=1.0,
    ):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.trackers = [OneEuro(min_cutoff, beta, d_cutoff) for _ in range(num_hands)]
        self.start_time = self.prev_time = time.monotonic()
        self.last_timestamp_ms = -1

    def process(self, frame):
        """Detect and smooth hands in a BGR frame. Returns a list of 21-(x, y) hand lists."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        curr_time = time.monotonic()
        timestamp_ms = int((curr_time - self.start_time) * 1000)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.detector.detect_for_video(mp_image, timestamp_ms)

        te = max(curr_time - self.prev_time, 1e-6)
        used_trackers = set()
        smooth_hands = []

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                raw_pts = [(lm.x * w, lm.y * h) for lm in hand_landmarks]
                raw_wrist = raw_pts[WRIST]

                best_idx = None
                best_dist = float("inf")

                for idx, tracker in enumerate(self.trackers):
                    if idx in used_trackers or tracker.smoothened_pts is None:
                        continue
                    prev_wrist = tracker.smoothened_pts[WRIST]
                    dist = math.hypot(raw_wrist[0] - prev_wrist[0], raw_wrist[1] - prev_wrist[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx

                if best_idx is None:
                    for idx in range(len(self.trackers)):
                        if idx not in used_trackers:
                            best_idx = idx
                            break

                used_trackers.add(best_idx)
                smooth_pts = self.trackers[best_idx].update(raw_pts, te)
                smooth_hands.append(smooth_pts)

        # Reset any tracker not matched to a visible hand in this frame
        for idx, tracker in enumerate(self.trackers):
            if idx not in used_trackers:
                tracker.reset()

        self.prev_time = curr_time
        return smooth_hands

    def close(self):
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    with HandTracker() as tracker:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            smooth_hands = tracker.process(frame)

            for hand_pts in smooth_hands:
                draw_hand(frame, hand_pts)

            cv2.imshow("Hand Tracking", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                filename = f"frame_{int(time.time() * 1000)}.png"
                cv2.imwrite(filename, frame)
                print(f"Saved {filename}")

    cap.release()
    cv2.destroyAllWindows()