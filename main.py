import cv2
import time
import math
import numpy as np
import sounddevice as sd
from tracker import HandTracker, draw_hand, WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP, to_int_pt

SAMPLE_RATE = 44100  # CD-quality audio (44,100 samples per second)


def generate_plucked_wave(freq, duration=1.2):
    """Synthesize a plucked string waveform using Karplus-Strong physical modeling."""
    # Buffer size N = samples per vibration cycle (smaller N -> faster repeat -> higher pitch)
    N = max(2, int(SAMPLE_RATE / freq))
    total_samples = int(SAMPLE_RATE * duration)

    # Start with white noise to simulate the chaotic snap of a pick
    buf = np.random.uniform(-1.0, 1.0, N).astype(np.float32)
    wave = np.zeros(total_samples, dtype=np.float32)

    # Ring-buffer loop: averages adjacent samples (low-pass filter) and decays by 0.996 each cycle
    for i in range(total_samples):
        idx = i % N
        next_idx = (idx + 1) % N
        wave[i] = buf[idx]
        buf[idx] = 0.996 * 0.5 * (buf[idx] + buf[next_idx])

    return wave


def length_to_freq(p1, p2):
    """Map string pixel length inversely to pitch: short (60px) -> 660Hz, long (450px) -> 130Hz."""
    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    clamped = max(60.0, min(450.0, length))
    ratio = (clamped - 60.0) / (450.0 - 60.0)
    return 660.0 - ratio * (660.0 - 130.0)


def point_to_segment_dist(px, py, p1, p2):
    """Return shortest pixel distance from fingertip (px, py) to finite string segment p1 -> p2."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0:
        return math.hypot(px - x1, py - y1)

    # Project fingertip onto the segment and clamp t to [0, 1] so hits stay between endpoints
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    return math.hypot(px - closest_x, py - closest_y)


def freq_to_color(freq):
    """Map pitch (130Hz bass -> 660Hz treble) to a vibrant BGR color using HSV."""
    ratio = (freq - 130.0)/(600.0 - 130.0)
    # Hue sweeps from warm orange/red (15) for bass up to electric cyan/violet (135) for treble
    hue = int(15+ ratio*120)
    bgr = cv2.cvtColor(np.uint8([[[hue, 230, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

def draw_vibrating_string(frame, s, now):
    """Draw a neon-glowing string that physically wiggles and flashes white when plucked."""
    p1, p2 = s["p1"], s["p2"]
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length == 0:
        return

    elapsed = now - s["last_pluck"]
    base_color = s["color"]

    # Calculate wiggle displacement for 1.0s after a pluck
    if elapsed < 1.0:
        amp = 14.0 * math.exp(-5.0 * elapsed) * math.sin(2 * math.pi * 18.0 * elapsed)
        nx, ny = -dy / length, dx / length  # Perpendicular unit vector

        t = np.linspace(0.0, 1.0, 24)
        disp = amp * np.sin(np.pi * t)
        xs = x1 + t * dx + disp * nx
        ys = y1 + t * dy + disp * ny
        pts = np.stack((xs, ys), axis=-1).astype(np.int32).reshape((-1, 1, 2))
    else:
        pts = np.array([to_int_pt(p1), to_int_pt(p2)], dtype=np.int32).reshape((-1, 1, 2))

    # Layer 1: Wide outer glow (dimmed version of the string's pitch color)
    glow_color = (base_color[0] // 2, base_color[1] // 2, base_color[2] // 2)
    cv2.polylines(frame, [pts], False, glow_color, 8, cv2.LINE_AA)

    # Layer 2: Bright inner core (flashes pure white for 0.12s right after a pluck)
    core_color = (255, 255, 255) if elapsed < 0.12 else base_color
    core_thickness = 3 if elapsed < 0.12 else 2
    cv2.polylines(frame, [pts], False, core_color, core_thickness, cv2.LINE_AA)

    # Anchor pins at both endpoints
    cv2.circle(frame, to_int_pt(p1), 5, base_color, -1, cv2.LINE_AA)
    cv2.circle(frame, to_int_pt(p2), 5, base_color, -1, cv2.LINE_AA)

# --- Polyphonic Audio Engine ---
# Stores currently ringing notes as [wave_array, current_sample_index]
active_voices = []


def audio_callback(outdata, frames, time_info, status):
    """Background callback that mixes all ringing strings into one continuous audio stream."""
    mix = np.zeros(frames, dtype=np.float32)
    still_playing = []

    for voice in active_voices:
        wave, pos = voice
        take = min(frames, len(wave) - pos)
        mix[:take] += wave[pos : pos + take]
        voice[1] += take
        if voice[1] < len(wave):
            still_playing.append(voice)

    active_voices[:] = still_playing
    # Scale down by 0.5 and clip to [-1, 1] to prevent distortion when multiple strings ring at once
    outdata[:, 0] = np.clip(mix * 0.5, -1.0, 1.0)


# Keep one low-latency stream open permanently so plucking never restarts the audio driver
stream = sd.OutputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32",
    blocksize=256,   # ~5.8ms audio buffer for near-instant pluck response
    latency="low",
    callback=audio_callback,
)
stream.start()

# --- Camera & Main Loop ---
# CAP_DSHOW + 640x480 keeps Windows webcam capture and MediaPipe inference fast
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

with HandTracker(beta = 0.01) as tracker:
    is_creating_string = False
    lost_pinch_frames = 0   # Grace-period counter to ignore brief 1-4 frame tracking flickers
    active_string = None
    strings = []

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Mirror-flip so hand movements match the screen naturally
        frame = cv2.flip(frame, 1)
        smooth_hands = tracker.process(frame)

        pinch_points = []
        pluck_tips = []

        # 1. Classify each detected hand as either pinching (create) or open (pluck)
        for hand_pts in smooth_hands:
            wrist = hand_pts[WRIST]
            middle_mcp = hand_pts[MIDDLE_MCP]
            thumb = hand_pts[THUMB_TIP]
            index = hand_pts[INDEX_TIP]

            # Scale-invariant pinch: compare thumb-index gap against palm size (works at any distance)
            hand_size = math.hypot(middle_mcp[0] - wrist[0], middle_mcp[1] - wrist[1])
            pinch_dist = math.hypot(index[0] - thumb[0], index[1] - thumb[1])

            # Hysteresis: tighter threshold (0.25) to start pinching, looser (0.35) to hold while stretching
            pinch_ratio = 0.35 if is_creating_string else 0.25
            if hand_size > 0 and pinch_dist < pinch_ratio * hand_size:
                pinch_pt = ((thumb[0] + index[0]) / 2, (thumb[1] + index[1]) / 2)
                cv2.circle(frame, to_int_pt(pinch_pt), 10, (0, 255, 255), -1)
                pinch_points.append(pinch_pt)
            else:
                # Only unpinched index fingertips can pluck strings
                pluck_tips.append(index)

            # Draw skeleton after tracking so lines never obscure fingers from MediaPipe
            draw_hand(frame, hand_pts)

        # 2. Draw saved strings (with glow + wiggle) and check for fingertip plucks
        now = time.time()
        for tip in pluck_tips:
            # Small glowing "pick" ring on unpinched index fingertips
            cv2.circle(frame, to_int_pt(tip), 7, (255, 255, 255), 2, cv2.LINE_AA)

        for s in strings:
            for tip_x, tip_y in pluck_tips:
                if point_to_segment_dist(tip_x, tip_y, s["p1"], s["p2"]) < 15:
                    if now - s["last_pluck"] > 0.25:
                        s["last_pluck"] = now
                        active_voices.append([s["wave"], 0])
            draw_vibrating_string(frame, s, now)

        # 3. Pinch-and-stretch string creation with live Hz readout
        if len(pinch_points) == 2:
            lost_pinch_frames = 0
            p1, p2 = pinch_points[0], pinch_points[1]

            if not is_creating_string and math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 120:
                is_creating_string = True

            if is_creating_string:
                active_string = (p1, p2)
                live_freq = length_to_freq(p1, p2)
                live_color = freq_to_color(live_freq)

                cv2.line(frame, to_int_pt(p1), to_int_pt(p2), live_color, 4, cv2.LINE_AA)
                mid = (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2) - 12)
                cv2.putText(
                    frame, f"{int(live_freq)} Hz", mid,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
                )
        elif is_creating_string:
            lost_pinch_frames += 1
            if lost_pinch_frames < 5 and active_string is not None:
                cv2.line(frame, to_int_pt(active_string[0]), to_int_pt(active_string[1]), (255, 0, 255), 4, cv2.LINE_AA)
            else:
                # Only lock the string if it was actually stretched (>= 40px)
                if active_string is not None:
                    p1, p2 = active_string
                    if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 40:
                        freq = length_to_freq(p1, p2)
                        strings.append({
                            "p1": p1,
                            "p2": p2,
                            "freq": freq,
                            "color": freq_to_color(freq),
                            "wave": generate_plucked_wave(freq),
                            "last_pluck": 0.0,
                        })
                is_creating_string = False
                active_string = None
                lost_pinch_frames = 0

        cv2.imshow("Hand Tracking", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            strings.clear()

# Cleanly shut down audio stream, webcam, and OpenCV windows
stream.stop()
stream.close()
cap.release()
cv2.destroyAllWindows()