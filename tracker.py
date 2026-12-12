from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
import numpy as np

CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
PINCH_RATIO_THRESHOLD = 0.38
BUTTON_HOLD_TIME, BUTTON_COOLDOWN = 0.8, 1.0
MIN_OBJECT_SIZE, MAX_OBJECT_SIZE, MAX_OBJECTS = 20.0, 120.0, 20
ZOOM_SENSITIVITY, ZOOM_DEADZONE = 0.12, 2.0
ROTATION_SENSITIVITY, ROTATION_DEADZONE, Z_ROTATION_STEP = 0.7, 1.0, 5.0

COLORS: List[Tuple[int, int, int]] = [(255, 255, 0), (255, 0, 255), (0, 255, 120), (0, 165, 255)]
BG_COLOR, GRID_COLOR, NEON_COLOR = (5, 10, 15), (25, 45, 55), (255, 255, 0)

WINDOW_NAME = "HandTrackingAR 2.0 - Phase 16"
SCREENSHOT_DIR = Path("screenshots")
WORKSPACE_FILE = Path("workspace_phase16.json")
HAND_MODEL_PATH = Path("hand_landmarker.task")
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
SUPPORTED_SHAPES = ("CUBE", "SPHERE", "PYRAMID")
DELETE_KEYS = (3014656, 127)  # Windows Delete & ASCII DEL (excludes '.' = 46)


@dataclass
class SceneObject:
    id: int
    name: str
    x: float
    y: float
    size: float
    color: Tuple[int, int, int]
    rotation_x: float = 0.0
    rotation_y: float = 0.0
    rotation_z: float = 0.0
    glow_phase: float = 0.0


@dataclass
class AppState:
    width: int
    height: int
    objects: List[SceneObject] = field(default_factory=list)
    selected_index: int = 0
    color_index: int = 0
    fullscreen_enabled: bool = False
    screenshot_counter: int = 1
    hovered_button: Optional[str] = None
    current_hover: Optional[str] = None
    hover_start_time: Optional[float] = None
    last_button_time: float = 0.0
    last_index_point: Optional[Tuple[int, int]] = None
    last_rotation_point: Optional[Tuple[int, int]] = None
    previous_two_hand_distance: Optional[float] = None
    gesture: str = "NO HAND"
    status_message: str = "PHASE 16 READY"
    status_until: float = field(default_factory=lambda: time.time() + 3.0)

    def set_status(self, message: str, duration: float = 2.0) -> None:
        self.status_message = message
        self.status_until = time.time() + duration

    @property
    def selected_object(self) -> SceneObject:
        return self.objects[self.selected_index]

    def clamp_position(self, x: float, y: float) -> Tuple[float, float]:
        return max(40.0, min(float(self.width - 40), x)), max(105.0, min(float(self.height - 130), y))

    def reset_tracking_deltas(self) -> None:
        self.last_index_point = self.last_rotation_point = self.previous_two_hand_distance = None


# --- 3D Geometry (Unit-Cached & Vectorized) ---
def _build_unit_sphere(rings: int = 8, segments: int = 12) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    verts = [
        [math.sin(p) * math.cos(t), math.cos(p), math.sin(p) * math.sin(t)]
        for i in range(rings + 1)
        for p in (math.pi * i / rings,)
        for j in range(segments)
        for t in (2.0 * math.pi * j / segments,)
    ]
    edges = []
    for i in range(rings + 1):
        for j in range(segments):
            cur = i * segments + j
            if i < rings:
                edges.append((cur, (i + 1) * segments + j))
            edges.append((cur, i * segments + (j + 1) % segments))
    return np.array(verts, dtype=np.float32), edges


_UNIT_GEOMETRY: Dict[str, Tuple[np.ndarray, List[Tuple[int, int]]]] = {
    "CUBE": (
        np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float32),
        [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)],
    ),
    "PYRAMID": (
        np.array([[-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1], [0, -1, 0]], dtype=np.float32),
        [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)],
    ),
    "SPHERE": _build_unit_sphere(),
}


def create_object(name: str, x: float, y: float, size: float, color: Tuple[int, int, int]) -> SceneObject:
    return SceneObject(id=time.time_ns() % 1_000_000_000, name=name, x=float(x), y=float(y), size=float(size), color=color)


def get_projected_points(obj: SceneObject) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    unit_verts, edges = _UNIT_GEOMETRY.get(obj.name, _UNIT_GEOMETRY["PYRAMID"])
    rx, ry, rz = map(math.radians, (obj.rotation_x, obj.rotation_y, obj.rotation_z))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rotated = (unit_verts * obj.size) @ rot_x.T @ rot_y.T @ rot_z.T
    factors = 350.0 / np.maximum(rotated[:, 2] + 350.0, 80.0)
    sx_pts = np.rint(obj.x + rotated[:, 0] * factors).astype(np.int32)
    sy_pts = np.rint(obj.y + rotated[:, 1] * factors).astype(np.int32)
    return list(zip(sx_pts.tolist(), sy_pts.tolist())), edges


# --- Rendering ---
def draw_glowing_objects(frame: np.ndarray, objects: List[SceneObject], selected_index: int, animation_time: float) -> None:
    h, w = frame.shape[:2]
    scale = 2
    glow_small = np.zeros((h // scale, w // scale, 3), dtype=np.uint8)
    projected = [get_projected_points(obj) for obj in objects]
    pulse = 0.65 + 0.35 * math.sin(animation_time * 3.0)

    for i, (obj, (pts, edges)) in enumerate(zip(objects, projected)):
        sel = i == selected_index
        g_color = tuple(int(c * pulse) for c in obj.color) if sel else obj.color
        for s, e in edges:
            cv2.line(glow_small, (pts[s][0] // scale, pts[s][1] // scale), (pts[e][0] // scale, pts[e][1] // scale), g_color, 4 if sel else 2, cv2.LINE_AA)

    blurred = cv2.resize(cv2.GaussianBlur(glow_small, (0, 0), sigmaX=6, sigmaY=6), (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(frame, 1.0, blurred, 0.75, 0, dst=frame)

    for i, (obj, (pts, edges)) in enumerate(zip(objects, projected)):
        sel = i == selected_index
        for s, e in edges:
            cv2.line(frame, pts[s], pts[e], obj.color, 3 if sel else 1, cv2.LINE_AA)
        if sel:
            center, radius = (int(obj.x), int(obj.y)), int(obj.size * 1.4)
            cv2.circle(frame, center, radius, obj.color, 1, cv2.LINE_AA)
            cv2.circle(frame, center, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.line(frame, (center[0] - 18, center[1]), (center[0] + 18, center[1]), obj.color, 1)
            cv2.line(frame, (center[0], center[1] - 18), (center[0], center[1] + 18), obj.color, 1)
            cv2.putText(frame, obj.name, (center[0] - 45, center[1] + radius + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, obj.color, 2, cv2.LINE_AA)


def draw_advanced_grid(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    horizon, cx = int(h * 0.58), w // 2
    for i in range(1, 12):
        p = i / 12
        y, a = int(horizon + (h - horizon) * p), int(25 + p * 45)
        cv2.line(frame, (0, y), (w, y), (a, a, 0), 1, cv2.LINE_AA)
    for i in range(-12, 13):
        cv2.line(frame, (cx, horizon), (cx + i * 100, h), GRID_COLOR, 1, cv2.LINE_AA)
    cv2.line(frame, (0, horizon), (w, horizon), (0, 100, 130), 1, cv2.LINE_AA)


def create_buttons() -> List[dict]:
    return [
        {"id": "cube", "label": "CUBE", "rect": (420, 25, 90, 45)},
        {"id": "sphere", "label": "SPHERE", "rect": (520, 25, 100, 45)},
        {"id": "pyramid", "label": "PYRAMID", "rect": (630, 25, 115, 45)},
        {"id": "color", "label": "COLOR", "rect": (755, 25, 95, 45)},
        {"id": "reset", "label": "RESET", "rect": (860, 25, 95, 45)},
    ]


def point_inside(point: Tuple[int, int], button: dict) -> bool:
    x, y, w, h = button["rect"]
    return x <= point[0] <= x + w and y <= point[1] <= y + h


def draw_button(frame: np.ndarray, button: dict, hovered: bool, progress: float, selected: bool) -> None:
    x, y, w, h = button["rect"]
    color = (0, 255, 100) if selected else ((0, 255, 255) if hovered else NEON_COLOR)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (10, 20, 28), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
    cv2.putText(frame, button["label"], (x + 12, y + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    if hovered:
        cv2.rectangle(frame, (x, y + h + 3), (x + int(w * progress), y + h + 7), (0, 255, 100), -1)


# --- Gesture Helpers & Hand-Only Compositing ---
def distance_between(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_index_point(landmarks, width: int, height: int) -> Tuple[int, int]:
    return int(landmarks[8].x * width), int(landmarks[8].y * height)


def is_pinching(landmarks, width: int, height: int) -> bool:
    thumb = (landmarks[4].x * width, landmarks[4].y * height)
    index = (landmarks[8].x * width, landmarks[8].y * height)
    palm = distance_between((landmarks[0].x * width, landmarks[0].y * height), (landmarks[9].x * width, landmarks[9].y * height))
    return palm >= 1e-3 and (distance_between(thumb, index) / palm) < PINCH_RATIO_THRESHOLD


class HandMaskCompositor:
    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.base_bg = np.full((height, width, 3), BG_COLOR, dtype=np.uint8)
        self.mask = np.zeros((height, width), dtype=np.uint8)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    def compose(self, camera_frame: np.ndarray, hand_landmarks_list) -> np.ndarray:
        h, w = camera_frame.shape[:2]
        if h != self.height or w != self.width:
            self.width, self.height = w, h
            self.base_bg = np.full((h, w, 3), BG_COLOR, dtype=np.uint8)
            self.mask = np.zeros((h, w), dtype=np.uint8)

        frame = self.base_bg.copy()
        if not hand_landmarks_list:
            return frame

        self.mask.fill(0)
        min_x, min_y, max_x, max_y = w, h, 0, 0
        for hand_lms in hand_landmarks_list:
            pts = [[max(0, min(w - 1, int(lm.x * w))), max(0, min(h - 1, int(lm.y * h)))] for lm in hand_lms]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            min_x, min_y, max_x, max_y = min(min_x, *xs), min(min_y, *ys), max(max_x, *xs), max(max_y, *ys)
            cv2.fillConvexPoly(self.mask, cv2.convexHull(np.array(pts, dtype=np.int32)), 255)
            for s, e in HAND_CONNECTIONS:
                cv2.line(self.mask, tuple(pts[s]), tuple(pts[e]), 255, thickness=24, lineType=cv2.LINE_AA)
            for p in pts:
                cv2.circle(self.mask, tuple(p), 14, 255, -1, cv2.LINE_AA)

        x1, y1, x2, y2 = max(0, min_x - 30), max(0, min_y - 30), min(w, max_x + 30), min(h, max_y + 30)
        if x2 <= x1 or y2 <= y1:
            return frame

        roi_mask = cv2.GaussianBlur(cv2.dilate(self.mask[y1:y2, x1:x2], self.kernel, iterations=1), (11, 11), 0)
        alpha = (roi_mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
        blended = camera_frame[y1:y2, x1:x2].astype(np.float32) * alpha + frame[y1:y2, x1:x2].astype(np.float32) * (1.0 - alpha)
        frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame


# --- HUD & Workspace Actions ---
def draw_hud(frame: np.ndarray, state: AppState, fps: float, hand_count: int, status_message: str) -> None:
    h, w = frame.shape[:2]
    obj = state.selected_object

    cv2.rectangle(frame, (0, 0), (w, 85), (5, 12, 20), -1)
    cv2.line(frame, (0, 85), (w, 85), (255, 180, 0), 1)
    cv2.putText(frame, "HAND TRACKING AR", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "PHASE 16 | DYNAMIC 3D WORKSPACE", (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 220), 1, cv2.LINE_AA)

    px = w - 300
    cv2.rectangle(frame, (px, 100), (w - 18, 320), (5, 15, 22), -1)
    cv2.rectangle(frame, (px, 100), (w - 18, 320), (0, 160, 200), 1)
    info = [
        ("OBJECT", f"{obj.name} (#{state.selected_index + 1})"),
        ("OBJECT COUNT", f"{len(state.objects)}/{MAX_OBJECTS}"),
        ("SIZE", f"{obj.size:.1f}"),
        ("ROT X", f"{obj.rotation_x % 360:.1f}"),
        ("ROT Y", f"{obj.rotation_y % 360:.1f}"),
        ("ROT Z", f"{obj.rotation_z % 360:.1f}"),
        ("FPS", f"{fps:.1f}"),
    ]
    for idx, (label, val) in enumerate(info):
        y = 125 + idx * 26
        cv2.putText(frame, label, (px + 15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 190, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, val, (px + 120, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (15, h - 110), (w - 15, h - 15), (5, 12, 20), -1)
    cv2.rectangle(frame, (15, h - 110), (w - 15, h - 15), (0, 120, 160), 1)
    cv2.putText(frame, f"GESTURE: {state.gesture}", (30, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"HANDS DETECTED: {hand_count}", (30, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "PINCH: DRAG | OPEN: ROTATE | TWO HANDS: ZOOM | WASD: MOVE", (440, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (180, 255, 255), 1, cv2.LINE_AA)
    if status_message:
        cv2.putText(frame, status_message, (w // 2 - 100, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 150), 2, cv2.LINE_AA)


def find_first_object(objects: List[SceneObject], name: str) -> Optional[int]:
    return next((i for i, o in enumerate(objects) if o.name == name), None)


def create_default_objects(width: int, height: int) -> List[SceneObject]:
    return [
        create_object("CUBE", width * 0.30, height * 0.43, 48, COLORS[0]),
        create_object("SPHERE", width * 0.50, height * 0.43, 48, COLORS[1]),
        create_object("PYRAMID", width * 0.70, height * 0.43, 48, COLORS[2]),
    ]


def create_new_cube(state: AppState) -> None:
    if len(state.objects) >= MAX_OBJECTS:
        return state.set_status(f"MAXIMUM {MAX_OBJECTS} OBJECTS ALLOWED")
    sel = state.selected_object
    nx, ny = state.clamp_position(sel.x + 55, sel.y + 45)
    state.objects.append(create_object("CUBE", nx, ny, sel.size, COLORS[len(state.objects) % len(COLORS)]))
    state.selected_index = len(state.objects) - 1
    state.set_status("NEW CUBE CREATED")


def duplicate_selected_object(state: AppState) -> None:
    if len(state.objects) >= MAX_OBJECTS:
        return state.set_status(f"MAXIMUM {MAX_OBJECTS} OBJECTS ALLOWED")
    orig = state.selected_object
    nx, ny = state.clamp_position(orig.x + 55, orig.y + 45)
    state.objects.append(SceneObject(
        id=time.time_ns() % 1_000_000_000, name=orig.name, x=nx, y=ny, size=orig.size,
        color=COLORS[len(state.objects) % len(COLORS)], rotation_x=orig.rotation_x,
        rotation_y=orig.rotation_y, rotation_z=orig.rotation_z, glow_phase=orig.glow_phase,
    ))
    state.selected_index = len(state.objects) - 1
    state.set_status(f"{orig.name} DUPLICATED")


def delete_selected_object(state: AppState) -> None:
    if len(state.objects) <= 1:
        return state.set_status("AT LEAST ONE OBJECT REQUIRED")
    name = state.selected_object.name
    state.objects.pop(state.selected_index)
    state.selected_index = min(state.selected_index, len(state.objects) - 1)
    state.reset_tracking_deltas()
    state.set_status(f"{name} DELETED")


def reset_objects(state: AppState) -> None:
    state.objects = create_default_objects(state.width, state.height)
    state.selected_index = state.color_index = 0
    state.reset_tracking_deltas()
    state.set_status("WORKSPACE RESET TO 3 DEFAULT OBJECTS")


def cycle_object_color(state: AppState) -> None:
    state.color_index = (state.color_index + 1) % len(COLORS)
    state.selected_object.color = COLORS[state.color_index]
    state.set_status("COLOR CHANGED")


def activate_button(state: AppState, button_id: str) -> None:
    if button_id in ("cube", "sphere", "pyramid"):
        name = button_id.upper()
        idx = find_first_object(state.objects, name)
        if idx is not None:
            state.selected_index = idx
            state.set_status(f"{name} SELECTED")
        else:
            state.set_status(f"NO {name} IN WORKSPACE")
    elif button_id == "color":
        cycle_object_color(state)
    elif button_id == "reset":
        reset_objects(state)


def save_workspace(state: AppState, path: Path = WORKSPACE_FILE) -> None:
    payload = {
        "selected_index": state.selected_index,
        "color_index": state.color_index,
        "objects": [{**asdict(o), "color": list(o.color)} for o in state.objects],
    }
    try:
        path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
        state.set_status("WORKSPACE SAVED")
        print("Workspace saved:", path.resolve())
    except (OSError, TypeError) as err:
        state.set_status("SAVE FAILED")
        print("Save error:", err)


def load_workspace(state: AppState, path: Path = WORKSPACE_FILE) -> None:
    if not path.exists():
        state.set_status("NO SAVED WORKSPACE")
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get("objects", [])
        if not isinstance(items, list) or not items or len(items) > MAX_OBJECTS:
            raise ValueError("Invalid object count in workspace.")

        required = ("name", "x", "y", "size", "rotation_x", "rotation_y", "rotation_z", "color")
        restored: List[SceneObject] = []
        for item in items:
            if not isinstance(item, dict) or any(k not in item for k in required):
                raise ValueError("Invalid object entry.")
            name = str(item["name"]).upper()
            if name not in SUPPORTED_SHAPES:
                raise ValueError(f"Unsupported object type: {name}")
            col = tuple(int(v) for v in item["color"])
            if len(col) != 3 or any(v < 0 or v > 255 for v in col):
                raise ValueError("Invalid object color.")
            cx, cy = state.clamp_position(float(item["x"]), float(item["y"]))
            size = max(MIN_OBJECT_SIZE, min(MAX_OBJECT_SIZE, float(item["size"])))
            restored.append(SceneObject(
                id=int(item.get("id", time.time_ns() % 1_000_000_000)),
                name=name, x=cx, y=cy, size=size, color=(col[0], col[1], col[2]),
                rotation_x=float(item["rotation_x"]), rotation_y=float(item["rotation_y"]),
                rotation_z=float(item["rotation_z"]), glow_phase=float(item.get("glow_phase", 0.0)),
            ))

        state.objects = restored
        state.selected_index = max(0, min(len(restored) - 1, int(data.get("selected_index", 0))))
        state.color_index = int(data.get("color_index", 0)) % len(COLORS)
        state.reset_tracking_deltas()
        state.set_status(f"WORKSPACE LOADED: {len(restored)} OBJECTS")
        print("Workspace loaded:", path.resolve())
    except (OSError, ValueError, TypeError, KeyError) as err:
        state.set_status("LOAD FAILED")
        print("Load error:", err)


def save_screenshot(frame: np.ndarray, state: AppState) -> None:
    SCREENSHOT_DIR.mkdir(exist_ok=True)
    fn = SCREENSHOT_DIR / f"HandTrackingAR_{time.strftime('%Y%m%d_%H%M%S')}_{state.screenshot_counter:03d}.png"
    try:
        if cv2.imwrite(str(fn), frame):
            state.screenshot_counter += 1
            state.set_status("SCREENSHOT SAVED")
            print("Screenshot saved:", fn.resolve())
        else:
            state.set_status("SCREENSHOT FAILED")
    except OSError as err:
        state.set_status("SCREENSHOT FAILED")
        print("Screenshot error:", err)


def toggle_fullscreen(state: AppState) -> None:
    state.fullscreen_enabled = not state.fullscreen_enabled
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if state.fullscreen_enabled else cv2.WINDOW_NORMAL)
    state.set_status("FULLSCREEN ON" if state.fullscreen_enabled else "WINDOW MODE")


# --- Input & Hand Tracking ---
def handle_mouse(event: int, mx: int, my: int, _flags: int, userdata: Any) -> None:
    if event != cv2.EVENT_LBUTTONDOWN or my <= 90 or not isinstance(userdata, AppState):
        return
    state = userdata
    hits = [
        (math.hypot(mx - int(o.x), my - int(o.y)), i)
        for i, o in enumerate(state.objects)
        if math.hypot(mx - int(o.x), my - int(o.y)) <= max(42, int(o.size * 1.8))
    ]
    if hits:
        state.selected_index = min(hits)[1]
        state.last_index_point = state.last_rotation_point = None
        state.set_status(f"{state.selected_object.name} SELECTED BY MOUSE")


def process_hand_gestures(state: AppState, buttons: List[dict], hand_data: List[dict], now: float) -> float:
    state.hovered_button = None
    progress = 0.0

    if len(hand_data) == 1:
        state.previous_two_hand_distance = None
        pt, pinch = hand_data[0]["point"], hand_data[0]["pinch"]
        state.hovered_button = next((b["id"] for b in buttons if point_inside(pt, b)), None)

        if state.hovered_button is not None:
            state.gesture = "VIRTUAL BUTTON"
            state.last_index_point = state.last_rotation_point = None
            if state.hovered_button != state.current_hover or state.hover_start_time is None:
                state.current_hover, state.hover_start_time = state.hovered_button, now
            held = now - state.hover_start_time
            progress = min(held / BUTTON_HOLD_TIME, 1.0)
            if held >= BUTTON_HOLD_TIME and now - state.last_button_time >= BUTTON_COOLDOWN:
                activate_button(state, state.hovered_button)
                state.last_button_time = state.hover_start_time = now
        else:
            state.current_hover = state.hover_start_time = None
            obj = state.selected_object
            if pinch:
                state.gesture, state.last_rotation_point = "PINCH / DRAG", None
                if state.last_index_point is not None:
                    obj.x, obj.y = state.clamp_position(obj.x + (pt[0] - state.last_index_point[0]) * 0.65, obj.y + (pt[1] - state.last_index_point[1]) * 0.65)
                state.last_index_point = pt
            else:
                state.gesture, state.last_index_point = "3D ROTATION", None
                if state.last_rotation_point is not None:
                    dx, dy = pt[0] - state.last_rotation_point[0], pt[1] - state.last_rotation_point[1]
                    if abs(dx) > ROTATION_DEADZONE:
                        obj.rotation_y += dx * ROTATION_SENSITIVITY
                    if abs(dy) > ROTATION_DEADZONE:
                        obj.rotation_x += dy * ROTATION_SENSITIVITY
                state.last_rotation_point = pt

    elif len(hand_data) >= 2:
        state.gesture = "TWO HAND ZOOM"
        state.current_hover = state.hover_start_time = state.last_index_point = state.last_rotation_point = None
        dist = distance_between(hand_data[0]["point"], hand_data[1]["point"])
        if state.previous_two_hand_distance is not None:
            delta = dist - state.previous_two_hand_distance
            if abs(delta) > ZOOM_DEADZONE:
                obj = state.selected_object
                obj.size = max(MIN_OBJECT_SIZE, min(MAX_OBJECT_SIZE, obj.size + delta * ZOOM_SENSITIVITY))
        state.previous_two_hand_distance = dist

    else:
        state.gesture = "NO HAND"
        state.current_hover = state.hover_start_time = None
        state.reset_tracking_deltas()

    return progress


def handle_keyboard(key: int, frame: np.ndarray, state: AppState) -> bool:
    k = key & 0xFF
    if k in (ord("q"), ord("Q"), 27):
        return False

    obj = state.selected_object
    if key == 19:
        save_workspace(state)
    elif key == 15:
        load_workspace(state)
    elif k in (ord("p"), ord("P")):
        save_screenshot(frame, state)
    elif k in (ord("f"), ord("F")):
        toggle_fullscreen(state)
    elif k == 9:
        state.selected_index = (state.selected_index + 1) % len(state.objects)
        state.reset_tracking_deltas()
        state.set_status(f"{state.selected_object.name} (#{state.selected_index + 1}) SELECTED")
    elif k in (ord("1"), ord("2"), ord("3")):
        name = SUPPORTED_SHAPES[k - ord("1")]
        if (idx := find_first_object(state.objects, name)) is not None:
            state.selected_index = idx
            state.set_status(f"{name} SELECTED")
    elif k in (ord("n"), ord("N")):
        create_new_cube(state)
    elif k in (ord("b"), ord("B")):
        duplicate_selected_object(state)
    elif key in DELETE_KEYS:
        delete_selected_object(state)
    elif k in (ord("c"), ord("C")):
        cycle_object_color(state)
    elif k in (ord("r"), ord("R")):
        reset_objects(state)
    elif k == ord("["):
        obj.rotation_z -= Z_ROTATION_STEP
        state.set_status("ROTATED LEFT")
    elif k == ord("]"):
        obj.rotation_z += Z_ROTATION_STEP
        state.set_status("ROTATED RIGHT")
    elif k in (ord("a"), ord("A"), ord("d"), ord("D"), ord("w"), ord("W"), ord("s"), ord("S")):
        dx = -10 if k in (ord("a"), ord("A")) else (10 if k in (ord("d"), ord("D")) else 0)
        dy = -10 if k in (ord("w"), ord("W")) else (10 if k in (ord("s"), ord("S")) else 0)
        obj.x, obj.y = state.clamp_position(obj.x + dx, obj.y + dy)
    elif k in (ord("+"), ord("=")):
        obj.size = min(MAX_OBJECT_SIZE, obj.size + 5)
    elif k in (ord("-"), ord("_")):
        obj.size = max(MIN_OBJECT_SIZE, obj.size - 5)
    elif k in (ord("x"), ord("X")):
        obj.rotation_x = obj.rotation_y = obj.rotation_z = 0.0
        state.set_status("ROTATION RESET")
    return True


# --- Camera & Main Loop ---
def initialize_camera(camera_index: int = 0) -> cv2.VideoCapture:
    cam = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam.release()
        cam = cv2.VideoCapture(camera_index)
    if not cam.isOpened():
        raise RuntimeError("Camera could not be opened. Check webcam connection and permissions.")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cam


def ensure_hand_model(model_path: Path = HAND_MODEL_PATH) -> Path:
    if not model_path.exists():
        print(f"Downloading hand landmarker model to {model_path}...")
        urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
    return model_path


def main() -> None:
    SCREENSHOT_DIR.mkdir(exist_ok=True)
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_hand_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    hands_model = vision.HandLandmarker.create_from_options(options)

    cap = initialize_camera(0)
    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        hands_model.close()
        raise RuntimeError("Camera frame unavailable.")

    h, w = cv2.flip(first_frame, 1).shape[:2]
    state = AppState(width=w, height=h, objects=create_default_objects(w, h))
    buttons, compositor = create_buttons(), HandMaskCompositor(w, h)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, CAMERA_WIDTH, CAMERA_HEIGHT)
    cv2.setMouseCallback(WINDOW_NAME, handle_mouse, state)

    print("\nPHASE 16 CONTROLS: Click=Select | TAB=Cycle | N=New Cube | B=Duplicate | DEL=Delete | P=Screenshot | Ctrl+S/O=Save/Load | F=Fullscreen | Q/ESC=Exit\n")

    prev_time = anim_start = time.time()
    fps = 0.0
    last_ts_ms = -1

    try:
        while True:
            ok, cam_frame = cap.read()
            if not ok:
                print("Camera frame error.")
                break

            cam_frame = cv2.flip(cam_frame, 1)
            state.height, state.width = cam_frame.shape[:2]

            now = time.time()
            elapsed, prev_time = now - prev_time, now
            if elapsed > 0:
                fps = (1.0 / elapsed) if fps == 0.0 else (fps * 0.85 + (1.0 / elapsed) * 0.15)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB))
            last_ts_ms = max(last_ts_ms + 1, int((now - anim_start) * 1000))
            results = hands_model.detect_for_video(mp_image, last_ts_ms)
            detected_hands = results.hand_landmarks
            hand_data = [
                {"point": get_index_point(hl, state.width, state.height),
                 "pinch": is_pinching(hl, state.width, state.height)}
                for hl in detected_hands
            ]

            frame = compositor.compose(cam_frame, detected_hands)
            for hl in detected_hands:
                vision.drawing_utils.draw_landmarks(frame, hl, vision.HandLandmarksConnections.HAND_CONNECTIONS)

            progress = process_hand_gestures(state, buttons, hand_data, now)
            draw_advanced_grid(frame)
            draw_glowing_objects(frame, state.objects, state.selected_index, now - anim_start)

            for b in buttons:
                t_idx = find_first_object(state.objects, b["id"].upper())
                draw_button(
                    frame, b, b["id"] == state.hovered_button,
                    progress if b["id"] == state.hovered_button else 0.0,
                    t_idx is not None and state.selected_index == t_idx,
                )

            draw_hud(frame, state, fps, len(hand_data), state.status_message if now < state.status_until else "")

            for item in hand_data:
                cv2.circle(frame, item["point"], 8, (0, 255, 100), -1, cv2.LINE_AA)
                cv2.circle(frame, item["point"], 13, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.putText(
                frame, "MOUSE: SELECT | TAB: CYCLE | N: NEW CUBE | B: DUPLICATE | DEL: DELETE | CTRL+S: SAVE | CTRL+O: LOAD",
                (25, state.height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1, cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1 or not handle_keyboard(cv2.waitKeyEx(1), frame, state):
                break
    finally:
        cap.release()
        hands_model.close()
        cv2.destroyAllWindows()
        print("HandTrackingAR Phase 16 closed successfully.")


if __name__ == "__main__":
    main()
