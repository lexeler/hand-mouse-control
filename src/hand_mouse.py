from __future__ import annotations

import argparse
import fcntl
import math
import os
import re
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Не найден mediapipe. Запусти ./setup.sh из папки проекта."
    ) from exc


Point = Tuple[float, float]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

EV_SYN = 0x00
EV_KEY = 0x01
EV_REL = 0x02
SYN_REPORT = 0
REL_X = 0x00
REL_Y = 0x01
BTN_LEFT = 0x110
BTN_RIGHT = 0x111
BUS_USB = 0x03
ABS_CNT = 0x40

UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_SET_RELBIT = 0x40045566


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class LowPassFilter:
    def __init__(self) -> None:
        self._value: Optional[float] = None

    def reset(self) -> None:
        self._value = None

    def apply(self, value: float, alpha: float) -> float:
        if self._value is None:
            self._value = value
            return value
        self._value = alpha * value + (1.0 - alpha) * self._value
        return self._value


class OneEuroFilter:
    """Adaptive low-pass filter: steady hand is smooth, fast hand stays responsive."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = LowPassFilter()
        self._dx = LowPassFilter()
        self._last_raw: Optional[float] = None
        self._last_time: Optional[float] = None

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._last_raw = None
        self._last_time = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def apply(self, value: float, now: float) -> float:
        if self._last_time is None or self._last_raw is None:
            self._last_time = now
            self._last_raw = value
            return self._x.apply(value, 1.0)

        dt = max(now - self._last_time, 1.0 / 240.0)
        raw_velocity = (value - self._last_raw) / dt
        filtered_velocity = self._dx.apply(raw_velocity, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(filtered_velocity)
        filtered = self._x.apply(value, self._alpha(cutoff, dt))

        self._last_time = now
        self._last_raw = value
        return filtered


class CursorFilter:
    def __init__(
        self,
        min_cutoff: float,
        beta: float,
        deadzone: float,
        jump_reset: float,
    ) -> None:
        self.deadzone = deadzone
        self.jump_reset = jump_reset
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._last_output: Optional[Point] = None

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._last_output = None

    def apply(self, target: Point, now: float) -> Point:
        if self._last_output is not None:
            if distance(target, self._last_output) > self.jump_reset:
                self.reset()

        x = self._fx.apply(target[0], now)
        y = self._fy.apply(target[1], now)

        if self._last_output is None:
            self._last_output = (x, y)
            return self._last_output

        dx = x - self._last_output[0]
        dy = y - self._last_output[1]
        delta = math.hypot(dx, dy)
        if delta <= self.deadzone:
            return self._last_output

        # Soft deadzone: suppress hand tremor without a visible jump when motion resumes.
        move_scale = (delta - self.deadzone) / delta
        self._last_output = (
            self._last_output[0] + dx * move_scale,
            self._last_output[1] + dy * move_scale,
        )
        return self._last_output


class PyAutoGuiMouse:
    name = "pyautogui"

    def __init__(self) -> None:
        try:
            import pyautogui
        except ModuleNotFoundError as exc:
            raise RuntimeError("Не найден pyautogui. Запусти ./setup.sh.") from exc
        except Exception as exc:
            raise RuntimeError(
                "PyAutoGUI не смог подключиться к графической сессии."
            ) from exc

        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True
        pyautogui.MINIMUM_DURATION = 0
        pyautogui.MINIMUM_SLEEP = 0
        self._pyautogui = pyautogui
        self.screen_size = tuple(int(v) for v in pyautogui.size())

    def move_to(self, point: Point) -> None:
        self._pyautogui.moveTo(int(point[0]), int(point[1]), duration=0)

    def click(self, button: str) -> None:
        self._pyautogui.click(button=button)

    def close(self) -> None:
        return None


class UInputMouse:
    name = "uinput"

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        self.screen_size = screen_size
        self._fd: Optional[int] = None
        self._last_target: Optional[Point] = None
        self._open()

    def _open(self) -> None:
        fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        try:
            for event_type in (EV_KEY, EV_REL):
                fcntl.ioctl(fd, UI_SET_EVBIT, event_type)
            for code in (BTN_LEFT, BTN_RIGHT):
                fcntl.ioctl(fd, UI_SET_KEYBIT, code)
            for code in (REL_X, REL_Y):
                fcntl.ioctl(fd, UI_SET_RELBIT, code)

            name = b"hand-mouse-control"
            device = struct.pack(
                "80sHHHHi" + ("i" * ABS_CNT * 4),
                name,
                BUS_USB,
                0x1209,
                0x0001,
                1,
                0,
                *([0] * ABS_CNT * 4),
            )
            os.write(fd, device)
            fcntl.ioctl(fd, UI_DEV_CREATE)
            time.sleep(0.15)
        except Exception:
            os.close(fd)
            raise
        self._fd = fd

    def _emit(self, event_type: int, code: int, value: int) -> None:
        if self._fd is None:
            return
        now = time.time()
        seconds = int(now)
        microseconds = int((now - seconds) * 1_000_000)
        event = struct.pack("llHHi", seconds, microseconds, event_type, code, int(value))
        os.write(self._fd, event)

    def _syn(self) -> None:
        self._emit(EV_SYN, SYN_REPORT, 0)

    def move_to(self, point: Point) -> None:
        if self._last_target is None:
            self._last_target = point
            return

        dx = int(round(point[0] - self._last_target[0]))
        dy = int(round(point[1] - self._last_target[1]))
        self._last_target = point

        if dx == 0 and dy == 0:
            return
        if dx:
            self._emit(EV_REL, REL_X, dx)
        if dy:
            self._emit(EV_REL, REL_Y, dy)
        self._syn()

    def click(self, button: str) -> None:
        code = BTN_RIGHT if button == "right" else BTN_LEFT
        self._emit(EV_KEY, code, 1)
        self._syn()
        time.sleep(0.025)
        self._emit(EV_KEY, code, 0)
        self._syn()

    def close(self) -> None:
        if self._fd is None:
            return
        try:
            fcntl.ioctl(self._fd, UI_DEV_DESTROY)
        finally:
            os.close(self._fd)
            self._fd = None


@dataclass
class GestureLatch:
    start_threshold: float
    release_threshold: float
    cooldown: float
    active: bool = False
    last_fire: float = -999.0

    def update(self, value: float, now: float) -> bool:
        if self.active:
            if value > self.release_threshold:
                self.active = False
            return False

        if value < self.start_threshold and now - self.last_fire >= self.cooldown:
            self.active = True
            self.last_fire = now
            return True

        return False


@dataclass(frozen=True)
class HandMetrics:
    cursor_point: Point
    index_tip: Point
    index_mcp: Point
    index_pip: Point
    middle_tip: Point
    middle_pip: Point
    thumb_tip: Point
    wrist: Point
    middle_mcp: Point
    index_up: bool
    middle_up: bool
    left_pinch: float
    right_pinch: float
    palm_size: float


@dataclass(frozen=True)
class RuntimeConfig:
    camera: int
    width: int
    height: int
    screen_width: int
    screen_height: int
    model_path: Path
    backend: str
    mirror: bool
    preview: bool
    draw_landmarks: bool
    no_control: bool
    no_clicks: bool
    margin: float
    sensitivity: float
    min_cutoff: float
    beta: float
    deadzone: float
    jump_reset: float
    pinch_start: float
    pinch_release: float
    click_cooldown: float
    click_freeze: float
    arm_delay: float
    duration: float
    detection_confidence: float
    tracking_confidence: float


def normalized_landmarks(hand_landmarks: object) -> Sequence[Point]:
    return [(lm.x, lm.y) for lm in hand_landmarks]


def get_hand_metrics(points: Sequence[Point]) -> HandMetrics:
    wrist = points[0]
    thumb_tip = points[4]
    index_mcp = points[5]
    index_pip = points[6]
    index_tip = points[8]
    middle_mcp = points[9]
    middle_pip = points[10]
    middle_tip = points[12]
    pinky_mcp = points[17]

    palm_size = max(
        distance(wrist, middle_mcp),
        distance(index_mcp, pinky_mcp),
        0.001,
    )

    index_up = index_tip[1] < index_pip[1] - 0.015
    middle_up = middle_tip[1] < middle_pip[1] - 0.015
    cursor_point = (
        index_tip[0] * 0.50 + index_pip[0] * 0.35 + index_mcp[0] * 0.15,
        index_tip[1] * 0.50 + index_pip[1] * 0.35 + index_mcp[1] * 0.15,
    )

    return HandMetrics(
        cursor_point=cursor_point,
        index_tip=index_tip,
        index_mcp=index_mcp,
        index_pip=index_pip,
        middle_tip=middle_tip,
        middle_pip=middle_pip,
        thumb_tip=thumb_tip,
        wrist=wrist,
        middle_mcp=middle_mcp,
        index_up=index_up,
        middle_up=middle_up,
        left_pinch=distance(thumb_tip, index_tip) / palm_size,
        right_pinch=distance(thumb_tip, middle_tip) / palm_size,
        palm_size=palm_size,
    )


def map_to_screen(
    point: Point,
    screen_size: Tuple[int, int],
    margin: float,
    sensitivity: float,
) -> Point:
    screen_w, screen_h = screen_size
    active = max(0.05, 1.0 - 2.0 * margin)

    x = (point[0] - margin) / active
    y = (point[1] - margin) / active

    x = 0.5 + (x - 0.5) * sensitivity
    y = 0.5 + (y - 0.5) * sensitivity

    x = clamp(x, 0.0, 1.0)
    y = clamp(y, 0.0, 1.0)

    return (x * (screen_w - 1), y * (screen_h - 1))


def draw_active_area(frame: np.ndarray, margin: float) -> None:
    height, width = frame.shape[:2]
    x1 = int(width * margin)
    y1 = int(height * margin)
    x2 = int(width * (1.0 - margin))
    y2 = int(height * (1.0 - margin))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 210, 120), 1)


def draw_hand_landmarks(frame: np.ndarray, points: Sequence[Point]) -> None:
    height, width = frame.shape[:2]

    def pixel(point: Point) -> Tuple[int, int]:
        return (
            int(clamp(point[0], 0.0, 1.0) * (width - 1)),
            int(clamp(point[1], 0.0, 1.0) * (height - 1)),
        )

    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(
            frame,
            pixel(points[connection.start]),
            pixel(points[connection.end]),
            (80, 190, 255),
            2,
            cv2.LINE_AA,
        )

    for point in points:
        cv2.circle(frame, pixel(point), 4, (50, 255, 120), -1, cv2.LINE_AA)


def draw_control_point(frame: np.ndarray, point: Point) -> None:
    height, width = frame.shape[:2]
    x = int(clamp(point[0], 0.0, 1.0) * (width - 1))
    y = int(clamp(point[1], 0.0, 1.0) * (height - 1))
    cv2.circle(frame, (x, y), 8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 5, (80, 255, 120), -1, cv2.LINE_AA)


def draw_text_lines(frame: np.ndarray, lines: Iterable[str]) -> None:
    y = 28
    for line in lines:
        cv2.putText(
            frame,
            line,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        y += 24


def apply_profile(args: argparse.Namespace) -> None:
    profiles = {
        "steady": {
            "min_cutoff": 0.42,
            "beta": 0.018,
            "deadzone": 14.0,
            "jump_reset": 520.0,
        },
        "balanced": {
            "min_cutoff": 0.62,
            "beta": 0.045,
            "deadzone": 8.0,
            "jump_reset": 560.0,
        },
        "fast": {
            "min_cutoff": 1.15,
            "beta": 0.11,
            "deadzone": 3.0,
            "jump_reset": 680.0,
        },
    }
    selected = profiles[args.profile]
    for key, value in selected.items():
        if getattr(args, key) is None:
            setattr(args, key, value)


def parse_args(argv: Sequence[str]) -> RuntimeConfig:
    parser = argparse.ArgumentParser(
        description="Управление мышью рукой через камеру.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="Индекс камеры OpenCV.")
    parser.add_argument("--width", type=int, default=640, help="Желаемая ширина кадра.")
    parser.add_argument("--height", type=int, default=480, help="Желаемая высота кадра.")
    parser.add_argument("--screen-width", type=int, default=0, help="Ширина экрана для uinput; 0 = определить автоматически.")
    parser.add_argument("--screen-height", type=int, default=0, help="Высота экрана для uinput; 0 = определить автоматически.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Путь к MediaPipe hand_landmarker.task.")
    parser.add_argument("--backend", choices=("auto", "uinput", "pyautogui"), default="auto", help="Способ управления мышью.")
    parser.add_argument(
        "--profile",
        choices=("steady", "balanced", "fast"),
        default="balanced",
        help="Готовый набор параметров сглаживания.",
    )
    parser.add_argument("--no-mirror", action="store_true", help="Не зеркалить изображение.")
    parser.add_argument("--hide-preview", action="store_true", help="Не показывать окно камеры.")
    parser.add_argument("--draw-landmarks", action="store_true", help="Рисовать полный скелет руки; полезно для диагностики, но медленнее.")
    parser.add_argument("--no-control", action="store_true", help="Только распознавать, не двигать мышь.")
    parser.add_argument("--no-clicks", action="store_true", help="Отключить клики.")
    parser.add_argument("--margin", type=float, default=0.13, help="Мертвая рамка кадра для полного хода курсора.")
    parser.add_argument("--sensitivity", type=float, default=1.10, help="Усиление движения руки.")
    parser.add_argument("--min-cutoff", dest="min_cutoff", type=float, default=None, help="Больше значение = быстрее, меньше сглаживания.")
    parser.add_argument("--beta", type=float, default=None, help="Больше значение = меньше задержка при быстрых движениях.")
    parser.add_argument("--deadzone", type=float, default=None, help="Пиксели, которые фильтр считает дрожанием.")
    parser.add_argument("--jump-reset", dest="jump_reset", type=float, default=None, help="Сброс фильтра при резком скачке цели.")
    parser.add_argument("--pinch-start", type=float, default=0.23, help="Порог начала щипка.")
    parser.add_argument("--pinch-release", type=float, default=0.31, help="Порог отпускания щипка.")
    parser.add_argument("--click-cooldown", type=float, default=0.38, help="Минимальная пауза между кликами.")
    parser.add_argument("--click-freeze", type=float, default=0.12, help="Пауза движения курсора после клика.")
    parser.add_argument("--arm-delay", type=float, default=1.0, help="Задержка перед включением управления после старта.")
    parser.add_argument("--duration", type=float, default=0.0, help="Автовыход через N секунд; 0 = без ограничения.")
    parser.add_argument("--detection-confidence", type=float, default=0.62, help="Порог первичного поиска руки.")
    parser.add_argument("--tracking-confidence", type=float, default=0.62, help="Порог трекинга руки.")

    args = parser.parse_args(argv)
    apply_profile(args)

    return RuntimeConfig(
        camera=args.camera,
        width=args.width,
        height=args.height,
        screen_width=max(0, args.screen_width),
        screen_height=max(0, args.screen_height),
        model_path=args.model_path,
        backend=args.backend,
        mirror=not args.no_mirror,
        preview=not args.hide_preview,
        draw_landmarks=args.draw_landmarks,
        no_control=args.no_control,
        no_clicks=args.no_clicks,
        margin=clamp(args.margin, 0.02, 0.35),
        sensitivity=clamp(args.sensitivity, 0.5, 2.5),
        min_cutoff=max(0.05, args.min_cutoff),
        beta=max(0.0, args.beta),
        deadzone=max(0.0, args.deadzone),
        jump_reset=max(60.0, args.jump_reset),
        pinch_start=max(0.05, args.pinch_start),
        pinch_release=max(args.pinch_start + 0.02, args.pinch_release),
        click_cooldown=max(0.05, args.click_cooldown),
        click_freeze=max(0.0, args.click_freeze),
        arm_delay=max(0.0, args.arm_delay),
        duration=max(0.0, args.duration),
        detection_confidence=clamp(args.detection_confidence, 0.1, 0.99),
        tracking_confidence=clamp(args.tracking_confidence, 0.1, 0.99),
    )


def detect_screen_size(config: RuntimeConfig) -> Tuple[int, int]:
    if config.screen_width and config.screen_height:
        return config.screen_width, config.screen_height

    try:
        result = subprocess.run(
            ["xrandr"],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        match = re.search(r"current\s+(\d+)\s+x\s+(\d+)", result.stdout)
        if match:
            return int(match.group(1)), int(match.group(2))
    except Exception:
        pass

    return 1920, 1080


def configure_mouse(config: RuntimeConfig) -> Tuple[Tuple[int, int], object | None]:
    screen_size = detect_screen_size(config)
    if config.no_control:
        return screen_size, None

    prefer_uinput = config.backend == "uinput" or (
        config.backend == "auto"
        and os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )

    if prefer_uinput:
        if not os.path.exists("/dev/uinput"):
            if config.backend == "uinput":
                raise SystemExit("Не найден /dev/uinput.")
        elif not os.access("/dev/uinput", os.W_OK):
            if config.backend == "uinput":
                raise SystemExit("Нет прав на запись в /dev/uinput. Нужна группа input.")
        else:
            try:
                mouse = UInputMouse(screen_size=screen_size)
                return screen_size, mouse
            except Exception as exc:
                if config.backend == "uinput":
                    raise SystemExit(f"Не удалось создать uinput-мышь: {exc}") from exc
                print(f"uinput недоступен, пробую PyAutoGUI: {exc}", file=sys.stderr)

    try:
        mouse = PyAutoGuiMouse()
        return mouse.screen_size, mouse
    except RuntimeError as exc:
        raise SystemExit(
            f"{exc} Запускай из обычного терминала рабочего стола или используй --backend uinput."
        ) from exc


def warn_about_wayland(config: RuntimeConfig, mouse: object | None) -> None:
    if config.no_control or getattr(mouse, "name", "") == "uinput":
        return

    session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if session_type == "wayland":
        print(
            "Предупреждение: сессия Wayland может блокировать управление мышью. "
            "Если курсор не двигается, выбери Ubuntu on Xorg на экране входа.",
            file=sys.stderr,
        )


def open_camera(config: RuntimeConfig) -> cv2.VideoCapture:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(config.camera, backend)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise SystemExit(
            f"Не удалось открыть камеру {config.camera}. Попробуй ./run.sh --camera 1"
        )
    return cap


def main(argv: Sequence[str]) -> int:
    config = parse_args(argv)

    if not config.model_path.exists():
        raise SystemExit(
            f"Не найдена модель руки: {config.model_path}\n"
            "Запусти ./setup.sh или скачай hand_landmarker.task в папку models/."
        )

    screen_size, mouse = configure_mouse(config)
    warn_about_wayland(config, mouse)

    cap = open_camera(config)
    base_options = BaseOptions(model_asset_path=str(config.model_path))
    hand_options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=config.detection_confidence,
        min_hand_presence_confidence=config.tracking_confidence,
        min_tracking_confidence=config.tracking_confidence,
    )

    cursor_filter = CursorFilter(
        min_cutoff=config.min_cutoff,
        beta=config.beta,
        deadzone=config.deadzone,
        jump_reset=config.jump_reset,
    )
    left_click = GestureLatch(
        start_threshold=config.pinch_start,
        release_threshold=config.pinch_release,
        cooldown=config.click_cooldown,
    )
    right_click = GestureLatch(
        start_threshold=config.pinch_start,
        release_threshold=config.pinch_release,
        cooldown=config.click_cooldown,
    )

    freeze_until = 0.0
    last_hand_time = 0.0
    frame_counter = 0
    fps_started = time.monotonic()
    fps = 0.0
    armed_at = time.monotonic() + config.arm_delay

    print("Жесты: указательный палец = движение, большой+указательный = левый клик, большой+средний = правый клик.")
    if getattr(mouse, "name", "") == "pyautogui":
        print("Выход: q в окне камеры или Ctrl+C в терминале. PyAutoGUI fail-safe: мышь в левый верхний угол.")
    else:
        print("Выход: q в окне камеры или Ctrl+C в терминале.")
    print(f"Экран: {screen_size[0]}x{screen_size[1]}. Backend: {getattr(mouse, 'name', 'none')}.")
    if config.no_control:
        print("Режим проверки: мышь и клики не выполняются.")

    started_at = time.monotonic()

    with vision.HandLandmarker.create_from_options(hand_options) as landmarker:
        while True:
            if config.duration and time.monotonic() - started_at >= config.duration:
                break

            ok, frame = cap.read()
            if not ok:
                print("Камера перестала отдавать кадры.", file=sys.stderr)
                break

            if config.mirror:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now = time.monotonic()
            timestamp_ms = int((now - started_at) * 1000)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            status = "no hand"
            gesture = "-"
            left_ratio = 0.0
            right_ratio = 0.0
            cursor_xy: Optional[Point] = None

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                points = normalized_landmarks(hand_landmarks)
                metrics = get_hand_metrics(points)
                left_ratio = metrics.left_pinch
                right_ratio = metrics.right_pinch
                last_hand_time = now

                if config.preview and config.draw_landmarks:
                    draw_hand_landmarks(frame, points)
                elif config.preview:
                    draw_control_point(frame, metrics.cursor_point)

                if now < armed_at:
                    status = "arming"
                else:
                    left_fired = False
                    right_fired = False
                    if not config.no_clicks:
                        left_fired = left_click.update(metrics.left_pinch, now)
                        right_allowed = metrics.left_pinch > config.pinch_release
                        right_event = right_click.update(metrics.right_pinch, now)
                        right_fired = right_allowed and right_event

                    if left_fired:
                        status = "tracking"
                        gesture = "left click"
                        freeze_until = now + config.click_freeze
                        if mouse is not None:
                            mouse.click(button="left")
                    elif right_fired:
                        status = "tracking"
                        gesture = "right click"
                        freeze_until = now + config.click_freeze
                        if mouse is not None:
                            mouse.click(button="right")
                    elif metrics.index_up:
                        status = "tracking"
                        gesture = "move"
                        target = map_to_screen(
                            metrics.cursor_point,
                            screen_size=screen_size,
                            margin=config.margin,
                            sensitivity=config.sensitivity,
                        )

                        if now >= freeze_until:
                            cursor_xy = cursor_filter.apply(target, now)
                            if mouse is not None:
                                mouse.move_to(cursor_xy)
                    else:
                        status = "hand paused"
                        gesture = "index down"
                        cursor_filter.reset()
            else:
                if now - last_hand_time > 0.25:
                    cursor_filter.reset()

            frame_counter += 1
            elapsed = now - fps_started
            if elapsed >= 0.5:
                fps = frame_counter / elapsed
                frame_counter = 0
                fps_started = now

            if config.preview:
                draw_active_area(frame, config.margin)
                lines = [
                    f"{status} | {gesture} | fps {fps:.1f}",
                    f"pinch L {left_ratio:.2f} R {right_ratio:.2f}",
                    f"smooth cutoff {config.min_cutoff:.2f} beta {config.beta:.3f} deadzone {config.deadzone:.1f}",
                ]
                if cursor_xy is not None:
                    lines.append(f"cursor {int(cursor_xy[0])}, {int(cursor_xy[1])}")
                if config.no_control:
                    lines.append("NO CONTROL")
                draw_text_lines(frame, lines)
                cv2.imshow("Hand Mouse Control", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    cursor_filter.reset()
            else:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    if mouse is not None:
        mouse.close()
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
