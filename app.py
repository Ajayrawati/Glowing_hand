"""Neon hand strings: a webcam hand-tracking visual effect."""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
FINGERTIPS = (4, 8, 12, 16, 20)

# OpenCV uses BGR colors.
PALETTES = (
    ((255, 70, 220), (255, 230, 50), (80, 255, 120), (40, 180, 255), (210, 80, 255)),
    ((255, 120, 30), (255, 220, 70), (110, 255, 80), (255, 80, 80), (220, 80, 255)),
    ((255, 255, 80), (255, 120, 40), (170, 70, 255), (50, 220, 255), (80, 255, 170)),
)


@dataclass
class Hand:
    points: list[tuple[int, int]]
    label: str = ""


class HandTracker:
    def __init__(self, detection_confidence: float = 0.65) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is required for live tracking. "
                "Run: python -m pip install -r requirements.txt"
            ) from exc

        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=0.55,
        )

    def process(self, frame: np.ndarray) -> list[Hand]:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        hands: list[Hand] = []

        if not result.multi_hand_landmarks:
            return hands

        handedness = result.multi_handedness or []
        for index, landmarks in enumerate(result.multi_hand_landmarks):
            points = [
                (
                    min(width - 1, max(0, int(mark.x * width))),
                    min(height - 1, max(0, int(mark.y * height))),
                )
                for mark in landmarks.landmark
            ]
            label = ""
            if index < len(handedness):
                label = handedness[index].classification[0].label
            hands.append(Hand(points, label))

        return sorted(hands, key=lambda hand: hand.points[0][0])

    def close(self) -> None:
        self._hands.close()


class NeonRenderer:
    def __init__(self, trail_length: int = 8) -> None:
        self.palette_index = 0
        self.show_hud = True
        self.show_trails = True
        self.trails: deque[list[tuple[tuple[int, int], tuple[int, int]]]] = deque(
            maxlen=trail_length
        )

    @property
    def colors(self) -> tuple[tuple[int, int, int], ...]:
        return PALETTES[self.palette_index]

    def cycle_palette(self) -> None:
        self.palette_index = (self.palette_index + 1) % len(PALETTES)

    @staticmethod
    def _glow_line(
        canvas: np.ndarray,
        glow: np.ndarray,
        start: tuple[int, int],
        end: tuple[int, int],
        color: tuple[int, int, int],
        width: int = 2,
        alpha: float = 1.0,
    ) -> None:
        scaled = tuple(int(channel * alpha) for channel in color)
        cv2.line(glow, start, end, scaled, width * 7, cv2.LINE_AA)
        cv2.line(canvas, start, end, scaled, width + 2, cv2.LINE_AA)
        core = tuple(min(255, int(channel * 0.35 + 165 * alpha)) for channel in color)
        cv2.line(canvas, start, end, core, max(1, width - 1), cv2.LINE_AA)

    @staticmethod
    def _glow_point(
        canvas: np.ndarray,
        glow: np.ndarray,
        point: tuple[int, int],
        color: tuple[int, int, int],
        radius: int = 4,
    ) -> None:
        cv2.circle(glow, point, radius * 4, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, point, radius + 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, point, max(1, radius - 1), (245, 245, 255), -1, cv2.LINE_AA)

    def render(
        self,
        frame: np.ndarray,
        hands: list[Hand],
        elapsed: float,
        fps: float = 0.0,
    ) -> np.ndarray:
        output = frame.copy()
        glow = np.zeros_like(frame)
        links: list[tuple[tuple[int, int], tuple[int, int]]] = []

        # Dim the camera slightly so the neon remains readable in bright rooms.
        output = cv2.convertScaleAbs(output, alpha=0.78, beta=-8)

        for hand_index, hand in enumerate(hands):
            hand_color = self.colors[(hand_index * 2) % len(self.colors)]
            for start_index, end_index in HAND_CONNECTIONS:
                self._glow_line(
                    output,
                    glow,
                    hand.points[start_index],
                    hand.points[end_index],
                    hand_color,
                    width=1,
                    alpha=0.55,
                )
            for fingertip in FINGERTIPS:
                self._glow_point(
                    output, glow, hand.points[fingertip], self.colors[fingertip % 5], 3
                )

        if len(hands) == 2:
            for color_index, fingertip in enumerate(FINGERTIPS):
                start = hands[0].points[fingertip]
                end = hands[1].points[fingertip]
                links.append((start, end))

                # A subtle wave makes each string look electrically alive.
                wave_points = self._wave_points(start, end, elapsed, color_index)
                for point_a, point_b in zip(wave_points, wave_points[1:]):
                    self._glow_line(
                        output, glow, point_a, point_b, self.colors[color_index], width=2
                    )

                spark_t = (elapsed * (0.38 + color_index * 0.035) + color_index * 0.17) % 1
                spark = self._lerp(start, end, spark_t)
                self._glow_point(output, glow, spark, self.colors[color_index], 3)

            self.trails.append(links)
        elif len(hands) == 1:
            palm = hand.points[0]
            for color_index, fingertip in enumerate(FINGERTIPS):
                start = palm
                end = hand.points[fingertip]
                self._glow_line(output, glow, start, end, self.colors[color_index], 2, 0.8)
        else:
            self.trails.clear()

        if self.show_trails and len(self.trails) > 1:
            for age, old_links in enumerate(self.trails):
                alpha = 0.04 + 0.16 * ((age + 1) / len(self.trails))
                for color_index, (start, end) in enumerate(old_links):
                    cv2.line(
                        glow,
                        start,
                        end,
                        tuple(int(value * alpha) for value in self.colors[color_index]),
                        2,
                        cv2.LINE_AA,
                    )

        blurred = cv2.GaussianBlur(glow, (0, 0), sigmaX=12, sigmaY=12)
        output = cv2.addWeighted(output, 1.0, blurred, 0.9, 0)
        output = cv2.addWeighted(output, 1.0, glow, 0.32, 0)

        if self.show_hud:
            self._draw_hud(output, len(hands), fps)
        return output

    @staticmethod
    def _lerp(
        start: tuple[int, int], end: tuple[int, int], amount: float
    ) -> tuple[int, int]:
        return (
            int(start[0] + (end[0] - start[0]) * amount),
            int(start[1] + (end[1] - start[1]) * amount),
        )

    @staticmethod
    def _wave_points(
        start: tuple[int, int],
        end: tuple[int, int],
        elapsed: float,
        offset: int,
        segments: int = 18,
    ) -> list[tuple[int, int]]:
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = max(1.0, math.hypot(dx, dy))
        normal_x, normal_y = -dy / length, dx / length
        points = []
        for segment in range(segments + 1):
            amount = segment / segments
            envelope = math.sin(math.pi * amount)
            wave = math.sin(amount * math.pi * 4 + elapsed * 5 + offset) * 3.5 * envelope
            points.append(
                (
                    int(start[0] + dx * amount + normal_x * wave),
                    int(start[1] + dy * amount + normal_y * wave),
                )
            )
        return points

    @staticmethod
    def _draw_hud(frame: np.ndarray, hand_count: int, fps: float) -> None:
        status = "ENERGY LINKED" if hand_count == 2 else "SHOW BOTH HANDS"
        color = (100, 255, 130) if hand_count == 2 else (80, 190, 255)
        cv2.rectangle(frame, (18, 18), (236, 76), (8, 12, 18), -1)
        cv2.rectangle(frame, (18, 18), (236, 76), color, 1)
        cv2.putText(frame, status, (32, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"TRACKED {hand_count}/2   {fps:02.0f} FPS",
            (32, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (190, 205, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Q quit   C color   T trails   H HUD   S snapshot",
            (18, frame.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 225, 230),
            1,
            cv2.LINE_AA,
        )


def synthetic_hands(width: int, height: int, elapsed: float) -> list[Hand]:
    """Create animated landmarks for demo and renderer testing."""
    hands = []
    for side in (-1, 1):
        center_x = int(width * (0.27 if side < 0 else 0.73))
        center_y = int(height * 0.62 + math.sin(elapsed * 1.7 + side) * 12)
        mirror = 1 if side < 0 else -1
        points = [(center_x, center_y)] * 21
        bases = ((-46, -12), (-25, -42), (0, -48), (25, -40), (45, -20))
        finger_ids = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                      (13, 14, 15, 16), (17, 18, 19, 20))
        for finger, ((base_x, base_y), ids) in enumerate(zip(bases, finger_ids)):
            for joint, landmark_id in enumerate(ids, start=1):
                spread = base_x * mirror
                extension = joint / 4
                points[landmark_id] = (
                    int(center_x + spread * (0.45 + extension * 0.55)),
                    int(center_y + base_y - extension * (60 + finger * 4)),
                )
        hands.append(Hand(points, "Left" if side < 0 else "Right"))
    return hands


def save_snapshot(frame: np.ndarray, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_dir / time.strftime("neon-hands-%Y%m%d-%H%M%S.jpg")
    cv2.imwrite(str(filename), frame)
    return filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Neon hand strings webcam effect")
    parser.add_argument("--camera", type=int, default=0, help="camera device number")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--demo", action="store_true", help="use animated fake hands")
    parser.add_argument("--headless", action="store_true", help="render without a window")
    parser.add_argument("--frames", type=int, default=0, help="stop after N frames")
    parser.add_argument("--output", type=Path, help="write the final frame to this path")
    return parser.parse_args()


def run() -> int:
    args = parse_args()
    renderer = NeonRenderer()
    tracker = None if args.demo else HandTracker()
    camera = None

    if not args.demo:
        camera = cv2.VideoCapture(args.camera)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not camera.isOpened():
            print(f"Could not open camera {args.camera}. Try --camera 1 or use --demo.")
            tracker.close()
            return 1

    started = previous = time.perf_counter()
    smoothed_fps = 0.0
    frame_number = 0
    rendered = None

    try:
        while True:
            if args.demo:
                frame = np.full((args.height, args.width, 3), (18, 14, 24), dtype=np.uint8)
                elapsed = time.perf_counter() - started
                hands = synthetic_hands(args.width, args.height, elapsed)
            else:
                ok, frame = camera.read()
                if not ok:
                    print("Camera stopped returning frames.")
                    return 1
                frame = cv2.flip(frame, 1)
                elapsed = time.perf_counter() - started
                hands = tracker.process(frame)

            now = time.perf_counter()
            instant_fps = 1.0 / max(0.0001, now - previous)
            smoothed_fps = instant_fps if not smoothed_fps else smoothed_fps * 0.9 + instant_fps * 0.1
            previous = now
            rendered = renderer.render(frame, hands, elapsed, smoothed_fps)
            frame_number += 1

            if not args.headless:
                cv2.imshow("Neon Hand Strings", rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    renderer.cycle_palette()
                elif key == ord("t"):
                    renderer.show_trails = not renderer.show_trails
                elif key == ord("h"):
                    renderer.show_hud = not renderer.show_hud
                elif key == ord("s"):
                    print(f"Saved {save_snapshot(rendered, Path('snapshots'))}")

            if args.frames and frame_number >= args.frames:
                break
    finally:
        if camera is not None:
            camera.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()

    if args.output and rendered is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), rendered)
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
