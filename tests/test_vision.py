import numpy as np
import pytest

from src import vision
from src.vision import _even, _even_coord, detect_streamer_webcam


class _FakeCv2:
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_POS_MSEC = 0
    COLOR_BGR2GRAY = 6
    INTER_AREA = 1

    def __init__(self, frames: list[np.ndarray], width: int, height: int) -> None:
        self.VideoCapture = lambda _: _FakeCapture(frames, width, height)

    @staticmethod
    def cvtColor(frame: np.ndarray, code: int) -> np.ndarray:
        return frame[..., 0]

    @staticmethod
    def resize(image: np.ndarray, size: tuple[int, int], interpolation: int = 0) -> np.ndarray:
        height, width = image.shape[:2]
        y_idx = np.linspace(0, height - 1, size[1]).astype(int)
        x_idx = np.linspace(0, width - 1, size[0]).astype(int)
        return image[np.ix_(y_idx, x_idx)]

    @staticmethod
    def absdiff(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return np.abs(first.astype(np.int16) - second.astype(np.int16)).astype(np.uint8)


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray], width: int, height: int) -> None:
        self._frames = iter(frames)
        self._width = width
        self._height = height

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == _FakeCv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop == _FakeCv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        return 0.0

    def set(self, prop: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = next(self._frames, None)
        return (frame is not None, frame)

    def release(self) -> None:
        return None


class _FakeCascade:
    def __init__(self, faces: list[tuple[int, int, int, int]]) -> None:
        self._faces = faces

    def detectMultiScale(self, *args: object, **kwargs: object) -> list[tuple[int, int, int, int]]:
        return self._faces


@pytest.fixture
def install_fake_vision(monkeypatch: pytest.MonkeyPatch):
    def _install(
        faces: list[tuple[int, int, int, int]],
        frames: list[np.ndarray],
        width: int = 800,
        height: int = 800,
    ) -> None:
        monkeypatch.setattr(vision, "cv2", _FakeCv2(frames, width, height))
        monkeypatch.setattr(vision, "_load_face_cascade", lambda: _FakeCascade(faces))

    return _install


def _frames(count: int = 7) -> list[np.ndarray]:
    return [np.zeros((800, 800, 3), dtype=np.uint8) for _ in range(count)]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (10, 10),
        (11, 10),
        (2, 2),
        (3, 2),
        (0, 2),
        (1, 2),
        (-1, 2),
        (-4, 2),
    ],
)
def test_even_returns_lower_even_value_with_floor_of_two(value: int, expected: int) -> None:
    assert _even(value) == expected


@pytest.mark.parametrize(
    "face_box",
    [
        (350, 300, 80, 100),
        (40, 50, 200, 250),
    ],
)
def test_detect_streamer_webcam_rejects_full_screen_speaker(
    install_fake_vision,
    face_box: tuple[int, int, int, int],
) -> None:
    install_fake_vision([face_box], _frames())

    assert detect_streamer_webcam("video.mp4", 0.0, 30.0) is None


def test_detect_streamer_webcam_rejects_static_face_region(install_fake_vision) -> None:
    poster = np.zeros((800, 800, 3), dtype=np.uint8)
    poster[60:220, 60:200] = 200
    install_fake_vision([(60, 60, 140, 160)], [poster.copy() for _ in range(7)])

    assert detect_streamer_webcam("video.mp4", 0.0, 30.0) is None


def test_detect_streamer_webcam_accepts_moving_edge_face(install_fake_vision) -> None:
    frames = []
    for offset in range(7):
        frame = np.zeros((800, 800, 3), dtype=np.uint8)
        frame[150:190, 70 + offset * 10 : 90 + offset * 10] = 255
        frames.append(frame)
    install_fake_vision([(60, 60, 140, 160)], frames)

    assert detect_streamer_webcam("video.mp4", 0.0, 30.0) is not None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (10, 10),
        (11, 10),
        (2, 2),
        (1, 0),
        (0, 0),
        (-3, 0),
    ],
)
def test_even_coord_allows_zero_and_floors_odd(value: int, expected: int) -> None:
    assert _even_coord(value) == expected


def test_detect_streamer_webcam_keeps_top_left_origin_at_zero(install_fake_vision) -> None:
    frames = []
    for offset in range(7):
        frame = np.zeros((800, 800, 3), dtype=np.uint8)
        frame[10:50, 10 + offset * 8 : 30 + offset * 8] = 255
        frames.append(frame)
    install_fake_vision([(0, 0, 100, 100)], frames, width=800, height=800)

    box = detect_streamer_webcam("video.mp4", 0.0, 30.0)
    assert box is not None
    assert box.x == 0
    assert box.y == 0
    assert box.x + box.w <= 800
    assert box.y + box.h <= 800


def test_detect_streamer_webcam_stays_within_odd_frame_bounds(install_fake_vision) -> None:
    frames = []
    for offset in range(7):
        frame = np.zeros((801, 801, 3), dtype=np.uint8)
        frame[670:760, 670 + offset * 10 : 700 + offset * 10] = 255
        frames.append(frame)
    install_fake_vision([(660, 660, 140, 140)], frames, width=801, height=801)

    box = detect_streamer_webcam("video.mp4", 0.0, 30.0, target_aspect=0.4)
    assert box is not None
    for coord in (box.x, box.y, box.w, box.h):
        assert coord % 2 == 0
    assert box.w >= 2 and box.h >= 2
    assert box.x >= 0 and box.y >= 0
    assert box.x + box.w <= 801
    assert box.y + box.h <= 801


def test_detect_streamer_webcam_returns_none_when_cascade_empty(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cap = _FakeCapture(_frames(), 800, 800)
    released = False

    def _mark_release() -> None:
        nonlocal released
        released = True

    cap.release = _mark_release  # type: ignore[method-assign]
    fake_cv2 = _FakeCv2([], 800, 800)
    fake_cv2.VideoCapture = lambda _: cap

    class _EmptyCascade:
        def empty(self) -> bool:
            return True

    monkeypatch.setattr(vision, "cv2", fake_cv2)
    monkeypatch.setattr(vision, "_load_face_cascade", lambda: _EmptyCascade())

    assert detect_streamer_webcam("video.mp4", 0.0, 30.0) is None
    assert released
    assert "failed to load" in capsys.readouterr().err


def test_detect_streamer_webcam_releases_capture_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = _FakeCapture(_frames(), 800, 800)
    released = False

    def _mark_release() -> None:
        nonlocal released
        released = True

    cap.release = _mark_release  # type: ignore[method-assign]
    fake_cv2 = _FakeCv2([], 800, 800)
    fake_cv2.VideoCapture = lambda _: cap

    class _BoomCascade:
        def detectMultiScale(self, *args: object, **kwargs: object) -> list:
            raise RuntimeError("opencv error")

    monkeypatch.setattr(vision, "cv2", fake_cv2)
    monkeypatch.setattr(vision, "_load_face_cascade", lambda: _BoomCascade())

    with pytest.raises(RuntimeError, match="opencv error"):
        detect_streamer_webcam("video.mp4", 0.0, 30.0)
    assert released


def test_detect_streamer_webcam_tolerates_single_fullscreen_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = []
    for offset in range(7):
        frame = np.zeros((800, 800, 3), dtype=np.uint8)
        frame[150:190, 70 + offset * 10 : 90 + offset * 10] = 255
        frames.append(frame)

    call_idx = {"n": 0}

    class _MixedCascade:
        def detectMultiScale(self, *args: object, **kwargs: object) -> list[tuple[int, int, int, int]]:
            idx = call_idx["n"]
            call_idx["n"] += 1
            if idx == 2:
                return [(350, 300, 80, 100)]  # single stray full-screen frame
            return [(60, 60, 140, 160)]

    monkeypatch.setattr(vision, "cv2", _FakeCv2(frames, 800, 800))
    monkeypatch.setattr(vision, "_load_face_cascade", lambda: _MixedCascade())

    assert detect_streamer_webcam("video.mp4", 0.0, 30.0) is not None


def test_detect_streamer_webcam_reuses_external_capture_without_releasing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = []
    for offset in range(7):
        frame = np.zeros((800, 800, 3), dtype=np.uint8)
        frame[150:190, 70 + offset * 10 : 90 + offset * 10] = 255
        frames.append(frame)
    cap = _FakeCapture(frames, 800, 800)
    released = False

    def _mark_release() -> None:
        nonlocal released
        released = True

    cap.release = _mark_release  # type: ignore[method-assign]
    monkeypatch.setattr(vision, "cv2", _FakeCv2([], 800, 800))
    monkeypatch.setattr(vision, "_load_face_cascade", lambda: _FakeCascade([(60, 60, 140, 160)]))

    box = detect_streamer_webcam("video.mp4", 0.0, 30.0, cap=cap)
    assert box is not None
    assert not released
