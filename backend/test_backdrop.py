"""Checks for BG Replace, Relight and picture lettering: the rules that decide what stays in front of a new background, the
marks a user makes by hand, the compositing arithmetic, the bookkeeping of the background library, what each relight setting
does to a frame and what the automatic light chooses, and how words and numbers are planned for and set on a picture.

No model, no GPU and no real video: frames, mattes and model answers are made up, so these checks are about the code's own
rules. That the models cut a real presenter out well is checked by eye on real recordings, not here.

Run: python3 backend/test_backdrop.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auto import backdrop, backdrop_paint, backdrop_tune, lettering, relight  # noqa: E402
from auto.options import Options  # noqa: E402

_REAL_MATTES = (backdrop.person_matte, backdrop.subject_matte)


def teardown_function() -> None:
    """Restore the real functions after a test supplies synthetic mattes."""
    backdrop.person_matte, backdrop.subject_matte = _REAL_MATTES


H, W = 160, 96


def scene(still: np.ndarray, usual: np.ndarray | None = None) -> dict:
    """A studied scene of H x W: `still` is the still layer, the wall is mid grey (128) and so is what the frame "usually" shows."""
    return {"ok": True, "width": W, "height": H, "still": still.astype(np.float32),
            "usual": usual if usual is not None else np.full((H // 4, W // 4, 3), 128, np.uint8), "plate": np.full((H, W, 3), 128.0, np.float32)}


def with_person(person: np.ndarray):
    """Make `backdrop.matte` use this matte instead of asking the portrait model."""
    backdrop.person_matte = lambda bgr: person.astype(np.float32)


def test_what_is_kept_is_the_person_now_plus_the_still_things() -> None:
    person = np.zeros((H, W), np.float32)
    person[40:120, 30:66] = 1.0
    with_person(person)
    still = np.zeros((H, W), np.float32)
    still[130:160, :] = 1.0                           # a table along the bottom
    frame = np.full((H, W, 3), 128, np.uint8)
    frame[130:, :] = 40
    base = scene(still)
    keep = backdrop.matte(frame, base)
    assert keep[80, 48] > 0.95, "the presenter is kept"
    assert keep[150, 10] > 0.95, "the table is kept although the portrait model does not see it"
    assert keep[10, 10] < 0.05, "the wall goes"

    # A shadow or a reflection changes how the table looks. It is still the table: no hole opens in it.
    shaded = frame.copy()
    shaded[130:, 20:60] = 230
    assert backdrop.matte(shaded, base)[150, 40] > 0.95


def test_the_presenters_seat_is_let_go_only_when_it_shows_bare_wall() -> None:
    with_person(np.zeros((H, W), np.float32))         # the presenter has leaned out of the picture
    still = np.zeros((H, W), np.float32)
    still[40:120, 30:66] = 1.0                        # where they always sat: part of the still layer
    still[130:160, :] = 1.0                           # and the table
    gate = np.zeros((H // 4, W // 4), np.float32)
    gate[10:30, 7:17] = 1.0                           # only the seat may be let go, never the table
    base = {**scene(still), "gate": gate, "wall": np.full((H // 4, W // 4, 3), 128, np.uint8)}
    frame = np.full((H, W, 3), 128, np.uint8)         # the seat now shows the grey wall
    frame[130:, :] = 128                              # and so, absurdly, does the table
    keep = backdrop.matte(frame, base)
    assert keep[80, 48] < 0.05, "the empty seat is not kept as a patch of old wall"
    assert keep[150, 48] > 0.95, "the table is outside the seat's zone and stays whatever it looks like"
    back = frame.copy()
    back[40:120, 30:66] = (200, 190, 185)             # something is in the seat again that is not wall
    assert backdrop.matte(back, base)[80, 48] > 0.95


def test_one_frame_dropouts_of_the_portrait_model_are_thrown_out() -> None:
    arm = np.zeros((8, 8), np.float32)
    arm[2:6, 2:6] = 1.0
    dropped = arm.copy()
    dropped[2:6, 4:6] = 0.0                           # half the arm missing in the middle frame only
    assert (backdrop.steady(arm, dropped, arm) == arm).all(), "a hole neither neighbour has is filled"
    moved = np.roll(arm, 2, axis=1)
    assert (backdrop.steady(arm, moved, moved) == moved).all(), "real movement (two of three agree) is kept"
    assert backdrop.steady(None, dropped, arm) is dropped and backdrop.steady(arm, dropped, None) is dropped, "the first and last frame have nothing to be steadied with"


def test_a_removed_thing_goes_even_when_the_portrait_model_counts_it_as_the_person() -> None:
    person = np.zeros((H, W), np.float32)
    person[40:120, 30:66] = 1.0
    person[124:156, 4:30] = 1.0                       # the portrait model also takes the box on the table for "person"
    with_person(person)
    still = np.zeros((H, W), np.float32)
    still[124:156, 4:30] = 1.0
    usual = np.full((H // 4, W // 4, 3), 128, np.uint8)
    usual[31:39, 1:8] = (200, 60, 20)                 # the box is blue
    frame = np.full((H, W, 3), 128, np.uint8)
    frame[124:156, 4:30] = (200, 60, 20)
    base = scene(still, usual)
    assert backdrop.matte(frame, base)[140, 16] > 0.95, "untouched, the box stays"

    mark = np.zeros((H // 2, W // 2), np.float32)     # marks are stored at half size
    mark[62:78, 2:15] = 1.0
    removed = backdrop.with_tweaks(base, [{"mode": "remove", "label": "the box", "mask": mark}])
    keep = backdrop.matte(frame, removed)
    assert keep[140, 16] < 0.05, "the box is gone"
    assert keep[80, 48] > 0.95, "the presenter is not"

    # A hand moves over where the box is: the place no longer looks as usual, so what the portrait model sees there is kept.
    hand = frame.copy()
    hand[124:156, 4:30] = (150, 170, 210)
    assert backdrop.matte(hand, removed)[140, 16] > 0.9


def test_marks_apply_in_order_and_the_later_one_wins() -> None:
    base = scene(np.zeros((H, W), np.float32))
    area = np.zeros((H // 2, W // 2), np.float32)
    area[10:30, 10:30] = 1.0
    kept = backdrop.with_tweaks(base, [{"mode": "remove", "label": "", "mask": area}, {"mode": "keep", "label": "", "mask": area}])
    assert kept["still"][40, 40] == 1.0 and kept.get("remove") is None, "keep after remove: kept, and nothing left to remove"
    gone = backdrop.with_tweaks(base, [{"mode": "keep", "label": "", "mask": area}, {"mode": "remove", "label": "", "mask": area}])
    assert gone["still"][40, 40] == 0.0 and gone["remove"][40, 40] == 1.0
    assert backdrop.with_tweaks(base, []) is base, "no marks: the scene itself, untouched"
    assert base["still"].max() == 0.0, "the studied scene is never changed in place"


def test_a_soft_edge_loses_the_old_walls_colour() -> None:
    frame = np.full((4, 4, 3), 128, np.uint8)         # the old wall is mid grey
    frame[:, 2:] = 20                                 # a dark thing on the right
    frame[:, 1] = 74                                  # its soft edge: half thing (20), half wall (128)
    keep = np.zeros((4, 4), np.float32)
    keep[:, 2:] = 1.0
    keep[:, 1] = 0.5
    new = np.zeros((4, 4, 3), np.uint8)
    new[:] = (0, 0, 250)                              # a red background
    out = backdrop.compose(frame, keep, {"plate": np.full((4, 4, 3), 128.0, np.float32)}, new)
    assert (out[:, 0] == new[:, 0]).all() and (out[:, 3] == frame[:, 3]).all(), "pure background and pure thing are copied as they are"
    edge = out[0, 1].astype(int)
    assert abs(edge[0] - 10) <= 2 and abs(edge[2] - 135) <= 2, f"half dark thing + half red, with no grey wall left in it: {edge}"


def test_the_background_is_fitted_to_cover_the_frame() -> None:
    import cv2

    with tempfile.TemporaryDirectory() as tmp:
        wide = Path(tmp) / "wide.png"
        img = np.zeros((100, 400, 3), np.uint8)
        img[:, 150:250] = 255                         # a white band in the middle of a wide picture
        cv2.imwrite(str(wide), img)
        fitted = backdrop.fit_background(wide, 90, 160, blur=0)
        assert fitted.shape == (160, 90, 3)
        assert fitted[:, 20:70].mean() > 240, "the middle of the picture is what is shown"
        soft = backdrop.fit_background(wide, 160, 90, blur=3.0)
        assert 5 < int(soft[45, 34].mean()) < 250, "out of focus: the band's edge is a ramp, not a step"
        try:
            backdrop.fit_background(Path(tmp) / "missing.png", 90, 160)
        except ValueError:
            pass
        else:
            raise AssertionError("a picture that cannot be read must be an error")


def test_marks_are_stored_per_video_and_shared_with_its_clean_copy() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        old = backdrop.CACHE
        backdrop.CACHE = Path(tmp)
        try:
            upload, clean = Path(tmp) / "talk.mp4", Path(tmp) / "talk_clean.mp4"
            assert backdrop.load_tweaks(upload) == [] and backdrop.tweaks_stamp(upload) == ""
            mask = np.zeros((40, 24), np.float32)
            mask[5:20, 3:12] = 1.0
            backdrop.save_tweaks(upload, [{"mode": "remove", "label": "the box", "mask": mask}])
            got = backdrop.load_tweaks(clean)
            assert [(t["mode"], t["label"]) for t in got] == [("remove", "the box")], "marks made on the upload apply to the cleaned copy"
            assert got[0]["mask"].shape == (40, 24) and got[0]["mask"][10, 5] == 1.0 and got[0]["mask"][30, 20] == 0.0
            first = backdrop.tweaks_stamp(clean)
            assert first
            backdrop.save_tweaks(upload, [])
            assert backdrop.load_tweaks(upload) == [] and backdrop.tweaks_stamp(upload) != first, "changing the marks changes the stamp (so the finished video is made again)"
        finally:
            backdrop.CACHE = old


def test_a_video_that_cannot_be_done_well_is_refused_with_a_reason() -> None:
    blank = [np.full((H, W, 3), 128, np.uint8) for _ in range(6)]
    backdrop.person_matte = lambda bgr: np.zeros((32, 32), np.float32)
    backdrop.subject_matte = lambda bgr: np.zeros((64, 64), np.float32)
    assert backdrop.study(Path("x.mp4"), frames=blank)["why"] == "no person was found in the picture"
    assert backdrop.study(Path("x.mp4"), frames=blank[:2])["why"] == "too few frames could be read"

    def person(bgr: np.ndarray) -> np.ndarray:
        m = np.zeros((40, 24), np.float32)
        m[14:38, 6:18] = 1.0
        return m

    backdrop.person_matte = person
    backdrop.subject_matte = lambda bgr: np.pad(np.ones((50, 30), np.float32), ((14, 0), (17, 17)))
    still = backdrop.study(Path("x.mp4"), frames=blank)
    assert still["ok"] and still["still"].shape == (H, W) and still["plate"].shape == (H, W, 3)
    assert still["gate"].shape == (H // 4, W // 4) and still["wall"].shape == (H // 4, W // 4, 3)
    # A phone that re-sets its exposure makes the whole picture brighter or darker: that is not movement, and each frame's
    # exposure is read back off the wall.
    lit = [np.full((H, W, 3), 110 + 12 * k, np.uint8) for k in range(6)]
    relit = backdrop.study(Path("x.mp4"), frames=lit)
    assert relit["ok"] and relit["exposure_swing"] > 1.4, relit.get("why")
    assert abs(backdrop.exposure(lit[5], relit) / backdrop.exposure(lit[0], relit) - 170 / 110) < 0.05
    assert backdrop.exposure(lit[0], backdrop.person_only(relit) | {"sure": None}) == 1.0
    # A camera that moves shows a different piece of wall in every sample.
    stripes = np.tile((np.arange(W) // 12 % 2 * 120 + 60).astype(np.uint8)[None, :, None], (H, 1, 3))
    moving = [np.roll(stripes, 5 * k, axis=1) for k in range(6)]
    assert backdrop.study(Path("x.mp4"), frames=moving)["why"] == "the camera moves in this video"


def test_a_hand_held_camera_is_followed() -> None:
    """A wall with things on it, filmed from a slightly different place in every sample: the samples are laid over one
    another, the scene is learned as if the camera had stood still, and `follow` finds where the camera is in a frame and
    moves the still layer and the new background by the same amount."""
    import cv2

    h, w = 480, 288
    rng = np.random.default_rng(11)
    room = cv2.GaussianBlur(rng.integers(40, 220, (h + 80, w + 80, 3), dtype=np.uint8), (0, 0), 3)
    for _ in range(60):       # shelves and frames: corners to hold on to
        x, y = int(rng.integers(0, w + 40)), int(rng.integers(0, h + 40))
        cv2.rectangle(room, (x, y), (x + int(rng.integers(8, 30)), y + int(rng.integers(8, 30))), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    shifts = [(0, 0), (9, -6), (-12, 8), (15, 10), (-7, -11), (4, 13), (0, 0), (-14, 3)]
    at = lambda dx, dy: room[40 + dy:40 + dy + h, 40 + dx:40 + dx + w].copy()  # noqa: E731

    def person(bgr: np.ndarray) -> np.ndarray:
        m = np.zeros((40, 24), np.float32)
        m[22:40, 8:16] = 1.0
        return m

    backdrop.person_matte = person
    backdrop.subject_matte = lambda bgr: np.pad(np.ones((20, 10), np.float32), ((44, 0), (27, 27)))
    scene = backdrop.study(Path("x.mp4"), frames=[at(dx, dy) for dx, dy in shifts])
    assert scene["ok"] and scene.get("following"), scene.get("why")
    frame = at(10, -8)                 # against the middle sample, taken at (-7, -11): the room is 17 further left and 3 further up
    here, behind = backdrop.follow(frame, scene, np.zeros((h, w, 3), np.uint8))
    place = scene["last_place"]
    assert abs(place[0, 2] * 4 + 17) < 2.5 and abs(place[1, 2] * 4 + 3) < 2.5, place
    assert here["still"].shape == (h, w) and not here.get("following") and behind is not None and behind.shape == (h, w, 3)
    still_frame = backdrop.study(Path("x.mp4"), frames=[at(0, 0) for _ in range(6)])
    assert still_frame["ok"] and not still_frame.get("following") and backdrop.follow(frame, still_frame, None) == (still_frame, None)


def test_a_job_can_only_name_a_background_never_a_path() -> None:
    assert Options.from_dict({"backdrop": "../../etc/passwd"}).backdrop == "etcpasswd"
    assert Options.from_dict({"backdrop": "library_warm"}).backdrop == "library_warm"
    assert Options.from_dict({"backdrop": None}).backdrop == ""
    assert Options.from_dict({"backdrop_blur": 99}).backdrop_blur == 5 and Options.from_dict({"backdrop_blur": "soft"}).backdrop_blur == Options().backdrop_blur, "a blur is held within 0..5; nonsense is the default"
    assert backdrop.find("") is None and backdrop.find("no_such_room") is None


def test_painted_backgrounds_get_names_that_do_not_collide() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        old = backdrop.LIBRARY
        backdrop.LIBRARY = Path(tmp)
        try:
            assert backdrop_paint._ident("Reading corner!") == "reading_corner"
            (Path(tmp) / "reading_corner.png").write_bytes(b"x")
            assert backdrop_paint._ident("reading corner") == "reading_corner_2"
            assert backdrop_paint._ident("کتابخانه") == "کتابخانه", "a Persian name is kept"
            assert backdrop_paint._ident("!!!") == "room"
            assert [b["id"] for b in backdrop.library()] == ["reading_corner"]
            assert backdrop_paint.note_of("reading_corner") == {}, "a picture added by hand has no note"
        finally:
            backdrop.LIBRARY = old


def test_ideas_vary_by_chance_by_words_or_by_both() -> None:
    from auto import brain

    asked = []

    def fake(system: str, user: str, schema: dict, **kw):
        asked.append((system, user))
        return {"rooms": [{"name": "Oak study", "scene": "Tall oak shelves with old books and a brass lamp."},
                          {"name": "Bright study", "scene": "White shelves, pale books and a trailing plant by a window."},
                          {"name": "short", "scene": "too short"}]}, {}

    real = brain.ask_json
    brain.ask_json = fake
    try:
        same = backdrop_paint.ideas(3, "a warm library", "seeds")["ideas"]
        assert not asked, "the same words again need no model"
        assert {i["scene"] for i in same} == {"a warm library"} and len({i["seed"] for i in same}) == 3

        words = backdrop_paint.ideas(3, "a warm library", "words")["ideas"]
        assert [i["name"] for i in words] == ["Oak study", "Bright study"], "an unusably short room is dropped"
        assert len({i["seed"] for i in words}) == 1, "reworded only: one seed, so the words are the only difference"
        assert "a warm library" in asked[-1][1]

        both = backdrop_paint.ideas(2, "a warm library", "both")["ideas"]
        assert len({i["seed"] for i in both}) == 2 and len({i["scene"] for i in both}) == 2

        from_video = backdrop_paint.ideas(2, "", "both")
        assert len(from_video["ideas"]) == 2 and "suit" in asked[-1][0], "no description: rooms that suit the video are asked for"

        brain.ask_json = lambda *a, **k: (None, {"error": "model is not loaded"})
        fallback = backdrop_paint.ideas(2, "a warm library", "words")
        assert [i["scene"] for i in fallback["ideas"]] == ["a warm library"] * 2 and "model is not loaded" in fallback["note"]
    finally:
        brain.ask_json = real


def test_a_described_thing_is_found_by_asking_about_each_region() -> None:
    from auto import brain

    frame = np.full((H, W, 3), 128, np.uint8)
    box = np.zeros((H // 2, W // 2), np.float32)
    box[60:76, 2:16] = 1.0
    box_part = np.zeros_like(box)
    box_part[62:74, 4:14] = 1.0                       # another outline of the same box
    wall = np.zeros_like(box)
    wall[0:50, :] = 1.0
    sess = {"frame": frame, "candidates": [wall, box, box_part]}

    class Yes:
        def __init__(self, p: float):
            self.p = p

        def p_yes(self) -> float:
            return self.p

    answers = {"the blue box": [0.02, 0.97, 0.8], "the painting": [0.3, 0.1, 0.1]}
    real_json, real_yes = brain.ask_json, brain.yes_no
    brain.ask_json = lambda *a, **k: ({"things": [{"action": "remove", "thing": "the blue box"}, {"action": "keep", "thing": "the painting"}]}, {})
    brain.yes_no = lambda kind, subject, state, question, **kw: Yes(answers[subject.rsplit(":", 1)[0]][int(subject.rsplit(":", 1)[1])])
    try:
        marks, notes = backdrop_tune.find_described(sess, "جعبه آبی حذف بشه، تابلو بمونه")
        assert [(m["mode"], m["label"]) for m in marks] == [("remove", "the blue box")]
        assert marks[0]["mask"][70, 10] == 1.0 and marks[0]["mask"][10, 10] == 0.0, "both outlines of the box, and none of the wall"
        assert len(notes) == 1 and "the painting" in notes[0] and "30%" in notes[0], "a thing no region is, is reported and not guessed"
        brain.ask_json = lambda *a, **k: (None, {"error": "busy"})
        assert backdrop_tune.find_described(sess, "whatever")[0] == []
    finally:
        brain.ask_json, brain.yes_no = real_json, real_yes


def lit_scene() -> tuple:
    """A grey frame with a square presenter in the middle of it, and the cut-out that says so."""
    frame = np.full((H, W, 3), 100, np.uint8)
    keep = np.zeros((H, W), np.float32)
    keep[30:130, 24:72] = 1.0
    return frame, keep


def test_neutral_light_changes_nothing_and_settings_are_held_in_range() -> None:
    frame, keep = lit_scene()
    assert relight.is_neutral(relight.clean({})) and relight.apply(frame, keep, relight.clean({})) is frame
    wild = relight.clean({"key": 99, "azimuth": "left", "exposure": float("nan"), "key_colour": "red", "rim_colour": "#12ab9F", "bogus": 1})
    assert wild["key"] == 1.5 and wild["azimuth"] == 0.0 and wild["exposure"] == 0.0 and wild["key_colour"] == "#FFFFFF" and wild["rim_colour"] == "#12AB9F"
    assert "bogus" not in wild and not relight.is_neutral(wild)


def test_a_key_light_brightens_the_side_it_comes_from() -> None:
    frame, keep = lit_scene()
    left = relight.apply(frame, keep, relight.clean({"key": 1.0, "azimuth": -80, "height": 0}))
    assert left[80, 28].mean() > left[80, 68].mean() + 15, "light from the left: the left edge of the presenter is the brighter one"
    right = relight.apply(frame, keep, relight.clean({"key": 1.0, "azimuth": 80, "height": 0}))
    assert right[80, 68].mean() > right[80, 28].mean() + 15
    above = relight.apply(frame, keep, relight.clean({"key": 1.0, "azimuth": 0, "height": 80}))
    assert above[34, 48].mean() > above[126, 48].mean() + 15, "light from above: the top edge is the brighter one"
    assert (left[5, 5] == frame[5, 5]).all(), "the background is not lit by the key"
    warm = relight.apply(frame, keep, relight.clean({"key": 1.0, "azimuth": 0, "height": 20, "key_colour": "#FF8020"}))
    b, g, r = (int(v) for v in warm[80, 48])
    assert r > g > b, f"an orange light leaves more red than blue: {(r, g, b)}"


def test_each_plain_setting_does_what_it_says() -> None:
    frame, keep = lit_scene()
    up = relight.apply(frame, keep, relight.clean({"exposure": 1.0}))
    assert 185 <= up[80, 48].mean() <= 205 and (up[5, 5] == 100).all(), "one stop doubles the presenter, not the background"
    dim = relight.apply(frame, keep, relight.clean({"background": -1.0}))
    assert dim[5, 5].mean() < 60 and abs(int(dim[80, 48].mean()) - 100) <= 2, "a darker background leaves the presenter alone"
    warm = relight.apply(frame, keep, relight.clean({"warmth": 1.0}))
    assert warm[80, 48][2] > warm[80, 48][0] + 20, "warmer: more red than blue"
    big, big_keep = np.full((640, 384, 3), 100, np.uint8), np.zeros((640, 384), np.float32)        # an edge needs a few pixels to show
    big_keep[120:520, 96:288] = 1.0
    rim = relight.apply(big, big_keep, relight.clean({"rim": 1.5, "azimuth": -40, "rim_colour": "#40A0FF"}))
    assert rim[320, 284].mean() > 110 and rim[320, 100].mean() < 104 and rim[320, 192].mean() < 104, "the edge light sits on the outline, on the side away from the key"
    assert rim[320, 284][0] > rim[320, 284][2], "and has the colour it was given (blue here)"

    # Shadow fill lifts a dark half of the presenter and leaves the bright half as bright as it was.
    frame[30:130, 24:48] = 35
    frame[30:130, 48:72] = 150
    filled = relight.apply(frame, keep, relight.clean({"shadows": 1.0}))
    assert filled[80, 34].mean() > 35 * 1.3 and abs(int(filled[80, 62].mean()) - 150) <= 8

    # Bright things are rolled off, never clipped to plain white.
    frame[:] = 230
    assert relight.apply(frame, keep, relight.clean({"key": 1.5, "azimuth": 0, "height": 25}))[80, 48].max() < 255


def test_the_automatic_light_fixes_what_was_measured() -> None:
    dark, why = relight.auto({"face": 80.0, "left": 80.0, "right": 80.0, "harsh": 0.1, "cast": 0.0})
    assert 0.25 < dark["exposure"] <= 0.35 and dark["shadows"] == 0 and dark["key"] > 0 and any("brightened" in w for w in why)
    harsh, _ = relight.auto({"face": 128.0, "left": 130.0, "right": 126.0, "harsh": 0.5, "cast": 0.0})
    assert 0.2 < harsh["shadows"] <= 0.3 and harsh["exposure"] == 0
    both, _ = relight.auto({"face": 80.0, "left": 80.0, "right": 80.0, "harsh": 0.5, "cast": 0.0})
    assert 0 < both["exposure"] < dark["exposure"], "shadows are lifted too, so the exposure is raised less"
    blue, why = relight.auto({"face": 128.0, "left": 128.0, "right": 128.0, "harsh": 0.1, "cast": -0.2})
    assert 0.1 < blue["warmth"] <= 0.3 and any("blue" in w for w in why)
    fine, _ = relight.auto({"face": 118.0, "left": 118.0, "right": 118.0, "harsh": 0.1, "cast": 0.02})
    assert fine["exposure"] == 0 and fine["shadows"] == 0 and fine["warmth"] == 0 and fine["key"] <= 0.2, "a decently lit face gets a touch of shape and nothing else"
    lopsided, why = relight.auto({"face": 128.0, "left": 100.0, "right": 170.0, "harsh": 0.1, "cast": 0.0})
    assert lopsided["azimuth"] < 0 and any("left side" in w for w in why), "the darker left side gets the light"
    room = relight.room_light(np.dstack([np.tile(np.linspace(20, 230, 64, dtype=np.uint8), (64, 1))] * 3))
    assert room["azimuth"] > 20, "a background brighter on the right puts its light on the right"
    in_room, why = relight.auto({"face": 128.0, "left": 128.0, "right": 128.0, "harsh": 0.1, "cast": 0.0}, room)
    assert in_room["azimuth"] == round(room["azimuth"], 3) and in_room["rim"] > 0 and any("new background" in w for w in why)
    assert relight.room_light(None) is None


def test_an_automatic_light_is_turned_down_until_the_picture_takes_it() -> None:
    frame, keep = lit_scene()
    frame[30:130, 24:72] = 190                              # a presenter in pale clothes: little room left above
    strong = relight.clean({"exposure": 0.6, "shadows": 0.5, "key": 0.6, "rim": 0.3, "warmth": 0.2})
    weights = np.array([0.114, 0.587, 0.299])
    on = keep > 0.6
    before = float((frame @ weights)[on].mean())
    assert float((relight.apply(frame, keep, strong) @ weights)[on].mean()) > before * 1.15, "as asked for, it would be far too bright"
    tamed, kept = relight.tame(strong, [frame], [keep])
    after = relight.apply(frame, keep, tamed) @ weights
    assert kept < 1.0 and float(after[on].mean()) <= before * 1.125 and float((after[on] > 238).mean()) <= 0.02
    assert tamed["warmth"] == strong["warmth"], "only the brightening is turned down"
    gentle = relight.clean({"key": 0.1, "azimuth": -30})
    assert relight.tame(gentle, [frame], [keep]) == (gentle, 1.0), "a light the picture takes is left as chosen"


def test_brightening_does_not_make_colours_louder() -> None:
    frame, keep = lit_scene()
    frame[30:130, 24:72] = (60, 80, 160)                    # a strong orange-red
    lit = relight.apply(frame, keep, relight.clean({"exposure": 0.8})).astype(float)
    spread = lambda px: float(px.max() - px.min())  # noqa: E731
    assert lit[80, 48].mean() > 1.4 * np.mean((60, 80, 160)), "it is brighter"
    assert spread(lit[80, 48]) < 1.45 * 100, "but its colour grew much less than its brightness did (plain multiplying would give 1.74 times)"


def test_the_face_is_measured_where_the_face_is() -> None:
    frame = np.full((H, W, 3), 200, np.uint8)
    keep = np.zeros((H, W), np.float32)
    keep[20:150, 20:76] = 1.0
    frame[20:150, 20:76] = 60                              # a dark body ...
    frame[24:60, 34:48] = 90                               # ... a face whose left half ...
    frame[24:60, 48:62] = 150                              # ... is darker than its right
    seen = relight.measure([frame], [keep], [(0.5, 42 / H, 16 / W)])
    assert seen["left"] < 100 < seen["right"] and 85 <= seen["face"] <= 155
    assert relight.measure([frame], [np.zeros((H, W), np.float32)], [None])["face"] == relight.FACE_TARGET, "no presenter: nothing is measured, nothing gets changed"


def test_writing_is_only_planned_for_pictures_that_need_it() -> None:
    from auto import brain

    class Yes:
        def __init__(self, p: float):
            self.p = p

        def p_yes(self) -> float:
            return self.p

    asked = []
    real_json, real_yes = brain.ask_json, brain.yes_no
    brain.yes_no = lambda *a, **k: (asked.append("needed?"), Yes(0.92))[1]
    brain.ask_json = lambda *a, **k: (asked.append("plan"), ({"surface": "calendar page", "scene": "A wall calendar with one large blank page, hanging on a plain wall.",
                                                               "items": [{"text": "3", "role": "number"}, {"text": "روز", "role": "label"}, {"text": " ", "role": "label"}],
                                                               "style": "bold", "colour": "#1A1A1A"}, {}))[1]
    try:
        soup = {"id": "s", "concept": "salty food", "prompt": "A bowl of food seasoned with salt.", "sentence_text": "غذاهای شور"}
        assert lettering.plan(soup) is None and asked == [], "a bowl of soup is not even asked about"

        days = {"id": "d", "concept": "three days", "prompt": "A wall calendar showing three days.", "sentence_text": "تا سه روز اول"}
        plan = lettering.plan(days, "fa")
        assert asked == ["needed?", "plan"]
        assert plan["items"] == [{"text": "۳", "role": "number"}, {"text": "روز", "role": "label"}], "Persian digits, and the empty piece dropped"
        prompt = lettering.scene_prompt(plan)
        assert "blank" in prompt and "No text" in prompt and "3" not in prompt and "۳" not in prompt, "the image model is never told what will be written"

        brain.yes_no = lambda *a, **k: Yes(0.3)
        assert lettering.plan(days, "fa") is None, "the model is not sure writing is needed: the picture is painted as usual"
        brain.yes_no = lambda *a, **k: Yes(0.9)
        brain.ask_json = lambda *a, **k: ({"surface": "sign", "scene": "A sign.", "items": [], "style": "bold", "colour": "#000000"}, {})
        assert lettering.plan(days, "fa") is None, "a plan with nothing to write is no plan"
    finally:
        brain.ask_json, brain.yes_no = real_json, real_yes


def test_writing_is_laid_out_and_kept_readable() -> None:
    lines = lettering._lines([{"text": "روز", "role": "label"}, {"text": "۳", "role": "number"}, {"text": "فقط", "role": "headline"}])
    assert [t for t, _ in lines] == ["فقط", "۳", "روز"], "headline above, number in the middle, label under it"
    assert abs(sum(s for _, s in lines) - 1.0) < 1e-6 and lines[1][1] > lines[0][1] > lines[2][1], "the number gets the most room"
    assert lettering.readable_ink("#EEEEEE", (250, 250, 250)) == "#151515", "pale ink on a white page becomes dark"
    assert lettering.readable_ink("#202020", (30, 30, 40)) == "#F7F7F7", "dark ink on a dark sign becomes light"
    assert lettering.readable_ink("#c01818", (250, 250, 250)) == "#C01818", "an ink that stands out is kept"
    assert lettering.localise(" 50%  off ", "fa") == "۵۰٪ off" and lettering.localise("50% off", "en") == "50% off"


def test_a_surfaces_lean_is_read_from_its_top_edge() -> None:
    level = np.pad(np.ones((100, 150), np.uint8), 50)
    assert lettering.tilt(level) == 0.0
    leaning = np.zeros((200, 300), np.uint8)
    for x in range(60, 240):
        leaning[40 + int((x - 60) * 0.1):160, x] = 1            # the top edge drops one pixel in ten: about 5.7 degrees, right end lower
    assert 5.0 < lettering.tilt(leaning) < 6.5
    assert lettering.tilt(leaning[:, ::-1]) < -5.0, "mirrored, it leans the other way"
    assert lettering.tilt(np.zeros((50, 50), np.uint8)) == 0.0, "nothing there: no lean"


def test_writing_is_drawn_inside_its_box() -> None:
    import cv2

    with tempfile.TemporaryDirectory() as tmp:
        page = np.full((300, 200, 3), 255, np.uint8)
        src, out = Path(tmp) / "page.png", Path(tmp) / "done.png"
        cv2.imwrite(str(src), page)
        box = (40, 80, 160, 240)
        lettering.draw(src, out, [{"text": "۳", "role": "number"}, {"text": "روز", "role": "label"}], box, style="bold", colour="#101010")
        done = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.where(done < 128)
        assert ys.size > 200, "something was written"
        assert xs.min() >= box[0] and xs.max() <= box[2] and ys.min() >= box[1] and ys.max() <= box[3], "and all of it inside the box"
        assert (ys.max() - ys.min()) > 0.5 * (box[3] - box[1]), "big enough to fill most of the box's height"
        assert cv2.imread(str(src), cv2.IMREAD_GRAYSCALE).min() == 255, "the painted picture itself is left as it was"


def test_the_compiled_pixel_work_gives_the_numpy_picture() -> None:
    """fastpix.py does compose's and relight's arithmetic in one walk over the frame: the result may differ from the numpy
    versions by one grey level where a rounding falls the other way, never by more; and the middle of three mattes found
    without sorting is the median."""
    from auto import fastpix

    if not fastpix.READY:
        return
    rng = np.random.default_rng(3)
    h, w = 96, 128
    frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    room = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    keep = np.clip(rng.random((h, w), dtype=np.float32) * 1.6 - 0.3, 0.0, 1.0)      # plenty of 0, of 1 and of in-between
    scene = {"plate": rng.random((h, w, 3), dtype=np.float32) * 255.0, "sure": None}
    light = relight.clean({"exposure": 0.5, "shadows": 0.5, "key": 0.8, "azimuth": -40, "rim": 0.6, "background": -0.3, "warmth": 0.3})
    fast = (backdrop.compose(frame, keep, scene, room), relight.apply(frame, keep, light))
    fastpix.READY = False
    try:
        slow = (backdrop.compose(frame, keep, scene, room), relight.apply(frame, keep, light))
    finally:
        fastpix.READY = True
    for a, b in zip(fast, slow):
        assert int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()) <= 1
    assert float((fast[0] != slow[0]).mean()) < 0.01 and float((fast[1] != slow[1]).mean()) < 0.01
    three = [rng.random((40, 50), dtype=np.float32) for _ in range(3)]
    assert np.array_equal(backdrop.steady(*three), np.median(np.stack(three), axis=0))


def test_the_person_model_leaves_the_card_when_asked() -> None:
    """On the graphics card the person model is a guest: `leave_card` takes it off, returns only when no frame is in it any
    more, and keeps it off for a while, so an engine that starts next finds the memory free."""
    import threading

    running = threading.Event()
    release_frame = threading.Event()
    left = threading.Event()

    class OnCard:
        def run(self, _names: object, feed: dict) -> list:
            running.set()
            assert release_frame.wait(timeout=10)
            return [np.zeros((1, 1, 4, 4), np.float32)]

    def leave() -> None:
        backdrop.leave_card()
        left.set()

    saved = dict(backdrop._card)
    answer: list = []
    worker = threading.Thread(target=lambda: answer.append(backdrop.person_matte(np.zeros((64, 64, 3), np.uint8))))
    leaver = threading.Thread(target=leave)
    try:
        backdrop._card.update(session=OnCard(), refused=False, away_until=0.0, running=0, guest=True)
        assert backdrop.on_card()
        worker.start()
        assert running.wait(timeout=5), "the frame never reached the card"
        leaver.start()
        assert not left.wait(timeout=0.1), "the card was released while a frame was still running"
        release_frame.set()
        assert left.wait(timeout=5)
        assert backdrop._card["running"] == 0 and not backdrop.on_card()
        worker.join(timeout=5)
        assert answer and answer[0].shape == (4, 4)
        assert backdrop._card_session() is None
        backdrop.return_to_card()
        assert backdrop._card["away_until"] == 0.0
    finally:
        release_frame.set()
        for thread in (worker, leaver):
            if thread.ident is not None:
                thread.join(timeout=5)
        backdrop._card.clear()
        backdrop._card.update(saved)


def main() -> None:
    real = (backdrop.person_matte, backdrop.subject_matte)
    try:
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                backdrop.person_matte, backdrop.subject_matte = real
                fn()
    finally:
        backdrop.person_matte, backdrop.subject_matte = real
    print("backdrop checks passed")


if __name__ == "__main__":
    main()
