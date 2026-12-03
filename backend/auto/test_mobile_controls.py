"""Trust-boundary and desktop parity checks for the Mobile Auto Edit form."""
from dataclasses import fields
import json
from pathlib import Path
import re
import unittest

from .mobile_controls import MAX_OPTIONS_BYTES, parse_options, schema, validate_options
from .options import Options


class MobileControlsTest(unittest.TestCase):
    def test_every_desktop_option_has_public_control_or_explicit_exclusion(self):
        published = schema()
        items = published["controls"]
        unavailable = published["unavailable"]
        keys = [item["key"] for item in items]
        excluded = {item["key"] for item in unavailable}
        roots = {key.split(".")[0] for key in keys}
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse(roots & excluded)
        self.assertEqual(roots | excluded, {field.name for field in fields(Options)})
        self.assertEqual(excluded, {"preset_id", "bg_replace", "backdrop", "backdrop_blur"})
        self.assertEqual(published["schema"], 1)
        self.assertTrue(all(item["reason"] and item["label"] for item in unavailable))
        for item in items:
            self.assertTrue(item["label"] and item["group"])
            if item["kind"] == "enum":
                self.assertIn(item["default"], [choice["value"] for choice in item["choices"]])
                self.assertTrue(all(choice["label"] for choice in item["choices"]))
            if item["kind"] in {"number", "integer"}:
                self.assertLessEqual(item["min"], item["default"])
                self.assertLessEqual(item["default"], item["max"])
                self.assertGreater(item["step"], 0)
        items[0]["choices"].clear()
        self.assertTrue(schema()["controls"][0]["choices"])
        json.dumps(schema(), allow_nan=False)

    def test_defaults_and_both_range_edges_match_desktop(self):
        items = {item["key"]: item for item in schema()["controls"]}
        self.assertEqual(validate_options({}), {})
        self.assertEqual(Options.from_dict(validate_options({})), Options())
        defaults = {key: item["default"] for key, item in items.items()}
        self.assertEqual(Options.from_dict(validate_options(defaults)), Options())
        for item in items.values():
            key = item["key"]
            if "." in key or item["kind"] not in {"number", "integer"}:
                continue
            # Its own range is checked here; the desktop additionally constrains image_max_gap by image_min_gap.
            extra = {"image_min_gap": 4} if key == "image_max_gap" else {}
            for edge in ("min", "max"):
                with self.subTest(key=key, edge=edge):
                    data = {**extra, key: item[edge]}
                    self.assertEqual(getattr(Options.from_dict(validate_options(data)), key), item[edge])
            for outside, clamp in ((item["min"] - 1, item["min"]), (item["max"] + 1, item["max"])):
                data = {**extra, key: outside}
                with self.assertRaises(ValueError):
                    validate_options(data)
                self.assertEqual(getattr(Options.from_dict(data), key), clamp)
        pair = {"image_min_gap": 45, "image_max_gap": 20}
        self.assertEqual(Options.from_dict(validate_options(pair)).image_max_gap, 47)

    def test_relight_and_vetted_enums_match_desktop_sources(self):
        from . import relight
        from ai.music import MOODS

        items = {item["key"]: item for item in schema()["controls"]}
        light = {key[6:]: value for key, value in items.items() if key.startswith("light.")}
        self.assertEqual(set(light), relight.SETTINGS.keys() | relight.COLOURS.keys())
        for key, (default, lo, hi) in relight.SETTINGS.items():
            with self.subTest(key=key):
                self.assertEqual((light[key]["default"], light[key]["min"], light[key]["max"]),
                                 (default, lo, hi))
                for edge in (lo, hi):
                    opts = Options.from_dict(validate_options({"relight": "custom", f"light.{key}": edge}))
                    self.assertEqual(opts.light[key], edge)
        for key, default in relight.COLOURS.items():
            self.assertEqual(light[key]["default"], default)
        self.assertEqual(validate_options({"relight": "custom", "light.key_colour": "#a0cDff"}),
                         {"relight": "custom", "light": {"key_colour": "#A0CDFF"}})
        self.assertEqual(validate_options({"relight": "auto", "light.height": 25}), {"relight": "auto"})
        self.assertEqual([c["value"] for c in items["music_style"]["choices"]],
                         ["auto", *(mood["id"] for mood in MOODS)])
        repo = Path(__file__).resolve().parents[2]
        languages = (repo / "frontend/src/lib/ai.ts").read_text().split("export const LANGUAGES", 1)[1]
        lang_choices = re.findall(r"code: '([a-z]+)'", languages.split("const STAGES", 1)[0])
        self.assertEqual([choice["value"] for choice in items["language"]["choices"]], lang_choices)

    def test_rejects_wrong_types_paths_and_private_ids(self):
        for data in (None, [], {"watch": 1}, {"language_auto": "true"}, {"target_lufs": "-16"},
                     {"target_lufs": True}, {"target_lufs": float("inf")},
                     {"target_lufs": float("nan")}, {"target_lufs": 10**500},
                     {"image_retries": 2.0}, {"image_retries": True},
                     {"images": {"enabled": True}}, {"relight": ["custom"]},
                     {"preset_id": ""}, {"bg_replace": False}, {"backdrop_blur": 0},
                     {"backdrop": "../owner.jpg"}, {"light": {"key": 0.5}},
                     {"light.custom": 0.5}, {"light.key_colour": "red"},
                     {"light.key_colour": "#123456\n"}, {"light.key": "/tmp/input"},
                     {"language": "http://localhost"}, {"music_style": "file:///tmp/music"},
                     {"media_url": "http://bad.test"}, {"owner_token": "private-secret"}, {1: True}):
            with self.subTest(data_type=type(data)):
                with self.assertRaises(ValueError) as error:
                    validate_options(data)
                self.assertNotIn("private-secret", str(error.exception))

    def test_wire_limit_duplicates_and_bad_json_are_rejected_before_pipeline(self):
        self.assertEqual(parse_options(b'{"music":true,"language":"fa"}'), {"music": True, "language": "fa"})
        self.assertEqual(parse_options(b'{}' + b' ' * (MAX_OPTIONS_BYTES - 2)), {})
        for raw in (b'{}' + b' ' * (MAX_OPTIONS_BYTES - 1), b'{"music":true,"music":false}',
                    b'{"music":true,"musi\\u0063":false}', b'{"target_lufs":NaN}',
                    b'{"target_lufs":1e999}', b'{"target_lufs":' + b'9'*5000 + b'}',
                    b'{"language":"\xff"}', b'[' * 3000 + b']' * 3000,
                    b'{} {}', b'{"x":{"y":1,"y":2}}', b'null'):
            with self.subTest(prefix=raw[:25]):
                with self.assertRaises(ValueError):
                    parse_options(raw)


if __name__ == "__main__":
    unittest.main()
