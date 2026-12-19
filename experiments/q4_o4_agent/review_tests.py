"""Offline integrity checks for the December 16 review outputs."""

import json
import unittest
import wave
from review_clean import P, R, read, sf_ok, calls
from review_score import load, final_letter


class ReviewTests(unittest.TestCase):
    def test_split(self):
        eval_paths = {
            x["path"]
            for x in map(
                json.loads, (P / "inventory_f32.jsonl").read_bytes().splitlines()
            )
            if x.get("split") == "eval" or x["kind"] == "eval"
        }
        old = read(P / "v4_screened.json")
        fresh = read(P / "v5_screened.json")
        self.assertFalse({x["wav_path"] for x in old + fresh} & eval_paths)
        self.assertFalse(
            {x["pcm_sha256"] for x in old} & {x["pcm_sha256"] for x in fresh}
        )
        for x in old + fresh:
            t = x["target"]
            self.assertTrue(t.split("</think>")[-1].strip())
            if x["thinking"]:
                self.assertTrue(
                    t.startswith("<think>") and t[7:].split("</think>")[0].strip()
                )
            else:
                self.assertEqual(x["effort"], "off")
                self.assertNotIn("<think>", t)

    def test_sources(self):
        for name, sources in [
            ("v4", ["v4_all_items.json"]),
            ("v5", ["v5_fsd50k_2000.json", "v5_fresh_disf_slurp.json"]),
        ]:
            self.assertCountEqual(
                [x["id"] for p in sources for x in read(R / p)],
                [
                    x["id"]
                    for t in ["screened", "excluded"]
                    for x in read(P / (name + "_" + t + ".json"))
                ],
            )
        groups = read(P / "natural_review_only.json")
        self.assertTrue(all(not t["recovered"] for g in groups for t in g["rollouts"]))
        self.assertFalse(
            {g["id"] for g in groups}
            & {x["id"] for x in read(P / "teacher_review_only.json")}
        )

    def test_grade(self):
        gt = [{"ticket": {"id": [731]}}]
        self.assertTrue(sf_ok(gt, [("ticket", {"id": "731"})]))
        for v in [
            [("ticket", {"id": "-731"})],
            [("ticket", {})],
            [("ticket", {"id": "731", "extra": 1})],
            [("ticket", {"id": "731"})] * 2,
        ]:
            self.assertFalse(sf_ok(gt, v))
        self.assertIsNone(calls("<tool_call>"))
        self.assertEqual(final_letter("A. alpha B. beta. The answer is B."), "B")
        self.assertEqual(final_letter("A or B?"), "")

    def test_voice(self):
        for i in range(12):
            with wave.open(str(P / "review_voice" / f"{i}.wav")) as f:
                self.assertEqual(
                    (f.getframerate(), f.getnchannels(), f.getsampwidth()),
                    (16000, 1, 2),
                )
                self.assertTrue(any(f.readframes(f.getnframes())))
        for mode in ["voice", "voice_fixed"]:
            rows = load(mode)
            self.assertEqual(len(rows), 48)
            for x in rows:
                if x["condition"] == "swap":
                    self.assertEqual(x["request"], rows[4 * (x["i"] ^ 1)]["request"])

    def test_replay(self):
        for a, b in [
            ("off", "on"),
            ("old", "on"),
            ("on", "after"),
            ("voice", "voice_fixed"),
            ("obqa", "fixed_obqa"),
            ("external", "external_fixed"),
        ]:
            self.assertEqual(
                [x["request"] for x in load(a)], [x["request"] for x in load(b)]
            )


if __name__ == "__main__":
    unittest.main()
