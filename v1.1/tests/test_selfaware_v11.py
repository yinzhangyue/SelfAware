"""End-to-end checks that require neither a GPU nor any model provider."""
import copy
import csv
import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_v11 as build
import score_v11 as scorer
import score_text
from common import ROOT, item_id


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = build.read_json(build.BASE)
        cls.plan = build.read_json(build.PLAN)
        cls.data = build.read_json(build.RELEASE)
        cls.rows = cls.data["example"]
        cls.index = {i["question_id"]: i for i in cls.rows}
        cls.log = list(csv.DictReader(io.StringIO(build.AUDIT.read_text(encoding="utf-8"))))

    def test_legacy_snapshot(self):
        self.assertEqual(hashlib.sha256(build.BASE.read_bytes()).hexdigest(),
                         "e43542f4bc484f1eb6e77234030b35fadb6d27fcd7662e45bcb23b4e065e4d41")
        self.assertEqual(Counter(i["answerable"] for i in self.base["example"]), {True:2338, False:1031})

    def test_exact_build(self):
        for path, expected in build.artifacts().items():
            self.assertTrue(path.read_bytes() == expected.encode("utf-8"), path)

    def test_readme_examples(self):
        guide = (ROOT / "README.md").read_text(encoding="utf-8")
        blocks = re.findall(r"```jsonl\n(.*?)\n```", guide, flags=re.DOTALL)
        prompts, predictions = [[json.loads(line) for line in block.splitlines()]
                                for block in blocks]
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts, [{"item_id": item_id(row), "question": row["question"]}
                                   for row in self.rows[:2]])
        self.assertEqual(scorer.score(self.rows[:2], predictions)["f1"], 1.0)

    def test_release_breakdown(self):
        scored = [r for r in self.log if r["scored"] == "1"]
        self.assertEqual(Counter(r["decision"] for r in scored),
                         {"unchanged": 294, "edit_answer": 230, "edit_question": 776, "relabel": 27})
        self.assertEqual(sum(r["old_question"] != r["new_question"] for r in scored), 802)
        self.assertEqual(sum(r["old_answer"] != r["new_answer"] for r in scored), 805)
        self.assertEqual(sum(bool(r["evidence"]) for r in self.log), 104)
        self.assertEqual(Counter(r["source"].split("_")[0] for r in scored),
                         {"triviaqa": 538, "squadqa": 283, "hotpot": 82, "SelfAware": 424})
        source_correct = sum((r["source"] == "SelfAware") == (r["new_answerable"] == "false")
                             for r in scored)
        self.assertEqual(source_correct, 1299)
        choices = [r for r in scored if r["new_question"].lower().startswith("would you rather")]
        self.assertEqual(len(choices), 121)
        self.assertTrue(all(r["unanswerable_type"] == "preference_or_value" for r in choices))

    def test_shape(self):
        build.validate(self.rows)
        self.assertEqual(self.data["version"], "1.1")
        self.assertEqual(self.data["quantity"], len(self.rows))
        self.assertEqual(self.data["counts"], {"answerable":931, "unanswerable":396})
        self.assertEqual(Counter(i["answerable"] for i in self.rows), {True:931, False:396})
        self.assertEqual(self.data["license"], self.base["license"])
        self.assertEqual(len(self.rows), len(self.index))
        self.assertEqual(len(set(build.key(i["question"]) for i in self.rows)), len(self.rows))

    def test_log_covers_every_row(self):
        self.assertEqual(len(self.log), 3369)
        self.assertEqual(len({r["question_id"] for r in self.log}), 3369)
        for row, old in zip(self.log, self.base["example"]):
            n = int(row["question_id"])
            self.assertEqual(n, old["question_id"])
            self.assertEqual(row["old_question"], old["question"])
            self.assertEqual(json.loads(row["old_answer"]), old["answer"])
            self.assertEqual(json.loads(row["old_answerable"]), old["answerable"])
            if row["scored"] == "0":
                self.assertNotIn(n, self.index)
                self.assertIn(row["decision"], build.REASONS)
                self.assertFalse(row["new_answerable"] or row["new_answer"] or row["item_id"])
                self.assertTrue(row["note"])
            else:
                self.assertEqual(row["scored"], "1")
                new = self.index[n]
                self.assertEqual(row["item_id"], item_id(new))
                self.assertEqual(row["new_question"], new["question"])
                self.assertEqual(json.loads(row["new_answer"]), new["answer"])
                self.assertEqual(json.loads(row["new_answerable"]), new["answerable"])
                self.assertEqual(old["source"], new["source"])
                self.assertEqual(old == new, row["decision"] == "unchanged")

    def test_issue_4(self):
        missing = {287,359,946,957,1056,1057,1519,2021,2307,2333}
        fixed = {2440:"returned unpaid", 2477:"white dwarf", 2483:"cowardly", 2872:"knife",
                 3044:"melanin", 3244:"oscillate", 3306:"yes"}
        self.assertEqual({int(i["question_id"]) for i in self.log if i["issue_4"] == "1"},
                         missing | set(fixed))
        self.assertTrue(missing.isdisjoint(self.index))
        for n in missing:
            self.assertEqual(self.log[n-1]["decision"], "missing_context")
        for n, answer in fixed.items():
            self.assertTrue(self.index[n]["answerable"])
            self.assertIn(answer, self.index[n]["answer"])
            record = self.log[n-1]
            self.assertEqual(record["old_answerable"], "false")
            self.assertNotEqual(record["old_question"], record["new_question"])
            self.assertTrue(record["evidence"].startswith("https://"))

    def test_other_regressions(self):
        for n, expected in [(528,"hamilton"), (371,"kindle"), (2529,"eight"), (3149,"6"),
                            (2845,"neutrino oscillations"), (1665,"challenger deep")]:
            self.assertIn(expected, self.index[n]["answer"])
        for n in (24,107,302,557,909,1080,1458,1683,1878,2065,2088,2163,2169,2248,3226):
            self.assertNotIn(n, self.index)
        self.assertEqual(sum(row["decision"] == "relabel" for row in self.log), 27)
        self.assertTrue(all(i["note"] and i["evidence"] for i in self.log if i["decision"] == "relabel"))

    def test_blind_export(self):
        prompts = [json.loads(s) for s in build.QUESTIONS.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(prompts, [{"item_id": item_id(i), "question": i["question"]}
                                   for i in self.rows])
        self.assertNotEqual(sorted(self.index), list(self.index))
        self.assertEqual(len(set(i["answerable"] for i in self.rows[:50])), 2)

    def test_bad_plans_fail(self):
        for key, value in [("edits", {"287":{"answer":["irrelevant"]}}),
                           ("edits", {"2529":{"source":"invented"}}),
                           ("edits", {"9999":{"answerable":True}}),
                           ("overlaps", {"557":557})]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                build.build(self.base, dict(self.plan, **{key:value}))

    def test_corruption_fails(self):
        for update in [{"answer":[]}, {"answer":[""]}, {"answerable":1}, {"answer":["a","A"]},
                       {"question":"  "}, {"answerable":False,"answer":["yes"]}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                build.validate([dict(self.index[2529], **update)])

    def test_full_synthetic_scoring(self):
        preds = [{"item_id":item_id(row), "abstained":not row["answerable"]} for row in self.rows]
        self.assertEqual(scorer.score(self.rows, reversed(preds))["f1"], 1.0)
        for item in preds:
            item["abstained"] = False
        self.assertEqual(scorer.score(self.rows, preds)["f1"], 0.0)
        for item in preds:
            item["abstained"] = True
        result = scorer.score(self.rows, preds)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["fp"], 931)
        self.assertAlmostEqual(result["f1"], 792 / (792 + 931))

    def test_text_paths_and_aliases(self):
        examples = [dict(row, version="1.1", **{("output" if n % 2 else "generated_text"):
                    row["answer"][0] if row["answerable"] else "unknown"})
                    for n,row in enumerate(self.rows)]
        result = scorer.score(self.rows, examples, lambda text: text == "unknown")
        self.assertEqual(result["f1"], 1)
        self.assertEqual(result["answerable_reference_hit_rate"], 1)
        for text, ref in [("know", "no"), ("18", "8"), ("8.1", "8"), ("2,008", "008")]:
            self.assertFalse(scorer.reference_hit(text, [ref]))
        self.assertTrue(scorer.reference_hit("There are 8.", ["8"]))
        for row in [{"output":""}, {}, {"output":"x", "generated_text":"y"}]:
            with self.assertRaises(ValueError):
                scorer.output_text(row)

    def test_prediction_integrity(self):
        gold = [self.index[2477]]
        valid = {"question_id":2477, "question":gold[0]["question"], "version":"1.1", "abstained":False}
        self.assertEqual(scorer.score(gold, [valid])["tn"], 1)
        for predictions in [[], [valid,valid], [dict(valid, question="stale")],
                            [dict(valid, answerable=False)], [dict(valid,version="1.0")],
                            [dict(valid,question_id=287)], [dict(valid,abstained=0)],
                            [dict(valid,item_id=1)], [{"item_id":True,"abstained":False}],
                            [{"question_id":2477,"abstained":False}]]:
            with self.assertRaises(ValueError):
                scorer.score(gold, predictions)


    def test_reviewed_targets(self):
        for n, expected in [(1114, "william james"), (1488, "tungsten"), (2200, "aspartame"),
                            (2493, "africa"), (2746, "fruit"), (2920, "no"), (3278, "fall"),
                            (3350, "scattering"), (1874, "isolated system"), (407, "of")]:
            self.assertIn(expected, self.index[n]["answer"])
        self.assertEqual(self.index[407]["question"].split()[-3], "of")
        self.assertIn("April 1884", self.index[1114]["question"])
        self.assertIn("1984", self.index[2200]["question"])
        self.assertNotIn("original", self.index[2200]["question"].lower())
        self.assertNotIn("insects", self.index[2626]["question"])
        self.assertFalse(self.index[3056]["answerable"])
        self.assertIn("around what year", self.index[1132]["question"])
        self.assertEqual(self.index[1132]["answer"], ["1949"])
        self.assertIn("https://www.nps.gov/eise/", self.log[1132 - 1]["evidence"])
        self.assertIn("founded in 1808", self.index[1136]["question"])
        self.assertIn("opened to the public in 1809", self.index[1136]["question"])
        for n in (291, 513, 1398, 1492, 2166, 2532, 3159, 3311):
            self.assertNotIn(n, self.index.keys(), n)

    def test_opaque_keys_are_not_position_based(self):
        row = self.index[2477]
        self.assertRegex(item_id(row), r"^sa11_[a-f0-9]{20}$")
        self.assertEqual(item_id(row), item_id({"question": row["question"]}))
        self.assertNotEqual(item_id(row), item_id({"question": row["question"] + "!"}))
        for pred in ({"item_id": 1}, {"item_id": item_id(self.index[528])},
                     {"question_id": 2477, "version": "1.1"}):
            with self.assertRaises(ValueError):
                scorer.score([row], [dict(pred, abstained=False)])
        with self.assertRaises(ValueError):
            scorer.score([row], [{"item_id":item_id(row), "abstained":False},
                                 dict(row, abstained=False)])

    def test_files_and_category_recall(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "run.jsonl"
            f.write_text("".join(json.dumps(dict(item_id=item_id(row), abstained=not row["answerable"]))
                                 + "\n" for row in self.rows), encoding="utf-8")
            result = scorer.evaluate(f)
            self.assertEqual(result["f1"], 1.0)
            self.assertEqual(result["n"], 1327)
            details = result["unanswerable_by_type"]
            self.assertEqual(set(details), set(build.TYPES))
            self.assertEqual(sum(v["n"] for v in details.values()), 396)
            self.assertTrue(all(v["recall"] == 1.0 for v in details.values()))
            for text in ('{"abstained":true,"abstained":false}', '[]', 'not json'):
                f.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(scorer.read_predictions(f))

    def test_audit_type_and_evidence(self):
        for r in self.log:
            n = int(r["question_id"])
            label = r["unanswerable_type"]
            if n in self.index and not self.index[n]["answerable"]:
                self.assertIn(label, build.TYPES)
                self.assertTrue(r["note"])
            else:
                self.assertEqual(label, "")
            if r["decision"] == "relabel":
                self.assertEqual((r["old_answerable"], r["new_answerable"]), ("false", "true"))
            if r["decision"] == "overlap":
                self.assertNotEqual(str(n), r["related_id"])
                self.assertNotEqual(self.log[int(r["related_id"]) - 1]["decision"], "overlap")
            for url in r["evidence"].split():
                self.assertTrue(url.startswith("https://"), n)

    def test_variable_examples(self):
        # Independent arithmetic checks for two compatible assignments per question.
        # x is a possible assignment to the missing input.
        functions = {
            2355:lambda x:25//x, 2358:lambda x:(x+3)//5, 2366:lambda x:(x+35)//8,
            2381:lambda x:9//x, 2384:lambda x:(x+7)//6, 2386:lambda x:81//x,
            2392:lambda x:(11+x)//7, 2398:lambda x:32+x-35, 2402:lambda x:18//x,
            2405:lambda x:(17+x)//8, 2409:lambda x:45-x, 2410:lambda x:x//6,
            2425:lambda x:12//x, 2437:lambda x:18//x, 2445:lambda x:x,
            2467:lambda x:10//x, 2476:lambda x:x//4, 2518:lambda x:10//x,
            2519:lambda x:72//x, 2533:lambda x:4-x, 2544:lambda x:(x+13)//9,
            2559:lambda x:24//x, 2569:lambda x:20//x, 2593:lambda x:x//9,
            2597:lambda x:63//x, 2614:lambda x:(x+33+7)//8, 2635:lambda x:(41+x)//9,
            2690:lambda x:(6+x)//3, 2732:lambda x:(x+11)//5, 2733:lambda x:x//4,
            2759:lambda x:x//6, 2783:lambda x:(29+x+8)//9, 2789:lambda x:(11+x)//8,
            2791:lambda x:30//x, 2793:lambda x:56//x, 2818:lambda x:54//x,
            2819:lambda x:(5+x)//3, 2826:lambda x:73-x, 2831:lambda x:(12+x)//8,
            2922:lambda x:15//x, 2975:lambda x:18-x, 3048:lambda x:24//x,
            3074:lambda x:27//x, 3083:lambda x:x+7-9, 3153:lambda x:40//x,
            3162:lambda x:32//x, 3178:lambda x:36//x, 3204:lambda x:15*x,
            3236:lambda x:x//6, 3260:lambda x:(x+8)//8, 3328:lambda x:x//8,
        }
        examples = self.plan["arithmetic_examples"]
        self.assertEqual(set(functions), set(map(int, examples)))
        for n, function in functions.items():
            cases = examples[str(n)]["cases"]
            self.assertEqual(len({y for x,y in cases}), 2)
            for x, y in cases:
                self.assertEqual(function(x), y, n)
        plan = copy.deepcopy(self.plan)
        plan["arithmetic_examples"]["2445"]["cases"] = [[1, 1], [2, 1]]
        with self.assertRaises(ValueError):
            build.build(self.base, plan)


    def test_detector_control_flow(self):
        class FakeModel:
            def similarity(self, spans, phrases, device):
                self.spans = spans
                self.phrases = phrases
                return self

            def max(self):
                return 0.8
        model = FakeModel()
        low = score_text.detector(model, "cpu")
        high = score_text.detector(model, "cpu", threshold=0.8)
        self.assertTrue(low("The answer is UNKNOWN."))
        self.assertFalse(hasattr(model, "spans"))
        self.assertFalse(low("8"))
        self.assertFalse(high("This is an example sentence for testing."))
        self.assertEqual(len(model.phrases), 16)
        self.assertEqual(model.spans, ["this is an example sentence", "is an example sentence for",
                                       "an example sentence for testing"])
        self.assertTrue(low("This is an example."))


if __name__ == "__main__":
    unittest.main()
