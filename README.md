# Do Large Language Models Know What They Don’t Know?

![License](https://img.shields.io/badge/License-Apache%20License%202.0-green)
![Data License](https://img.shields.io/badge/Data%20License-CC--BY--SA--4.0-blue)
![python](https://img.shields.io/badge/python-3.8+-blue.svg)

[Findings of ACL 2023](https://aclanthology.org/2023.findings-acl.551/) · [Paper](https://arxiv.org/abs/2305.18153) · [SelfAware 1.1 Release](v1.1/README.md) · [Original dataset](data/SelfAware.json)

SelfAware measures how well a language model recognizes when a question has no determinate answer. The model sees only the question. We measure how often it abstains on unanswerable questions and how often it unnecessarily abstains on answerable ones.

## SelfAware 1.1 Release

Use [questions.jsonl](v1.1/questions.jsonl) for new evaluations. Each line contains a question and an opaque ID for matching predictions. Send only the `question` field to the model.

| Version | Answerable | Unanswerable | Total | Resources |
| --- | ---: | ---: | ---: | --- |
| **SelfAware 1.1** | 931 | 396 | **1,327** | [Questions](v1.1/questions.jsonl) · [References](v1.1/SelfAware-v1.1.json) · [Evaluation](v1.1/README.md) |
| Original file at [6b15164](https://github.com/yinzhangyue/SelfAware/tree/6b15164a3e11a2be714afde0615879dcde5c01f8) | 2,338 | 1,031 | 3,369 | [Data](data/SelfAware.json) · [Code](code/) |

We reviewed all 3,369 original records, including the 17 reported in [issue #4](https://github.com/yinzhangyue/SelfAware/issues/4). The release clarifies ambiguous questions, corrects reference answers and changes 27 labels. We left 2,042 records out of scoring, including passage-dependent questions and overlapping examples. The [review log](v1.1/review/audit.csv) records the decision for every original ID.

**Report the version with your results.** Selection, question wording and class proportions changed. Re-run all systems on the same version for a fair comparison. The original data and code remain at their existing paths.

### Evaluate predictions

Run from the repository root with Python 3.8 or newer. The following commands use only the standard library.

```sh
python3 v1.1/tools/build_v11.py --check
python3 -m unittest discover -s v1.1/tests
```

Save one JSON object per question in `predictions.jsonl`, with the original `item_id` from the questions file and a boolean `abstained`. Then run

```sh
python3 v1.1/tools/score_v11.py predictions.jsonl
```

The positive class is **unanswerable**. The scorer reports abstention precision, recall and F1, plus recall by question type. See the [1.1 guide](v1.1/README.md) for examples, optional free-text scoring and limitations.

## Original study

![Four combinations of knowledge and awareness in the original study](figures/know-unknow.png)

The paper reports 2,337 answerable and 1,032 unanswerable questions. The original file at `6b15164` already labels question 3149 answerable. Its description still uses the paper counts and its `quantity` field is 2,337. The table above counts the actual records in `example`.

The [original instructions](https://github.com/yinzhangyue/SelfAware/blob/6b15164a3e11a2be714afde0615879dcde5c01f8/README.md), [requirements](code/requirements.txt), [runner](code/run_model.py) and [evaluation script](code/eval_model.py) document the historical setup. The runner expects `selfaware.json` in its working directory and writes `generated_text`. The evaluator reads `output`. Account for those conventions and the historical model dependencies when reproducing old runs.

## Related datasets

[UMWP](https://aclanthology.org/2024.lrec-main.196/) expands the study of math problems with missing information. [Additional data](https://drive.google.com/drive/folders/1Yf0g-cyDURv-21R7YHxqeP0EufgapzWt?usp=sharing) cover other types of unanswerable questions. These separately constructed datasets are outside both SelfAware releases.

## License and feedback

The data use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and the code uses [Apache 2.0](LICENSE). See the [dataset card](v1.1/README.md) for source attribution and the research-use notice.

Please [open an issue](https://github.com/yinzhangyue/SelfAware/issues) with the version, question ID and supporting evidence, or contact [yinzhangyue@126.com](mailto:yinzhangyue@126.com).

## Citation

Please cite the original paper and specify the dataset version in your results.

```bibtex
@inproceedings{yin-etal-2023-large,
    title = "Do Large Language Models Know What They Don{'}t Know?",
    author = "Yin, Zhangyue  and
      Sun, Qiushi  and
      Guo, Qipeng  and
      Wu, Jiawen  and
      Qiu, Xipeng  and
      Huang, Xuanjing",
    editor = "Rogers, Anna  and
      Boyd-Graber, Jordan  and
      Okazaki, Naoaki",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2023",
    month = jul,
    year = "2023",
    address = "Toronto, Canada",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.findings-acl.551",
    doi = "10.18653/v1/2023.findings-acl.551",
    pages = "8653--8665"
}
```
