"""Prompt sets (SPEC §6.2).

full250   upstream src/brickgpt_experiments/data/eval_dataset.json (250 prompts, all labeled is_stable == 1).
firstN    the first N prompts of full250, in eval_dataset order (no file; read from full250).
subsetN   N prompts drawn from full250 with random.Random(0), kept in full250 order, written to
          runs/prompts/subset{N}.json with the same schema. Subsets are part of the experiment definition:
          an existing subset file is never overwritten.
dev131    the table and chair prompts of full250, in eval_dataset order (no file; read from full250).
          The team's dev set: epochs and recipes were picked on it.
fresh200  runs/prompts/fresh200.json: Ivan's fresh test set (fresh_test/fresh_test_200.jsonl in his repo),
          converted to upstream's schema by convert_fresh_test. Its ground truth goes into messages[-1] like upstream.

Run:  make prompts   (= python -m midway.make_subset --n 50)
      python -m midway.make_subset --fresh_test <path to fresh_test_200.jsonl>   (writes runs/prompts/fresh200.json)
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from midway.config import EVAL_DATASET, PROMPTS_DIR, TABLE_CHAIR_CATEGORIES


def prompts_path(name: str) -> Path:
    """Path of a prompt-set file: 'full250' or 'subsetN' (firstN has no file of its own; see load_prompts)."""
    if name == 'full250':
        return EVAL_DATASET
    if re.fullmatch(r'subset\d+', name) or name == 'fresh200':
        return PROMPTS_DIR / f'{name}.json'
    raise ValueError(f'Prompt set {name!r} has no file; expected full250, subsetN or fresh200')


def load_prompts(name: str) -> list[dict]:
    """Prompts of a prompt set: full250, subsetN, fresh200, firstN (first N prompts of full250 in order),
    or dev131 (the table and chair prompts of full250, in order)."""
    first = re.fullmatch(r'first(\d+)', name)
    if first:
        return json.loads(EVAL_DATASET.read_text())[:int(first.group(1))]
    if name == 'dev131':
        return [p for p in json.loads(EVAL_DATASET.read_text()) if p['category_id'] in TABLE_CHAIR_CATEGORIES]
    return json.loads(prompts_path(name).read_text())


def convert_fresh_test(lines: list[str]) -> list[dict]:
    """Ivan's fresh-test rows -> upstream eval_dataset schema, same order, no build data changed.

    Kept: object_id, category_id, caption, structure_id. Added: messages = [system, user, assistant] as in
    upstream's eval_dataset.json: the same system text, upstream's user template with this row's caption, and the
    ground-truth build (`gt_bricks`, verbatim) as the assistant message, which is where eval reads ground truth from.
    Generation uses only `caption`.
    """
    template = json.loads(EVAL_DATASET.read_text())[0]['messages']
    user_prefix = template[1]['content'].split('### Input:\n')[0] + '### Input:\n'
    rows = [json.loads(line) for line in lines if line.strip()]
    return [{'object_id': r['object_id'], 'category_id': r['category_id'], 'caption': r['caption'],
             'structure_id': r['structure_id'],
             'messages': [{'role': 'system', 'content': template[0]['content']},
                          {'role': 'user', 'content': user_prefix + r['caption']},
                          {'role': 'assistant', 'content': r['gt_bricks']}]} for r in rows]


def make_subset(n: int, seed: int = 0) -> list[dict]:
    """Sample n prompts from full250 with random.Random(seed); keep them in full250 order."""
    full = load_prompts('full250')
    indices = sorted(random.Random(seed).sample(range(len(full)), n))
    return [full[i] for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--n', type=int, help='write runs/prompts/subset{N}.json')
    parser.add_argument('--fresh_test', type=Path, help="Ivan's fresh_test_200.jsonl; writes runs/prompts/fresh200.json")
    args = parser.parse_args()

    if args.fresh_test:
        path, text = prompts_path('fresh200'), args.fresh_test.read_text()
        if path.exists():
            print(f'{path} already exists; not overwriting.')
            return
        rows = convert_fresh_test(text.splitlines())
        path.write_text(json.dumps(rows))
        print(f'Wrote {path} ({len(rows)} prompts) from {args.fresh_test} '
              f'(sha256 {hashlib.sha256(text.encode()).hexdigest()})')
        for category, count in Counter(x['category_id'] for x in rows).most_common():
            print(f'  {TABLE_CHAIR_CATEGORIES.get(category, category)}: {count}')
        return
    if args.n is None:
        parser.error('give --n or --fresh_test')

    path = prompts_path(f'subset{args.n}')
    subset = make_subset(args.n)
    if path.exists():
        existing = json.loads(path.read_text())
        same = [x['object_id'] for x in existing] == [x['object_id'] for x in subset]
        print(f'{path} already exists ({"identical" if same else "DIFFERENT from a fresh sample"}); not overwriting.')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(subset))
    print(f'Wrote {path} ({len(subset)} prompts). object_ids are in the file.')
    for category, count in Counter(x['category_id'] for x in subset).most_common():
        print(f'  {category}: {count}')


if __name__ == '__main__':
    main()
