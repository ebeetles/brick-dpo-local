"""Final-phase additions: dev131/fresh200 prompt sets, runs/<model>/ folders, fill/dense, Ivan's tolerance labels."""
import json

import pytest

from midway.aggregate import find_runs, primary_run_set, tolerance_check, unevaluated_run_dirs
from midway.check_run import ERROR, OK, check_model_folder
from midway.make_subset import convert_fresh_test, load_prompts
from midway.per_sample_eval import attach_ivan_tolerance, evaluate_row, run_info
from midway.shapes import fill, parse_build, parse_build_checked

TABLE, CHAIR = '04379243', '03001627'


# ---------------------------------------------------------------- prompt sets

def test_dev131_is_the_table_and_chair_prompts_of_full250_in_order():
    full, dev = load_prompts('full250'), load_prompts('dev131')
    assert [p['object_id'] for p in dev] == [p['object_id'] for p in full if p['category_id'] in (TABLE, CHAIR)]
    assert (len(dev), sum(p['category_id'] == TABLE for p in dev)) == (131, 80)


def test_fresh200_is_disjoint_from_full250_and_has_parseable_ground_truth():
    fresh = load_prompts('fresh200')
    assert len(fresh) == len({p['object_id'] for p in fresh}) == 200
    assert sum(p['category_id'] == TABLE for p in fresh) == 122 and sum(p['category_id'] == CHAIR for p in fresh) == 78
    assert not {p['object_id'] for p in fresh} & {p['object_id'] for p in load_prompts('full250')}
    assert all(parse_build_checked(p['messages'][-1]['content'])[1] is None for p in fresh)


def test_convert_fresh_test_keeps_build_verbatim_and_uses_upstream_schema():
    line = json.dumps({'object_id': 'o1', 'category_id': CHAIR, 'structure_id': 's1', 'caption': 'A chair.',
                       'gt_bricks': '2x4 (0,0,0)\n2x4 (0,0,1)', 'gt_n': 2})
    [row] = convert_fresh_test([line, ''])
    assert row['messages'][-1] == {'role': 'assistant', 'content': '2x4 (0,0,0)\n2x4 (0,0,1)'}
    assert row['messages'][1]['content'].endswith('### Input:\nA chair.')
    assert row['messages'][0]['content'] == load_prompts('full250')[0]['messages'][0]['content']
    assert (row['object_id'], row['category_id'], row['caption'], row['structure_id']) == ('o1', CHAIR, 'A chair.', 's1')


# ---------------------------------------------------------------- fill / dense

@pytest.mark.parametrize('text, expected', [
    ('2x4 (0,0,0)', 1.0),                              # one brick fills its own box
    ('1x1 (0,0,0)\n1x1 (1,1,0)', 0.5),                 # 2 voxels in a 2x2x1 box
    ('1x1 (0,0,0)\n1x1 (0,0,1)\n1x1 (1,1,1)', 3 / 8),  # 3 voxels in a 2x2x2 box
])
def test_fill(text, expected):
    assert fill(parse_build(text)) == pytest.approx(expected)


def test_fill_of_empty_build_is_none():
    assert fill(parse_build('')) is None


def row(output: str, gt: str) -> dict:
    return {'object_id': 'o1', 'category_id': CHAIR, 'caption': 'c', 'output': output, 'generation_time': 1.0,
            'messages': [{'role': 'assistant', 'content': gt}]}


def test_dense_flag_and_stable_not_dense():
    solid = evaluate_row(row('2x2 (0,0,0)', '1x1 (0,0,0)\n1x1 (1,1,0)'), 'rs', 42, 0)  # fill 1.0 vs GT 0.5
    assert solid['stable'] and solid['dense'] is True and solid['stable_not_dense'] is False
    sparse = evaluate_row(row('1x1 (0,0,0)\n1x1 (1,1,0)', '2x4 (0,0,0)'), 'rs', 42, 0)  # fill 0.5 vs GT 1.0
    assert sparse['dense'] is False and sparse['stable_not_dense'] is True
    no_gt = evaluate_row(row('2x2 (0,0,0)', '') | {'messages': None}, 'rs', 42, 0)
    assert no_gt['gt_fill'] is None and no_gt['dense'] is None and no_gt['stable_not_dense'] is None


# ---------------------------------------------------------------- runs/<model>/ folders

def make_run(path, rows=1):
    path.mkdir(parents=True)
    (path / 'generated_dataset.json').write_text('[]')
    (path / 'per_sample.jsonl').write_text('{}\n' * rows)


def test_model_folders_are_found_and_kept_apart(tmp_path):
    runs = tmp_path / 'runs'
    make_run(runs / 'rs_full250_s42')
    make_run(runs / 'prefix_ep2' / 'rs_dev131_s42')
    make_run(runs / 'prefix_ep2' / 'rs_fresh200_s42')
    (runs / 'rs_full250_s42' / 'cross_check').mkdir()
    (runs / 'rs_full250_s42' / 'cross_check' / 'generated_dataset.json').write_text('[]')  # not a run
    (runs / 'prefix_ep2' / 'rs_fresh200_s43').mkdir()                                       # never evaluated
    (runs / 'prefix_ep2' / 'rs_fresh200_s43' / 'generated_dataset.json').write_text('[]')

    run_sets, unrecognized = find_runs(runs)
    assert sorted(run_sets) == ['prefix_ep2/rs_dev131', 'prefix_ep2/rs_fresh200', 'rs_full250'] and not unrecognized
    assert run_info(runs / 'prefix_ep2' / 'rs_dev131_s42', runs)['model'] == 'prefix_ep2'
    assert run_info(runs / 'rs_full250_s42', runs)['model'] == 'brickgpt'
    assert unevaluated_run_dirs(runs) == ['runs/prefix_ep2/rs_fresh200_s43']


def test_table1_ignores_other_models_and_final_prompt_sets():
    def rs(model, prompts, n):
        return {'model': model, 'setting': 'rs', 'prompts': prompts, 'n_prompts': n, 'reportable': True}
    agg = {'run_sets': {'a': rs('brickgpt', 'subset50', 50), 'b': rs('brickgpt', 'fresh200', 200),
                        'c': rs('prefix_ep2', 'full250', 250), 'd': rs('brickgpt', 'dev131', 131)}}
    assert primary_run_set(agg, 'rs')['prompts'] == 'subset50'
    assert primary_run_set(agg, 'rs', model='prefix_ep2')['prompts'] == 'full250'
    assert primary_run_set(agg, 'rs', prompt_sets='fresh200')['prompts'] == 'fresh200'


@pytest.mark.parametrize('parts, level', [
    (('rs_full250_s42',), OK),                         # released BrickGPT, directly in runs/
    (('prefix_ep2', 'rs_fresh200_s42'), OK),
    (('brickgpt', 'rs_fresh200_s42'), ERROR),          # released BrickGPT must not hide in a model folder
    (('Prefix-EP2', 'rs_fresh200_s42'), ERROR),
])
def test_check_model_folder(tmp_path, parts, level):
    runs = tmp_path / 'runs'
    assert check_model_folder(runs.joinpath(*parts), runs)[0][0] == level


# ---------------------------------------------------------------- Ivan's tolerance labels

def test_ivan_tolerance_labels_are_attached_and_checked(tmp_path):
    (tmp_path / 'failures.json').write_text(json.dumps({'builds': [
        {'object_id': 'a', 'stable@0': True, 'stable@1e-06': True},
        {'object_id': 'b', 'stable@0': False, 'stable@1e-06': True}]}))
    records = [{'object_id': 'a', 'stable': True}, {'object_id': 'b', 'stable': False}]
    attach_ivan_tolerance(records, tmp_path)
    assert [r['stable_tol1e6_ivan'] for r in records] == [True, True]
    assert tolerance_check(records) == {'n_labeled': 2, 'n_disagree': 0, 'disagree': [], 'ok': True}

    records[1]['stable'] = True  # our verdict differs from his tol-0 label: his 1e-6 column must not be trusted
    assert tolerance_check(records)['ok'] is False and tolerance_check(records)['disagree'] == ['b']


def test_no_failures_json_means_no_labels(tmp_path):
    records = [{'object_id': 'a', 'stable': True}]
    attach_ivan_tolerance(records, tmp_path)
    assert records[0]['stable_tol1e6_ivan'] is None and tolerance_check(records)['ok'] is False
