#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Reproduce the paper's evaluation of the released models, as listed in paper_results.json.

  python reproduce.py run --data imagenet256=img256.zip --data ffhq256=ffhq-256x256.zip --data cifar10=cifar10.zip \\
                          --refs refs/ [--models S M] [--seeds 100 101] [-- <evaluate_checkpoint.py flags>]
  python reproduce.py report

run       evaluates every (model, seed) as one unit into results/<model>/seed<N>/, with evaluate_checkpoint.py.
          Complete units are skipped, so run resumes after an interruption, and --models/--seeds split the work
          across GPUs or machines. All units share one reference-feature cache, results/reference-cache. --refs is
          the folder that `evaluate_checkpoint.py --download` filled; --data gives each dataset's training images.
          A unit may be extended by further metrics evaluated separately on the same checkpoint and seed, in a sibling
          folder results/<model>/seed<N>+<name>/; report folds them in.
report    checks that each model's units are the paper's protocol on the paper's model and can be combined, prints
          every number next to the published one, and writes results/report.csv and results/numbers-eval.tex. The
          macros hold full-precision values: round and scale them in LaTeX (e.g. siunitx).
"""

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def unit_folder(out, model, seed):
    return Path(out) / model / f'seed{seed}'


def load_complete(folder):
    """A unit's results.json if its evaluation finished, else None."""
    path = folder / 'results.json'
    report = json.loads(path.read_text()) if path.is_file() else None
    return report if report and report['status'] == 'complete' else None


def merge_extras(unit, folder):
    """Fold in extra units for the same model and seed, in sibling folders named <seed folder>+<anything> (e.g.
    seed100+clip): evaluations of further metrics on the same checkpoint, seed and labels, run separately."""
    for extra_folder in sorted(folder.parent.glob(folder.name + '+*')):
        extra = load_complete(extra_folder)
        if extra is None:
            sys.exit(f'{extra_folder} is not complete.')
        same = (extra['generated']['checkpoint_sha256'] == unit['generated']['checkpoint_sha256']
                and [r['seed'] for r in extra['runs']] == [r['seed'] for r in unit['runs']]
                and all(extra['settings'].get(k) == unit['settings'].get(k) for k in ('labels', 'num_gen')))
        overlap = set(extra['settings']['metrics']) & set(unit['settings']['metrics'])
        if not same or overlap:
            sys.exit(f'{extra_folder} cannot extend {folder}: ' + (f'it repeats {sorted(overlap)}' if overlap else
                     'a different checkpoint, seed, label rule or image count'))
        unit['settings']['metrics'] = unit['settings']['metrics'] + extra['settings']['metrics']
        unit['runs'][0]['results'].update(extra['runs'][0]['results'])
        unit['references'] = {**unit['references'], **extra['references']}
        unit.setdefault('extra_units', []).append(extra)
    return unit


def check_checkpoint(spec, local_files_only):
    """Fetch a model's checkpoint and check that it is the paper's file, before hours of evaluation use it."""
    import evaluate_checkpoint as ec
    sha256 = ec.file_hash(ec.hub_file(spec['checkpoint'], local_files_only))
    if sha256 != spec['sha256']:
        sys.exit(f'{spec["checkpoint"]}: sha256 {sha256}, not the paper\'s {spec["sha256"]}.')


def run(args, paper):
    data = dict(item.split('=', 1) for item in args.data)
    cache = [] if '--reference-cache' in args.extra else ['--reference-cache', str(Path(args.out) / 'reference-cache')]
    unfinished = []
    for model in args.models or paper['models']:
        spec = paper['models'][model]
        if spec['protocol'] not in data:
            sys.exit(f'{model} needs --data {spec["protocol"]}=<training images>.')
        if any(not load_complete(unit_folder(args.out, model, seed)) for seed in args.seeds or paper['seeds']):
            check_checkpoint(spec, '--local-files-only' in args.extra)
        for seed in args.seeds or paper['seeds']:
            folder = unit_folder(args.out, model, seed)
            if load_complete(folder):
                print(f'{model} seed {seed}: complete, skipped', flush=True)
                continue
            if folder.exists():  # never touched: another job may still be writing it
                unfinished.append(str(folder))
                print(f'{model} seed {seed}: {folder} exists but is not complete; skipped', flush=True)
                continue
            folder.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(HERE / 'evaluate_checkpoint.py'), '--checkpoint', spec['checkpoint'],
                       '--data', data[spec['protocol']], '--protocol', spec['protocol'], '--labels', spec['labels'],
                       *(['--refs', args.refs] if args.refs else []),
                       '--reference', '--metrics', *paper['metrics'], *spec.get('extra_metrics', []), '--seed', str(seed),
                       '--num-runs', '1', '--num-gen', str(paper['num_gen']), '--outdir', str(folder), *cache, *args.extra]
            print(f'{model} seed {seed}: ' + ' '.join(command), flush=True)
            subprocess.run(command, check=True)
    if unfinished:
        print('\nThese units are incomplete. If no job is still running in them, delete them and run again:\n  '
              + '\n  '.join(unfinished))


def comparable(report):
    """Everything that can change a unit's numbers apart from its seed, which every unit of a model must share."""
    settings = report['settings']
    return dict(
        checkpoint=report['generated']['checkpoint_sha256'],
        code={k: report['code'][k] for k in ('script_sha256', 'repo_python_sha256', 'git_commit', 'git_uncommitted')},
        references={name: {k: ref.get(k) for k in ('image_manifest_sha256', 'rows_sha256', 'selection', 'used')}
                    for name, ref in report['references'].items()},
        versions=report['versions'], python=report['python'],
        settings={k: settings.get(k) for k in ('metrics', 'num_gen', 'batch_gen', 'batch_size', 'ema_std', 'network_key',
                                               'pr_num_real', 'dino_num_real', 'labels', 'kernels')},
        extras=[comparable(extra) for extra in report.get('extra_units', [])])


def protocol_errors(report, seed, spec, paper):
    """How a unit departs from the paper's protocol for its model (empty if it does not)."""
    settings, errors = report['settings'], []
    if report['generated']['checkpoint_sha256'] != spec['sha256']:
        errors.append(f'checkpoint sha256 {report["generated"]["checkpoint_sha256"][:16]}... is not the paper model\'s')
    if settings['num_gen'] != paper['num_gen']:
        errors.append(f'{settings["num_gen"]} generated images, not {paper["num_gen"]}')
    if set(settings['metrics']) != set(paper['metrics'] + spec.get('extra_metrics', [])):
        errors.append('a different set of metrics')
    if settings.get('labels') != spec['labels']:
        errors.append(f'{settings.get("labels")} class labels, not {spec["labels"]}')
    if settings.get('kernels'):
        errors.append('the model ran as CUDA kernels (GPU-dependent images), not --reference')
    if [r['seed'] for r in report['runs']] != [seed]:
        errors.append(f'seeds {[r["seed"] for r in report["runs"]]}, not [{seed}]')
    return errors


def hardware_used(report):
    """Every GPU setup behind a unit's numbers: its own run's, and those that computed its cached reference features."""
    setups = {json.dumps(report['hardware'], sort_keys=True)}.union(*(hardware_used(e) for e in report.get('extra_units', [])))
    for name, ref in report['references'].items():
        record = ref.get('cache_provenance')
        if isinstance(record, dict):
            setups.add(json.dumps(record['hardware'], sort_keys=True))
        elif record is not None:
            setups.add(f'{name} reference features: {record}')
    return setups


def summarize(values, kind):
    """The paper's statistic over the seeds: the mean (with sample std), or EDM's lowest of the first three."""
    if kind == 'mean':
        return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None
    if kind == 'min3':
        return min(values[:3]), None
    raise ValueError(f'Unknown statistic {kind!r} in paper_results.json.')


def macro_name(*parts):
    """LaTeX macro names allow letters only: inception_fid -> InceptionFid, vgg16_recall -> VggRecall."""
    return ''.join(word.capitalize() if word.islower() else word
                   for part in parts for word in ''.join(c for c in part if not c.isdigit()).split('_'))


def report(args, paper):
    seeds, kind = paper['seeds'], paper['statistic']
    rows, macros, warnings = [], [], []
    for model, spec in paper['models'].items():
        units = {seed: load_complete(unit_folder(args.out, model, seed)) for seed in seeds}
        units = {seed: unit and merge_extras(unit, unit_folder(args.out, model, seed)) for seed, unit in units.items()}
        missing = [seed for seed, unit in units.items() if unit is None]
        if missing:
            print(f'{model}: seeds {missing} are not complete; run them first. Skipped.')
            continue
        for seed, unit in units.items():
            errors = protocol_errors(unit, seed, spec, paper)
            if errors:
                sys.exit(f'{model} seed {seed} is not the paper\'s evaluation: {"; ".join(errors)}.')
        first = comparable(units[seeds[0]])
        for seed in seeds[1:]:
            differs = [key for key, value in comparable(units[seed]).items() if value != first[key]]
            if differs:
                sys.exit(f'{model}: seed {seed} differs from seed {seeds[0]} in {", ".join(differs)}, so they cannot be combined.')
        hardware = set().union(*(hardware_used(unit) for unit in units.values()))
        if len(hardware) > 1:  # the noise is drawn on the CPU, so this changes numbers only by rounding, but say so
            warnings.append(f'{model}: its numbers come from more than one GPU setup (its seeds, or the cached reference '
                            'features they used), so they mix GPU roundings: ' + ' | '.join(sorted(hardware)))
        results = [units[seed]['runs'][0]['results'] for seed in seeds]
        for metric in results[0]:
            value, std = summarize([r[metric] for r in results], kind)
            published = spec.get('published', {}).get(metric)
            rows.append(dict(model=model, metric=metric, statistic=kind, value=value, std=std, seeds=len(seeds),
                             published=published, difference=None if published is None else value - published))
            names = [macro_name('Eval', model, metric)] + ([spec['macros'][metric]] if metric in spec.get('macros', {}) else [])
            macros += [f'\\newcommand{{\\{name}}}{{{value!r}}}' for name in names]
            if std is not None:
                macros.append(f'\\newcommand{{\\{macro_name("Eval", model, metric, "Std")}}}{{{std!r}}}')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'report.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['model'])
        writer.writeheader()
        writer.writerows(rows)
    header = [f'% Written by reproduce.py report on {time.strftime("%Y-%m-%d %H:%M")}: the {kind} over seeds {seeds}.',
              '% Full-precision values, KID and KD as raw MMD^2: round and scale them in LaTeX.']
    (out / 'numbers-eval.tex').write_text('\n'.join(header + [f'% WARNING: {w}' for w in warnings] + macros) + '\n')

    print(f'{"model":6s} {"metric":20s} {kind:>12s} {"std":>12s} {"published":>10s} {"difference":>11s}')
    for row in rows:
        show = lambda value, form: '' if value is None else format(value, form)
        print(f'{row["model"]:6s} {row["metric"]:20s} {show(row["value"], ".6g"):>12s} {show(row["std"], ".3g"):>12s} '
              f'{show(row["published"], "g"):>10s} {show(row["difference"], "+.4f"):>11s}')
    print(f'Wrote {out / "report.csv"} and {out / "numbers-eval.tex"}.')
    for warning in warnings:
        print(f'\n{"!" * 100}\n!! WARNING: {warning}\n{"!" * 100}', file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['run', 'report'])
    parser.add_argument('--out', default='results', help='Results folder (default: results).')
    parser.add_argument('--data', action='append', default=[], metavar='DATASET=PATH',
                        help='Training images per dataset (imagenet256, ffhq256, cifar10).')
    parser.add_argument('--refs', help='The folder evaluate_checkpoint.py --download filled.')
    parser.add_argument('--models', nargs='+', help='Only these models of paper_results.json.')
    parser.add_argument('--seeds', nargs='+', type=int, help='Only these seeds.')
    parser.add_argument('extra', nargs='*', help='Further evaluate_checkpoint.py flags, after --.')
    # Split at -- by hand: argparse before Python 3.12.7 rejects flags after -- once 'extra' has matched empty at 'run'.
    argv = sys.argv[1:] if argv is None else list(argv)
    cut = argv.index('--') if '--' in argv else len(argv)
    args = parser.parse_args(argv[:cut])
    args.extra += argv[cut + 1:]
    paper = json.loads((HERE / 'paper_results.json').read_text())
    (run if args.command == 'run' else report)(args, paper)


if __name__ == '__main__':
    main()
