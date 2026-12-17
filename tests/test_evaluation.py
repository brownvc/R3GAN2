# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Checks of the evaluation's sampling and protocol rules. Run: python tests/test_evaluation.py

CPU only, a few seconds.
"""

import contextlib
import io
import json
import os
import statistics
import sys
import tempfile
from types import SimpleNamespace
import zipfile

import numpy as np
import PIL.Image
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'R3GAN2-didactic'))  # the PyTorch model code (the root's runs only as CUDA kernels)

from R3GAN2.MagnitudePreservingLayers import BiasedPointwiseConvolutionWithNoiseInjection
from R3GAN2.Networks import FeedForwardNetwork
import importlib.util
_spec = importlib.util.spec_from_file_location('evaluate_checkpoint', os.path.join(REPO, 'evaluate_checkpoint.py'))
evaluate_checkpoint = importlib.util.module_from_spec(_spec)  # the root's, not R3GAN2-didactic's own copy
sys.modules['evaluate_checkpoint'] = evaluate_checkpoint
_spec.loader.exec_module(evaluate_checkpoint)


def release_ffn_forward(ffn, x, InputGain, ResidualGain):
    """FeedForwardNetwork.forward as first released, before inference was split into chunks."""
    y = ffn.LinearLayer1(x, Gain=InputGain.view(1, -1, 1, 1))
    y = ffn.LinearLayer2(ffn.NonLinearity(y))
    y = ffn.LinearLayer3(ffn.NonLinearity(y), Gain=ResidualGain.view(-1, 1, 1, 1))
    return x + y


def test_ffn_chunking():
    ffn = FeedForwardNetwork(BiasedPointwiseConvolutionWithNoiseInjection, 8, 24, 4, 3)
    x, InputGain, ResidualGain = torch.randn(5, 8, 6, 6), torch.rand([]) + 0.5, torch.rand(8)
    torch.manual_seed(1)
    expected = release_ffn_forward(ffn, x, InputGain, ResidualGain)  # the didactic code as its authors wrote it
    evaluate_checkpoint.patch_reference_model()
    try:
        with torch.no_grad():
            torch.manual_seed(1)
            assert torch.equal(ffn(x, InputGain, ResidualGain), expected)  # one chunk: the same computation (CPU tensors)
            evaluate_checkpoint.REFERENCE_SPLIT_BYTES = evaluate_checkpoint.REFERENCE_CHUNK_BYTES = 2 * 24 * 6 * 6 * 4
            torch.manual_seed(1)  # split, two images per chunk
            assert torch.allclose(ffn(x, InputGain, ResidualGain), expected, rtol=0, atol=1e-5)
        torch.manual_seed(1)
        assert torch.equal(ffn(x, InputGain, ResidualGain), expected)  # never split with autograd
    finally:
        evaluate_checkpoint.REFERENCE_SPLIT_BYTES, evaluate_checkpoint.REFERENCE_CHUNK_BYTES = 2 ** 31, 2 ** 29


def test_stratified_labels():
    # ImageNet's shape in miniature: most classes full, a few short, one class absent from the training set.
    training = np.repeat(np.arange(5), [1300, 1300, 1300, 732, 1000])
    labels = evaluate_checkpoint.stratified_labels(training, 6, 1000, seed=100)
    counts = np.bincount(labels, minlength=6)
    assert counts.sum() == 1000 and counts[5] == 0
    assert np.all(np.abs(counts - 1000 * np.bincount(training, minlength=6) / len(training)) < 1)
    assert np.array_equal(labels, evaluate_checkpoint.stratified_labels(training, 6, 1000, seed=100))
    assert not np.array_equal(labels, evaluate_checkpoint.stratified_labels(training, 6, 1000, seed=101))
    # --labels balanced: every class exactly total / c_dim (ImageNet: 50 each).
    balanced = evaluate_checkpoint.stratified_labels(np.arange(1000), 1000, 50000, 100, 'fid-label-balanced')
    assert np.all(np.bincount(balanced, minlength=1000) == 50)


def test_zip_folder_reference():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'imagenet256.zip')
        with zipfile.ZipFile(path, 'w') as archive:
            for name in ('imagenet256/train/0/a.png', 'imagenet256/train/1/b.png', 'imagenet256/val/0/c.png'):
                archive.writestr(name, b'')
        whole, train = evaluate_checkpoint.RGBDataset(path), evaluate_checkpoint.RGBDataset(path + '/imagenet256/train')
        assert len(whole) == 3 and train.names == ['imagenet256/train/0/a.png', 'imagenet256/train/1/b.png']
        assert whole.identity()['image_manifest_sha256'] != train.identity()['image_manifest_sha256']
        whole.close()
        train.close()


def test_pr_subset_ignores_seed():
    # One --pr-num-real subset for every job, so how the seeds were split into jobs cannot change a result.
    rows = [evaluate_checkpoint.reference_rows('adm_pr', 70000, SimpleNamespace(pr_num_real=10000, seed=seed))[0]
            for seed in (0, 100, 101)]
    assert len(rows[0]) == 10000 and all(np.array_equal(rows[0], other) for other in rows[1:])


def test_dino_metrics_ignore_selection():
    # dino_recall requested alone equals dino_recall from the full run: the DINOv2 group is always computed whole.
    ec, rng = evaluate_checkpoint, np.random.RandomState(0)
    ref = ec.Reference('dino', 'real', dict(count=400), np.arange(400), 'every image', 'dino', features=rng.randn(400, 8))
    gen = rng.randn(400, 8)
    subsets = ec.dgm_prdc_subsets  # draw 200 of the 400 rows, so which rows are drawn matters
    ec.dgm_prdc_subsets = lambda real_size, gen_size, rng: subsets(real_size, gen_size, rng, reduced_n=200)
    try:
        alone, _ = ec.score_dino(ref, gen, ec.Context(('dino_recall',), 0, 400, None))
        full, _ = ec.score_dino(ref, gen, ec.Context(ec.FAMILIES['dino'].metrics, 0, 400, None))
    finally:
        ec.dgm_prdc_subsets = subsets
    assert alone == dict(dino_recall=full['dino_recall']) and len(full) == 6


def test_protocol_fills_references():
    with tempfile.TemporaryDirectory() as folder:
        refs = os.path.join(folder, 'refs')
        os.mkdir(refs)
        for name in ('imagenet256.zip', 'VIRTUAL_imagenet256_labeled.npz', 'ffhq256.zip', 'data.zip', 'ck.pkl'):
            with zipfile.ZipFile(os.path.join(refs, name), 'w'):
                pass
        common = ['--checkpoint', os.path.join(refs, 'ck.pkl'), '--data', os.path.join(refs, 'data.zip'), '--refs', refs]
        parse = lambda *extra: evaluate_checkpoint.parse_args(common + list(extra))
        imagenet, ffhq, cifar = parse('--protocol', 'imagenet256'), parse('--protocol', 'ffhq256'), parse('--protocol', 'cifar10')
        assert imagenet.pr_real.endswith('VIRTUAL_imagenet256_labeled.npz') and imagenet.pr_num_real == 0
        assert imagenet.labels == 'balanced'  # the paper's protocol is the default
        assert os.path.normpath(imagenet.dino_real).endswith(os.path.normpath('imagenet256.zip/imagenet256/train'))
        assert ffhq.dino_real.endswith('ffhq256.zip') and ffhq.pr_num_real == 10000 and ffhq.pr_real == ffhq.data
        assert cifar.dino_real == cifar.data and cifar.pr_num_real == 10000
        explicit = parse('--protocol', 'ffhq256', '--pr-num-real', '5000')  # an explicit flag wins
        assert explicit.pr_num_real == 5000
        # adm_fid needs an ADM batch: in the default metrics only where one exists, an error if asked for without one
        assert 'adm_fid' in imagenet.metrics and imagenet.adm_fid_real == imagenet.pr_real
        assert 'adm_fid' not in cifar.metrics and 'inception_fid' in cifar.metrics
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                parse('--protocol', 'cifar10', '--metrics', 'adm_fid')
                raise AssertionError('adm_fid without an ADM batch was accepted')
            except SystemExit:
                pass


def test_adm_fid_uses_batch_statistics():
    # adm_fid scores against the batch's stored full-training-set mu/sigma (not its bundled images), as ADM's evaluator.
    ec, rng = evaluate_checkpoint, np.random.RandomState(0)
    gen = rng.randn(500, 6).astype(np.float32)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'VIRTUAL_test.npz')
        mu, sigma = ec.adm_statistics(gen)
        np.savez(path, arr_0=rng.randint(0, 256, (4, 8, 8, 3), np.uint8), mu=mu, sigma=sigma)
        args = SimpleNamespace(adm_fid_real=path, data=os.path.join(folder, 'data'), nearest_neighbors=0)
        ref = ec.prepare_references(args, ['adm_fid'], dict(count=0))['adm_fid']
    assert abs(ec.score_adm_fid(ref, gen, None)[0]['adm_fid']) < 1e-4
    shifted = ec.score_adm_fid(ref, gen + 0.5, None)[0]['adm_fid']
    assert abs(shifted - 6 * 0.25) < 1e-3  # FID of a pure mean shift: |delta mu|^2


def test_reproduce_report():
    import reproduce
    paper = dict(seeds=[1, 2, 3], statistic='mean', metrics=['inception_fid'], num_gen=10, models=dict(
        S=dict(checkpoint='x', sha256='a', protocol='cifar10', labels='stratified', published=dict(inception_fid=2.0),
               macros=dict(inception_fid='FidOursS'))))

    def unit(seed, fid, gpu, checkpoint='a', num_gen=10, labels='stratified'):
        return dict(status='complete', generated=dict(checkpoint_sha256=checkpoint),
                    code=dict(script_sha256='s', repo_python_sha256='r', git_commit='c', git_uncommitted=[]),
                    references=dict(inception_fid=dict(image_manifest_sha256='m', rows_sha256='w', selection='every image', used=5)),
                    versions=dict(torch='2'), python='3.12', hardware=dict(gpus=[gpu], cuda='12.8', cudnn=91002),
                    settings=dict(metrics=['inception_fid'], num_gen=num_gen, batch_gen=128, batch_size=32, ema_std=None,
                                  network_key='auto', pr_num_real=0, dino_num_real=50000, labels=labels),
                    runs=[dict(seed=seed, results=dict(inception_fid=fid))])

    def refused(because):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                reproduce.report(SimpleNamespace(out=out), paper)
        except SystemExit as error:
            return because in str(error)
        return False

    with tempfile.TemporaryDirectory() as out:
        def write(seed, *args, **kwargs):
            folder = reproduce.unit_folder(out, 'S', seed)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'results.json').write_text(json.dumps(unit(seed, *args, **kwargs)))
        for seed, fid, gpu in ((1, 2.1, 'NVIDIA L40'), (2, 2.3, 'NVIDIA L40'), (3, 2.2, 'NVIDIA RTX A6000')):
            write(seed, fid, gpu)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as stderr:
            reproduce.report(SimpleNamespace(out=out), paper)
        tex = open(os.path.join(out, 'numbers-eval.tex')).read()
        mean = statistics.mean([2.1, 2.3, 2.2])  # written at full precision, for LaTeX to round
        assert f'\\newcommand{{\\FidOursS}}{{{mean!r}}}' in tex and '\\EvalSInceptionFidStd' in tex
        assert 'WARNING' in tex and 'WARNING' in stderr.getvalue()  # mixed GPUs: combined, but loudly
        write(3, 2.2, 'NVIDIA L40', num_gen=5)
        assert refused('generated images')  # not the paper's protocol
        write(3, 2.2, 'NVIDIA L40', labels='balanced')
        assert refused('class labels')  # not the label rule the paper's runs used
        write(3, 2.2, 'NVIDIA L40', checkpoint='b')
        assert refused('not the paper model')  # not the paper's checkpoint

        # A metric evaluated separately (seed<N>+<name>) is folded into its seed's unit.
        write(3, 2.2, 'NVIDIA L40')
        paper['models']['S']['extra_metrics'] = ['clip_fid']
        assert refused('a different set of metrics')  # clip_fid missing until the extra units exist
        for seed in (1, 2, 3):
            extra = unit(seed, 0, 'NVIDIA L40')
            extra['settings']['metrics'], extra['runs'][0]['results'] = ['clip_fid'], dict(clip_fid=seed / 10)
            folder = reproduce.unit_folder(out, 'S', seed).with_name(f'seed{seed}+clip')
            folder.mkdir()
            (folder / 'results.json').write_text(json.dumps(extra))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            reproduce.report(SimpleNamespace(out=out), paper)
        assert '\\EvalSClipFid}{0.2' in open(os.path.join(out, 'numbers-eval.tex')).read()


def test_reference_downloads_are_checked():
    # A changed or truncated download (Google Drive quota pages, a moved file) must stop --download, not warn.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'refs.zip')
        with zipfile.ZipFile(path, 'w') as archive:
            for i in range(2):
                bits = io.BytesIO()
                PIL.Image.new('RGB', (4, 4)).save(bits, 'PNG')
                archive.writestr(f'{i}.png', bits.getvalue())
        sha256 = evaluate_checkpoint.file_hash(path)
        evaluate_checkpoint.verify_reference(path, sha256, '', 2)
        for wrong in ((path, 'f' * 64, '', 2), (path, sha256, '', 3)):
            try:
                evaluate_checkpoint.verify_reference(*wrong)
                raised = False
            except RuntimeError:
                raised = True
            assert raised, wrong


def test_paper_checkpoints_are_pinned_to_a_commit():
    # resolve/main would follow later commits of the Hugging Face repositories.
    import re
    paper = json.load(open(os.path.join(REPO, 'paper_results.json')))
    for model, spec in paper['models'].items():
        assert re.fullmatch(r'https://huggingface\.co/brownvc/[^/]+/resolve/[0-9a-f]{40}/[^/]+\.pkl', spec['checkpoint']), model


def test_reproduce_checks_the_checkpoint_before_evaluating(monkeypatch):
    import reproduce
    paper = dict(models=dict(S=dict(checkpoint='https://huggingface.co/brownvc/R/resolve/' + '0' * 40 + '/G.pkl',
                                    sha256='paper', protocol='imagenet256', labels='balanced')),
                 seeds=[100], metrics=['adm_fid'], num_gen=10)
    monkeypatch.setattr(evaluate_checkpoint, 'hub_file', lambda url, local_files_only=False: 'G.pkl')
    monkeypatch.setattr(evaluate_checkpoint, 'file_hash', lambda path: 'another file')
    launched = []
    monkeypatch.setattr(reproduce.subprocess, 'run', lambda *a, **k: launched.append(a))
    with tempfile.TemporaryDirectory() as out:
        args = SimpleNamespace(data=['imagenet256=img256.zip'], extra=[], out=out, models=None, seeds=None, refs=None)
        try:
            reproduce.run(args, paper)
            raised = False
        except SystemExit as error:
            raised = 'sha256' in str(error)
    assert raised and not launched


def test_local_files_only_is_set_before_any_download():
    # parse_args downloads a Hugging Face --checkpoint, so huggingface_hub must already be offline by then.
    saved = os.environ.pop('HF_HUB_OFFLINE', None)
    try:
        with tempfile.TemporaryDirectory() as folder:
            data, checkpoint = os.path.join(folder, 'data.zip'), os.path.join(folder, 'G.pkl')
            for path in (data, checkpoint):
                open(path, 'wb').close()
            evaluate_checkpoint.parse_args(['--local-files-only', '--data', data, '--checkpoint', checkpoint])
        assert os.environ.get('HF_HUB_OFFLINE') == '1'
    finally:
        os.environ.pop('HF_HUB_OFFLINE', None)
        if saved is not None:
            os.environ['HF_HUB_OFFLINE'] = saved


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name)
