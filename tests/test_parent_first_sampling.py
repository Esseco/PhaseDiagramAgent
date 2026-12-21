import hashlib
import json
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import read, write

from phase_agent.science.mlip.parent_first_sampling import run_parent_first_sampling


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.parametrize("reject_geometry", [False, True])
def test_parent_relaxation_precedes_perturbation_and_only_selected_are_exported(tmp_path, monkeypatch, reject_geometry):
    atoms = Atoms('NaCoNiO2', positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [0, 0, 2]],
                  cell=[6, 6, 6], pbc=True)
    parent = tmp_path / 'parent.vasp'
    reference = tmp_path / 'reference.vasp'
    model = tmp_path / 'model'
    write(parent, atoms, format='vasp')
    write(reference, atoms, format='vasp')
    model.write_bytes(b'model')
    events = []
    paths = []
    from phase_agent.science.mlip import layered_perturbations as nepkit_sampling
    original = nepkit_sampling.perturb_layered_oxide_structure
    valid = nepkit_sampling.valid_geometry
    def perturb(*args, **kwargs):
        events.append('perturb')
        return original(*args, **kwargs)
    def geometry(*args, **kwargs):
        assert events[-1] in {'perturb', 'geometry'}
        events.append('geometry')
        return False if reject_geometry and events.count('geometry') == 2 else valid(*args, **kwargs)
    monkeypatch.setattr(nepkit_sampling, 'perturb_layered_oxide_structure', perturb)
    monkeypatch.setattr(nepkit_sampling, 'valid_geometry', geometry)

    def relax(job):
        events.append('relax')
        final = Path(job['output_directory']) / 'initial_relaxed.vasp'
        final.parent.mkdir()
        structure = read(job['structure_path'])
        structure.positions[0, 2] += 0.25
        write(final, structure, format='vasp')
        return {'status': 'completed', 'optimizer_converged': True,
                'structure_path': str(final), 'structure_checksum': sha(final),
                'extrapolation_monitor': {'extrapolation_failure': False, 'failures': [],
                                          'final_feature_difference': 0.2}}

    def extract(inputs, encoder, cache):
        events.append('extract')
        paths.extend(inputs)
        _fake_features(inputs, cache)

    def sample(cache, output, target, reference_count):
        events.append('direct')
        assert reference_count == 1 and target == 2
        assert len(read(paths[2], index=':')) == 3 - int(reject_geometry)
        assert read(paths[2], index=0).positions[0, 2] == pytest.approx(0.25)
        output.mkdir()
        (output / 'selected_indices.json').write_text(json.dumps([
            {'source': paths[2], 'frame': 0}, {'source': paths[2], 'frame': 1}]), encoding='utf8')
        return {'n_samples': 2}

    out = tmp_path / 'result'
    result = run_parent_first_sampling([{'record_id': 'r1', 'path': str(parent), 'sha256': sha(parent)}],
        [{'path': str(reference), 'sha256': sha(reference)}], out, model_path=model,
        model_sha256=sha(model), feature_model_path='unused', target=2, frames_per_parent=3,
        relax_fn=relax, encoder_factory=lambda _: None, extract_fn=extract, sample_fn=sample)
    assert events == ['relax', 'perturb', 'geometry', 'geometry', 'geometry', 'extract', 'direct']
    assert result['selected_count'] == 2 and result['candidate_count'] == 3 - int(reject_geometry)
    assert sorted(p.name for p in out.iterdir()) == ['result.json', 'selected_0000.vasp', 'selected_0001.vasp']
    manifest = json.loads((out / 'result.json').read_text(encoding='utf8'))
    assert len(manifest['candidate_exclusions']['geometry_excluded']) == int(reject_geometry)
    assert all(item['parent_record_id'] == 'r1' and item['sha256'] == sha(out / item['path'])
               for item in manifest['selected'])
    assert not list(tmp_path.glob('.parent-first-*'))


def test_parent_first_rejects_changed_inputs_before_relaxation(tmp_path):
    p = tmp_path / 'input'; p.write_bytes(b'x')
    model = tmp_path / 'model'; model.write_bytes(b'model')
    with pytest.raises(ValueError, match='input_sha256_mismatch'):
        run_parent_first_sampling([{'record_id':'r','path':str(p),'sha256':'bad'}], [], tmp_path/'out',
            model_path=model, model_sha256=sha(model), feature_model_path='unused',
            relax_fn=lambda job: pytest.fail('relax must not run'), encoder_factory=lambda _: None,
            extract_fn=lambda *args: None, sample_fn=lambda *args, **kwargs: None)


def test_feature_checkpoint_is_checked_before_any_parent_relaxation(tmp_path):
    parent = tmp_path / 'parent'; parent.write_bytes(b'parent')
    model = tmp_path / 'model'; model.write_bytes(b'model')
    checkpoint = tmp_path / 'feature'; checkpoint.mkdir()
    (checkpoint / 'weights').write_bytes(b'weights')
    args = ([{'record_id': 'r', 'path': str(parent), 'sha256': sha(parent)}], [], tmp_path / 'out')
    kwargs = dict(model_path=model, model_sha256=sha(model), feature_model_path=checkpoint,
                  feature_model_sha256='0' * 64, target=1,
                  relax_fn=lambda job: pytest.fail('relax must not run'))
    with pytest.raises(ValueError, match='feature_model_sha256_mismatch'):
        run_parent_first_sampling(*args, **kwargs)
    assert not (tmp_path / 'out').exists()
    assert not (tmp_path / 'out.parents').exists()
    (checkpoint / 'weights').unlink()
    with pytest.raises(ValueError, match='feature_model_missing'):
        run_parent_first_sampling(*args, **kwargs)


def test_parent_first_rejects_unmonitored_relaxation(tmp_path):
    atoms = Atoms('NaCoNiO2', positions=[[0,0,0],[2,0,0],[0,2,0],[2,2,0],[0,0,2]],
                  cell=[6,6,6], pbc=True)
    parent = tmp_path / 'parent.vasp'; write(parent, atoms, format='vasp')
    model = tmp_path / 'model'; model.write_bytes(b'model')
    def relax(job):
        final = Path(job['output_directory']) / 'initial_relaxed.vasp'
        final.parent.mkdir()
        write(final, read(parent), format='vasp')
        return {'status':'completed','optimizer_converged':True,'structure_path':str(final),
                'structure_checksum':sha(final),'extrapolation_monitor':{'extrapolation_failure':False}}
    out = tmp_path / 'result'
    with pytest.raises(ValueError, match='parent_first_relaxation_unverified'):
        run_parent_first_sampling([{'record_id':'r','path':str(parent),'sha256':sha(parent)}], [], out,
            model_path=model, model_sha256=sha(model), feature_model_path='unused', target=1,
            relax_fn=relax, encoder_factory=lambda _: None, extract_fn=lambda *args: None,
            sample_fn=lambda *args, **kwargs: None)
    assert not out.exists()
    assert not list(tmp_path.glob('.parent-first-*'))


def test_resume_after_direct_failure_does_not_repeat_completed_relaxation(tmp_path):
    atoms = Atoms('NaCoNiO2', positions=[[0,0,0],[2,0,0],[0,2,0],[2,2,0],[0,0,2]],
                  cell=[6,6,6], pbc=True)
    parent = tmp_path/'parent.vasp'; write(parent, atoms, format='vasp')
    model = tmp_path/'model'; model.write_bytes(b'model')
    calls = []
    def relax(job):
        calls.append('relax')
        final = Path(job['output_directory'])/'initial_relaxed.vasp'; final.parent.mkdir()
        write(final, read(job['structure_path']), format='vasp')
        return {'status':'completed','optimizer_converged':True,'structure_path':str(final),
                'structure_checksum':sha(final), 'extrapolation_monitor':{'extrapolation_failure':False,
                'failures':[], 'final_feature_difference':0.1}}
    sources = []
    def extract(inputs, encoder, cache):
        sources[:] = inputs; _fake_features(inputs, cache)
    def failed(*args, **kwargs):
        raise RuntimeError('direct failed')
    def success(cache, output, target, reference_count):
        output.mkdir(); (output/'selected_indices.json').write_text(
            json.dumps([{'source':sources[-1], 'frame':0}]), encoding='utf8')
        return {'n_samples':1}
    args = ([{'record_id':'r','path':str(parent),'sha256':sha(parent)}], [], tmp_path/'out')
    kwargs = dict(model_path=model, model_sha256=sha(model), feature_model_path='unused', target=1,
                  relax_fn=relax, encoder_factory=lambda _:None, extract_fn=extract)
    with pytest.raises(RuntimeError, match='direct failed'):
        run_parent_first_sampling(*args, **kwargs, sample_fn=failed)
    assert not (tmp_path/'out').exists()
    result = run_parent_first_sampling(*args, **kwargs, sample_fn=success)
    assert result['selected_count'] == 1 and calls == ['relax']


def test_all_parents_relax_before_any_perturbation(tmp_path, monkeypatch):
    from phase_agent.science.mlip import layered_perturbations as sampler
    atoms = Atoms('NaCoNiO2', positions=[[0,0,0],[2,0,0],[0,2,0],[2,2,0],[0,0,2]],
                  cell=[6,6,6], pbc=True)
    first = tmp_path/'p0.vasp'; write(first, atoms, format='vasp')
    atoms.positions[0,2] += 0.1
    second = tmp_path/'p1.vasp'; write(second, atoms, format='vasp')
    model = tmp_path/'model'; model.write_bytes(b'model')
    events, sources = [], []
    original = sampler.perturb_layered_oxide_structure
    def perturb(*args, **kwargs):
        events.append('perturb'); return original(*args, **kwargs)
    monkeypatch.setattr(sampler, 'perturb_layered_oxide_structure', perturb)
    def relax(job):
        events.append('relax'); final = Path(job['output_directory'])/'initial_relaxed.vasp'; final.parent.mkdir()
        write(final, read(job['structure_path']), format='vasp')
        return {'status':'completed','optimizer_converged':True,'structure_path':str(final),
                'structure_checksum':sha(final), 'extrapolation_monitor':{'extrapolation_failure':False,
                'failures':[], 'final_feature_difference':0.1}}
    def extract(inputs, encoder, cache):
        events.append('extract'); sources[:] = inputs; _fake_features(inputs, cache)
    def sample(cache, output, target, reference_count):
        events.append('direct'); output.mkdir(); (output/'selected_indices.json').write_text(
            json.dumps([{'source':sources[-1], 'frame':0}]), encoding='utf8'); return {'n_samples':1}
    run_parent_first_sampling([{'record_id':'r0','path':str(first),'sha256':sha(first)},
        {'record_id':'r1','path':str(second),'sha256':sha(second)}], [], tmp_path/'out',
        model_path=model, model_sha256=sha(model), feature_model_path='unused', target=1,
        frames_per_parent=2, relax_fn=relax, encoder_factory=lambda _:None,
        extract_fn=extract, sample_fn=sample)
    assert events == ['relax','relax','perturb','perturb','extract','direct']


def test_cli_resolves_bundle_inputs_and_binds_manifest(tmp_path, monkeypatch):
    import phase_agent.science.mlip.parent_first_sampling as worker
    root=tmp_path/'input'; root.mkdir()
    parent=root/'p.vasp'; parent.write_text('parent',encoding='utf8')
    reference=root/'r.vasp'; reference.write_text('reference',encoding='utf8')
    manifest=root/'input_manifest.json'
    data={'schema':'parent-first-hpc-input-v1','scope_id':'scope','round_evidence_digest':'digest',
          'baseline_hull_version':'hull','parents':[{'path':'p.vasp','sha256':sha(parent)}],
          'references':[{'path':'r.vasp','sha256':sha(reference)}], 'model_path':'/model',
          'model_sha256':'a'*64,'feature_model_path':'/feature','feature_model_sha256':'b'*64,
          'target':100,'frames_per_parent':36,'seed':42,'min_distance_A':1.0,'volume_ratio':[0.75,1.25]}
    manifest.write_text(json.dumps(data),encoding='utf8')
    seen={}
    def fake(parents,references,output,**kwargs):
        seen.update(parents=parents,references=references,kwargs=kwargs)
        return {'status':'completed'}
    monkeypatch.setattr(worker,'run_parent_first_sampling',fake)
    worker.main(['--input',str(manifest),'--output',str(tmp_path/'results'/'selected'),
                 '--checkpoint-dir',str(tmp_path/'input'/'checkpoints')])
    assert seen['parents'][0]['path']==str(parent.resolve())
    assert seen['kwargs']['binding']['input_manifest_sha256']==sha(manifest)
    with pytest.raises(ValueError,match='checkpoint_inside_results'):
        worker.main(['--input',str(manifest),'--output',str(tmp_path/'results'/'selected'),
                     '--checkpoint-dir',str(tmp_path/'results'/'checkpoints')])


def test_real_direct_pipeline_with_synthetic_feature_encoder(tmp_path):
    import numpy as np
    atoms=Atoms('NaCoNiO2', positions=[[0,0,0],[2,0,0],[0,2,0],[2,2,0],[0,0,2]], cell=[6,6,6], pbc=True)
    parent=tmp_path/'p.vasp';write(parent,atoms,format='vasp')
    model=tmp_path/'model';model.write_bytes(b'model')
    def relax(job):
        final=Path(job['output_directory'])/'initial_relaxed.vasp';final.parent.mkdir()
        write(final,read(job['structure_path']),format='vasp')
        return {'status':'completed','optimizer_converged':True,'structure_path':str(final),'structure_checksum':sha(final),
                'extrapolation_monitor':{'extrapolation_failure':False,'failures':[], 'final_feature_difference':0.1}}
    class Encoder:
        metadata={'type':'synthetic','model_sha256':'b'*64}
        def __call__(self, structure):
            return np.concatenate([structure.positions.reshape(-1), structure.cell.array.reshape(-1)])
    result=run_parent_first_sampling([{'record_id':'r','path':str(parent),'sha256':sha(parent)}], [], tmp_path/'out',
        model_path=model,model_sha256=sha(model),feature_model_path='unused',feature_model_sha256='b'*64,
        target=2,frames_per_parent=5,relax_fn=relax,encoder_factory=lambda _:Encoder())
    assert result['status']=='completed' and result['selected_count']==2


def _fake_features(inputs, cache):
    import h5py
    import numpy as np
    from ase.io import read
    indices = [(source, frame) for source, path in enumerate(inputs)
               for frame, _ in enumerate(read(path, index=':'))]
    with h5py.File(cache, 'x') as h:
        h.create_dataset('features', data=np.zeros((len(indices), 2), dtype='f4'), maxshape=(None, 2))
        h.create_dataset('indices', data=np.array(indices, dtype='i8'))



@pytest.mark.parametrize("bad", [1.01, float("nan"), None])
def test_perturbation_feature_filter_applies_before_direct(tmp_path, bad):
    import h5py
    import numpy as np
    atoms = Atoms('NaCoNiO2', positions=[[0,0,0],[2,0,0],[0,2,0],[2,2,0],[0,0,2]], cell=[6,6,6], pbc=True)
    parent = tmp_path/'parent.vasp'; write(parent, atoms, format='vasp')
    model = tmp_path/'model'; model.write_bytes(b'model')
    def relax(job):
        final=Path(job['output_directory'])/'initial_relaxed.vasp'; final.parent.mkdir()
        write(final,read(parent),format='vasp')
        return {'status':'completed','optimizer_converged':True,'structure_path':str(final),
                'structure_checksum':sha(final),'extrapolation_monitor':{'extrapolation_failure':False,
                'failures':[], 'final_feature_difference':0.1}}
    sources=[]
    def extract(inputs, encoder, cache):
        sources.extend(inputs)
        with h5py.File(cache,'x') as h:
            h.create_dataset('features',data=np.array([[0.0],[1.0]] + ([] if bad is None else [[bad]]),dtype='f4'),maxshape=(None,1))
            h.create_dataset('indices',data=np.array([[0,0],[1,0]] + ([] if bad is None else [[1,1]]),dtype='i8'))
    def sample(cache, output, target, reference_count):
        with h5py.File(cache) as h:
            assert h['indices'][:].tolist()==[[1,0]]
        output.mkdir(); (output/'selected_indices.json').write_text(json.dumps([{'source':sources[1],'frame':0}]))
        return {'n_samples':1}
    args=([{'record_id':'r','path':str(parent),'sha256':sha(parent)}],[],tmp_path/'out')
    kw=dict(model_path=model,model_sha256=sha(model),feature_model_path='unused',frames_per_parent=2,
            relax_fn=relax,encoder_factory=lambda _:None,extract_fn=extract,sample_fn=sample)
    run_parent_first_sampling(*args,target=1,**kw)
    result=json.loads((tmp_path/'out'/'result.json').read_text())
    assert {k:v for k,v in result['perturbation_feature_filter'].items() if k != 'excluded'}=={'threshold':1.0,'accepted':1,'rejected':1}
    assert result['perturbation_feature_filter']['excluded'][0]['reason']==('feature_difference_missing' if bad is None else 'feature_difference_invalid' if bad != bad else 'feature_difference_above_threshold')
    assert result['selected'][0]['perturbation_feature_difference']==1.0
    sources.clear()
    with pytest.raises(ValueError,match='insufficient_candidates_after_feature_filter'):
        run_parent_first_sampling(args[0],[],tmp_path/'out2',target=2,**kw)


def test_skips_unconverged_parent_and_uses_1000_relax_steps(tmp_path):
    from ase.build import bulk

    p1 = tmp_path / 'p1.vasp'
    p2 = tmp_path / 'p2.vasp'
    model = tmp_path / 'm.model'
    write(p1, bulk('Cu', 'fcc', a=3.6).repeat((2, 2, 2)), format='vasp')
    write(p2, bulk('Cu', 'fcc', a=3.62).repeat((2, 2, 2)), format='vasp')
    model.write_bytes(b'm')
    steps_seen = []

    def relax(job):
        steps_seen.append(job['parameters']['relax_steps'])
        final = Path(job['output_directory']) / 'initial_relaxed.vasp'
        final.parent.mkdir()
        write(final, read(job['structure_path']), format='vasp')
        converged = Path(job['structure_path']).name == 'p2.vasp'
        return {
            'status': 'completed',
            'optimizer_converged': converged,
            'structure_path': str(final),
            'structure_checksum': sha(final),
            'extrapolation_monitor': {
                'extrapolation_failure': False,
                'failures': [],
                'final_feature_difference': 0.2,
            },
        }

    sources = []

    def extract(inputs, encoder, cache):
        sources[:] = inputs
        _fake_features(inputs, cache)

    def sample(cache, output, target, reference_count):
        output.mkdir()
        (output / 'selected_indices.json').write_text(
            json.dumps([{'source': sources[-1], 'frame': 0}])
        )
        return {'n_samples': 1}

    out = tmp_path / 'out_skip'
    res = run_parent_first_sampling(
        [
            {'record_id': 'r1', 'path': str(p1), 'sha256': sha(p1)},
            {'record_id': 'r2', 'path': str(p2), 'sha256': sha(p2)},
        ],
        [],
        out,
        model_path=model,
        model_sha256=sha(model),
        feature_model_path='unused',
        target=1,
        frames_per_parent=2,
        relax_fn=relax,
        encoder_factory=lambda _: None,
        extract_fn=extract,
        sample_fn=sample,
    )
    assert res['status'] == 'completed'
    assert steps_seen == [1000, 1000]
    saved = json.loads((out / 'result.json').read_text())
    assert saved['unconverged_parents'] == [
        {'record_id': 'r1', 'reason': 'optimizer_not_converged', 'final_feature_difference': 0.2}
    ]
    pca_coords = saved['direct_report']['pca_coords']
    assert pca_coords['n_frames'] == 2
    assert pca_coords['reference_count'] == 0
    assert len(pca_coords['pc1']) == 2
    assert len(pca_coords['pc2']) == 2
    assert len(pca_coords['explained_variance_ratio']) == 2
    assert pca_coords['selected_rows'] == [0]


def test_extract_pca_coords_from_cache_handles_feature_row_and_fallback(tmp_path):
    import h5py
    import numpy as np
    from phase_agent.science.mlip.parent_first_sampling import extract_pca_coords_from_cache

    cache = tmp_path / 'features.h5'
    src_a = str((tmp_path / 'a.vasp').resolve())
    src_b = str((tmp_path / 'b.vasp').resolve())
    with h5py.File(cache, 'w') as h:
        h.create_dataset(
            'features',
            data=np.array([[0.0, 0.0, 1.0], [1.0, 0.5, 0.0], [2.0, 1.0, -1.0], [3.0, 1.5, -2.0]]),
        )
        h.create_dataset('indices', data=np.array([[0, 0], [1, 0], [1, 1], [1, 2]]))
        h.attrs['sources'] = json.dumps([src_a, src_b])

    direct_coords = extract_pca_coords_from_cache(
        cache, [{'source': src_b, 'frame': 1, 'feature_row': 2}], reference_count=1
    )
    assert direct_coords is not None
    assert direct_coords['n_frames'] == 4
    assert direct_coords['reference_count'] == 1
    assert direct_coords['selected_rows'] == [2]
    assert len(direct_coords['pc1']) == 4 and len(direct_coords['pc2']) == 4

    fallback_coords = extract_pca_coords_from_cache(
        cache, [{'source': src_b, 'frame': 2}], reference_count=1
    )
    assert fallback_coords is not None
    assert fallback_coords['selected_rows'] == [3]

    assert extract_pca_coords_from_cache(tmp_path / 'missing.h5', []) is None


@pytest.mark.parametrize('use_default', [False, True])
def test_kmeans_pp_can_sample_relaxed_parents_and_perturbations_together(tmp_path, use_default):
    import numpy as np
    from ase.build import bulk

    p1 = tmp_path / 'p1.vasp'
    model = tmp_path / 'm.model'
    write(p1, bulk('Cu', 'fcc', a=3.6).repeat((2, 2, 2)), format='vasp')
    model.write_bytes(b'm')

    def relax(job):
        final = Path(job['output_directory']) / 'initial_relaxed.vasp'
        final.parent.mkdir()
        write(final, read(job['structure_path']), format='vasp')
        return {
            'status': 'completed',
            'optimizer_converged': True,
            'structure_path': str(final),
            'structure_checksum': sha(final),
            'extrapolation_monitor': {
                'extrapolation_failure': False,
                'failures': [],
                'final_feature_difference': 0.2,
            },
        }

    def extract(atoms_list, *, model_path=None):
        return np.array([[float(i) * 0.1, float(i) * 0.05, 1.0] for i in range(len(atoms_list))])

    def sample(cand_feats, cand_weights, *, reference_features=None, n_select=1, seed=42):
        assert len(cand_feats) == 3  # 1 relaxed parent + 2 perturbations
        return [0, 2]  # pick relaxed parent (row 0) and 2nd perturbation (row 2)

    out = tmp_path / 'out_joint'
    res = run_parent_first_sampling(
        [{'record_id': 'r1', 'path': str(p1), 'sha256': sha(p1)}],
        [],
        out,
        model_path=model,
        model_sha256=sha(model),
        target=2,
        frames_per_parent=2,
        sampling_method='kmeans_pp',
        include_relaxed_parents=True,
        relax_fn=relax,
        extract_fn=extract,
        sample_fn=None if use_default else sample,
    )
    assert res['status'] == 'completed'
    saved = json.loads((out / 'result.json').read_text())
    if use_default:
        assert saved['direct_report']['method'] == 'weighted_kmeans_pp_fps'
        assert saved['direct_report']['fps'] is True
    assert saved['candidate_count'] == 3
    assert saved['parent_relaxations'][0]['n_relaxation_frames'] == 1
    assert saved['parent_relaxations'][0]['n_perturbations'] == 2
    assert saved['selected'][0]['candidate_kind'] == 'relaxed_parent'
    assert saved['selected'][0]['perturbation_feature_difference'] == 0.0
    assert saved['direct_report']['pca_coords']['n_frames'] == 3
    assert saved['direct_report']['pca_coords']['selected_rows'] == [0, 2]


def test_joey_direct_omits_reference_cluster_and_checks_source_digest(tmp_path):
    from phase_agent.science.mlip.direct_sampling import extract, run

    source = tmp_path / 'frames.extxyz'
    frames = [Atoms('Na', positions=[[value, 0, 0]]) for value in (0, 0, 10, 20)]
    write(source, frames)
    cache = tmp_path / 'features.h5'
    extract([source], lambda atoms: [atoms.positions[0, 0]], cache)
    output = tmp_path / 'out'
    report = run(cache, output, 3, reference_count=1)
    selection = json.loads((output / 'selected_indices.json').read_text(encoding='utf8'))
    assert report['n_samples'] == 2
    assert {row['frame'] for row in selection} == {2, 3}
    assert {row['feature_row'] for row in selection} == {2, 3}

    write(source, frames[:-1])
    with pytest.raises(ValueError, match='DIRECT source trajectory changed'):
        run(cache, tmp_path / 'changed', 3, reference_count=1)
