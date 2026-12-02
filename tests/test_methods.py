"""Physical, data-layout and architecture checks for the compact workflow."""
import contextlib
import csv
import importlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import qutip as qt
import torch
from cvqem.physics import markov_operators, NMRCSystem
from cvqem.train import TrainingDataset, TimeGroupedBatchSampler, optimizer_and_scheduler, main as train_main
from cvqem.models.cnn import DAEM_UNet
from cvqem.models.transformer_adaln import TransformerAdaLN
from cvqem.datasets.test_markovian import trajectory as markov_trajectory
from cvqem.datasets.test_non_markovian import trajectory as nm_trajectory

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


class MethodTests(unittest.TestCase):
    def test_markov_operators(self):
        a, n, h, rates = markov_operators('squeezing')
        expected = -.25 * a.dag() ** 2 * a ** 2 + n + a.dag() ** 2 + a ** 2
        np.testing.assert_allclose(h.full(), expected.full(), atol=1e-12)
        np.testing.assert_allclose(rates, np.array([.3,.4,.5,.6,.7]) / 3)
        a, n, h, _ = markov_operators('kerr')
        np.testing.assert_allclose(h.full(), (1.2*a.dag()**2*a**2).full(), atol=1e-12)

    def test_rc_liouvillian_matches_qutip(self):
        system = NMRCSystem(system_cutoff=3, rc_l_cutoff=2, rc_d_cutoff=2)
        dims = [[3,2,2]] * 2
        for sign in [1,-1]:
            h = qt.Qobj(system.hamiltonian(sign,.3), dims=dims)
            collapse = [qt.Qobj(c,dims=dims) for c in system.c_ops]
            np.testing.assert_allclose(system.liouvillian(sign,.3).toarray(), qt.liouvillian(h,collapse).full(), atol=1e-12)
        np.testing.assert_allclose((system.hamiltonian(1,.3)-system.hamiltonian(-1,.3)).toarray(), (2*system.h_sys).toarray(), atol=1e-12)

    def test_single_state_trajectory_shapes(self):
        values, rates = markov_trajectory('squeezing',.2+.1j,np.array([0.,.01]),rates=[0.,.1])
        self.assertEqual(values.shape,(2,2,2304))
        np.testing.assert_array_equal(values[0,0],values[0,1])
        system = NMRCSystem(system_cutoff=3,rc_l_cutoff=2,rc_d_cutoff=2)
        values, rates = nm_trajectory(.2+.1j,np.array([0.,.01]),rates=[0.,.3],system=system)
        self.assertEqual(values.shape,(2,2,2304)); self.assertTrue(np.isfinite(values).all())

    def test_nm_pre_evolution_density_vectors(self):
        from cvqem.datasets.train_non_markovian import pre_evolution
        system = NMRCSystem(system_cutoff=3, rc_l_cutoff=2, rc_d_cutoff=2)
        with patch('cvqem.datasets.train_non_markovian.PRE_TIMES', np.array([0., .01])):
            vectors = pre_evolution(system, .2+.1j, trajectories=2, cores=1)
        self.assertEqual(len(vectors), 2)
        for vector in vectors:
            density = vector.reshape((12,12), order='F')
            self.assertAlmostEqual(float(np.trace(density).real), 1., places=9)

    def test_training_reference_normalization_and_time_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            values = np.random.default_rng(9).normal(size=(11,5,2304)).astype(np.float32)
            np.savez(Path(tmp)/'sample.npz',wigner_values=values,time_points=np.linspace(0,1,11),loss_rates=[.1,.2,.3,.4,.5])
            dataset = TrainingDataset(tmp)
            self.assertEqual(len(dataset),10)
            inputs,t,target = dataset[0]
            expected = (torch.from_numpy(values[0,0])-dataset.mean)/dataset.std
            torch.testing.assert_close(target.reshape(-1),expected)
            self.assertEqual(tuple(inputs.shape),(5,48,48))
            self.assertGreater(float(t),0)
            sampler = TimeGroupedBatchSampler(dataset.samples,2)
            self.assertEqual(sorted(i for group in sampler for i in group),list(range(10)))

    def test_two_main_text_models(self):
        models = [(TransformerAdaLN(),6538387),(DAEM_UNet(),7790273)]
        x = torch.zeros(1,5,48,48); t = torch.tensor([.2])
        for model,count in models:
            self.assertEqual(sum(p.numel() for p in model.parameters()),count)
            model.eval()
            with torch.inference_mode():
                output = model(x,t,None,torch.zeros_like(t)).output if isinstance(model,TransformerAdaLN) else model(x,t)
            self.assertEqual(tuple(output.shape),(1,1,48,48)); self.assertTrue(torch.isfinite(output).all())
        transformer = models[0][0]
        self.assertEqual(transformer.predict_ideal_state2(x[0],0,step_size=0).numel(),2304)

    def test_optimization_settings(self):
        for kind,decay,warmup,minimum in [('cnn',0,10,1e-6),('transformer',.01,20,1e-5)]:
            model = torch.nn.Linear(1,1)
            optimizer,scheduler = optimizer_and_scheduler(model,kind,1.5e-4)
            self.assertIsInstance(optimizer,torch.optim.AdamW if kind=='transformer' else torch.optim.Adam)
            self.assertAlmostEqual(optimizer.param_groups[0]['weight_decay'],decay)
            self.assertEqual(scheduler._milestones,[warmup])
            self.assertAlmostEqual(scheduler._schedulers[1].eta_min,minimum)

    def test_four_generation_interfaces_and_shared_training(self):
        cases = [('train_markovian',['--benchmark','squeezing']),('train_non_markovian',[]),('test_markovian',['--benchmark','squeezing']),('test_non_markovian',[])]
        for name,extra in cases:
            module = importlib.import_module('cvqem.datasets.'+name)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                module.main(['--output','generated/interface_check','--dry-run',*extra])
            config = json.loads(out.getvalue()); self.assertEqual(config['hamiltonian_scale'],1)
            if name.startswith('test_'):self.assertEqual(config['num_initial_states'],1)
        for bench in ['kerr','squeezing','non_markovian']:
            for kind in ['cnn','transformer']:
                with patch('cvqem.train.TrainingDataset') as dataset, contextlib.redirect_stdout(io.StringIO()) as out:
                    train_main(['--benchmark',bench,'--model',kind,'--root',str(ROOT),'--output','runs/interface_check','--dry-run'])
                dataset.assert_not_called(); self.assertEqual(json.loads(out.getvalue())['model'],kind)

    def test_markovian_initial_point_convention(self):
        from cvqem.evaluate import predict
        stack = np.ones((5,2304),dtype=np.float32)
        with patch('cvqem.evaluate.torch.from_numpy',side_effect=AssertionError('network path entered')):
            result = predict(None,'cnn_baseline',None,None,stack,0,'cpu',benchmark='kerr')
        np.testing.assert_array_equal(result,stack[0].reshape(48,48).astype(np.float64)/(100*np.pi/2))

    def test_evaluation_writes_the_shared_three_column_format(self):
        from cvqem import evaluate
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);data_dir=tmp/'test';data_dir.mkdir()
            values=np.ones((2,6,2304),dtype=np.float32);values[:,0]=0
            np.savez(data_dir/'evolution.npz',wigner_values=values,time_points=[0.,1.],loss_rates=[0,.1,.2,.3,.4,.5])
            output=tmp/'evaluated.csv'
            argv=['evaluate','--benchmark','squeezing','--root',str(ROOT),'--test-dir',str(data_dir),'--transformer-checkpoint','local_transformer.pth','--cnn-checkpoint','local_cnn.pth','--times','1','--output',str(output)]
            bundle=(torch.nn.Identity(),torch.tensor(0.),torch.tensor(1.))
            with patch.object(sys,'argv',argv),patch('cvqem.evaluate.checked_checkpoint',return_value=bundle),patch('cvqem.evaluate.predict',return_value=np.zeros((48,48))),contextlib.redirect_stdout(io.StringIO()):
                evaluate.main()
            with output.open() as f:
                reader=csv.DictReader(f);self.assertEqual(reader.fieldnames,['time','model','L1']);rows=list(reader)
            self.assertEqual([r['model'] for r in rows],['noisy','cnn','transformer_adaln'])
            self.assertAlmostEqual(float(rows[0]['L1']),1/(100*np.pi/2))
            self.assertEqual(float(rows[1]['L1']),0)

    def test_structure_and_reference_csvs(self):
        models = {p.name for p in (ROOT/'src/cvqem/models').glob('*.py') if p.name!='__init__.py'}
        self.assertEqual(models,{'cnn.py','transformer_adaln.py'})
        generators = {p.name for p in (ROOT/'src/cvqem/datasets').glob('*.py') if p.name!='__init__.py'}
        self.assertEqual(generators,{'train_markovian.py','train_non_markovian.py','test_markovian.py','test_non_markovian.py'})
        for bench in ['kerr','squeezing','non_markovian']:
            with (ROOT/'results/reference'/f'{bench}.csv').open() as f:
                reader=csv.DictReader(f)
                self.assertEqual(reader.fieldnames,['time','model','L1'])
                rows=list(reader)
            self.assertEqual(len(rows),63)
            self.assertEqual({r['model'] for r in rows},{'noisy','cnn','transformer_adaln'})
            self.assertTrue(all(float(r['L1'])>=0 for r in rows))
            self.assertEqual(len({round(float(r['time']),5) for r in rows}),21)
            from cvqem.plot import read_curves
            self.assertEqual(len(read_curves(ROOT/'results/reference'/f'{bench}.csv')),63)


if __name__=='__main__':
    unittest.main()
