"""CPU checks against the independent NumPy reference and analytic limits."""
import importlib.util
import io
import sys
import unittest
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from matrix_trajectory_v228 import MatrixOptimizer, RULES
from matrix_trajectory_v228.history import Bank, two_windows, observe, candidates, select
from matrix_trajectory_v228.solver import Problem, propose, dot, A0

torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location("numeric_reference", root/"output/research/v228/reference.py")
ref = None
if Path(spec.origin).exists():
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref
    spec.loader.exec_module(ref)


def record(x, radius, z=0., born=0):
    u, s, vt = torch.linalg.svd(x, full_matrices=False)
    r = min(2, len(s))
    return dict(L=u[:, :r]*s[:r], V=vt.T[:, :r], B=radius, z=z, born=born, weight=1.)


def normalized(x):
    return x/x.norm()


class Numeric(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(228)

    def test_window_kink_and_tie(self):
        x = torch.diag(torch.tensor([1., 0.], dtype=torch.double))
        h, low, up = two_windows(x, x.flip((0, 1)))
        self.assertAlmostEqual(low, .5)
        self.assertAlmostEqual(up, .5)
        torch.testing.assert_close(h.square(), torch.full_like(h, .5))
        a = record(x, 1.)
        self.assertIs(select([a, dict(a, born=1)])[0], a)

    def test_exact_and_blocked(self):
        x = torch.eye(2, dtype=torch.double)
        g = torch.diag(x.new_tensor([.8, .6]))
        a = torch.diag(x[0])
        drivers = torch.stack((g, a, x/x.norm()))
        bank = Bank(drivers.shape, "cpu", [
            [record(a, .4), record(g, 1.)], [record(a, 1., 1.)], []])
        problem = Problem(drivers, bank, 1., .95)
        sol, _ = problem.solve(rel=0., absolute=1e-12, limit=100)
        torch.testing.assert_close(sol[0].diag(), x.new_tensor([.4, .44097031811]), atol=2e-6, rtol=0)
        torch.testing.assert_close(sol[1], torch.zeros_like(a))
        torch.testing.assert_close(sol[2], drivers[2]*A0)

    def test_cancellation_at_origin_face(self):
        g = torch.randn(36,2,5,dtype=torch.double)
        g /= torch.linalg.vector_norm(g,dim=(1,2),keepdim=True)
        bank = Bank(g.shape, "cpu", [[record(a,.1,.1)] for a in g])
        w = torch.randn_like(g).float()
        new,_,_,z,_,line = propose(w,-g,bank,1.,"Full")
        self.assertTrue(torch.equal(w,new))
        self.assertTrue(torch.equal(z,bank.z))
        self.assertTrue(bool(line["blocked"].all()))
        # Positive slack, even if very small, does not describe an origin face.
        bank.z -= 1e-14
        self.assertFalse(bool(Problem(g,bank,1.,.95).zero_face.any()))
        free = Bank(g.shape, "cpu", [[] for _ in g])
        with self.assertRaisesRegex(ArithmeticError, "no valid rounded write"):
            propose(torch.full_like(w,1e20),-g,free,1.,"Full")

    def test_active_floor(self):
        g = torch.diag(normalized(torch.tensor([.574,.434,.525,.453], dtype=torch.double)))[None]
        a = g.new_tensor([[-.17337409,.98485604,0,0],[-.24159918,0,.97037613,0],
                          [-.16868628,0,0,.98566979]])
        radii = [.07834512,.109175,.07622677]
        bank = Bank(g.shape, "cpu", [[record(torch.diag(normalized(t)), r) for t,r in zip(a,radii)]])
        p = Problem(g, bank, 1., .95)
        x, _ = p.solve(rel=0., absolute=1e-11, limit=200)
        self.assertAlmostEqual(float(dot(g,x)), .50849347504, places=7)
        self.assertGreater(float(p.evaluate(x)[-1]), 0)
        x0, _ = Problem(g, bank, 1., 0.).solve(rel=0., absolute=1e-11, limit=200)
        self.assertLess(float(dot(g,x0)), float(p.floor)-.001)

    @unittest.skipIf(ref is None, "independent local design reference unavailable")
    def test_random_boxes(self):
        # 2 x 5 lets the factors represent arbitrary dense test rows exactly.
        g = torch.randn(80,2,5,dtype=torch.double)
        records = []
        for i in range(len(g)):
            atoms, row = [], []
            for j in range(i%5):
                a = normalized(torch.randn_like(g[i]))
                if j == 1 and i%2 == 0:
                    b = normalized(a-(a*atoms[0]).sum()*atoms[0])
                    a = .995*atoms[0] + (1-.995**2)**.5*b
                atoms.append(a)
                r = float(.04 + .24*torch.rand(()))
                row.append(record(a, r, r*float(1.98*torch.rand(())-.99)))
            if row and i%7 == 0:
                g[i] = atoms[0]
            g[i] = normalized(g[i])
            records.append(select(row))
        bank = Bank(g.shape, "cpu", records)
        p = Problem(g,bank,1.,.95)
        x, _ = p.solve()
        f, bound, ok, d, h, _, _, _ = p.evaluate(x)
        self.assertTrue(bool(ok.all()))
        torch.testing.assert_close(bound, -dot(h,d)-.5*dot(d,d), atol=1e-9, rtol=1e-7)
        for i,row in enumerate(records):
            a = [r["L"] @ r["V"].T for r in row]
            A = torch.stack(a).flatten(1) if row else g.new_empty(0,g[0].numel())
            n = len(row)
            expected, info = ref.solve(g[i].numpy(), A.numpy(), p.lo[i,:n].numpy(),
                                       p.hi[i,:n].numpy(), rel=0., absolute=1e-9, limit=500)
            diff = float(f[i]) - info["objective"]
            self.assertGreaterEqual(diff, -1.1e-9)
            self.assertLessEqual(diff, float(bound[i])+1e-9)
            self.assertLessEqual(float((x[i]-torch.from_numpy(expected)).norm()),
                                 (2*float(bound[i]))**.5 + (2e-9)**.5)


def tensors():
    return [torch.nn.Parameter(.03 * torch.randn(*shape))
            for shape in ((8, 6), (8,), (8, 6), (5, 2, 3, 3), (2, 5))]


def direction(p, index):
    d = torch.zeros_like(p)
    d.flatten()[index % p.numel()] = 1.
    return d


def drive(params, step, stage, noise=.025):
    for p in params:
        p.grad = direction(p, stage) + noise*torch.randn_like(p)
        if stage:
            p.grad += .6*direction(p, stage-1)
        if step % 7 == 0:
            p.grad.neg_()


class TrainingInterface(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(901)

    def test_multiple_tasks_and_actual_displacement(self):
        params = tensors()
        opt = MatrixOptimizer(params, steps_per_task=40)
        clips, observed = 0, 0
        probes = []
        for stage in range(6):
            before = [g.batch(g.params).detach().clone().double() for g in opt.groups]
            initial = [g.bank.z.clone() for g in opt.groups]
            for i in range(40):
                drive(params, i, stage)
                opt.param_groups[0]["lr"] = .1 if i else .04
                rng = torch.random.get_rng_state()
                opt.step()
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                if not i:
                    probes.extend(opt.groups[0].observer["left"].unbind())
                self.assertTrue(bool(opt.last["certified"].all()))
                self.assertTrue(bool((opt.last["bound"] <= opt.last["tolerance"]).all()))
                clips += int(opt.last["clipped_ray"].sum())
                for g in opt.groups:
                    self.assertTrue(bool((g.bank.z.abs() <= g.bank.radius).all()))
            for g,z0,start in zip(opt.groups, initial, before):
                displacement = g.batch(g.params).detach().double()-start
                torch.testing.assert_close(g.bank.z, z0+g.bank.obs(displacement), atol=1e-11, rtol=1e-11)
            report = opt.finish_task()
            self.assertEqual(report["steps"], 40)
            self.assertEqual(report["blocks"], 4)
            for part in report["parts"]:
                self.assertLessEqual(len(part["kept"]), 4)
                self.assertEqual(part["mean"]["certified"], 1)
                observed += part["registered"]
        self.assertEqual(len(probes), len(torch.unique(torch.stack(probes), dim=0)))
        self.assertGreater(clips, 0)
        self.assertGreater(observed, 16)
        self.assertTrue(any(g.bank.k == 4 for g in opt.groups))

    def test_free_match_and_controls(self):
        initial = torch.randn(4, 6)*.02
        params = {k: torch.nn.Parameter(initial.clone()) for k in RULES}
        opts = {k: MatrixOptimizer([p], steps_per_task=30, rule=k) for k,p in params.items()}
        for stage in range(2):
            for i in range(30):
                drive([params["Full"]], i, stage)
                for name, opt in opts.items():
                    params[name].grad = params["Full"].grad.clone()
                    lengths = opts["Full"].last["length"] if name=="Match" and stage else None
                    opt.step(lengths=lengths)
                if stage == 0:
                    for name in ("Free","Match","Path"):
                        self.assertTrue(torch.equal(params["Full"],params[name]))
                self.assertLessEqual(float(opts["Match"].last["length_error"].max()), 1e-4)
            for name, opt in opts.items():
                readout = opt.finish_task()
                if name in ("Match","Free"):
                    self.assertEqual(readout["history_bytes"], 0)
        with self.assertRaises(ValueError):
            opts["Full"].step(lengths=torch.ones(1))

    def test_checkpoint_and_task_clock(self):
        params = tensors()[:2]
        opt = MatrixOptimizer(params, steps_per_task=30)
        for i in range(30):
            drive(params,i,0)
            opt.step()
        with self.assertRaises(RuntimeError):
            opt.step()
        opt.finish_task(next_steps=40)
        self.assertEqual(opt.groups[0].bank.k, 1)
        for i in range(40):
            if i in (0, 2, 18, 36, 38):
                new = [torch.nn.Parameter(p.detach().clone()) for p in params]
                snap = io.BytesIO()
                torch.save(opt.state_dict(), snap)
                snap.seek(0)
                restored = MatrixOptimizer(new, steps_per_task=10)
                restored.load_state_dict(torch.load(snap, map_location="cpu", weights_only=True))
            drive(params,i,1)
            for p, q in zip(params,new):
                q.grad = p.grad.clone()
            opt.step()
            restored.step()
            for p,q in zip(params,new):
                self.assertTrue(torch.equal(p,q))
            torch.testing.assert_close(restored.groups[0].bank.z, opt.groups[0].bank.z,
                                       rtol=0, atol=0)
        self.assertEqual(restored.finish_task(), opt.finish_task())

    def test_atomic_rejection_and_zero(self):
        params = tensors()
        opt = MatrixOptimizer(params, steps_per_task=30)
        with self.assertRaises(RuntimeError):
            opt.finish_task()
        for i in range(30):
            drive(params,i,0)
            opt.step()
        opt.finish_task()
        drive(params,0,1)
        opt.step()
        old = [p.detach().clone() for p in params]
        z = opt.groups[0].bank.z.clone()
        obs = opt.groups[0].observer["yl"].clone()
        params[-1].grad.fill_(float("nan"))
        with self.assertRaises(ArithmeticError):
            opt.step()
        self.assertEqual(opt.calls,1)
        self.assertTrue(torch.equal(z,opt.groups[0].bank.z))
        self.assertTrue(torch.equal(obs,opt.groups[0].observer["yl"]))
        self.assertTrue(all(torch.equal(p,t) for p,t in zip(params,old)))
        opt.zero_grad(set_to_none=True)
        params[-1].grad = torch.zeros_like(params[-1])
        opt.step()
        drive(params,1,1)
        opt.param_groups[0]["lr"] = 0.
        opt.step()
        self.assertTrue(all(torch.equal(p,t) for p,t in zip(params,old)))
        self.assertEqual(opt.calls,3)

    def test_real_backward_conv_vector_and_scalar(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(3,4,3), torch.nn.BatchNorm2d(4),
                                    torch.nn.Flatten(), torch.nn.Linear(4*4*4, 7))
        gain = torch.nn.Parameter(torch.tensor(1.))
        opt = MatrixOptimizer([*model.parameters(), gain], steps_per_task=2)
        for i in range(2):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(gain*model(torch.randn(3,3,6,6)), torch.arange(3)).backward()
            initial_gain = gain.detach().clone()
            w, bias = model[0].weight.detach().clone(), model[0].bias.detach().clone()
            opt.step()
            self.assertFalse(torch.equal(model[0].weight, w))
            torch.testing.assert_close(model[0].bias, bias-.1*A0*model[0].bias.grad)
            torch.testing.assert_close(gain, initial_gain-.1*A0*gain.grad)
        self.assertEqual(opt.finish_task()["history_bytes"], 0)



class ExistingTrainer(unittest.TestCase):
    def test_shared_head_boundaries_and_traces(self):
        import json
        import os
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from class_ten_radius_v224.driver import build
        from matrix_trajectory_v228.trial import operator

        # Exercise the actual trainer entry and its 22-block invariant with
        # small parameter-only models. No dataset setup or replay callback.
        with patch.dict(os.environ, {"BASE": str(root/"pacs_gate_v16")}), tempfile.TemporaryDirectory() as tmp:
            for ref in (220, 221):
                _, base, _, _ = build(ref)
                wrapper = operator(base, directory=tmp)
                job = [1 if ref==220 else 3, 3, 0, 31, 1]
                plan = dict(reference=ref, epochs=2, rate=.1)
                for rule in ("Full", "Match"):
                    torch.manual_seed(97)
                    model = torch.nn.Sequential(*[torch.nn.Linear(6,6) for _ in range(22)])
                    state = SimpleNamespace(job=job, rule=rule, plan=plan, batches=15, bank=None)
                    for stage in range(2):
                        opt = wrapper(model, None, state, stage, state.bank)
                        for i in range(30):
                            opt.param_groups[0]["lr"] = .05 if i < 15 else .1
                            drive(model.parameters(), i, stage)
                            opt.step()
                        report = opt.finish()
                        json.dumps(report, allow_nan=False)
                        self.assertEqual(report["selected_step"],30)
                        self.assertEqual(report["checks"]["blocks"],22)
                        self.assertEqual(state.trajectory["trajectory"]["stage"],stage+1)
                        self.assertEqual(report["external_scalar_control"], rule=="Match" and stage>0)
                        if rule == "Full":
                            self.assertGreater(report["optimizer_history"],0)
                        else:
                            self.assertEqual(report["optimizer_history"],0)
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_full_size_synthetic_backward(self):
        from torchvision.models import resnet18
        torch.manual_seed(45)
        model = resnet18(weights=None)
        model.conv1 = torch.nn.Conv2d(3, 64, 3, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()
        model.fc = torch.nn.Sequential(torch.nn.Linear(512,128), torch.nn.Linear(128,100))
        opt = MatrixOptimizer(model.parameters(), steps_per_task=1800)
        loss = torch.nn.functional.cross_entropy(model(torch.randn(2,3,32,32)), torch.tensor([3,71]))
        loss.backward()
        opt.param_groups[0]["lr"] = .02
        opt.step()
        self.assertEqual(opt.blocks,22)
        self.assertEqual(int(opt.last["certified"].sum()),22)
        self.assertTrue(bool((opt.last["work"] >= opt.last["floor"]).all()))


class HistoricalDirection(unittest.TestCase):
    @unittest.skipIf(ref is None, "independent local design reference unavailable")
    def test_identical_stream_and_sketch(self):
        # Match probes explicitly. Torch and NumPy use different RNGs.
        torch.manual_seed(177)
        b, m, n, steps = 2, 7, 13, 107
        seeds = [4, 9]
        state = {}
        reference = [ref.Observer((m, n), steps, seed) for seed in seeds]
        for j, obs in enumerate(reference):
            rng = torch.Generator().manual_seed(seeds[j])
            obs.O = [torch.randn(d,4,dtype=torch.double,generator=rng).numpy() for d in (m,n)]
        for i in range(steps):
            g = torch.randn(b,m,n,dtype=torch.double)*.05
            g[:,0,0] += (-1)**(i//3)
            if i >= steps-steps//10:
                g[1] = 0.
                g[1,1,1] = 1.
            g /= torch.linalg.vector_norm(g,dim=(1,2),keepdim=True)
            delta = .0007 * g + .00001 * torch.randn_like(g)
            state = observe(state,g,delta,i,steps,seeds,"Full")
            for j, obs in enumerate(reference):
                obs.add(g[j].numpy(),delta[j].numpy())
        items = candidates(state,(b,m,n),steps,0,"Full")
        self.assertEqual([x is not None for x,_ in items], [True, False])
        for (item, detail),obs in zip(items,reference):
            other = obs.finish(0)
            for name in ("log_e","confidence"):
                self.assertAlmostEqual(detail[name],obs.detail[name],places=8)
            for x,y in zip(detail["energy"],obs.detail["energy"]):
                self.assertAlmostEqual(x,y,places=8)
            self.assertEqual(item is None,other is None)
            if item:
                actual = item["L"] @ item["V"].T
                alignment = float((actual * torch.from_numpy(other.dense())).sum())
                self.assertAlmostEqual(abs(alignment), 1., places=8)
                self.assertAlmostEqual(item["B"],other.B,places=8)

    def test_spike_and_empty_basis(self):
        # A single late pulse raises the third-window mean above 1/mn, but
        # cannot pass the multiplicative test. The other row is rank-zero.
        state = {}
        for i in range(90):
            g = torch.zeros(2,5,9,dtype=torch.double)
            g[0,0 if i<81 or i==89 else 1,0] = 1.
            state = observe(state,g,.002*g,i,90,[19,20],"Full")
        full = candidates(state,g.shape,90,0,"Full")
        ablate = candidates(state,g.shape,90,0,"NoTest")
        self.assertEqual([item for item,_ in full],[None,None])
        self.assertIsNotNone(ablate[0][0])
        self.assertFalse(full[0][1]["tail_pass"])
        self.assertIsNone(ablate[1][0])

    @unittest.skipIf(ref is None, "independent local design reference unavailable")
    def test_packed_rounding_against_reference(self):
        torch.manual_seed(912)
        w = torch.randn(4,6,8)*.05
        seed = torch.zeros(6,8,dtype=torch.double)
        seed[0,0] = 1.
        records = [[], [record(seed,.0003,.00029)], [], [record(seed,.0002,-.00019)]]
        bank = Bank(w.shape, "cpu",records)
        grads = torch.randn_like(w)
        grads[1,0,0] -= 8.
        grads[3,0,0] += 8.
        stored,_,_,z,_,metrics = propose(w,grads,bank,1.,"Full")
        self.assertTrue(bool(metrics["clipped_ray"].any()))
        for i,row in enumerate(records):
            history = [ref.Record(r["L"].numpy(), r["V"].numpy(),r["B"],1.,0,r["z"])
                       for r in row]
            new, meta = ref.step(w[i].numpy(),grads[i].numpy(),.0004*(6*8)**.5/A0,history)
            torch.testing.assert_close(stored[i],torch.from_numpy(new),rtol=0,atol=1e-8)
            self.assertAlmostEqual(float(metrics["bound"][i]), meta["actual_bound"], places=7)
            if history:
                self.assertAlmostEqual(float(z[i,0]),history[0].z,places=9)

if __name__ == "__main__":
    unittest.main(verbosity=2)
