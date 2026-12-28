"""Ordinary batching has one selection path for serial and caller-prepared inputs."""

import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import conds, controlnet, hooks, model_management, patcher_extension, samplers, utils
from dinkster_inference.hooks import create_transformer_options_from_hooks
from dinkster_inference.multigpu import MultiGPUThreadPool


@pytest.mark.parametrize("failure", [None, "evaluate", "later_prepare"])
def test_ordered_jobs_keep_consumed_plan_snapshots_until_round_drain(failure):
    from dinkster_inference.window_dispatch import ordered_device_jobs

    snapshots, drained = [], []

    class Pool:
        devices = (torch.device("cpu", 0), torch.device("cpu", 1))

        def __init__(self):
            self.results = {}

        def submit(self, device, function, *arguments):
            try:
                self.results[device] = (function(*arguments), None)
            except RuntimeError as error:
                self.results[device] = (None, error.with_traceback(None))

        def get_result(self, device):
            assert all(snapshot() is not None for snapshot in snapshots)
            drained.append(device)
            return self.results.pop(device)

    def prepare(device, index):
        if index == 2:
            assert all(snapshot() is None for snapshot in snapshots)
            raise RuntimeError("later preparation failed")
        tensor = torch.empty(1)
        snapshots.append(weakref.ref(tensor))
        plan = {"input": tensor}
        return index, plan, (tensor,)

    def evaluate(device, item):
        index, plan, _ = item
        plan.clear()
        del item, plan, _
        if failure == "evaluate" and index == 0:
            raise RuntimeError("evaluation failed")
        return index * 3

    # The pool drops argument references immediately, leaving round ownership
    # responsible for retaining snapshots after the evaluator clears its plan.
    pool = Pool()
    count = 3 if failure == "later_prepare" else 2
    if failure is None:
        assert list(ordered_device_jobs(pool, pool.devices, range(count), evaluate, prepare=prepare)) == [0, 3]
    else:
        with pytest.raises(RuntimeError) as retained:
            list(ordered_device_jobs(pool, pool.devices, range(count), evaluate, prepare=prepare))
        assert retained.value.__traceback__ is not None
    assert drained == list(pool.devices)
    assert all(snapshot() is None for snapshot in snapshots)


class Model:
    is_clip = False

    def __init__(self, free_memory=100):
        self.current_patcher = self
        self.free_memory = free_memory
        self.calls = []
        self.events = []

    def prepare_hook_patches_current_keyframe(self, timestep, group, options):
        self.events.append(('keyframe', group))

    def prepare_state(self, timestep, options):
        self.events.append(('state',))

    def get_free_memory(self, device):
        self.events.append(('fit', len(self.calls)))
        return self.free_memory

    def memory_required(self, shape, cond_shapes):
        return shape[0]

    def apply_hooks(self, hooks):
        self.events.append(('hooks', hooks))
        return create_transformer_options_from_hooks(self, hooks)

    def apply_model(self, x, timestep, **c):
        options = c['transformer_options']
        self.calls.append((x.shape[0], options['uuids'], options['cond_or_uncond']))
        self.events.append(('model',))
        value = c['value'].reshape(-1, 1, 1, 1)
        residual = c.get('control', {}).get('output', [0])[0]
        return x + value + options.get('offset', 0) + residual


def conditioning(value, uuid, **options):
    return {'model_conds': {'value': conds.CONDRegular(torch.tensor([value], dtype=torch.float32))},
            'uuid': uuid, **options}


def group(offset):
    result = hooks.HookGroup()
    result.add(hooks.TransformerOptionsHook({'offset': offset}))
    return result


@pytest.mark.parametrize('free_memory', [1.6, 100])
def test_prepared_regions_cfg_defaults_and_hooks_match_serial(free_memory):
    a, b = group(5), group(9)
    conditions = [
        [conditioning(2, 'positive-region', area=(3, 2, 0, 0), hooks=a),
         conditioning(7, 'positive-default', default=True, hooks=b)],
        [conditioning(-3, 'negative-region', area=(3, 2, 0, 2), hooks=a),
         conditioning(11, 'negative-default', default=True, hooks=b)], None]
    x, t = torch.arange(12.).reshape(1, 1, 3, 4), torch.tensor([0.5])
    wrapped = []

    def wrapper(apply, inputs):
        wrapped.append(tuple(inputs['cond_or_uncond']))
        return apply(inputs['input'], inputs['timestep'], **inputs['c']) + 100

    options = {'model_function_wrapper': wrapper}
    serial = Model(free_memory)
    expected = [x + torch.tensor([107., 107., 116., 116.]),
                x + torch.tensor([120., 120., 102., 102.]), torch.zeros_like(x)]
    direct = samplers.calc_cond_batch(serial, conditions, x, t, options)
    prepared_model = Model(free_memory)
    plan = samplers.prepare_cond_batch_inputs(prepared_model, conditions, x, t, options)
    assert not prepared_model.calls
    assert all(event[0] != 'hooks' for event in prepared_model.events)
    actual = samplers.calc_cond_batch_prepared(prepared_model, plan)
    for direct_output, prepared_output, want in zip(direct, actual, expected):
        torch.testing.assert_close(direct_output, want, rtol=0, atol=0)
        torch.testing.assert_close(prepared_output, want, rtol=0, atol=0)
    assert prepared_model.calls == serial.calls
    assert [event for event in prepared_model.events if event[0] in ('hooks', 'model')] == [
        event for event in serial.events if event[0] in ('hooks', 'model')]
    assert len(wrapped) == 2 * len(serial.calls)
    assert plan.batches is plan.x_in is plan.timestep is plan.model_options is None
    with pytest.raises(RuntimeError, match='already been consumed'):
        samplers.calc_cond_batch_prepared(prepared_model, plan)


@pytest.mark.parametrize('failure', ['prepare', 'submit'])
def test_window_dispatch_closes_undispatched_plan_with_retained_error(monkeypatch, failure):
    from dinkster_inference.window_dispatch import ordered_device_jobs

    tensor = torch.ones(1)
    batch = samplers.CondBatch(None, tensor, {}, tensor, [], {object(): {'effect': tensor}})
    plan = samplers.PreparedCondBatch(tensor, tensor, {}, 1, [batch])
    alias = plan.batches
    pool = MultiGPUThreadPool([torch.device('cpu:0'), torch.device('cpu:1')])

    def prepare(device, value):
        if value == 1:
            raise ValueError('later preparation failed')
        return {'prepared': (plan,)}

    def refuse(*args):
        raise ValueError('submission refused')

    if failure == 'submit':
        monkeypatch.setattr(pool, 'submit', refuse)
    try:
        with pytest.raises(ValueError) as retained_error:
            list(ordered_device_jobs(pool, pool.devices, range(2 if failure == 'prepare' else 1),
                                     lambda *args: pytest.fail('undispatched plan ran'), prepare=prepare))
        assert retained_error.traceback
        assert plan.batches is plan.x_in is plan.timestep is plan.model_options is None
        assert alias == []
    finally:
        pool.shutdown()


def test_serial_batches_remain_lazy_and_recheck_memory_after_each_forward():
    model = Model(1.6)
    original = model.apply_model
    free_memory = model.get_free_memory
    inputs = []

    def forward(*arguments, **named):
        inputs.append(weakref.ref(arguments[0]))
        model.free_memory = 100
        return original(*arguments, **named)

    def available(device):
        assert all(value() is None for value in inputs), 'previous batch inputs still occupy memory'
        return free_memory(device)

    model.apply_model = forward
    model.get_free_memory = available
    conditions = [[conditioning(value, value) for value in (1, 2, 4, 9)]]
    x = torch.zeros(1, 1, 2, 3)
    result = samplers.calc_cond_batch(model, conditions, x, torch.tensor([0.5]), {})
    assert [call[0] for call in model.calls] == [1, 3]
    assert [event for event in model.events if event[0] == 'fit'] == [('fit', 0), ('fit', 1)]
    torch.testing.assert_close(result[0], torch.full_like(x, 4), rtol=0, atol=0)


def test_input_changing_calc_wrappers_stay_serial_and_preplanning_refuses_them():
    model, options = Model(), {}
    calls = []

    def wrapper(executor, model, conditions, x, timestep, model_options):
        calls.append(True)
        changed = [[conditioning(8, 'replacement')]]
        return [output * 3 for output in executor(model, changed, x + 2, timestep, model_options)]

    patcher_extension.add_wrapper(patcher_extension.WrappersMP.CALC_COND_BATCH, wrapper, options, is_model_options=True)
    x, t = torch.ones(1, 1, 2, 3), torch.tensor([0.5])
    conditions = [[conditioning(1, 'original')]]
    with pytest.raises(ValueError, match='CALC_COND_BATCH wrappers require ordinary serial execution'):
        samplers.prepare_cond_batch_inputs(model, conditions, x, t, options)
    assert not calls and not model.events
    actual = samplers.calc_cond_batch(model, conditions, x, t, options)
    torch.testing.assert_close(actual[0], torch.full_like(x, 33), rtol=0, atol=0)
    assert calls == [True] and model.calls == [(1, ['replacement'], [0])]


@pytest.mark.parametrize('failure', [None, 'preparation', 'missing payload', 'forward', 'undispatched'])
def test_worker_uses_final_batch_control_inputs_and_releases_failed_plans(monkeypatch, failure):
    caller = threading.get_ident()
    encodes, effects, learned = [], [], []

    class VAE:
        def spacial_compression_encode(self):
            return 1

        def encode(self, pixels):
            assert threading.get_ident() == caller
            encodes.append(tuple(pixels.shape))
            if failure == 'preparation' and len(encodes) == 2:
                raise RuntimeError('encoding failed')
            return pixels.movedim(-1, 1) * 2

    class Residual(torch.nn.Module):
        dtype = torch.float32

        def forward(self, hint, **kwargs):
            assert threading.get_ident() != caller
            learned.append(tuple(hint.shape))
            if failure == 'forward':
                raise RuntimeError('control failed')
            return {'output': [hint * 3]}

    upscale = utils.common_upscale
    effect = controlnet.ControlBase.control_effect

    def resize(*arguments, **named):
        assert threading.get_ident() == caller
        return upscale(*arguments, **named)

    def effect_on_caller(self, x, options, chunks):
        assert threading.get_ident() == caller
        effects.append((tuple(x.shape), chunks, options['uuids'], options['cond_areas']))
        return effect(self, x, options, chunks)

    monkeypatch.setattr(utils, 'common_upscale', resize)
    monkeypatch.setattr(controlnet.ControlBase, 'control_effect', effect_on_caller)
    monkeypatch.setattr(model_management, 'loaded_models', lambda **kwargs: [])
    monkeypatch.setattr(model_management, 'load_models_gpu', lambda models: None)
    control = controlnet.ControlNet(compression_ratio=1)
    control.control_model = Residual()
    control.set_cond_hint(torch.ones(1, 1, 4, 4))
    mask = torch.arange(16.).reshape(1, 1, 4, 4) / 16
    control.set_effect_mask(mask)
    control.vae = VAE()
    control.pre_run(SimpleNamespace(model_sampling=SimpleNamespace(
        timestep=lambda t: t, calculate_input=lambda t, x: x)), lambda p: 1 - p)
    conditions = [[conditioning(2, 'region', area=(2, 2, 1, 2), control=control)],
                  [conditioning(5, 'full', control=control)],
                  [conditioning(9, 'second-full', control=control)]]
    for condition in conditions:
        condition[0]['model_conds']['c_crossattn'] = conds.CONDRegular(torch.zeros(1, 1, 1))
    x, t, model = torch.zeros(1, 1, 4, 4), torch.tensor([0.5]), Model()
    pool = MultiGPUThreadPool([torch.device('cpu')])
    try:
        if failure == 'preparation':
            with pytest.raises(RuntimeError, match='encoding failed'):
                samplers.prepare_cond_batch_inputs(model, conditions, x, t, {})
            assert not learned and not model.calls
        else:
            plan = samplers.prepare_cond_batch_inputs(model, conditions, x, t, {})
            assert encodes == [(1, 2, 2, 1), (1, 4, 4, 1)]
            assert effects == [((1, 1, 2, 2), 1, ['region'], ((2, 2, 1, 2),)),
                               ((2, 1, 4, 4), 2, ['second-full', 'full'], (None, None))]
            if failure == 'undispatched':
                hint = weakref.ref(plan.batches[0].control_inputs[control]['hint'])
                effect = weakref.ref(plan.batches[0].control_inputs[control]['effect'])

                def fail_later_window(prepared):
                    raise RuntimeError('later window failed')

                with pytest.raises(RuntimeError, match='later window failed') as retained:
                    fail_later_window(plan)
                assert retained.value.__traceback__ is not None
                assert hint() is not None and effect() is not None
                plan.close()
                plan.close()
                assert hint() is None and effect() is None
                assert plan.batches is plan.x_in is plan.timestep is plan.model_options is None
                assert not learned and not model.calls
                with pytest.raises(RuntimeError, match='already been consumed'):
                    samplers.calc_cond_batch_prepared(model, plan)
                return
            if failure == 'missing payload':
                plan.batches[0].control_inputs.clear()
            pool.submit(torch.device('cpu'), samplers.calc_cond_batch_prepared, model, plan)
            result, error = pool.get_result(torch.device('cpu'))
            if failure == 'missing payload':
                assert isinstance(error, KeyError) and error.args == (control,)
            elif failure == 'forward':
                assert isinstance(error, RuntimeError) and str(error) == 'control failed'
            else:
                assert error is None
                expected_region = torch.zeros_like(x)
                expected_region[:, :, 1:3, 2:4] = 2 + 6 * mask[:, :, 1:3, 2:4]
                torch.testing.assert_close(result[0], expected_region, rtol=0, atol=0)
                torch.testing.assert_close(result[1], 5 + 6 * mask, rtol=0, atol=0)
                torch.testing.assert_close(result[2], 9 + 6 * mask, rtol=0, atol=0)
            assert plan.batches is plan.x_in is plan.timestep is plan.model_options is None
            assert len(encodes) == 2
    finally:
        pool.shutdown()
        control.cleanup()
    assert control.cond_hint is None


def test_window_dispatch_records_prepared_payload_before_consumption(monkeypatch):
    from dinkster_inference import memory_reservations
    from dinkster_inference.window_dispatch import ordered_device_jobs

    caller = threading.get_ident()
    streams, records = {}, []

    class Stream:
        device = torch.device('cpu')

        def wait_event(self, event):
            pass

    class Event:
        def record(self, stream):
            pass

    def current(devices):
        return {device: streams.setdefault((device, threading.get_ident()), Stream()) for device in devices}

    monkeypatch.setattr(memory_reservations, 'thread_streams', current)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda tensor, stream: records.append((tensor, stream)))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: pytest.fail('device synchronization'))
    tensors = [torch.tensor([float(i)]) for i in range(8)]
    owner = SimpleNamespace(unrelated_model_state=torch.tensor([-100.]))
    batch = samplers.CondBatch(None, tensors[3], {'nested': conds.CONDList([tensors[4]])}, tensors[5], [],
                              {owner.__class__: {'hint': tensors[6], 'effect': tensors[7]}})
    plan = samplers.PreparedCondBatch(tensors[0], tensors[1], {'nested': [tensors[2]], 'owner': owner}, 1, [batch])

    def evaluate(device, prepared):
        worker = streams[(device, threading.get_ident())]
        assert threading.get_ident() != caller
        assert all(any(recorded is tensor and stream is worker for recorded, stream in records) for tensor in tensors)
        assert not any(recorded is owner.unrelated_model_state for recorded, stream in records)
        prepared.batches.clear()
        prepared.batches = prepared.x_in = prepared.timestep = prepared.model_options = None
        return tensors[6] + tensors[7]

    pool = MultiGPUThreadPool([torch.device('cpu')])
    try:
        output, = ordered_device_jobs(pool, pool.devices, [plan], evaluate)
    finally:
        pool.shutdown()
    torch.testing.assert_close(output, torch.tensor([13.]), rtol=0, atol=0)
    assert plan.batches is plan.x_in is plan.timestep is plan.model_options is None
