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
        assert 'control_inputs' not in options
        self.calls.append((x.shape[0], options['uuids'], options['cond_or_uncond']))
        self.events.append(('model',))
        value = c['value'].reshape(-1, 1, 1, 1)
        residual = c.get('control', {}).get('output', [0])[0]
        return x + value + options.get('offset', 0) + residual


def conditioning(value, uuid, **options):
    return {'model_conds': {'value': conds.CONDRegular(torch.tensor([value], dtype=torch.float32))},
            'uuid': uuid, **options}


@pytest.mark.parametrize('failure', ['prepare', 'submit', 'worker', None])
@pytest.mark.parametrize('callback', [False, True])
def test_dispatch_cleanup_closes_all_returned_plans_after_drain(monkeypatch, failure, callback):
    from dinkster_inference.window_dispatch import ordered_device_jobs

    devices = (torch.device('cpu', 0), torch.device('cpu', 1))
    pool = MultiGPUThreadPool(list(devices))
    plans, tensors, closed = [], [], []
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    admit, get_result = pool._admit, pool.get_result

    def prepare(device, index):
        if failure == 'prepare' and index == 1:
            raise RuntimeError('prepare refused')
        tensor = torch.ones(1)
        plan = samplers.PreparedCondBatch(tensor, tensor, {}, 0, [])
        plans.append(plan)
        tensors.append(weakref.ref(tensor))
        return plan

    def evaluate(device, plan):
        if device == devices[0]:
            entered.set()
            if failure == 'worker':
                assert release.wait(10)
            assert plan.x_in is not None
            done.set()
        elif failure == 'worker':
            raise RuntimeError('worker refused')
        return 3

    def enqueue(device, *arguments):
        if failure == 'submit' and device == devices[1]:
            raise RuntimeError('submit refused')
        return admit(device, *arguments)

    def collect(device):
        release.set()
        return get_result(device)

    def cleanup(plan):
        assert failure in ('prepare', 'submit') or done.is_set()
        closed.append(plan)
        plan.close()

    monkeypatch.setattr(pool, '_admit', enqueue)
    monkeypatch.setattr(pool, 'get_result', collect)
    try:
        jobs = ordered_device_jobs(pool, devices, range(2), evaluate, prepare=prepare,
                                   cleanup=cleanup if callback else None)
        if failure is None:
            assert list(jobs) == [3, 3]
        else:
            with pytest.raises(RuntimeError, match=f'{failure} refused') as retained:
                list(jobs)
            assert retained.value.__traceback__ is not None
        assert closed == (plans if callback else [])
        assert len(plans) == (1 if failure == 'prepare' else 2)
        assert all(plan.x_in is plan.timestep is plan.model_options is plan.batches is None for plan in plans)
        assert all(tensor() is None for tensor in tensors)
    finally:
        release.set()
        pool.shutdown()


@pytest.mark.parametrize('failure', [False, True])
@pytest.mark.parametrize('snapshot', [False, True])
def test_dispatch_retains_plan_snapshot_until_the_whole_round_drains(monkeypatch, failure, snapshot):
    from dinkster_inference.window_dispatch import ordered_device_jobs

    devices = (torch.device('cpu', 0), torch.device('cpu', 1))
    pool = MultiGPUThreadPool(list(devices))
    consumed, release = threading.Event(), threading.Event()
    tensors = []
    get_result = pool.get_result

    def prepare(device, index):
        tensor = torch.ones(1)
        plan = samplers.PreparedCondBatch(tensor, tensor, {}, 0, [])
        tensors.append(weakref.ref(tensor))
        if snapshot:
            return plan, (plan.x_in, plan.timestep, plan.model_options, tuple(plan.batches))
        return plan

    def evaluate(device, payload):
        plan = payload[0] if snapshot else payload
        del payload
        plan.close()
        if device == devices[0]:
            consumed.set()
            if failure:
                raise ValueError('consumed plan failed')
        else:
            assert release.wait(10)
        return 3

    def collect(device):
        if device == devices[1]:
            assert consumed.wait(10)
            assert all(tensor() is not None for tensor in tensors)
            release.set()
        return get_result(device)

    monkeypatch.setattr(pool, 'get_result', collect)
    try:
        if failure:
            with pytest.raises(ValueError, match='consumed plan failed') as retained:
                list(ordered_device_jobs(pool, devices, range(2), evaluate, prepare=prepare))
            assert retained.value.__traceback__ is not None
        else:
            assert list(ordered_device_jobs(pool, devices, range(2), evaluate, prepare=prepare)) == [3, 3]
        assert all(tensor() is None for tensor in tensors)
    finally:
        release.set()
        pool.shutdown()


@pytest.mark.parametrize('failure', [False, True])
def test_dispatch_retains_the_weight_of_an_evaluation_that_shares_a_prediction(monkeypatch, failure):
    # The masked entry has the model inputs of the one before it, so it is not run and only its
    # weight is kept, for its share of that entry's prediction. The plan is the weight's one owner.
    from dinkster_inference.window_dispatch import ordered_device_jobs

    devices = (torch.device('cpu', 0), torch.device('cpu', 1))
    pool = MultiGPUThreadPool(list(devices))
    consumed, release = threading.Event(), threading.Event()
    models, weights = [Model(), Model()], []
    x, t = torch.arange(12.).reshape(1, 1, 3, 4), torch.tensor([0.5])
    mask = torch.tensor([[[0., 0., 1., 1.]] * 3])
    conditions = [[conditioning(2, 'base'), conditioning(2, 'region', mask=mask)]]
    get_area_and_mult, get_result = samplers.get_area_and_mult, pool.get_result

    def weigh(*arguments):
        evaluation = get_area_and_mult(*arguments)
        if torch.is_tensor(evaluation.mult):
            weights.append(weakref.ref(evaluation.mult))
        return evaluation

    def prepare(device, index):
        return samplers.prepare_cond_batch_inputs(models[index], conditions, x, t, {})

    def evaluate(device, plan):
        result = samplers.calc_cond_batch_prepared(models[devices.index(device)], plan)
        assert plan.batches is None
        del plan
        if device == devices[0]:
            consumed.set()
            if failure:
                raise ValueError('consumed plan failed')
        else:
            assert release.wait(10)
        return result

    def collect(device):
        if device == devices[1]:
            assert consumed.wait(10)
            assert len(weights) == 2 and all(weight() is not None for weight in weights)
            release.set()
        return get_result(device)

    monkeypatch.setattr(samplers, 'get_area_and_mult', weigh)
    monkeypatch.setattr(pool, 'get_result', collect)
    try:
        jobs = ordered_device_jobs(pool, devices, range(2), evaluate, prepare=prepare)
        if failure:
            with pytest.raises(ValueError, match='consumed plan failed'):
                list(jobs)
        else:
            for result in jobs:
                torch.testing.assert_close(result[0], x + 2, rtol=0, atol=1e-6)
            del result
        assert [model.calls for model in models] == [[(1, ['base'], [0])]] * 2
        assert all(weight() is None for weight in weights)
    finally:
        release.set()
        pool.shutdown()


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


@pytest.mark.parametrize('cfg', [False, True])
@pytest.mark.parametrize('wrapped', [False, True])
def test_control_payload_is_private_to_control_evaluation_and_cleared_on_retry(cfg, wrapped):
    seen = []

    class Control(controlnet.ControlBase):
        fail = True

        def _prepare_inputs(self, x, t, cond, batched_number, options):
            return {'hint': torch.full_like(x, 3)}

        def get_control(self, x, t, cond, batched_number, options):
            assert cond['transformer_options'] is options
            hint = options['control_inputs'][self]['hint']
            seen.append(options)
            if self.fail:
                raise RuntimeError('control refused')
            return {'output': [hint]}

    def wrapper(apply, inputs):
        assert 'control_inputs' not in inputs['c']['transformer_options']
        return apply(inputs['input'], inputs['timestep'], **inputs['c'])

    control, model = Control(), Model()
    control.pre_run(None, lambda p: 1 - p)
    x, t = torch.zeros(1, 1, 2, 3), torch.tensor([0.5])
    caller_options = {'keep': 'caller', 'sample_sigmas': t}
    options = {'transformer_options': caller_options}
    pool = MultiGPUThreadPool([torch.device('cpu')]) if cfg else None
    if cfg:
        options.update(multigpu_clones={torch.device('cpu'): SimpleNamespace(model=model)}, multigpu_thread_pool=pool)
    if wrapped:
        options['model_function_wrapper'] = wrapper

    def evaluate(with_control):
        conditions = [[conditioning(2, 'condition', **({'control': control} if with_control else {}))]]
        if cfg:
            return samplers.calc_cond_batch(model, conditions, x, t, options)
        plan = samplers.prepare_cond_batch_inputs(model, conditions, x, t, options)
        return samplers.calc_cond_batch_prepared(model, plan)

    try:
        torch.testing.assert_close(evaluate(False)[0], x + 2, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match='control refused'):
            evaluate(True)
        assert seen and all('control_inputs' not in options for options in seen)
        assert caller_options == {'keep': 'caller', 'sample_sigmas': t}
        control.fail = False
        torch.testing.assert_close(evaluate(True)[0], x + 5, rtol=0, atol=0)
        assert all('control_inputs' not in options for options in seen)
        assert caller_options == {'keep': 'caller', 'sample_sigmas': t}
    finally:
        if pool is not None:
            pool.shutdown()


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
