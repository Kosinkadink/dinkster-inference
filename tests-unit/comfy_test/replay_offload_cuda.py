"""Run directly under an exclusive CUDA claim with cudaMallocAsync."""
import contextlib
import gc
import logging
import os
from pathlib import Path
import sys
from unittest.mock import patch
import weakref

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_inference import memory_management, model_management, model_patcher, model_prefetch, ops

memory_management.aimdo_enabled = True
device = torch.device("cuda", 0)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for scale in (2, 3, 5):
            block = torch.nn.Sequential(ops.manual_cast.Linear(128, 128, bias=False))
            block[0].weight = torch.nn.Parameter(torch.eye(128) * scale, requires_grad=False)
            self.blocks.append(block)

    def get_dynamic_vram__units(self):
        return list(self.blocks), []


def regression(group_size=0):
    model = Model()
    loader = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"))
    loader.partially_load(device)
    vbar = loader._vbar_get()
    assert all(hasattr(block[0], "_v") and block._v_block is not None for block in model.blocks)
    x_cpu = torch.arange(256, dtype=torch.float32).reshape(2, 128) / 128
    x = x_cpu.to(device)
    outputs = [torch.empty_like(x) for _ in model.blocks]
    traffic = []
    eager_calls = []
    cast = model_management.cast_to_gathered

    def measured_cast(sources, destination, *args, **kwargs):
        for dest in (destination, kwargs.get("r2")):
            if dest is not None and dest.device.type == "cuda":
                traffic.append(sum(s.numel() * s.element_size() for s in sources if s is not None))
        return cast(sources, destination, *args, **kwargs)

    def core(index):
        eager_calls.append(index)
        outputs[index].copy_(model.blocks[index](x if index == 0 else outputs[index - 1]))

    def residency_signature():
        signature = vbar.fault(vbar.base_addr, vbar.offset)
        assert signature is not None
        try:
            return tuple(signature)
        finally:
            vbar.unpin(vbar.base_addr, vbar.offset)

    def run(expected, *, cancel=False):
        before = len(traffic)
        cancellation_polls = 0

        def poll_cancellation():
            nonlocal cancellation_polls
            cancellation_polls += 1
            if cancellation_polls == 2:
                raise RuntimeError("cancelled")

        def grouped_core(index, block, graph):
            core(index)
            if cancel and index == 1:
                raise RuntimeError("cancelled")

        try:
            with model_prefetch.malloc_graph_scope(device):
                if group_size:
                    with (patch.object(model_management, "throw_exception_if_processing_interrupted", poll_cancellation)
                          if cancel else contextlib.nullcontext()):
                        model_prefetch.run_prefetch_blocks(
                            model.blocks, device, x.dtype, {"prefetch_dynamic_vbars": True}, grouped_core,
                            group_size=group_size, graph_inputs=(x, outputs))
                else:
                    queue = model_prefetch.make_prefetch_queue(list(model.blocks), device, {"prefetch_dynamic_vbars": True})
                    assert queue is not None
                    for index, block in enumerate(model.blocks):
                        key = (index, tuple((value.device, value.dtype, tuple(value.shape), value.stride(), value.data_ptr())
                                            for value in (x, *outputs)))
                        model_prefetch.prefetch_queue_pop(queue, device, block, dtype=x.dtype,
                                                        core=lambda index=index: core(index), enable_graph=True,
                                                        malloc_scope="block", graph_key=key)
                        if cancel and index == 1:
                            raise RuntimeError("cancelled")
                    model_prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")
            torch.cuda.synchronize()
            torch.testing.assert_close(outputs[-1].cpu(), expected, rtol=0, atol=0)
        except RuntimeError as error:
            if not cancel or str(error) != "cancelled":
                raise
        finally:
            if cancel:
                model_prefetch.cleanup_prefetch_queues()
        assert all(not hasattr(block[0], "_prefetch") for block in model.blocks)
        assert not any(state & 2 for state in vbar.get_residency())
        return sum(traffic[before:])

    try:
        with torch.inference_mode(), patch.object(model_management, "cast_to_gathered", measured_cast):
            cold_bytes = run(x_cpu * 30)
            assert cold_bytes == 3 * 128 * 128 * 4, cold_bytes
            for _ in range(2):
                assert run(x_cpu * 30) == 0
            owners = model.blocks[:1] if group_size > 1 else model.blocks
            assert all(hasattr(block, "_comfy_graph") for block in owners), "real CUDA capture did not occur"
            if group_size > 1:
                assert len(model.blocks[0]._comfy_graph["signatures"]) == len(model.blocks)
            calls = len(eager_calls)
            assert run(x_cpu * 30) == 0
            assert len(eager_calls) == calls, "resident execution did not replay"

            # A wrapper changes effective weights, not stored weights or page mappings.
            # Loading with dirty=False keeps even the leader's resolved signature intact.
            resident = residency_signature()
            resolved = tuple(block[0]._v_signature for block in model.blocks)
            wrapped = loader.clone()
            wrapped.add_weight_wrapper("blocks.1.0.weight", lambda weight: weight * 2)
            wrapped.load(device, dirty=False)
            assert all(block[0]._v_signature is signature for block, signature in zip(model.blocks, resolved))
            assert residency_signature() == resident
            calls = eager_calls.count(1)
            assert run(x_cpu * 60) == 0
            assert eager_calls.count(1) == calls + 1, "a non-leading runtime wrapper must reject group replay"
            assert residency_signature() == resident
            loader.load(device, dirty=False)
            assert all(block[0]._v_signature is signature for block, signature in zip(model.blocks, resolved))
            calls = len(eager_calls)
            assert run(x_cpu * 30) == 0
            assert len(eager_calls) == calls, "replay did not recover after removing the wrapper"
            assert residency_signature() == resident
            logging.warning("PASS non-leading effective-weight invalidation and replay recovery; page signature %s", resident)

            # Public patch loading dirties resolved weights without remapping the VBAR page.
            loader.add_patches({"blocks.1.0.weight": (torch.eye(128),)})
            loader.partially_load(device)
            assert residency_signature() == resident
            run(x_cpu * 40)
            assert run(x_cpu * 40) == 0

            torch.cuda.synchronize()
            assert vbar.free_memory(1 << 30) > 0
            assert not vbar.loaded_size()
            vbar.set_watermark(32 << 20)
            assert run(x_cpu * 40) > 0
            run(x_cpu * 40)
            assert run(x_cpu * 40) == 0

            # No resident slots: the ordinary cast buffers must turn over safely.
            model_prefetch.cleanup_prefetch_queues()
            vbar.set_watermark(0)
            for _ in range(model_management.NUM_STREAMS * 3 + 1):
                run(x_cpu * 40)
                assert all(not hasattr(block, "_comfy_graph") for block in model.blocks)
                assert len(model_management.STREAM_AIMDO_CAST_BUFFERS) <= model_management.NUM_STREAMS
            run(x_cpu * 40, cancel=True)
            assert not model_prefetch.PREFETCH_QUEUES and not model_prefetch.MALLOC_GRAPHS
            vbar.set_watermark(32 << 20)
            for _ in range(3):
                run(x_cpu * 40)
            wrapper_scale = [2]
            loader.add_weight_wrapper("blocks.0.0.weight", lambda weight: weight * wrapper_scale[0])
            loader.partially_load(device)
            run(x_cpu * 80)
            wrapper_scale[0] = 4
            calls = eager_calls.count(0)
            assert run(x_cpu * 160) == 0
            assert eager_calls.count(0) == calls + 1, "runtime weight functions must stay eager"
            run(x_cpu * 160, cancel=True)
            assert all(not hasattr(block, "_comfy_graph") for block in model.blocks)
            assert not model_prefetch.PREFETCH_QUEUES and not model_prefetch.MALLOC_GRAPHS
            assert not model_management.PENDING_VBAR_CASTS
            buffers = [weakref.ref(buffer) for buffer in model_management.STREAM_AIMDO_CAST_BUFFERS.values()]
            model_management.reset_cast_buffers()
            gc.collect()
            assert all(ref() is None for ref in buffers)
            assert not model_management.STREAM_AIMDO_CAST_BUFFERS
        logging.warning("PASS replay, changed weights, eviction/reload, eager slot turnover and cancellation")
        logging.warning("weight transfer bytes: %s", traffic)
    finally:
        torch.cuda.synchronize()
        model_prefetch.cleanup_prefetch_queues()
        loader.unpatch_model(device_to=torch.device("cpu"))
        assert loader.loaded_ram_size() == 0
        model.dynamic_vbars.clear()
        vbar.close()
        outputs.clear()
        x = None
        gc.collect()


if __name__ == "__main__":
    regression(int(os.environ.get("REPLAY_GROUP_SIZE", "0")))
