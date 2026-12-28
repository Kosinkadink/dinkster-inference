"""A pin release distinguishes a completed save from a refused new registration."""

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import offloader_writeback, ops, utils


@pytest.mark.parametrize("outcome", ["saved", "pending", "vbar", "address"])
def test_pin_release_after_registration_refusal(outcome):
    class VBAR:
        complete = True
        pending = True

        def set_writeback(self, *args, **kwargs):
            if outcome == "saved":
                pin.copy_(latest)
                self.pending = False
            raise RuntimeError("registration refused")

        def clear_writeback(self, address):
            self.pending = False

        def writeback_saved(self, address):
            return not self.pending

        def set_writeback_complete(self, complete):
            self.complete = complete

    module = ops.WritableWeight((7,), torch.uint8)
    state, backing = utils.create_safetensors(module.state_dict())
    module.load_state_dict(state, assign=True)
    pin = torch.zeros(7, dtype=torch.uint8)
    latest = torch.tensor([3, 11, 29, 47, 101, 173, 251], dtype=torch.uint8)
    vbar = VBAR()
    old_vbar = VBAR() if outcome == "vbar" else vbar
    address = latest.data_ptr()
    module._v = (vbar, address, 7)
    module._v_weight = latest
    module.__dict__["_v_signature"] = object()
    module._pins = {"weights": {"pin": pin, "dirty": False}}
    module.__dict__["_pin_subset"] = "weights"
    module.__dict__["_v_writeback"] = (old_vbar, address + (1 if outcome == "address" else 0), "weights")

    offloader_writeback.release_pin(module, "weights")
    if outcome == "saved":
        assert vbar.complete
        assert module._v_signature is None
        assert module._pins["weights"]["dirty"], "the saved pin must be flushed before it is freed"
        assert torch.equal(pin, latest)
    else:
        assert not vbar.complete, "a genuine refusal must protect the current VBAR's pages"
        assert module._v_signature is not None
        assert not module._pins["weights"]["dirty"]
