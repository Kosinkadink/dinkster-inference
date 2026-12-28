


PROBED_PLACES = ["in a callback of the unload", "while a weight is unpinned", "while an injection is taken off"]
PROBED_PINNED = ["diffusion_model.input_blocks.0.0.weight", "diffusion_model.input_blocks.0.0.bias"]


class ProbedCleanup:
    """The cleanup of the patcher that loaded the model of an `Injected`, held up once at
    one of `PROBED_PLACES`. The model is loaded and injected, no job holds it, and two of its
    weights are pinned."""

    def __init__(self, monkeypatch, place):
        self.place, self.thread, self.then = place, None, None
        self.reached, self.go_on, self.unpinned = threading.Event(), threading.Event(), []
        self.model = model = Injected()
        model.shared.add_callback_with_key(patcher_extension.CallbacksMP.ON_UNLOAD_RAM, "probe", lambda patcher: self.at(PROBED_PLACES[0]))
        model.before = lambda what: self.at(PROBED_PLACES[2]) if what == "eject" else None
        monkeypatch.setattr(mm, "unpin_memory", self.unpin)
        self.joining = model.shared.clone()
        self.loading = [model.shared.clone()]
        assert torch.equal(contextvars.Context().run(sample, self.loading[0]), model.with_injection)
        gc.collect()
        assert model.seen()[2:] == ("flipped", 1) and len(mm.current_loaded_models) == 1
        self.loading[0].pinned.update(PROBED_PINNED)
        assert self.joining.pinned is self.loading[0].pinned
        self.before = model.seen()

    def unpin(self, weight):
        self.unpinned.append(weight)
        self.at(PROBED_PLACES[1])
        return True

    def at(self, place):
        if place != self.place or self.then is None or self.reached.is_set():
            return
        if self.thread is not None and threading.current_thread() is not self.thread:
            return
        self.reached.set()
        self.then()

    def on_a_thread(self):
        """Drops the patcher on a thread, and returns when its cleanup is held up there."""
        self.thread, self.then = dropped_on_a_thread(self.loading), lambda: self.go_on.wait(10)
        self.thread.start()
        assert self.reached.wait(10)

    def finish(self):
        self.go_on.set()
        self.thread.join(10)
        assert not self.thread.is_alive()

    def here(self, then):
        """Drops the patcher on this thread, and calls `then` where its cleanup is held up."""
        self.then = then
        self.loading.clear()
        gc.collect()
        assert self.reached.is_set()

    def said(self, what):
        seen = self.model.seen()
        done = seen[0][len(self.before[0]):]
        print(f"{what}: weight {seen[2]}, injections on {seen[3]}, since the load {done}, unpinned {len(self.unpinned)} of {len(PROBED_PINNED)}")
        return seen[2:], done


def far(result, expected):
    return (result - expected).abs().max().item()


@pytest.mark.parametrize("held", ["by no job", "by another job"])
@pytest.mark.parametrize("place", [PROBED_PLACES[0], PROBED_PLACES[2]])
def test_probe_a_load_outside_a_run_beside_the_cleanup(world, monkeypatch, place, held):
    cleanup = ProbedCleanup(monkeypatch, place)
    model, joining = cleanup.model, cleanup.joining
    a, b = Job(), Job()
    if held == "by another job":
        a.run(mm.load_models_gpu, [cleanup.loading[0]])
    cleanup.on_a_thread()
    b.run(mm.load_models_gpu, [joining])
    cleanup.said("loaded beside the cleanup")
    print("the patcher that was loaded says it has injected:", joining.is_injected)
    cleanup.finish()
    cleanup.said("cleanup done")
    try:
        result = b.run(sample, joining)
    except memory_reservations.AdmissionRefused as refused:
        print("the sampling is refused:", refused.reason, refused.temporary, refused)
        result = None
    else:
        print("largest difference of the sampling from the one with the injection:", far(result, model.with_injection),
              "and from the one without:", far(result, model.plain))
    a.end()
    b.end()
    assert result is None or torch.equal(result, model.with_injection)


@pytest.mark.parametrize("unloaded_by", ["a job that has the model to itself", "a call that frees memory"])
@pytest.mark.parametrize("place", [PROBED_PLACES[0], PROBED_PLACES[2]])
def test_probe_an_unload_beside_the_cleanup(world, monkeypatch, place, unloaded_by):
    cleanup = ProbedCleanup(monkeypatch, place)
    model = cleanup.model
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    cleanup.on_a_thread()
    if unloaded_by == "a job that has the model to itself":
        with memory_reservations.exclusive([cleanup.joining]):
            mm.unload_model_and_clones(cleanup.joining)
            copied = model.weight().detach().clone()
    else:
        mm.free_memory(1e30, torch.device("cpu"))
        copied = model.weight().detach().clone()
    cleanup.said("unloaded beside the cleanup")
    cleanup.finish()
    state, done = cleanup.said("cleanup done")
    result = model.alone(model.base.clone())
    print("the weight is as it was copied:", torch.equal(model.weight(), copied), "largest difference of a sampling without the injection:",
          far(result, model.plain))
    assert torch.equal(copied, model.original) and state == ("as loaded", 0) and torch.equal(result, model.plain)


def gone_beside(cleanup):
    state, done = cleanup.said("cleanup done")
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 2)
    assert len(cleanup.unpinned) == len(PROBED_PINNED) and not cleanup.joining.pinned


@pytest.mark.parametrize("place", PROBED_PLACES)
def test_probe_a_clone_that_goes_on_another_thread_beside_the_cleanup(world, monkeypatch, place):
    cleanup = ProbedCleanup(monkeypatch, place)
    clone = [cleanup.model.shared.clone()]
    cleanup.on_a_thread()
    clone.clear()
    gc.collect()
    cleanup.said("the clone gone beside the cleanup")
    cleanup.finish()
    gone_beside(cleanup)


@pytest.mark.parametrize("place", PROBED_PLACES)
def test_probe_a_clone_that_goes_on_the_same_thread_inside_the_cleanup(world, monkeypatch, place):
    cleanup = ProbedCleanup(monkeypatch, place)
    clone = [cleanup.model.shared.clone()]

    def goes():
        clone.clear()
        gc.collect()
        cleanup.said("the clone gone inside the cleanup")

    cleanup.here(goes)
    assert not clone
    gc.collect()
    gone_beside(cleanup)
