"""Parity tests: a recorded prep tape must equal the eager op chain."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import PrepTape, Reg

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


def test_tape_matches_eager_chain():
    torch.manual_seed(0)
    dev = "cuda"
    MAXB, W = 32, 24
    idxbuf = torch.full((MAXB,), -1, dtype=torch.int32, device=dev)
    table = torch.randint(0, 1000, (4096,), dtype=torch.int32, device=dev)
    srcrows = torch.randint(0, 99, (MAXB * 16,), dtype=torch.int32, device=dev)
    twod = torch.zeros(MAXB, W, dtype=torch.int32, device=dev)
    qsl = torch.zeros(MAXB + 1, dtype=torch.int32, device=dev)
    cached = torch.arange(MAXB + 1, dtype=torch.int32, device=dev)
    gsrc = torch.randint(0, 4096, (MAXB,), dtype=torch.int32, device=dev)

    tape = PrepTape(dev)
    tape.fill(idxbuf, n=Reg.BS, value=-1)
    tape.barrier()
    tape.gather(idxbuf, table, gsrc, n=Reg.REAL_BS, oob_value=-7)
    tape.copy(qsl, cached, n=Reg.TOKENS)
    tape.copy2d(twod, srcrows, rows=Reg.BS, src_cols=16, pad_value=-1)
    tape.filltail(qsl, live=Reg.TOKENS, total=MAXB + 1, value=555)
    tape.finalize()
    assert len(tape) == 5

    for bs, real in [(8, 8), (8, 5), (32, 32), (1, 1)]:
        ref_idx = table[gsrc[:real].long()]
        tape.run({Reg.BS: bs, Reg.REAL_BS: real, Reg.TOKENS: bs + 1})
        torch.cuda.synchronize()
        assert torch.equal(idxbuf[:real], ref_idx), (bs, real)
        assert (idxbuf[real:bs] == -1).all()
        assert torch.equal(qsl[: bs + 1], cached[: bs + 1])
        assert (qsl[bs + 1 :] == 555).all()
        assert torch.equal(twod[:bs, :16], srcrows[: bs * 16].view(bs, 16))
        assert (twod[:bs, 16:] == -1).all()


def test_gather_negative_index_pads():
    dev = "cuda"
    dst = torch.zeros(4, dtype=torch.int32, device=dev)
    src = torch.arange(10, dtype=torch.int32, device=dev)
    idx = torch.tensor([3, -1, 7, -1], dtype=torch.int32, device=dev)
    tape = PrepTape(dev)
    tape.gather(dst, src, idx, n=4, oob_value=-7)
    tape.finalize()
    tape.run({})
    torch.cuda.synchronize()
    assert dst.tolist() == [3, -7, 7, -7]


def test_finalized_tape_rejects_new_ops():
    dev = "cuda"
    buf = torch.zeros(8, dtype=torch.int32, device=dev)
    tape = PrepTape(dev)
    tape.fill(buf, n=8, value=1)
    tape.finalize()
    with pytest.raises(RuntimeError):
        tape.fill(buf, n=8, value=2)
    with pytest.raises(RuntimeError):
        tape.barrier()


def test_dependent_source_write_precedes_gather_read():
    """Exercise a cross-program RAW hazard, not only two writes to dst."""
    dev = "cuda"
    n = 1 << 18
    src = torch.zeros(n, dtype=torch.int32, device=dev)
    idx = torch.tensor([n - 1], dtype=torch.int32, device=dev)
    dst = torch.zeros(1, dtype=torch.int32, device=dev)

    tape = PrepTape(dev)
    tape.fill(src, n=n, value=123)
    tape.barrier()
    tape.gather(dst, src, idx, n=1)
    tape.finalize()
    assert isinstance(tape._descs, tuple) and len(tape._descs) == 2

    tape.run({})
    torch.cuda.synchronize()
    assert dst.item() == 123


@pytest.mark.parametrize("BS", [8, 300])
def test_state_pages_reads_the_input_slot_when_present(BS):
    torch.manual_seed(1)
    dev = "cuda"
    rows = torch.randint(1, 500, (BS, 2), dtype=torch.int32, device=dev)
    # Requests whose input checkpoint was consumed evolve slot 1 in place.
    rows[::3, 0] = 0
    state_in = torch.zeros(BS + 4, dtype=torch.int32, device=dev)
    state_out = torch.zeros(BS + 4, dtype=torch.int32, device=dev)

    tape = PrepTape(dev)
    tape.state_pages(
        state_in, state_out, rows_ptr=Reg.PTR0, bs=Reg.BS, row_stride=Reg.USER0
    )
    tape.filltail(state_in, live=Reg.BS, total=BS + 4, value=-1)
    tape.filltail(state_out, live=Reg.BS, total=BS + 4, value=-1)
    tape.finalize()
    assert isinstance(tape._descs, torch.Tensor)
    tape.run({Reg.BS: BS, Reg.PTR0: rows, Reg.USER0: rows.stride(0)})
    torch.cuda.synchronize()

    ref_in = torch.where(rows[:, 0] > 0, rows[:, 0], rows[:, 1])
    assert torch.equal(state_in[:BS], ref_in)
    assert torch.equal(state_out[:BS], rows[:, 1])
    assert (state_in[BS:] == -1).all()
    assert (state_out[BS:] == -1).all()


def test_filltail_writes_int64_buffers():
    """Graph input buffers that index a request pool are int64; a tail written
    as int32 would leave every other 4 bytes of the pair stale."""
    dst = torch.arange(16, dtype=torch.int64, device="cuda")
    before = dst.clone()
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, 16, -7)
    tape.finalize()
    tape.run({Reg.BS: 5})
    assert torch.equal(dst[:5], before[:5])
    assert dst[5:].tolist() == [-7] * 11
    assert dst.dtype == torch.int64


def test_filltail_preserves_full_tiles_before_the_tail():
    dst = torch.arange(131, dtype=torch.int32, device="cuda")
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, dst.numel(), -7)
    tape.finalize()
    tape.run({Reg.BS: 129})
    assert dst.tolist() == list(range(129)) + [-7, -7]


def test_filltail_int32_and_int64_share_one_launch():
    """Mixed widths must coexist in a stage: that is what the input buffers are."""
    a = torch.zeros(12, dtype=torch.int32, device="cuda")
    b = torch.zeros(12, dtype=torch.int64, device="cuda")
    tape = PrepTape("cuda")
    tape.filltail(a, Reg.BS, 12, 3)
    tape.filltail(b, Reg.BS, 12, 1 << 40)
    tape.finalize()
    tape.run({Reg.BS: 4})
    assert a.tolist() == [0] * 4 + [3] * 8
    assert b.tolist() == [0] * 4 + [1 << 40] * 8


def test_filltail_rejects_a_width_it_cannot_address():
    tape = PrepTape("cuda")
    with pytest.raises(TypeError):
        tape.filltail(torch.zeros(4, dtype=torch.int16, device="cuda"), Reg.BS, 4, 0)


def test_same_registers_still_execute_padding_after_buffers_change():
    dst = torch.zeros(64, dtype=torch.int64, device="cuda")
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, 64, Reg.USER0)
    tape.finalize()
    for live in (16, 16, 32, 32, 1, 1, 64, 16):
        dst.fill_(99)
        tape.run({Reg.BS: live, Reg.USER0: 1 << 40})
        assert dst.tolist() == [99] * live + [1 << 40] * (64 - live)


def test_cached_registers_keep_omitted_values_and_refresh_changed_pointers():
    rows = [
        torch.tensor([[0, i], [i + 1, i + 2]], device="cuda", dtype=torch.int32)
        for i in (7, 20)
    ]
    state_in = torch.empty(2, device="cuda", dtype=torch.int32)
    state_out = torch.empty_like(state_in)
    tape = PrepTape("cuda")
    tape.state_pages(state_in, state_out, Reg.PTR0, Reg.BS, Reg.USER0)
    tape.finalize()
    tape.run({Reg.BS: 2, Reg.USER0: 2, Reg.PTR0: rows[0]})
    for source in (rows[0], rows[1], rows[1], rows[0]):
        state_in.fill_(-999)
        state_out.fill_(-999)
        tape.run({Reg.PTR0: source})
        assert torch.equal(
            state_in, torch.where(source[:, 0] > 0, source[:, 0], source[:, 1])
        )
        assert torch.equal(state_out, source[:, 1])


def test_register_cache_preserves_ordered_stream_switches():
    dst = torch.empty(64, device="cuda", dtype=torch.int32)
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, 64, -1)
    tape.finalize()
    previous = torch.cuda.current_stream()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for index, live in enumerate((8, 8, 16, 16, 8, 8)):
        stream = streams[index % 2]
        stream.wait_stream(previous)
        with torch.cuda.stream(stream):
            dst.fill_(7)
            tape.run({Reg.BS: live})
        stream.synchronize()
        assert dst.tolist() == [7] * live + [-1] * (64 - live)
        previous = stream


def test_graph_replay_cannot_leave_a_stale_register_cache():
    dst = torch.empty(64, device="cuda", dtype=torch.int32)
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, 64, -1)
    tape.finalize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tape.run({Reg.BS: 8})
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tape.run({Reg.BS: 8})
        for _ in range(3):
            dst.fill_(7)
            tape.run({Reg.BS: 16})
            graph.replay()  # Writes eight to the GPU without calling run().
            dst.fill_(7)
            tape.run({Reg.BS: 16})
    stream.synchronize()
    assert dst.tolist() == [7] * 16 + [-1] * 48


def test_register_cache_does_not_specialize_changed_counts():
    from tokenspeed_kernel.ops.metadata.triton_tape import _prep_tape_kernel
    from utils import assert_no_triton_compile

    dst = torch.empty(128, device="cuda", dtype=torch.int32)
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, 128, -1)
    tape.finalize()
    tape.run({Reg.BS: 8})
    with assert_no_triton_compile(_prep_tape_kernel):
        for live in (1, 1, 17, 17, 33, 65, 96, 128, 8):
            dst.fill_(7)
            tape.run({Reg.BS: live})
            assert dst.tolist() == [7] * live + [-1] * (128 - live)


def _register_cache_release_resume():
    import gc

    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        dst = torch.empty(64, device="cuda", dtype=torch.int64)
        tape = PrepTape("cuda")
        tape.filltail(dst, Reg.BS, 64, -7)
        tape.finalize()
    tape.run({Reg.BS: 16})
    pointers = [dst.data_ptr(), tape._regs_dev.data_ptr()]
    for _ in range(3):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            item["total_size"]
            for item in torch.cuda.memory_snapshot()
            if item["device"] == torch.cuda.current_device()
            and tuple(item["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        saver.resume(tag="weights")
        assert [dst.data_ptr(), tape._regs_dev.data_ptr()] == pointers
        dst.fill_(99)
        tape.run({Reg.BS: 16})
        assert dst.tolist() == [99] * 16 + [-7] * 48


def test_cached_registers_survive_memory_release_resume():
    import subprocess
    import sys

    saver = pytest.importorskip("torch_memory_saver")
    source = f"import runpy; runpy.run_path({__file__!r})['_register_cache_release_resume']()"
    with saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=120)
