"""Week 4: continuous batching must not change anyone's output."""

import torch


def test_scheduler_matches_single_request(tiny_model):
    from nukvah.generate import generate_cached
    from nukvah.scheduler import Request, Scheduler

    g = torch.Generator().manual_seed(3)
    specs = [(5, 12), (17, 3), (9, 20), (2, 7), (11, 15), (20, 1), (6, 9)]  # (prompt len, new tokens)
    requests = [
        Request(i, torch.randint(0, 512, (n,), generator=g).tolist(), max_new_tokens=m)
        for i, (n, m) in enumerate(specs)
    ]

    expected = {}
    for r in requests:
        out = generate_cached(tiny_model, torch.tensor([r.prompt_ids]), r.max_new_tokens)
        expected[r.request_id] = out[0, len(r.prompt_ids):].tolist()

    sched = Scheduler(tiny_model, max_batch_size=3, max_seq_len=64)
    for r in requests:
        sched.add_request(r)
    finished = sched.run_until_done()

    assert len(finished) == len(requests)
    for r in finished:
        assert r.done
        assert r.output_ids == expected[r.request_id], f"request {r.request_id} differs"
