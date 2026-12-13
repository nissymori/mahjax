"""Steps per second of a mahjax env on one or more GPUs, with uniformly random legal actions.

    python -I benchmarks/throughput.py [--src <tree>] [--env red_4p] [--round-mode half]
        [--devices 8] [--envs-per-device 1024 8192] [--observe]

The envs are split evenly over the first ``--devices`` local devices (by default all of
them): ``jax.pmap`` over the devices, ``jax.vmap`` over the envs of each. Each env plays
uniformly random legal actions, and a game that ends is dealt again (``auto_reset``). With
``--observe``, ``env.observe`` also runs after every step, and its output is summed into a
checksum so that XLA cannot drop it. A call runs ``--steps-per-call`` steps in a
``lax.fori_loop``. The first call compiles and a second one warms up. The timed calls then
run ``--steps`` steps of each env, and the clock stops after ``jax.block_until_ready``.
mahjax is imported from the source tree ``--src``, by default the one holding this script.
Prints one JSON line per batch size. A batch that does not fit prints its error.
"""

import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", default=REPO, help="the source tree that holds the package mahjax")
    p.add_argument("--env", default="red_4p")
    p.add_argument("--round-mode", default="half", choices=["single", "east", "half"])
    p.add_argument("--devices", type=int, default=0, help="the number of local devices to use (0: all)")
    p.add_argument("--envs-per-device", type=int, nargs="+", default=[8192])
    p.add_argument("--observe", action="store_true", help="also call env.observe after every step")
    p.add_argument("--steps", type=int, default=1000, help="steps of each env in the timed calls")
    p.add_argument("--steps-per-call", type=int, default=100)
    args = p.parse_args()
    sys.path.insert(0, args.src)

    import jax
    import jax.numpy as jnp

    import mahjax
    from mahjax.wrappers.auto_reset_wrapper import auto_reset

    devices = jax.local_devices()
    if args.devices:
        devices = devices[: args.devices]
    n_dev = len(devices)
    env = mahjax.make(args.env, round_mode=args.round_mode)
    step = auto_reset(env.step, env.init)
    print(f"mahjax {mahjax.__version__} from {os.path.dirname(mahjax.__file__)}; jax {jax.__version__}; "
          f"{n_dev} x {devices[0].device_kind}", flush=True)

    def run(key, state, checksum):
        def body(_, carry):
            key, state, checksum = carry
            key, k_act, k_step = jax.random.split(key, 3)
            logits = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
            action = jax.random.categorical(k_act, logits).astype(jnp.int32)
            state = step(state, action, k_step)
            if args.observe:
                for leaf in jax.tree_util.tree_leaves(env.observe(state)):
                    checksum = checksum + jnp.sum(leaf.astype(jnp.float32))
            return key, state, checksum

        return jax.lax.fori_loop(0, args.steps_per_call, body, (key, state, checksum))

    p_init = jax.pmap(jax.vmap(env.init), devices=devices)
    p_run = jax.pmap(jax.vmap(run), devices=devices)
    calls = max(1, args.steps // args.steps_per_call)

    for per_dev in args.envs_per_device:
        n = per_dev * n_dev
        rec = dict(env=args.env, round_mode=args.round_mode, observe=args.observe, devices=n_dev, envs=n)
        try:
            keys = jax.random.split(jax.random.PRNGKey(0), n).reshape(n_dev, per_dev, -1)
            state = p_init(keys)
            checksum = jnp.zeros((n_dev, per_dev), jnp.float32)
            t0 = time.perf_counter()
            keys, state, checksum = jax.block_until_ready(p_run(keys, state, checksum))
            rec["compile_sec"] = round(time.perf_counter() - t0, 1)
            keys, state, checksum = jax.block_until_ready(p_run(keys, state, checksum))
            t0 = time.perf_counter()
            for _ in range(calls):
                keys, state, checksum = p_run(keys, state, checksum)
            jax.block_until_ready((keys, state, checksum))
            sec = time.perf_counter() - t0
            rec.update(sec=round(sec, 3), steps_per_sec=round(n * calls * args.steps_per_call / sec))
        except Exception as e:  # a batch that does not fit must not stop the others
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
