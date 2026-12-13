"""Random games on the transparent table (``mahjax.transparent_4p``), with the invariants of the glass checked at
every step.

    python -I benchmarks/transparent_check.py [--src TREE] [--round-mode single] [--round-end auto]
        [--batch 128] [--steps 2000] [--seeds 0,1]

Each step, every game plays a random legal action. Calls, kans and the opaque kinds are made more likely and wins less
likely, so that they and the exhaustive draws occur often; an ended game is dealt again. Checked at every step (the
number of states that fail each check is printed; the exit code is 1 if any check failed):

  conserve     the opaque copy of each type is in exactly one place: a hand, a river (not called), a meld, or the
               wall (the live wall left, the replacement tiles left, the 10 places of the indicators)
  hand         a hand that holds the opaque copy holds the type; the glass copies in a hand are 0-3
  haitei       the haitei line stays at 14; the next draw index never goes below 13
  kinds        an offered kind takes a copy that the hand holds: a glass discard of t a glass copy besides the drawn
               tile, DISCARD_OPAQUE + t the opaque copy besides the drawn tile, PON_OPAQUE the opaque copy and two
               glass copies in the hand; an offered opaque call has its plain call offered too
  transition   the kind that the action names leaves the hand: the river slot of the discard says it, the hand keeps
               the other kind; a plain pon or chi keeps the opaque copy when the hand has glass copies enough; an
               opaque pon or chi takes it
  last_tile    no call is legal on the 70th tile in the rivers (ron only)
  draw70       a round that ends in an exhaustive draw has 70 tiles in the rivers (round mode single)
  observation  glass_hand is hand - opaque of each seat; opaque_seen never names a type whose opaque copy another
               player holds; tiles_seen in [0, 4] and at least the own hand; opaque_count the opaque tiles held
"""

import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKS = ("conserve", "hand", "haitei", "kinds", "transition", "last_tile", "draw70", "observation")
EVENTS = (
    "steps", "discard_glass_tedashi", "discard_opaque", "tsumogiri_opaque", "pon", "pon_opaque", "chi", "chi_opaque",
    "kan", "rounds_ended", "exhaustive", "exhaustive_with_kan", "last_tile_windows",
)


def main():  # noqa: C901
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=REPO, help="the source tree to import mahjax from")
    p.add_argument("--round-mode", default="single")
    p.add_argument("--round-end", default="auto")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=100)
    args = p.parse_args()
    src = os.path.abspath(args.src)
    sys.path.insert(0, src)

    import jax
    import jax.numpy as jnp

    import mahjax
    from mahjax.common.meld import Meld
    from mahjax.common.tile import River, Tile
    from mahjax.transparent_4p import constants as C
    from mahjax.transparent_4p.action import Action
    from mahjax.transparent_4p.logic import to_shared_action

    if os.path.dirname(os.path.abspath(mahjax.__file__)) != os.path.join(src, "mahjax"):
        sys.exit(f"mahjax was imported from {mahjax.__file__}, not from {src}; run with python -I")
    if args.steps % args.chunk:
        sys.exit("--steps must be a multiple of --chunk")
    T = Tile.NUM_TILE_TYPE
    DO = Action.DISCARD_OPAQUE
    CALLS = [Action.PON, Action.PON_RED, Action.OPEN_KAN] + list(range(Action.CHI_L, Action.CHI_R_RED + 1))
    CALLS += [Action.PON_OPAQUE, Action.CHI_L_OPAQUE, Action.CHI_M_OPAQUE, Action.CHI_R_OPAQUE]
    CALLS = jnp.array(CALLS)
    env = mahjax.make("transparent_4p", round_mode=args.round_mode, round_end=args.round_end)
    single = args.round_mode == "single"

    def ttype(x):
        return Tile.to_tile_type(jnp.asarray(x, dtype=jnp.int32))

    def river_count(s):
        r = River.decode_river(s.players.river)  # (6, 4, 24)
        return ((r[0] >= 0) & (r[2] == 0)).sum()

    def opaque_locations(s):
        p, rs = s.players, s.round_state
        count = p.opaque.astype(jnp.int32).sum(axis=0)
        r = River.decode_river(p.river)
        tile, gray = r[0].reshape(-1), r[2].reshape(-1)
        keep = p.river_opaque.reshape(-1) & (tile >= 0) & (gray == 0)
        count = count.at[jnp.where(keep, ttype(tile), 0)].add(keep.astype(jnp.int32))
        melds = p.melds.reshape(-1)
        bits = p.meld_opaque.reshape(-1).astype(jnp.int32)
        valid = ~Meld.is_empty(melds)
        chi_index = Meld._chi_index(Meld.action(melds))
        target = Meld.target(melds)
        low = jnp.where(chi_index >= 0, target - chi_index, target)
        for j in range(3):
            has = valid & (((bits >> j) & 1) == 1)
            count = count.at[jnp.where(has, jnp.clip(low + j, 0, T - 1), 0)].add(has.astype(jnp.int32))
        ix = jnp.arange(C.NUM_PHYSICAL_TILES)
        live_left = (ix >= rs.last_deck_ix.astype(jnp.int32)) & (ix <= rs.next_deck_ix)
        n_kan = p.n_kan.astype(jnp.int32).sum()
        rinshan_left = (ix >= C.RINSHAN_IX + n_kan) & (ix < C.RINSHAN_IX + 4)
        indicators = ix < C.RINSHAN_IX
        w = (live_left | rinshan_left | indicators) & rs.deck_opaque
        count = count.at[jnp.where(w, ttype(rs.deck), 0)].add(w.astype(jnp.int32))
        return count

    def besides(s):
        """(glass, opaque) copies of each type in the current player's hand besides the drawn tile."""
        p, rs = s.players, s.round_state
        c_p = s.current_player
        held = p.opaque[c_p]
        glass_ = p.hand[c_p].astype(jnp.int32) - held.astype(jnp.int32)
        drawn = (rs.last_draw >= 0) & (jnp.arange(T) == ttype(rs.last_draw))
        return glass_ - (drawn & ~rs.last_draw_opaque).astype(jnp.int32), held & ~(drawn & rs.last_draw_opaque)

    def check_state(s):
        out = {}
        out["conserve"] = jnp.all(opaque_locations(s) == 1)
        held, hand = s.players.opaque, s.players.hand.astype(jnp.int32)
        glass_ = hand - held.astype(jnp.int32)
        out["hand"] = jnp.all(~held | (hand >= 1)) & jnp.all((glass_ >= 0) & (glass_ <= 3))
        out["haitei"] = (s.round_state.last_deck_ix == C.DEAD_WALL_TILES) & (s.round_state.next_deck_ix >= 13)
        mask = s.legal_action_mask
        g, o = besides(s)
        t = jnp.clip(ttype(s.round_state.target), 0, T - 1)
        c_p = s.current_player
        kinds = jnp.all(~mask[:T] | (g > 0)) & jnp.all(~mask[DO:DO + T] | o)
        kinds &= ~mask[Action.PON_OPAQUE] | (held[c_p, t] & (glass_[c_p, t] >= 2) & mask[Action.PON])
        for k, plain in enumerate((Action.CHI_L, Action.CHI_M, Action.CHI_R)):
            kinds &= ~mask[Action.CHI_L_OPAQUE + k] | mask[plain]
        out["kinds"] = ~s.terminated & kinds | s.terminated
        rows = s.players.legal_action_mask
        last = (river_count(s) == 70) & (s.round_state.target >= 0) & ~s.terminated
        out["last_tile"] = ~last | ~rows[:, CALLS].any()
        obs = env.observe(s)
        priv = env.observe_privileged(s)
        order = (jnp.arange(4) + c_p) % 4
        ok = jnp.all(obs["glass_hand"].astype(jnp.int32) == glass_[order])
        ok &= jnp.all(~(obs["opaque_seen"][None, :] & priv["others_opaque"]))
        ok &= jnp.all((obs["tiles_seen"] >= 0) & (obs["tiles_seen"] <= 4))
        ok &= jnp.all(obs["tiles_seen"].astype(jnp.int32) >= hand[c_p])
        ok &= jnp.all(obs["opaque_count"].astype(jnp.int32) == held.astype(jnp.int32).sum(-1)[order])
        out["observation"] = ok
        return out, last

    def check_step(pre, a, post):
        """The transition checks, and the events."""
        shared, opaque_first = to_shared_action(a)
        c_p = pre.current_player
        same_round = (post.round_state.round_step >= pre.round_state.round_step) & ~pre.terminated
        is_tsumogiri = a == Action.TSUMOGIRI
        is_discard = (shared < T) | is_tsumogiri
        t = jnp.where(is_tsumogiri, ttype(pre.round_state.last_draw), jnp.clip(shared, 0, T - 1))
        t = jnp.clip(t, 0, T - 1)
        idx = pre.players.discard_counts[c_p].astype(jnp.int32)
        expected = jnp.where(is_tsumogiri, pre.round_state.last_draw_opaque, opaque_first)
        d_ok = post.players.river_opaque[c_p, idx] == expected
        d_ok &= post.players.opaque[c_p, t] == (pre.players.opaque[c_p, t] & ~expected)
        d_ok &= River.decode_tile(post.players.river[c_p, idx]) >= 0
        held, hand = pre.players.opaque[c_p], pre.players.hand[c_p].astype(jnp.int32)
        glass_ = hand - held.astype(jnp.int32)
        tt = jnp.clip(ttype(pre.round_state.target), 0, T - 1)
        is_pon = shared == Action.PON
        p_ok = jnp.where(opaque_first, ~post.players.opaque[c_p, tt] & held[tt],
                         (glass_[tt] < 2) | (post.players.opaque[c_p, tt] == held[tt]))
        is_chi = (shared == Action.CHI_L) | (shared == Action.CHI_M) | (shared == Action.CHI_R)
        chi_index = (shared - Action.CHI_L) // 2
        low = tt - chi_index
        c_ok = jnp.bool_(True)
        took_opaque = jnp.bool_(False)
        for j in range(3):
            u = jnp.clip(low + j, 0, T - 1)
            from_hand = j != chi_index
            both = held[u] & (glass_[u] >= 1)
            took_opaque |= from_hand & both
            kept = post.players.opaque[c_p, u] == held[u]
            c_ok &= ~from_hand | jnp.where(opaque_first, ~both | ~post.players.opaque[c_p, u], ~both | kept)
        c_ok &= ~opaque_first | took_opaque
        ok = jnp.where(is_discard, d_ok, jnp.where(is_pon, p_ok, jnp.where(is_chi, c_ok, True)))
        transition = ~same_round | ok
        draw70 = jnp.bool_(True)
        ended = post.terminated & ~pre.terminated
        exhaustive = ended & post.round_state.is_abortive_draw_normal & ~post.players.has_won.any()
        if single:
            draw70 = ~exhaustive | (river_count(post) == 70)
        is_kan = ((37 <= shared) & (shared < 71)) | (shared == Action.OPEN_KAN)
        events = {
            "steps": jnp.int32(1),
            "discard_glass_tedashi": (a < T) & same_round,
            "discard_opaque": (a >= DO) & (a < DO + T),
            "tsumogiri_opaque": is_tsumogiri & pre.round_state.last_draw_opaque,
            "pon": a == Action.PON,
            "pon_opaque": a == Action.PON_OPAQUE,
            "chi": is_chi & ~opaque_first,
            "chi_opaque": is_chi & opaque_first,
            "kan": is_kan,
            "rounds_ended": post.round_state.terminated_round & ~pre.round_state.terminated_round if single else
            post.round_state.round_step < pre.round_state.round_step,
            "exhaustive": exhaustive,
            "exhaustive_with_kan": exhaustive & (post.players.n_kan.sum() > 0),
        }
        return {"transition": transition, "draw70": draw70}, events

    def bias_logits(mask):
        bias = jnp.zeros(mask.shape[-1], dtype=jnp.float32)
        bias = bias.at[37:71].set(3.0).at[Action.OPEN_KAN].set(3.0)
        bias = bias.at[CALLS].add(2.0).at[DO:DO + T].set(1.0)
        bias = bias.at[Action.RON].set(-2.5).at[Action.TSUMO].set(-2.5).at[Action.KYUUSHU].set(-5.0)
        return jnp.where(mask, bias, -1e9)

    v_init, v_step = jax.vmap(env.init), jax.vmap(env.step)
    v_check_state, v_check_step = jax.vmap(check_state), jax.vmap(check_step)
    batch = args.batch

    def body(carry, _):
        state, key = carry
        key, k_act, k_step, k_deal = jax.random.split(key, 4)
        logits = jax.vmap(bias_logits)(state.legal_action_mask)
        action = jax.vmap(jax.random.categorical)(jax.random.split(k_act, batch), logits).astype(jnp.int32)
        stepped = v_step(state, action, jax.random.split(k_step, batch))
        s_checks, last = v_check_state(stepped)
        t_checks, events = v_check_step(state, action, stepped)
        events["last_tile_windows"] = last
        fails = {k: (~v).sum() for k, v in {**s_checks, **t_checks}.items()}
        counts = {k: jnp.asarray(v).astype(jnp.int32).sum() for k, v in events.items()}
        dealt = v_init(jax.random.split(k_deal, batch))
        ended = stepped.terminated | stepped.truncated
        state = jax.tree_util.tree_map(
            lambda new, old: jnp.where(ended.reshape((batch,) + (1,) * (old.ndim - 1)), new, old), dealt, stepped
        )
        return (state, key), (fails, counts)

    chunk = jax.jit(lambda state, key: jax.lax.scan(body, (state, key), None, length=args.chunk))
    total_fail = {k: 0 for k in CHECKS}
    total_events = {k: 0 for k in EVENTS}
    t0 = time.time()
    for seed in [int(s) for s in args.seeds.split(",")]:
        key, k_init = jax.random.split(jax.random.PRNGKey(seed))
        state = jax.jit(v_init)(jax.random.split(k_init, batch))
        init_checks, _ = jax.jit(v_check_state)(state)
        for k, v in init_checks.items():
            total_fail[k] += int((~np.asarray(v)).sum())
        for _ in range(args.steps // args.chunk):
            (state, key), (fails, counts) = chunk(state, key)
            fails, counts = jax.device_get((fails, counts))
            for k in CHECKS:
                total_fail[k] += int(np.asarray(fails[k]).sum())
            for k in EVENTS:
                total_events[k] += int(np.asarray(counts[k]).sum())
    print(f"transparent_4p {args.round_mode} {args.round_end}: {args.steps} steps of {batch} games, "
          f"seeds {args.seeds}, {time.time() - t0:.0f}s (mahjax from {mahjax.__file__})")
    print("events (states): " + ", ".join(f"{k} {v}" for k, v in total_events.items()))
    bad = {k: v for k, v in total_fail.items() if v}
    for k in CHECKS:
        print(f"  {k:12s} {'FAILED in ' + str(total_fail[k]) + ' states' if total_fail[k] else 'ok'}")
    print("TRANSPARENT CHECK " + ("FAILED" if bad else "OK"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
