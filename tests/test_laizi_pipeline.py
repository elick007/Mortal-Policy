# coding=utf-8
"""Comprehensive unit & end-to-end smoke tests for the Two-Player Laizi Mahjong pipeline."""
import os
import sys
import tempfile
import threading
import unittest

import numpy as np
import torch

from laizi.arena import OneVsOne
from laizi.bot import LaiziBot
from laizi.client import run_client
from laizi.common import drain_remote, submit_param_remote
from laizi.consts import ACTION_SPACE, NUM_TILES, OBS_CHANNELS
from laizi.dataset import (
    has_exchange_three,
    load_samples_from_file,
    parse_laizi_round,
)
from laizi.engine import HeuristicLaiziEngine, RandomLaiziEngine
from laizi.game.DEF import (
    GUI_CARD_ID,
    SUIT_PERMUTATIONS,
    ActionLabelRange,
    ActionType,
    decode_action,
    encode_action,
    encode_kan_select_tile,
    permute_tile_id,
)
from laizi.game.game import MahjongGame
from laizi.model import Brain, CategoricalPolicy, ValueHead, build_models
from laizi.one_vs_one import run_benchmark
from laizi.server import create_server
from laizi.state_encoder import encode_from_game, permute_sample
from laizi.train_offline_phase1 import train as train_offline
from laizi.train_online import train as train_online


def _tile_id_to_raw(tile_id: int):
    if tile_id == GUI_CARD_ID:
        return [5, 1]
    return [tile_id // 9 + 1, tile_id % 9 + 1]


class TestLaiziPipeline(unittest.TestCase):

    def test_01_rlcard_rule_and_payoff_parity(self):
        """Verify 100% step-by-step parity with ~/RLCard-mahjong/rlcard/games/mahjong_laizi."""
        rlcard_root = "/root/RLCard-mahjong"
        if not os.path.isdir(rlcard_root):
            self.skipTest("RLCard-mahjong directory not present")
        if rlcard_root not in sys.path:
            sys.path.insert(0, rlcard_root)
        from rlcard.games.mahjong_laizi.game import MahjongGame as OrigGame

        rng = np.random.RandomState(12345)
        for seed in range(25):
            g_new = MahjongGame(light_state=False)
            g_orig = OrigGame()
            g_new.np_random = np.random.RandomState(seed)
            g_orig.np_random = np.random.RandomState(seed)

            s_new, p_new = g_new.init_game()
            s_orig, p_orig = g_orig.init_game()
            self.assertEqual(p_new, p_orig)

            while not g_new.is_over():
                self.assertFalse(g_orig.is_over())
                leg_new = g_new.get_legal_actions(s_new)
                leg_orig = g_orig.get_legal_actions(s_orig)
                self.assertEqual(leg_new, leg_orig)

                act_types = sorted(leg_new.keys())
                chosen_type = act_types[rng.randint(0, len(act_types))]
                vals = leg_new[chosen_type]
                if vals == 1:
                    chosen_val = None
                else:
                    chosen_val = vals[rng.randint(0, len(vals))]

                s_new, p_new = g_new.step((chosen_type, chosen_val))
                s_orig, p_orig = g_orig.step((chosen_type, chosen_val))
                self.assertEqual(p_new, p_orig)

            self.assertTrue(g_orig.is_over())
            _, w_new, pay_new = g_new.judger.judge_game(g_new)
            _, w_orig, pay_orig = g_orig.judger.judge_game(g_orig)
            self.assertEqual(w_new, w_orig)
            self.assertEqual(pay_new, pay_orig)

    def test_02_dealer_rotation_and_step_back(self):
        """Verify dealer_id=1 gives Seat 1 14 initial tiles, first play turn, and TIANHU."""
        game = MahjongGame(allow_step_back=True, light_state=False)
        game.np_random = np.random.RandomState(77)
        _, pid = game.init_game(dealer_id=1)
        self.assertEqual(pid, 1)
        self.assertEqual(len(game.players[1].hand), 14)
        self.assertEqual(len(game.players[0].hand), 13)

        # Seat 1 defines que, then Seat 0 defines que, then Seat 1 plays first
        game.step((ActionType.ActionTypeDefineQue, 0))
        self.assertEqual(game.get_player_id(), 0)
        game.step_back()
        self.assertEqual(game.get_player_id(), 1)

        game.step((ActionType.ActionTypeDefineQue, 0))
        game.step((ActionType.ActionTypeDefineQue, 1))
        self.assertEqual(game.get_player_id(), 1)

    def test_03_online_vs_offline_encoder_exact_equivalence(self):
        """Verify `encode_from_game(MahjongGame)` matches `parse_laizi_round` bit-for-bit."""
        heur = HeuristicLaiziEngine()
        matched_steps = 0

        for seed in range(15):
            dealer_id = seed % 2
            game = MahjongGame(light_state=False)
            game.np_random = np.random.RandomState(1000 + seed)
            game.init_game(dealer_id=dealer_id)

            init_c0 = [_tile_id_to_raw(c.get_card_id()) for c in game.players[0].hand]
            init_c1 = [_tile_id_to_raw(c.get_card_id()) for c in game.players[1].hand]
            m_oper = []
            online_trace = []

            while not game.is_over():
                pid = game.get_player_id()
                obs, mask = encode_from_game(game, pid)
                acts, _ = heur.react_batch([obs], [mask])
                act_id = acts[0]
                online_trace.append((pid, obs, act_id, mask))

                cur_state = game.get_state(pid)
                pending_kan = game.round.pending_kan_select
                prev_deck_len = len(game.dealer.deck)
                rob_target = (
                    game.players[pid].rob_gong_card.get_card_id()
                    if game.players[pid].rob_gong_card is not None
                    else None
                )
                top_target = (
                    game.dealer.get_table_top().get_card_id()
                    if game.dealer.get_table_top() is not None
                    else None
                )

                if pending_kan is not None:
                    act_type = pending_kan
                    act_val = act_id - ActionLabelRange.ACTION_DISCARD_BEG
                else:
                    act_type, act_val = decode_action(act_id)
                    if act_type == ActionType.ActionTypePong:
                        act_val = cur_state["pong_cards"][0]
                    elif act_type == ActionType.ActionTypeGong:
                        act_val = cur_state["gong_cards"][0]
                    elif act_type == ActionType.ActionTypeConcealedGong:
                        cands = cur_state["concealed_gong_cards"]
                        act_val = cands[0] if len(cands) == 1 else None
                    elif act_type == ActionType.ActionTypeAddGong:
                        cands = cur_state["add_gong_cards"]
                        act_val = cands[0] if len(cands) == 1 else None

                game.step(act_id)
                new_deck_len = len(game.dealer.deck)

                # If step entered pending_kan_select, wait for the 2nd step to emit raw op
                if game.round.pending_kan_select is not None:
                    continue

                if act_type == ActionType.ActionTypeDefineQue:
                    m_oper.append([pid, 57, [[act_val + 1, 1]], []])
                elif act_type == ActionType.ActionTypeDiscard:
                    m_oper.append([pid, 2, [_tile_id_to_raw(act_val)], []])
                    if not game.is_over() and new_deck_len < prev_deck_len:
                        drawn_p = game.get_player_id()
                        drawn_tid = game.players[drawn_p].hand[-1].get_card_id()
                        m_oper.append([drawn_p, 1, [_tile_id_to_raw(drawn_tid)], []])
                    elif game.is_over() and game.round.winner is None:
                        m_oper.append([1 - pid, 9, [], []])
                elif act_type == ActionType.ActionTypePong:
                    m_oper.append([pid, 5, [_tile_id_to_raw(act_val)], []])
                elif act_type == ActionType.ActionTypeGong:
                    m_oper.append([pid, 6, [_tile_id_to_raw(act_val)], []])
                    if not game.is_over() and new_deck_len < prev_deck_len:
                        drawn_tid = game.players[pid].hand[-1].get_card_id()
                        m_oper.append([pid, 1, [_tile_id_to_raw(drawn_tid)], []])
                    elif game.is_over() and game.round.winner is None:
                        m_oper.append([pid, 9, [], []])
                elif act_type == ActionType.ActionTypeConcealedGong:
                    m_oper.append([pid, 13, [_tile_id_to_raw(act_val)] * 4, []])
                    if not game.is_over() and new_deck_len < prev_deck_len:
                        drawn_tid = game.players[pid].hand[-1].get_card_id()
                        m_oper.append([pid, 1, [_tile_id_to_raw(drawn_tid)], []])
                    elif game.is_over() and game.round.winner is None:
                        m_oper.append([pid, 9, [], []])
                elif act_type == ActionType.ActionTypeAddGong:
                    if not game.is_over() and game.get_player_id() == 1 - pid:
                        # Opponent has rob-kong opportunity; defer emitting 11 vs 60 until opponent acts
                        pass
                    else:
                        m_oper.append([pid, 11, [_tile_id_to_raw(act_val)], []])
                        if not game.is_over() and new_deck_len < prev_deck_len:
                            drawn_tid = game.players[pid].hand[-1].get_card_id()
                            m_oper.append([pid, 1, [_tile_id_to_raw(drawn_tid)], []])
                        elif game.is_over() and game.round.winner is None:
                            m_oper.append([pid, 9, [], []])
                elif act_type == ActionType.ActionTypePass:
                    if rob_target is not None:
                        # Opponent passed rob-kong -> emit konger's 11 + replacement draw
                        konger = 1 - pid
                        m_oper.append([konger, 11, [_tile_id_to_raw(rob_target)], []])
                        if not game.is_over() and new_deck_len < prev_deck_len:
                            drawn_tid = game.players[konger].hand[-1].get_card_id()
                            m_oper.append([konger, 1, [_tile_id_to_raw(drawn_tid)], []])
                        elif game.is_over() and game.round.winner is None:
                            m_oper.append([konger, 9, [], []])
                    else:
                        if not game.is_over() and new_deck_len < prev_deck_len:
                            drawn_tid = game.players[pid].hand[-1].get_card_id()
                            m_oper.append([pid, 1, [_tile_id_to_raw(drawn_tid)], []])
                        elif game.is_over() and game.round.winner is None:
                            m_oper.append([pid, 9, [], []])
                elif act_type == ActionType.ActionTypeHu:
                    if rob_target is not None:
                        m_oper.append([pid, 60, [_tile_id_to_raw(rob_target)], []])
                    elif game.round.is_self_drawn:
                        win_tid = game.players[pid].hand[-1].get_card_id()
                        m_oper.append([pid, 8, [_tile_id_to_raw(win_tid)], []])
                    else:
                        m_oper.append([pid, 7, [_tile_id_to_raw(top_target)], []])

            payoffs = game.get_payoffs()
            doc = {
                "m_state": 181,
                "m_zhuang": dealer_id,
                "m_baseScore": 1,
                "m_card0": init_c0,
                "m_card1": init_c1,
                "m_card2": [],
                "m_card3": [],
                "m_oper": m_oper,
                "m_rst": {"m_result": 0, "m_baseScore": 1, "m_score": [payoffs[0], payoffs[1], 0, 0]},
            }
            offline_samples = parse_laizi_round(doc, exchange_mode="post", skip_single_action=False)
            self.assertEqual(len(offline_samples), len(online_trace))
            for (_, obs_on, act_on, mask_on), (obs_off, act_off, mask_off, _, _, _) in zip(
                online_trace, offline_samples
            ):
                self.assertEqual(act_on, act_off)
                np.testing.assert_array_equal(mask_on, mask_off)
                np.testing.assert_allclose(obs_on, obs_off, atol=1e-6)
                matched_steps += 1

        self.assertGreater(matched_steps, 200)

    def test_04_real_laizi_data_and_suit_augmentation(self):
        """Verify real ~/suphx/laizi_data parsing and exact S_3 suit permutation equivariance."""
        data_dir = "/root/suphx/laizi_data"
        self.assertTrue(os.path.isdir(data_dir))
        files = sorted(
            os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".json")
        )[:15]
        self.assertEqual(len(files), 15)

        samples_post = []
        samples_filter = []
        for fp in files:
            samples_post.extend(load_samples_from_file(fp, exchange_mode="post", skip_single_action=False))
            samples_filter.extend(load_samples_from_file(fp, exchange_mode="filter", skip_single_action=False))

        self.assertGreater(len(samples_post), 1000)
        self.assertGreaterEqual(len(samples_post), len(samples_filter))

        self.assertEqual(ACTION_SPACE, 36)
        self.assertEqual(OBS_CHANNELS, 169)
        with self.assertRaises(ValueError):
            encode_action(ActionType.ActionTypeDiscard, GUI_CARD_ID)

        for obs, act, mask, _, _, _ in samples_post[:200]:
            self.assertEqual(obs.shape, (OBS_CHANNELS, NUM_TILES))
            self.assertEqual(mask.shape, (ACTION_SPACE,))
            self.assertTrue(mask[act])

        # Verify permute_sample matches permuting raw document before encoding
        import json

        with open(files[0], "r", encoding="utf-8-sig") as f:
            doc = json.load(f)[0]

        def permute_raw_card(rc, perm):
            if rc[0] == 5:
                return [5, 1]
            if rc[0] in (1, 2, 3):
                return [perm[rc[0] - 1] + 1, rc[1]]
            return rc

        orig_samples = parse_laizi_round(doc, exchange_mode="post", skip_single_action=False)
        self.assertGreater(len(orig_samples), 5)

        for perm in SUIT_PERMUTATIONS[1:]:
            doc_perm = dict(doc)
            doc_perm["m_card0"] = [permute_raw_card(c, perm) for c in doc["m_card0"]]
            doc_perm["m_card1"] = [permute_raw_card(c, perm) for c in doc["m_card1"]]
            new_oper = []
            for op in doc["m_oper"]:
                who, code, cards, extra = op[0], op[1], op[2], op[3:]
                if code == 57:
                    new_cards = [[perm[cards[0][0] - 1] + 1, cards[0][1]]]
                elif code in (1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 58, 60):
                    new_cards = [permute_raw_card(c, perm) for c in cards]
                else:
                    new_cards = cards
                new_oper.append([who, code, new_cards, *extra])
            doc_perm["m_oper"] = new_oper

            raw_perm_samples = parse_laizi_round(doc_perm, exchange_mode="post", skip_single_action=False)
            self.assertEqual(len(raw_perm_samples), len(orig_samples))
            for (o1, a1, m1, _, _, _), (o2, a2, m2, _, _, _) in zip(orig_samples, raw_perm_samples):
                op1, ap1, mp1 = permute_sample(o1, a1, m1, perm)
                self.assertEqual(ap1, a2)
                np.testing.assert_array_equal(mp1, m2)
                np.testing.assert_allclose(op1, o2, atol=1e-6)

    def test_05_cuda_and_cpu_models_and_arena(self):
        """Verify Brain + Policy + ValueHead forward/backward on GPU and Duplicate Arena."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        brain = Brain(conv_channels=64, num_blocks=4, Norm="GN").to(dev)
        policy = CategoricalPolicy().to(dev)
        value = ValueHead().to(dev)

        bsz = 16
        obs = torch.randn(bsz, OBS_CHANNELS, NUM_TILES, device=dev)
        mask = torch.zeros(bsz, ACTION_SPACE, dtype=torch.bool, device=dev)
        mask[:, 0] = True
        mask[:, 9:16] = True

        phi = brain(obs)
        probs = policy(phi, mask)
        v_out = value(phi)

        self.assertEqual(probs.shape, (bsz, ACTION_SPACE))
        self.assertEqual(v_out.shape, (bsz,))
        self.assertTrue(torch.all(probs[~mask] == 0.0))
        np.testing.assert_allclose(probs.sum(dim=-1).detach().cpu().numpy(), np.ones(bsz), atol=1e-5)

        loss = -torch.log(probs[:, 0] + 1e-8).mean() + v_out.pow(2).mean()
        loss.backward()
        for m in (brain, policy, value):
            for p in m.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

        # Heuristic vs Random duplicate arena check
        arena = OneVsOne(parallel_envs=16)
        stat, _ = arena.py_vs_py(
            challenger=HeuristicLaiziEngine(),
            champion=RandomLaiziEngine(seed=7),
            seed_start=500,
            seed_count=20,
        )
        self.assertEqual(stat.games, 40)
        self.assertEqual(stat.pairs, 20)
        self.assertGreater(stat.avg_score, 0.5)

    def test_06_end_to_end_offline_online_server_and_bot(self):
        """Smoke-test Offline Phase 1 -> Online Phase 2 (in-process & TCP) -> 1v1 -> Bot."""
        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "state.pth")
            best_file = os.path.join(tmpdir, "best.pth")
            idx_file = os.path.join(tmpdir, "file_index.pth")
            tb_dir = os.path.join(tmpdir, "tb")
            tp_dir = os.path.join(tmpdir, "train_play")
            test_dir = os.path.join(tmpdir, "test_play")
            buf_dir = os.path.join(tmpdir, "buffer")
            drn_dir = os.path.join(tmpdir, "drain")

            cfg = {
                "control": {
                    "version": 4,
                    "online": False,
                    "state_file": state_file,
                    "best_state_file": best_file,
                    "tensorboard_dir": tb_dir,
                    "device": dev_str,
                    "enable_cudnn_benchmark": False,
                    "enable_amp": False,
                    "enable_compile": False,
                    "batch_size": 32,
                    "opt_step_every": 1,
                    "save_every": 4,
                    "val_every": 4,
                    "val_batches": 2,
                    "test_every": 4,
                    "submit_every": 4,
                    "old_update_every": 4,
                    "max_steps": 4,
                },
                "resnet": {"conv_channels": 64, "num_blocks": 2, "norm": "GN"},
                "dataset": {
                    "data_dir": "/root/suphx/laizi_data",
                    "globs": ["/root/suphx/laizi_data/*.json"],
                    "file_index": idx_file,
                    "exchange_mode": "post",
                    "val_ratio": 0.2,
                    "seed": 42,
                    "max_files": 6,
                    "file_batch_size": 4,
                    "reserve_ratio": 0.0,
                    "shuffle_buffer_size": 128,
                    "num_workers": 0,
                    "num_epochs": 1,
                    "skip_single_action": True,
                    "enable_augmentation": True,
                    "augmented_first": False,
                },
                "policy": {
                    "offline_mode": "awr_value",
                    "awr_beta": 1.0,
                    "awr_clip": 20.0,
                    "value_warmup_steps": 2,
                    "value_coef": 0.5,
                    "detach_value_backbone": False,
                    "online_advantage_mode": "duplicate_value",
                    "entropy_weight": 1e-3,
                    "clip_ratio": 0.2,
                    "dual_clip": 3.0,
                },
                "optim": {
                    "eps": 1e-8,
                    "betas": [0.9, 0.999],
                    "weight_decay": 1e-2,
                    "max_grad_norm": 1.0,
                    "scheduler": {
                        "peak": 3e-4,
                        "final": 3e-5,
                        "warm_up_steps": 2,
                        "max_steps": 20,
                    },
                },
                "train_play": {
                    "default": {
                        "games": 8,
                        "parallel_envs": 8,
                        "log_dir": tp_dir,
                        "repeats": 1,
                        "explore_rate": 1.0,
                    }
                },
                "test_play": {
                    "games": 8,
                    "parallel_envs": 8,
                    "log_dir": test_dir,
                },
                "baseline": {
                    "train": {
                        "type": "checkpoint",
                        "fallback": "heuristic",
                        "device": dev_str,
                        "state_file": best_file,
                    },
                    "test": {
                        "type": "heuristic",
                        "device": dev_str,
                        "state_file": best_file,
                    },
                },
                "online": {
                    "in_process": True,
                    "max_epochs": 1,
                    "history_window": 5,
                    "enable_compile": False,
                    "remote": {"host": "127.0.0.1", "port": 0},
                    "server": {
                        "buffer_dir": buf_dir,
                        "drain_dir": drn_dir,
                        "capacity": 32,
                        "force_sequential": False,
                    },
                },
                "1v1": {
                    "seed_start": 5000,
                    "games_per_iter": 8,
                    "iters": 1,
                    "parallel_envs": 8,
                    "log_dir": os.path.join(tmpdir, "1v1"),
                    "challenger": {
                        "type": "checkpoint",
                        "name": "chal",
                        "device": dev_str,
                        "state_file": best_file,
                        "enable_amp": False,
                    },
                    "champion": {
                        "type": "heuristic",
                        "name": "heur",
                        "device": dev_str,
                        "state_file": best_file,
                        "enable_amp": False,
                    },
                },
            }

            # 1. Offline Phase 1
            res_off = train_offline(cfg)
            self.assertEqual(res_off["steps"], 4)
            self.assertTrue(os.path.exists(state_file))
            self.assertTrue(os.path.exists(best_file))

            # 2. Online Phase 2 (in-process self-play + Dual-Clip PPO)
            cfg["control"]["max_steps"] = 2
            cfg["control"]["save_every"] = 2
            cfg["control"]["test_every"] = 2
            res_on = train_online(cfg)
            self.assertGreaterEqual(res_on["steps"], 1)

            # 3. Distributed TCP Server + Client round-trip check
            server = create_server(cfg)
            port = server.server_address[1]
            cfg["online"]["remote"]["port"] = port
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            try:
                brain, policy_net, value_net = build_models(cfg, torch.device("cpu"))
                remote = ("127.0.0.1", port)
                submit_param_remote(remote, brain, policy_net, value_net, is_idle=True)
                run_client(cfg, max_iters=1)
                drained_dir = drain_remote(remote)
                drained_files = os.listdir(drained_dir)
                self.assertGreater(len(drained_files), 0)
            finally:
                server.shutdown()
                server.server_close()

            # 4. 1v1 Benchmark & Standalone Bot check
            bench_res = run_benchmark(cfg)
            self.assertEqual(bench_res["total_games"], 8)

            bot = LaiziBot(state_file=best_file, device=dev_str)
            g = MahjongGame(light_state=True)
            g.init_game(dealer_id=0)
            act_id, info = bot.act_on_game(g)
            self.assertIn(act_id, (2, 3, 4))
            self.assertEqual(info["type"], "define_que")

    def test_07_multi_kan_two_step_select_parity(self):
        """Verify rare >=2 same-type kong triggers Mortal-style 2-step kan_select identically online & offline."""
        from laizi.game.dealer import MahjongDealer

        # Construct a deterministic deck: Seat 0 gets 4x 1万 (0), 4x 2万 (1), plus non-winning fillers
        # Deal order in init_game(dealer_id=0): 13 to Seat 0, 13 to Seat 1, 1 to Seat 0, then draws
        hand0_ids = [0, 0, 0, 0, 1, 1, 1, 1, 3, 5, 7, 9, 11, 13]
        hand1_ids = [2, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
        draw_seq = [15, 17, 19, 21]

        dealer_helper = MahjongDealer(reset_deck=True)
        # set_deck puts `lis` at the top of the deck to be popped first
        dealer_helper.set_deck(hand0_ids[:13] + hand1_ids + [hand0_ids[13]] + draw_seq)
        custom_deck = dealer_helper.deck

        game = MahjongGame(allow_step_back=True, light_state=False)
        game.init_game(reset_deck=False, initial_deck=custom_deck, dealer_id=0)

        # Both define que = 2 (bamboo)
        obs_q0, mask_q0 = encode_from_game(game, 0)
        game.step(encode_action(ActionType.ActionTypeDefineQue, 2))
        obs_q1, mask_q1 = encode_from_game(game, 1)
        game.step(encode_action(ActionType.ActionTypeDefineQue, 2))

        # Step 1 of own turn: Seat 0 holds 4x tile 0 and 4x tile 1 -> ACTION_CONCEALED_GONG legal
        obs_s1, mask_s1 = encode_from_game(game, 0)
        self.assertTrue(mask_s1[ActionLabelRange.ACTION_CONCEALED_GONG])
        self.assertEqual(obs_s1[166, 0], 1.0)
        self.assertEqual(obs_s1[166, 1], 1.0)
        self.assertEqual(obs_s1[168, 0], 0.0)

        # Choose CONCEALED_GONG -> enters pending_kan_select
        game.step(ActionLabelRange.ACTION_CONCEALED_GONG)
        self.assertEqual(game.round.pending_kan_select, ActionType.ActionTypeConcealedGong)
        self.assertEqual(game.get_player_id(), 0)

        # Step 2: at_kan_select == 1.0 and ONLY tiles 0 and 1 are masked True in slots 9..35
        obs_s2, mask_s2 = encode_from_game(game, 0)
        self.assertEqual(obs_s2[168, 0], 1.0)
        self.assertEqual(int(mask_s2.sum()), 2)
        self.assertTrue(mask_s2[encode_kan_select_tile(0)])
        self.assertTrue(mask_s2[encode_kan_select_tile(1)])

        # Also check step_back restores cleanly from pending_kan_select
        self.assertTrue(game.step_back())
        self.assertIsNone(game.round.pending_kan_select)
        game.step(ActionLabelRange.ACTION_CONCEALED_GONG)

        # Select tile 1 to concealed-kong, then discard tile 13, then terminate as draw
        chosen_kan_tile = 1
        game.step(encode_kan_select_tile(chosen_kan_tile))
        self.assertIsNone(game.round.pending_kan_select)
        drawn_after_kong = game.players[0].hand[-1].get_card_id()
        obs_after, mask_after = encode_from_game(game, 0)
        self.assertEqual(obs_after[168, 0], 0.0)
        self.assertTrue(mask_after[ActionLabelRange.ACTION_CONCEALED_GONG])  # tile 0 still available!

        # Verify offline parser produces exact matching Step 1 & Step 2 observations and masks
        doc = {
            "m_state": 181,
            "m_zhuang": 0,
            "m_baseScore": 1,
            "m_card0": [_tile_id_to_raw(t) for t in hand0_ids],
            "m_card1": [_tile_id_to_raw(t) for t in hand1_ids],
            "m_card2": [],
            "m_card3": [],
            "m_oper": [
                [0, 57, [[3, 1]], []],
                [1, 57, [[3, 1]], []],
                [0, 13, [_tile_id_to_raw(chosen_kan_tile)] * 4, []],
                [0, 1, [_tile_id_to_raw(drawn_after_kong)], []],
                [0, 2, [_tile_id_to_raw(13)], []],
                [1, 9, [], []],
            ],
            "m_rst": {"m_result": 0, "m_baseScore": 1, "m_score": [0, 0, 0, 0]},
        }
        offline = parse_laizi_round(doc, exchange_mode="post", skip_single_action=False)
        # Expected sequence: que0, que1, s1(CONCEALED_GONG), s2(kan_select tile 1), after_kong(discard 13)
        self.assertEqual(len(offline), 5)
        self.assertEqual(offline[2][1], ActionLabelRange.ACTION_CONCEALED_GONG)
        self.assertEqual(offline[3][1], encode_kan_select_tile(chosen_kan_tile))
        np.testing.assert_array_equal(offline[2][2], mask_s1)
        np.testing.assert_allclose(offline[2][0], obs_s1, atol=1e-6)
        np.testing.assert_array_equal(offline[3][2], mask_s2)
        np.testing.assert_allclose(offline[3][0], obs_s2, atol=1e-6)
        np.testing.assert_array_equal(offline[4][2], mask_after)
        np.testing.assert_allclose(offline[4][0], obs_after, atol=1e-6)

        # Also verify permute_sample works cleanly on 2nd-step kan_select sample
        perm = (1, 2, 0)
        o_p, a_p, m_p = permute_sample(obs_s2, encode_kan_select_tile(1), mask_s2, perm)
        self.assertEqual(a_p, encode_kan_select_tile(permute_tile_id(1, perm)))
        self.assertTrue(m_p[a_p])
        self.assertEqual(o_p[168, 0], 1.0)
        self.assertEqual(o_p[166, permute_tile_id(0, perm)], 1.0)
        self.assertEqual(o_p[166, permute_tile_id(1, perm)], 1.0)

    def test_08_no_opponent_pass_leak_online_and_offline(self):
        """Verify opponent PASS (discard & rob-kong) never leaks into viewer obs while self PASS is kept."""
        import json
        from laizi.game.dealer import MahjongDealer

        # 1. Online discard PASS: swap 2 hidden tiles of Seat 1 so Seat 1 can pong tile 0 (and passes) vs cannot
        def run_discard_pass_game(p1_hand):
            p0_hand = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            draws = [16, 17, 25, 26]
            d = MahjongDealer(reset_deck=True)
            d.set_deck(p0_hand[:13] + p1_hand + [p0_hand[13]] + draws)
            g = MahjongGame(light_state=False)
            g.init_game(reset_deck=False, initial_deck=d.deck, dealer_id=0)
            g.step((ActionType.ActionTypeDefineQue, 2))
            g.step((ActionType.ActionTypeDefineQue, 2))
            g.step((ActionType.ActionTypeDiscard, 0))
            return g

        g_pass = run_discard_pass_game([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        g_nopass = run_discard_pass_game([1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])

        self.assertIn(ActionType.ActionTypePass, g_pass.get_legal_actions(g_pass.get_state(1)))
        self.assertNotIn(ActionType.ActionTypePass, g_nopass.get_legal_actions(g_nopass.get_state(1)))
        g_pass.step((ActionType.ActionTypePass, None))

        # Seat 1 MUST still see its own PASS in slot 0 (ch 137 == 1, ch 138 == 0)
        obs_p1_after_pass, _ = encode_from_game(g_pass, 1)
        self.assertEqual(obs_p1_after_pass[137, 0], 1.0)
        self.assertEqual(obs_p1_after_pass[138, 0], 0.0)
        self.assertEqual(obs_p1_after_pass[131, 0], 1.0)

        g_pass.step((ActionType.ActionTypeDiscard, 16))
        g_nopass.step((ActionType.ActionTypeDiscard, 16))
        obs_p0_pass, _ = encode_from_game(g_pass, 0)
        obs_p0_nopass, _ = encode_from_game(g_nopass, 0)
        np.testing.assert_array_equal(obs_p0_pass, obs_p0_nopass)

        # 2. Online rob-kong PASS: Seat 0 does AddGong(0); Seat 1 tenpai (passes rob-kong) vs non-tenpai
        def run_robkong_pass_game(p1_13):
            p0_h = [0, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
            draws = [0, 15, 0, 16]
            d = MahjongDealer(reset_deck=True)
            d.set_deck(p0_h[:13] + p1_13 + [p0_h[13]] + draws)
            g = MahjongGame(light_state=False)
            g.init_game(reset_deck=False, initial_deck=d.deck, dealer_id=0)
            g.step((ActionType.ActionTypeDefineQue, 2))
            g.step((ActionType.ActionTypeDefineQue, 2))
            g.step((ActionType.ActionTypeDiscard, 14))
            g.step((ActionType.ActionTypeDiscard, 0))
            g.step((ActionType.ActionTypePong, 0))
            g.step((ActionType.ActionTypeDiscard, 13))
            if ActionType.ActionTypePass in g.get_legal_actions(g.get_state(1)):
                g.step((ActionType.ActionTypePass, None))
            g.step((ActionType.ActionTypeDiscard, 15))
            g.step((ActionType.ActionTypeAddGong, 0))
            return g

        g_rk_pass = run_robkong_pass_game([1, 2, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7])
        g_rk_no = run_robkong_pass_game([1, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11])
        self.assertEqual(g_rk_pass.get_player_id(), 1)
        g_rk_pass.step((ActionType.ActionTypePass, None))
        self.assertEqual(g_rk_pass.get_player_id(), 0)
        self.assertEqual(g_rk_no.get_player_id(), 0)
        obs_rk_pass, _ = encode_from_game(g_rk_pass, 0)
        obs_rk_no, _ = encode_from_game(g_rk_no, 0)
        np.testing.assert_array_equal(obs_rk_pass, obs_rk_no)

        # 3. Offline replay: swapping opponent's 2 hidden tiles yields identical Seat 0 observations
        def make_offline_doc(p1_hand):
            p0_hand = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            return {
                "m_state": 181,
                "m_zhuang": 0,
                "m_baseScore": 1,
                "m_card0": [_tile_id_to_raw(t) for t in p0_hand],
                "m_card1": [_tile_id_to_raw(t) for t in p1_hand],
                "m_card2": [],
                "m_card3": [],
                "m_oper": [
                    [0, 57, [[3, 1]], []],
                    [1, 57, [[3, 1]], []],
                    [0, 2, [_tile_id_to_raw(0)], []],
                    [1, 1, [_tile_id_to_raw(16)], []],
                    [1, 2, [_tile_id_to_raw(16)], []],
                    [0, 1, [_tile_id_to_raw(17)], []],
                    [0, 2, [_tile_id_to_raw(17)], []],
                    [1, 9, [], []],
                ],
                "m_rst": {"m_result": 0, "m_baseScore": 1, "m_score": [0, 0, 0, 0]},
            }

        s0_pass = parse_laizi_round(
            make_offline_doc([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            target_seats=(0,),
            skip_single_action=False,
        )
        s0_nopass = parse_laizi_round(
            make_offline_doc([1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            target_seats=(0,),
            skip_single_action=False,
        )
        self.assertEqual(len(s0_pass), len(s0_nopass))
        for (o1, a1, m1, *_), (o2, a2, m2, *_) in zip(s0_pass, s0_nopass):
            self.assertEqual(a1, a2)
            np.testing.assert_array_equal(m1, m2)
            np.testing.assert_array_equal(o1, o2)

        # 4. Real dataset check: zero opponent PASS exposed, while self PASS is preserved
        data_dir = "/root/suphx/laizi_data"
        if os.path.isdir(data_dir):
            files = sorted(
                os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".json")
            )[:30]
            self_pass_seen = 0
            for fp in files:
                with open(fp, "r", encoding="utf-8-sig") as f:
                    rounds = json.load(f)
                for doc in rounds:
                    for obs, *_ in parse_laizi_round(doc, exchange_mode="post", skip_single_action=True):
                        self.assertFalse(obs[137, 0] > 0.5 and obs[138, 0] > 0.5)
                        self.assertFalse(obs[145, 0] > 0.5 and obs[146, 0] > 0.5)
                        if (obs[137, 0] > 0.5 and obs[138, 0] < 0.5) or (
                            obs[145, 0] > 0.5 and obs[146, 0] < 0.5
                        ):
                            self_pass_seen += 1
            self.assertGreater(self_pass_seen, 0)

    def test_09_behavior_log_prob_and_async_ppo_consumer(self):
        """Verify true mixture behavior log_prob in engine and per-sample consumption in async PPO."""
        import math
        import socket
        from laizi.common import recv_msg, send_msg
        from laizi.engine import LaiziMortalEngine

        class FixedBrain(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(x.shape[0], 1024, device=x.device)

        class FixedPolicy(torch.nn.Module):
            def __init__(self, p0: float, p1: float):
                super().__init__()
                self.l0 = math.log(p0)
                self.l1 = math.log(p1)

            def forward_logits(self, phi, mask):
                logits = torch.full((phi.shape[0], mask.shape[1]), -torch.inf, device=phi.device)
                logits[:, 0] = self.l0
                logits[:, 1] = self.l1
                return logits

        obs = np.zeros((OBS_CHANNELS, NUM_TILES), dtype=np.float32)
        mask = np.zeros(ACTION_SPACE, dtype=bool)
        mask[0] = True
        mask[1] = True

        # 1. explore_rate=0.5 with p=(0.8, 0.2) -> mu=(0.9, 0.1)
        torch.manual_seed(123)
        eng_mix = LaiziMortalEngine(FixedBrain(), FixedPolicy(0.8, 0.2), explore_rate=0.5)
        acts, logps = eng_mix.react_batch([obs] * 4000, [mask] * 4000)
        acts_arr = np.asarray(acts)
        logps_arr = np.asarray(logps)
        self.assertGreater((acts_arr == 0).sum(), 0)
        self.assertGreater((acts_arr == 1).sum(), 0)
        self.assertAlmostEqual(float(np.mean(acts_arr == 0)), 0.9, delta=0.025)
        np.testing.assert_allclose(
            np.exp(logps_arr[acts_arr == 0]), 0.9, atol=1e-5
        )
        np.testing.assert_allclose(
            np.exp(logps_arr[acts_arr == 1]), 0.1, atol=1e-5
        )

        # 2. Exact tie p=(0.5, 0.5) with explore_rate=0.5 -> argmax picks 0 -> mu=(0.75, 0.25)
        torch.manual_seed(456)
        eng_tie = LaiziMortalEngine(FixedBrain(), FixedPolicy(0.5, 0.5), explore_rate=0.5)
        acts_t, logps_t = eng_tie.react_batch([obs] * 2000, [mask] * 2000)
        acts_t = np.asarray(acts_t)
        logps_t = np.asarray(logps_t)
        np.testing.assert_allclose(np.exp(logps_t[acts_t == 0]), 0.75, atol=1e-5)
        np.testing.assert_allclose(np.exp(logps_t[acts_t == 1]), 0.25, atol=1e-5)

        # 3. explore_rate=1.0 -> pure policy probs (0.8, 0.2)
        eng_pure = LaiziMortalEngine(FixedBrain(), FixedPolicy(0.8, 0.2), explore_rate=1.0)
        acts_p, logps_p = eng_pure.react_batch([obs] * 1000, [mask] * 1000)
        acts_p = np.asarray(acts_p)
        logps_p = np.asarray(logps_p)
        np.testing.assert_allclose(np.exp(logps_p[acts_p == 0]), 0.8, atol=1e-5)
        np.testing.assert_allclose(np.exp(logps_p[acts_p == 1]), 0.2, atol=1e-5)

        # 4. explore_rate=0.0 -> deterministic greedy -> behavior prob 1.0 (logp=0.0)
        eng_greedy = LaiziMortalEngine(FixedBrain(), FixedPolicy(0.8, 0.2), explore_rate=0.0)
        acts_g, logps_g = eng_greedy.react_batch([obs] * 16, [mask] * 16)
        self.assertTrue(all(a == 0 for a in acts_g))
        np.testing.assert_allclose(logps_g, 0.0, atol=1e-6)

        # 5. Async PPO trainer (in_process=False) consumes per-sample log_probs from shards
        def run_async_step_with_logp_shift(tmpdir: str, init_ckpt: dict, shard_data: dict, shift: float):
            sub = os.path.join(tmpdir, f"run_{shift}")
            os.makedirs(sub, exist_ok=True)
            state_file = os.path.join(sub, "state.pth")
            best_file = os.path.join(sub, "best.pth")
            torch.save(init_ckpt, state_file)
            cfg = {
                "control": {
                    "version": 4,
                    "online": True,
                    "state_file": state_file,
                    "best_state_file": best_file,
                    "tensorboard_dir": os.path.join(sub, "tb"),
                    "device": "cpu",
                    "enable_cudnn_benchmark": False,
                    "enable_amp": False,
                    "enable_compile": False,
                    "batch_size": 16,
                    "opt_step_every": 1,
                    "save_every": 1,
                    "test_every": 100,
                    "submit_every": 10,
                    "max_steps": 1,
                },
                "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"},
                "dataset": {
                    "skip_single_action": True,
                    "shuffle_buffer_size": 1,
                    "num_workers": 0,
                    "num_epochs": 1,
                    "enable_augmentation": False,
                    "augmented_first": False,
                    "seed": 42,
                },
                "policy": {
                    "online_advantage_mode": "return",
                    "entropy_weight": 0.0,
                    "clip_ratio": 0.2,
                    "dual_clip": 3.0,
                    "value_coef": 0.0,
                    "detach_value_backbone": False,
                },
                "optim": {
                    "eps": 1e-8,
                    "betas": [0.9, 0.999],
                    "weight_decay": 0.0,
                    "max_grad_norm": 0.0,
                    "scheduler": {
                        "peak": 1e-2,
                        "final": 1e-2,
                        "warm_up_steps": 0,
                        "max_steps": 10,
                    },
                },
                "train_play": {
                    "default": {
                        "games": 4,
                        "parallel_envs": 4,
                        "log_dir": os.path.join(sub, "tp"),
                        "repeats": 1,
                        "explore_rate": 0.5,
                    }
                },
                "test_play": {
                    "games": 4,
                    "parallel_envs": 4,
                    "log_dir": os.path.join(sub, "testp"),
                },
                "baseline": {
                    "train": {"type": "heuristic", "device": "cpu"},
                    "test": {"type": "heuristic", "device": "cpu"},
                },
                "online": {
                    "in_process": False,
                    "max_epochs": 1,
                    "history_window": 5,
                    "enable_compile": False,
                    "remote": {"host": "127.0.0.1", "port": 0},
                    "server": {
                        "buffer_dir": os.path.join(sub, "buf"),
                        "drain_dir": os.path.join(sub, "drn"),
                        "capacity": 16,
                        "force_sequential": False,
                    },
                },
            }

            server = create_server(cfg)
            port = server.server_address[1]
            cfg["online"]["remote"]["port"] = port
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            try:
                shard_path = os.path.join(sub, "rollout_test.npz")
                np.savez_compressed(
                    shard_path,
                    obs=shard_data["obs"],
                    actions=shard_data["actions"],
                    masks=shard_data["masks"],
                    returns=shard_data["returns"],
                    duplicate_diffs=shard_data["duplicate_diffs"],
                    log_probs=shard_data["log_probs"] + shift,
                )
                with open(shard_path, "rb") as f:
                    raw = f.read()
                with socket.socket() as conn:
                    conn.connect(("127.0.0.1", port))
                    send_msg(
                        conn,
                        {"type": "submit_replay", "logs": {"rollout_test.npz": raw}, "param_version": 1},
                    )
                    _ = recv_msg(conn)

                torch.manual_seed(999)
                res = train_online(cfg)
                self.assertEqual(res["steps"], 1)
                loaded = torch.load(state_file, weights_only=False, map_location="cpu")
                return loaded["policy_net"]["fc2.weight"].clone()
            finally:
                server.shutdown()
                server.server_close()

        with tempfile.TemporaryDirectory() as tmpdir:
            torch.manual_seed(7)
            init_cfg = {"control": {"version": 4}, "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"}}
            b0, p0, v0 = build_models(init_cfg, torch.device("cpu"))
            b0.eval()
            p0.eval()
            n_samp = 16
            rng = np.random.RandomState(7)
            s_obs = rng.randn(n_samp, OBS_CHANNELS, NUM_TILES).astype(np.float32)
            s_masks = np.zeros((n_samp, ACTION_SPACE), dtype=bool)
            s_masks[:, 9:13] = True
            with torch.no_grad():
                logits0 = p0.forward_logits(b0(torch.from_numpy(s_obs)), torch.from_numpy(s_masks))
                dist0 = torch.distributions.Categorical(logits=logits0)
                s_acts = np.array([9 + (i % 4) for i in range(n_samp)], dtype=np.int64)
                s_logps = dist0.log_prob(torch.from_numpy(s_acts)).numpy().astype(np.float32)
            s_rets = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_samp)], dtype=np.float32)
            shard_data = {
                "obs": s_obs,
                "actions": s_acts,
                "masks": s_masks,
                "returns": s_rets,
                "duplicate_diffs": s_rets,
                "log_probs": s_logps,
            }
            init_ckpt = {
                "mortal": b0.state_dict(),
                "policy_net": p0.state_dict(),
                "value_net": v0.state_dict(),
                "steps": 0,
                "timestamp": 0.0,
                "config": {"control": {"online": False}},
            }
            # Run A: shift=0.0 (on-policy ratio=1.0 -> unclipped gradient)
            w_on = run_async_step_with_logp_shift(tmpdir, init_ckpt, shard_data, shift=0.0)
            # Run B: shift=-5.0 (ratio=exp(5) >> 1+clip_ratio & >> dual_clip -> fully clipped gradient!)
            w_clipped = run_async_step_with_logp_shift(tmpdir, init_ckpt, shard_data, shift=-5.0)
            w_init = p0.state_dict()["fc2.weight"]
            # On-policy run updates policy_net; fully clipped ratio leaves policy_net unchanged
            self.assertGreater(float((w_on - w_init).abs().max().item()), 1e-4)
            self.assertLess(float((w_clipped - w_init).abs().max().item()), 1e-6)

    def test_10_dealer_first_turn_focus_tile_empty(self):
        """Verify dealer turn-1 focus_tile (ch 159) is empty online & offline, while later draws populate it."""
        import json

        # 1. Online check for both dealer_id=0 and dealer_id=1
        for dealer_id in (0, 1):
            g = MahjongGame(light_state=False)
            g.np_random = np.random.RandomState(2026 + dealer_id)
            g.init_game(dealer_id=dealer_id)
            g.step((ActionType.ActionTypeDefineQue, 0))
            g.step((ActionType.ActionTypeDefineQue, 1))
            self.assertEqual(g.get_player_id(), dealer_id)
            obs_t1, mask_t1 = encode_from_game(g, dealer_id)
            self.assertEqual(obs_t1[11, 0], 1.0)
            self.assertEqual(obs_t1[155, 0], 1.0)
            self.assertEqual(float(obs_t1[159].sum()), 0.0)

            # Play a discard and advance until dealer draws a real tile
            disc_actions = np.flatnonzero(
                mask_t1[ActionLabelRange.ACTION_DISCARD_BEG : ActionLabelRange.ACTION_DISCARD_END + 1]
            )
            g.step(int(ActionLabelRange.ACTION_DISCARD_BEG + disc_actions[0]))
            saw_later_draw = False
            for _ in range(10):
                if g.is_over():
                    break
                pid = g.get_player_id()
                obs_cur, mask_cur = encode_from_game(g, pid)
                if pid == dealer_id and obs_cur[158, 0] < 0.5 and not g.players[dealer_id].discard_only:
                    expected_tid = g.players[dealer_id].last_drawn_card_id
                    self.assertIsNotNone(expected_tid)
                    self.assertEqual(float(obs_cur[159].sum()), 1.0)
                    self.assertEqual(obs_cur[159, expected_tid], 1.0)
                    saw_later_draw = True
                    break
                # Pick PASS if available else first legal discard
                if mask_cur[ActionLabelRange.ACTION_PASS]:
                    g.step(ActionLabelRange.ACTION_PASS)
                else:
                    d_acts = np.flatnonzero(
                        mask_cur[ActionLabelRange.ACTION_DISCARD_BEG : ActionLabelRange.ACTION_DISCARD_END + 1]
                    )
                    if d_acts.size > 0:
                        g.step(int(ActionLabelRange.ACTION_DISCARD_BEG + d_acts[0]))
                    else:
                        g.step(int(np.flatnonzero(mask_cur)[0]))
            self.assertTrue(saw_later_draw)

        # 2. Offline check on real replays (both exchange-three and non-exchange rounds)
        data_dir = "/root/suphx/laizi_data"
        if os.path.isdir(data_dir):
            files = sorted(
                os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".json")
            )[:30]
            checked_ex = 0
            checked_noex = 0
            later_self_draws_with_focus = 0
            for fp in files:
                with open(fp, "r", encoding="utf-8-sig") as f:
                    rounds = json.load(f)
                for doc in rounds:
                    samples = parse_laizi_round(doc, exchange_mode="post", skip_single_action=False)
                    if len(samples) < 3:
                        continue
                    obs_t1 = samples[2][0]
                    if obs_t1[8, 0] < 0.5 and obs_t1[11, 0] > 0.5 and obs_t1[155, 0] > 0.5:
                        self.assertEqual(float(obs_t1[159].sum()), 0.0)
                        if has_exchange_three(doc):
                            checked_ex += 1
                        else:
                            checked_noex += 1
                    for obs, *_ in samples[3:]:
                        # Non-response, non-define_que, non-first-action turn
                        if obs[8, 0] < 0.5 and obs[158, 0] < 0.5 and obs[155, 0] < 0.5 and obs[159].sum() > 0:
                            later_self_draws_with_focus += 1
            self.assertGreater(checked_ex, 0)
            self.assertGreater(checked_noex, 0)
            self.assertGreater(later_self_draws_with_focus, 100)

    def test_11_force_sequential_no_deadlock_and_lockstep(self):
        """Verify force_sequential=True never deadlocks when shards/round < min_drain_shards and blocks during train."""
        import socket
        from laizi.common import recv_msg, send_msg

        with tempfile.TemporaryDirectory() as tmpdir:
            buf_dir = os.path.join(tmpdir, "buf")
            drn_dir = os.path.join(tmpdir, "drn")
            cfg = {
                "control": {
                    "version": 4,
                    "online": True,
                    "state_file": os.path.join(tmpdir, "state.pth"),
                    "best_state_file": os.path.join(tmpdir, "best.pth"),
                    "tensorboard_dir": os.path.join(tmpdir, "tb"),
                    "device": "cpu",
                    "enable_cudnn_benchmark": False,
                    "enable_amp": False,
                    "enable_compile": False,
                    "batch_size": 16,
                    "opt_step_every": 1,
                    "save_every": 100,
                    "test_every": 100,
                    "submit_every": 100,
                    "max_steps": 0,
                },
                "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"},
                "dataset": {
                    "skip_single_action": True,
                    "shuffle_buffer_size": 64,
                    "num_workers": 0,
                    "num_epochs": 1,
                    "enable_augmentation": False,
                    "augmented_first": False,
                    "seed": 42,
                },
                "policy": {
                    "online_advantage_mode": "duplicate_value",
                    "entropy_weight": 1e-3,
                    "clip_ratio": 0.2,
                    "dual_clip": 3.0,
                    "value_coef": 0.5,
                    "detach_value_backbone": False,
                },
                "optim": {
                    "eps": 1e-8,
                    "betas": [0.9, 0.999],
                    "weight_decay": 1e-2,
                    "max_grad_norm": 1.0,
                    "scheduler": {
                        "peak": 3e-4,
                        "final": 3e-5,
                        "warm_up_steps": 0,
                        "max_steps": 20,
                    },
                },
                "train_play": {
                    "default": {
                        "games": 4,
                        "parallel_envs": 4,
                        "log_dir": os.path.join(tmpdir, "tp"),
                        "repeats": 1,
                        "explore_rate": 1.0,
                    }
                },
                "test_play": {
                    "games": 4,
                    "parallel_envs": 4,
                    "log_dir": os.path.join(tmpdir, "testp"),
                },
                "baseline": {
                    "train": {"type": "heuristic", "device": "cpu"},
                    "test": {"type": "heuristic", "device": "cpu"},
                },
                "online": {
                    "in_process": False,
                    "max_epochs": 2,
                    "history_window": 5,
                    "enable_compile": False,
                    "remote": {"host": "127.0.0.1", "port": 0},
                    "server": {
                        "buffer_dir": buf_dir,
                        "drain_dir": drn_dir,
                        "capacity": 8,
                        "min_drain_shards": 2,
                        "force_sequential": True,
                    },
                },
            }

            server = create_server(cfg)
            port = server.server_address[1]
            cfg["online"]["remote"]["port"] = port
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()

            def rpc(payload):
                with socket.socket() as conn:
                    conn.connect(("127.0.0.1", port))
                    send_msg(conn, payload)
                    return recv_msg(conn)

            try:
                # 1. Protocol-level check: 1 shard/round < min_drain_shards=2 does NOT deadlock
                brain, policy_net, value_net = build_models(cfg, torch.device("cpu"))
                submit_param_remote(("127.0.0.1", port), brain, policy_net, value_net, is_idle=True)

                r1 = rpc({"type": "get_param", "param_version": -1})
                self.assertEqual(r1["status"], "ok")
                self.assertEqual(r1["param_version"], 1)

                # Submit 1 shard (< min_drain_shards=2): drain must wait, client must still be allowed to sample
                rpc({"type": "submit_replay", "logs": {"s1.npz": b"a"}, "param_version": 1})
                self.assertEqual(rpc({"type": "drain"})["count"], 0)
                r2 = rpc({"type": "get_param", "param_version": 1})
                self.assertEqual(r2["status"], "ok")

                # Submit 2nd shard (== min_drain_shards=2): client pauses (overflow), drain succeeds & marks busy
                rpc({"type": "submit_replay", "logs": {"s2.npz": b"b"}, "param_version": 1})
                self.assertEqual(rpc({"type": "get_param", "param_version": 1})["status"], "samples overflow")
                d_rsp = rpc({"type": "drain"})
                self.assertEqual(d_rsp["count"], 2)

                # While trainer is busy (even after buffer_size == 0 or mid-epoch is_idle=False submit), client waits
                self.assertEqual(rpc({"type": "get_param", "param_version": 1})["status"], "trainer is busy")
                submit_param_remote(("127.0.0.1", port), brain, policy_net, value_net, is_idle=False)
                self.assertEqual(rpc({"type": "get_param", "param_version": 1})["status"], "trainer is busy")

                # Trainer finishes epoch (is_idle=True): client unblocks with latest param_version
                submit_param_remote(("127.0.0.1", port), brain, policy_net, value_net, is_idle=True)
                r3 = rpc({"type": "get_param", "param_version": 1})
                self.assertEqual(r3["status"], "ok")
                self.assertEqual(r3["param_version"], 3)

                # 2. End-to-end 2-epoch lockstep run with 1 client (4 games -> 1 shard/round, min_drain_shards=2)
                trainer_res = {}
                trainer_err = []

                def run_trainer_thread():
                    try:
                        trainer_res.update(train_online(cfg))
                    except Exception as ex:
                        trainer_err.append(ex)

                t_trainer = threading.Thread(target=run_trainer_thread, daemon=True)
                t_trainer.start()
                # 2 epochs * 2 shards/epoch = 4 client rollouts
                run_client(cfg, max_iters=4)
                t_trainer.join(timeout=30.0)
                self.assertFalse(t_trainer.is_alive(), "force_sequential trainer deadlocked")
                self.assertEqual(trainer_err, [])
                self.assertEqual(trainer_res.get("epochs"), 2)
                self.assertGreater(trainer_res.get("steps", 0), 0)
            finally:
                server.shutdown()
                server.server_close()

    def test_12_cpu_device_fallback_for_opponents_and_trainers(self):
        """Verify CUDA->CPU fallback applies uniformly to trainers, baseline opponents, 1v1, and bot."""
        from unittest.mock import patch
        from laizi.common import resolve_device
        from laizi.engine import load_engine_from_spec
        from laizi.player import TestPlayer, TrainPlayer

        with tempfile.TemporaryDirectory() as tmpdir:
            best_file = os.path.join(tmpdir, "best.pth")
            init_cfg = {
                "control": {"version": 4},
                "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"},
            }
            b, p, v = build_models(init_cfg, torch.device("cpu"))
            torch.save(
                {
                    "mortal": b.state_dict(),
                    "policy_net": p.state_dict(),
                    "value_net": v.state_dict(),
                    "config": init_cfg,
                },
                best_file,
            )

            with patch("torch.cuda.is_available", return_value=False):
                self.assertEqual(resolve_device("cuda:0"), torch.device("cpu"))
                self.assertEqual(resolve_device("CUDA:0"), torch.device("cpu"))
                self.assertEqual(resolve_device(torch.device("cuda:0")), torch.device("cpu"))

                eng = load_engine_from_spec(
                    {
                        "type": "checkpoint",
                        "state_file": best_file,
                        "device": "cuda:0",
                        "enable_amp": True,
                        "name": "opp",
                    }
                )
                self.assertEqual(eng.device, torch.device("cpu"))
                self.assertFalse(eng.enable_amp)

                cfg = {
                    "control": {"version": 4, "enable_amp": True, "device": "cuda:0"},
                    "train_play": {
                        "default": {
                            "games": 2,
                            "parallel_envs": 2,
                            "log_dir": os.path.join(tmpdir, "tp"),
                            "repeats": 1,
                            "explore_rate": 1.0,
                        }
                    },
                    "test_play": {
                        "games": 2,
                        "parallel_envs": 2,
                        "log_dir": os.path.join(tmpdir, "testp"),
                    },
                    "baseline": {
                        "train": {
                            "type": "checkpoint",
                            "state_file": best_file,
                            "device": "cuda:0",
                        },
                        "test": {
                            "type": "checkpoint",
                            "state_file": best_file,
                            "device": "cuda:0",
                        },
                    },
                }
                tp = TrainPlayer(cfg)
                self.assertEqual(tp.baseline_engine.device, torch.device("cpu"))
                testp = TestPlayer(cfg)
                self.assertEqual(testp.baseline_engine.device, torch.device("cpu"))

                bot = LaiziBot(state_file=best_file, device="cuda:0")
                self.assertEqual(bot.engine.device, torch.device("cpu"))
                g = MahjongGame(light_state=True)
                g.init_game(dealer_id=0)
                act_id, _ = bot.act_on_game(g)
                self.assertIn(act_id, (2, 3, 4))

    def test_13_max_steps_precheck_and_offline_resume_progress(self):
        """Verify max_steps precheck prevents extra updates on restart and offline resume continues progress."""
        from laizi.dataset import LaiziFileDatasetsIter, build_or_load_file_index

        data_dir = "/root/suphx/laizi_data"
        self.assertTrue(os.path.isdir(data_dir))

        # 1. Direct LaiziFileDatasetsIter deterministic chunk+sample resume parity (crossing chunk boundary)
        all_files = sorted(
            os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".json")
        )[:6]
        ds_full = LaiziFileDatasetsIter(
            all_files,
            file_batch_size=2,
            reserve_ratio=0.0,
            num_epochs=1,
            enable_augmentation=False,
            shuffle=True,
            seed=123,
            return_progress=True,
        )
        full_items = list(ds_full)
        self.assertGreater(len(full_items), 300)

        # Resume in 3 segments crossing chunk boundary: [0:50], [50:260], [260:end]
        collected = []
        cur_pass, cur_file_idx, cur_skip = 0, 0, 0
        for limit in (50, 210, len(full_items)):
            ds_part = LaiziFileDatasetsIter(
                all_files,
                file_batch_size=2,
                reserve_ratio=0.0,
                num_epochs=1,
                enable_augmentation=False,
                shuffle=True,
                seed=123,
                start_pass=cur_pass,
                start_file_idx=cur_file_idx,
                start_skip_samples=cur_skip,
                return_progress=True,
            )
            chunk_counts = {(cur_pass, cur_file_idx): cur_skip} if cur_skip > 0 else {}
            watermark = (cur_pass, cur_file_idx)
            taken = 0
            for item in ds_part:
                collected.append(item[:6])
                _, p_idx, f_idx = item[6], item[7], item[8]
                pos = (p_idx, f_idx)
                chunk_counts[pos] = chunk_counts.get(pos, 0) + 1
                if pos > watermark:
                    watermark = pos
                    for k in list(chunk_counts):
                        if k < watermark:
                            del chunk_counts[k]
                taken += 1
                if taken >= limit:
                    break
            cur_pass, cur_file_idx = watermark
            cur_skip = sum(chunk_counts.values())

        self.assertEqual(len(collected), len(full_items))
        for a, b in zip(collected, full_items):
            self.assertEqual(a[1], b[1])
            np.testing.assert_array_equal(a[0], b[0])

        # 2. Offline & Online max_steps precheck + offline split-vs-continuous resume parity
        with tempfile.TemporaryDirectory() as tmpdir:
            def make_cfg(sub: str, max_steps: int, num_workers: int = 0):
                d = os.path.join(tmpdir, sub)
                return {
                    "control": {
                        "version": 4,
                        "online": False,
                        "state_file": os.path.join(d, "state.pth"),
                        "best_state_file": os.path.join(d, "best.pth"),
                        "tensorboard_dir": os.path.join(d, "tb"),
                        "device": "cpu",
                        "enable_cudnn_benchmark": False,
                        "enable_amp": False,
                        "enable_compile": False,
                        "batch_size": 16,
                        "opt_step_every": 1,
                        "save_every": 100,
                        "val_every": 100,
                        "val_batches": 1,
                        "test_every": 100,
                        "submit_every": 100,
                        "max_steps": max_steps,
                    },
                    "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"},
                    "dataset": {
                        "data_dir": data_dir,
                        "globs": [os.path.join(data_dir, "*.json")],
                        "file_index": os.path.join(tmpdir, "shared_index.pth"),
                        "exchange_mode": "post",
                        "val_ratio": 0.2,
                        "seed": 42,
                        "max_files": 6,
                        "file_batch_size": 2,
                        "reserve_ratio": 0.0,
                        "shuffle_buffer_size": 64,
                        "num_workers": num_workers,
                        "num_epochs": 1,
                        "skip_single_action": True,
                        "enable_augmentation": False,
                        "augmented_first": False,
                    },
                    "policy": {
                        "offline_mode": "bc",
                        "awr_beta": 1.0,
                        "awr_clip": 20.0,
                        "value_warmup_steps": 2,
                        "value_coef": 0.5,
                        "detach_value_backbone": False,
                        "online_advantage_mode": "duplicate_value",
                        "entropy_weight": 1e-3,
                        "clip_ratio": 0.2,
                        "dual_clip": 3.0,
                    },
                    "optim": {
                        "eps": 1e-8,
                        "betas": [0.9, 0.999],
                        "weight_decay": 1e-2,
                        "max_grad_norm": 1.0,
                        "scheduler": {
                            "peak": 1e-3,
                            "final": 1e-4,
                            "warm_up_steps": 0,
                            "max_steps": 20,
                        },
                    },
                    "train_play": {
                        "default": {
                            "games": 4,
                            "parallel_envs": 4,
                            "log_dir": os.path.join(d, "tp"),
                            "repeats": 1,
                            "explore_rate": 1.0,
                        }
                    },
                    "test_play": {
                        "games": 4,
                        "parallel_envs": 4,
                        "log_dir": os.path.join(d, "testp"),
                    },
                    "baseline": {
                        "train": {"type": "heuristic", "device": "cpu"},
                        "test": {"type": "heuristic", "device": "cpu"},
                    },
                    "online": {
                        "in_process": True,
                        "max_epochs": 5,
                        "history_window": 5,
                        "enable_compile": False,
                        "remote": {"host": "127.0.0.1", "port": 0},
                        "server": {
                            "buffer_dir": os.path.join(d, "buf"),
                            "drain_dir": os.path.join(d, "drn"),
                            "capacity": 8,
                            "min_drain_shards": 2,
                            "force_sequential": False,
                        },
                    },
                }

            # Uninterrupted 6-step offline run
            torch.manual_seed(777)
            cfg_cont = make_cfg("cont", max_steps=6, num_workers=0)
            res_cont = train_offline(cfg_cont)
            self.assertEqual(res_cont["steps"], 6)
            w_cont = torch.load(cfg_cont["control"]["state_file"], weights_only=False)["policy_net"]["fc2.weight"]

            # Split offline run: 0->3, then restart at max_steps=3 (must be a no-op!), then 3->6
            torch.manual_seed(777)
            cfg_split = make_cfg("split", max_steps=3, num_workers=0)
            res_s1 = train_offline(cfg_split)
            self.assertEqual(res_s1["steps"], 3)
            ckpt_s1 = torch.load(cfg_split["control"]["state_file"], weights_only=False)
            self.assertIn("data_progress", ckpt_s1)
            self.assertEqual(ckpt_s1["data_progress"]["skip_samples"], 48)
            ts_s1 = ckpt_s1["timestamp"]

            # Restart with max_steps=3 -> must NOT run another step or overwrite checkpoint
            res_noop = train_offline(cfg_split)
            self.assertEqual(res_noop["steps"], 3)
            ckpt_noop = torch.load(cfg_split["control"]["state_file"], weights_only=False)
            self.assertEqual(ckpt_noop["steps"], 3)
            self.assertEqual(ckpt_noop["timestamp"], ts_s1)

            # Resume 3->6 -> must match continuous 6-step run bit-for-bit!
            cfg_split["control"]["max_steps"] = 6
            res_s2 = train_offline(cfg_split)
            self.assertEqual(res_s2["steps"], 6)
            w_split = torch.load(cfg_split["control"]["state_file"], weights_only=False)["policy_net"]["fc2.weight"]
            torch.testing.assert_close(w_split, w_cont, atol=1e-6, rtol=1e-6)

            # Multi-worker offline resume smoke test (0->2->4 with num_workers=2)
            cfg_mw = make_cfg("mw", max_steps=2, num_workers=2)
            self.assertEqual(train_offline(cfg_mw)["steps"], 2)
            cfg_mw["control"]["max_steps"] = 4
            self.assertEqual(train_offline(cfg_mw)["steps"], 4)

            # Online max_steps precheck: run to step 2, then restart with max_steps=2 (must be a no-op!)
            cfg_on = make_cfg("online", max_steps=2, num_workers=0)
            res_on1 = train_online(cfg_on)
            self.assertEqual(res_on1["steps"], 2)
            ckpt_on1 = torch.load(cfg_on["control"]["state_file"], weights_only=False)
            ts_on1 = ckpt_on1["timestamp"]
            w_on1 = ckpt_on1["policy_net"]["fc2.weight"].clone()
            self.assertIn("online_progress", ckpt_on1)

            res_on_noop = train_online(cfg_on)
            self.assertEqual(res_on_noop["steps"], 2)
            self.assertEqual(res_on_noop["epochs"], 0)
            ckpt_on_noop = torch.load(cfg_on["control"]["state_file"], weights_only=False)
            self.assertEqual(ckpt_on_noop["steps"], 2)
            self.assertEqual(ckpt_on_noop["timestamp"], ts_on1)
            torch.testing.assert_close(ckpt_on_noop["policy_net"]["fc2.weight"], w_on1)

    def test_14_online_adv_modes_per_batch_norm_and_grad_accum(self):
        """Verify duplicate_value target alignment, stale-stats immunity, and opt_step_every > 1 flushing."""
        import socket
        import warnings
        from laizi.common import recv_msg, send_msg

        with tempfile.TemporaryDirectory() as tmpdir:
            def run_single_shard(sub: str, adv_mode: str, init_ckpt: dict, shard: dict, opt_every: int = 1, max_steps: int = 1):
                d = os.path.join(tmpdir, sub)
                os.makedirs(d, exist_ok=True)
                sf = os.path.join(d, "state.pth")
                bf = os.path.join(d, "best.pth")
                torch.save(init_ckpt, sf)
                cfg = {
                    "control": {
                        "version": 4,
                        "online": True,
                        "state_file": sf,
                        "best_state_file": bf,
                        "tensorboard_dir": os.path.join(d, "tb"),
                        "device": "cpu",
                        "enable_cudnn_benchmark": False,
                        "enable_amp": False,
                        "enable_compile": False,
                        "batch_size": 8,
                        "opt_step_every": opt_every,
                        "save_every": opt_every * 10,
                        "test_every": opt_every * 10,
                        "submit_every": opt_every * 10,
                        "max_steps": max_steps,
                    },
                    "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"},
                    "dataset": {
                        "skip_single_action": True,
                        "shuffle_buffer_size": 1,
                        "num_workers": 0,
                        "num_epochs": 1,
                        "enable_augmentation": False,
                        "augmented_first": False,
                        "seed": 42,
                    },
                    "policy": {
                        "online_advantage_mode": adv_mode,
                        "entropy_weight": 0.0,
                        "clip_ratio": 0.2,
                        "dual_clip": 3.0,
                        "value_coef": 1.0,
                        "detach_value_backbone": False,
                    },
                    "optim": {
                        "eps": 1e-8,
                        "betas": [0.9, 0.999],
                        "weight_decay": 0.0,
                        "max_grad_norm": 1.0,
                        "scheduler": {
                            "peak": 1e-2,
                            "final": 1e-2,
                            "warm_up_steps": 0,
                            "max_steps": 20,
                        },
                    },
                    "train_play": {
                        "default": {
                            "games": 4,
                            "parallel_envs": 4,
                            "log_dir": os.path.join(d, "tp"),
                            "repeats": 1,
                            "explore_rate": 1.0,
                        }
                    },
                    "test_play": {
                        "games": 4,
                        "parallel_envs": 4,
                        "log_dir": os.path.join(d, "testp"),
                    },
                    "baseline": {
                        "train": {"type": "heuristic", "device": "cpu"},
                        "test": {"type": "heuristic", "device": "cpu"},
                    },
                    "online": {
                        "in_process": False,
                        "max_epochs": 1,
                        "history_window": 5,
                        "enable_compile": False,
                        "remote": {"host": "127.0.0.1", "port": 0},
                        "server": {
                            "buffer_dir": os.path.join(d, "buf"),
                            "drain_dir": os.path.join(d, "drn"),
                            "capacity": 8,
                            "min_drain_shards": 1,
                            "force_sequential": False,
                        },
                    },
                }
                server = create_server(cfg)
                port = server.server_address[1]
                cfg["online"]["remote"]["port"] = port
                srv_t = threading.Thread(target=server.serve_forever, daemon=True)
                srv_t.start()
                try:
                    sp = os.path.join(d, "shard.npz")
                    np.savez_compressed(sp, **shard)
                    with open(sp, "rb") as f:
                        raw = f.read()
                    with socket.socket() as conn:
                        conn.connect(("127.0.0.1", port))
                        send_msg(conn, {"type": "submit_replay", "logs": {"shard.npz": raw}, "param_version": 1})
                        _ = recv_msg(conn)
                    torch.manual_seed(101)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        res = train_online(cfg)
                    lr_warns = [
                        w for w in caught
                        if "lr_scheduler.step()" in str(w.message)
                    ]
                    self.assertEqual(lr_warns, [], f"Unexpected lr_scheduler warning: {lr_warns}")
                    return res, torch.load(sf, weights_only=False, map_location="cpu")
                finally:
                    server.shutdown()
                    server.server_close()

            torch.manual_seed(11)
            init_cfg = {"control": {"version": 4}, "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"}}
            b0, p0, v0 = build_models(init_cfg, torch.device("cpu"))
            b0.eval(); p0.eval(); v0.eval()
            n_samp = 24
            rng = np.random.RandomState(11)
            s_obs = rng.randn(n_samp, OBS_CHANNELS, NUM_TILES).astype(np.float32)
            s_masks = np.zeros((n_samp, ACTION_SPACE), dtype=bool)
            s_masks[:, 9:13] = True
            with torch.no_grad():
                logits0 = p0.forward_logits(b0(torch.from_numpy(s_obs)), torch.from_numpy(s_masks))
                dist0 = torch.distributions.Categorical(logits=logits0)
                s_acts = np.array([9 + (i % 4) for i in range(n_samp)], dtype=np.int64)
                s_logps = dist0.log_prob(torch.from_numpy(s_acts)).numpy().astype(np.float32)

            # Returns are strongly positive (+10), while dup_diffs are strongly negative (-10)
            shard = {
                "obs": s_obs,
                "actions": s_acts,
                "masks": s_masks,
                "returns": np.full(n_samp, 10.0, dtype=np.float32),
                "duplicate_diffs": np.array([-10.0 if i % 2 == 0 else -8.0 for i in range(n_samp)], dtype=np.float32),
                "log_probs": s_logps,
            }
            base_ckpt = {
                "mortal": b0.state_dict(),
                "policy_net": p0.state_dict(),
                "value_net": v0.state_dict(),
                "steps": 0,
                "timestamp": 0.0,
                "config": {"control": {"online": False}},
            }

            # 1. duplicate_value fits ValueHead toward dup_diffs (~ -9), while value fits returns (~ +10)
            _, ckpt_dv = run_single_shard("dv", "duplicate_value", base_ckpt, shard, opt_every=1, max_steps=3)
            _, ckpt_val = run_single_shard("val", "value", base_ckpt, shard, opt_every=1, max_steps=3)
            b_dv, _, v_dv = build_models(init_cfg, torch.device("cpu"))
            b_dv.load_state_dict(ckpt_dv["mortal"]); v_dv.load_state_dict(ckpt_dv["value_net"])
            b_val, _, v_val = build_models(init_cfg, torch.device("cpu"))
            b_val.load_state_dict(ckpt_val["mortal"]); v_val.load_state_dict(ckpt_val["value_net"])
            with torch.no_grad():
                pred_dv = float(v_dv(b_dv(torch.from_numpy(s_obs))).mean().item())
                pred_val = float(v_val(b_val(torch.from_numpy(s_obs))).mean().item())
            self.assertLess(pred_dv, 0.0)
            self.assertGreater(pred_val, 0.0)

            # 2. Stale shared_stats from an old online checkpoint does NOT poison per-batch PPO advantages
            shard_var = dict(shard)
            shard_var["returns"] = np.array([4.0 if i % 2 == 0 else -4.0 for i in range(n_samp)], dtype=np.float32)
            _, ckpt_seed_on = run_single_shard("seed_on", "value", base_ckpt, shard_var, opt_every=1, max_steps=1)
            ckpt_clean_stats = dict(ckpt_seed_on)
            ckpt_clean_stats["steps"] = 0
            ckpt_clean_stats["shared_stats"] = {"count": 0, "mean": 0.0, "variance": 0.0, "std_dev": 1.0}
            ckpt_stale_stats = dict(ckpt_seed_on)
            ckpt_stale_stats["steps"] = 0
            ckpt_stale_stats["shared_stats"] = {"count": 1_000_000, "mean": 100.0, "variance": 1.0, "std_dev": 1.0}
            _, ckpt_fresh = run_single_shard("fresh", "value", ckpt_clean_stats, shard_var, opt_every=1, max_steps=1)
            _, ckpt_stale = run_single_shard("stale", "value", ckpt_stale_stats, shard_var, opt_every=1, max_steps=1)
            torch.testing.assert_close(
                ckpt_fresh["policy_net"]["fc2.weight"],
                ckpt_stale["policy_net"]["fc2.weight"],
                atol=1e-6,
                rtol=1e-6,
            )

            # 3. Gradient accumulation (opt_step_every=2, 3 micro-batches): flushes trailing partial batch & steps scheduler twice
            res_acc, ckpt_acc = run_single_shard("accum", "value", base_ckpt, shard_var, opt_every=2, max_steps=3)
            self.assertEqual(res_acc["steps"], 3)
            # 2 full micro-batches -> 1 opt step + 1 trailing micro-batch flushed -> 2nd opt step
            self.assertEqual(ckpt_acc["scheduler"]["last_epoch"], 2)

    def test_15_multi_client_isolation_atomic_save_and_bot_kong_value(self):
        """Verify concurrent clients isolate log_dir/seeds, atomic save, no Manager leak, and bot kong value."""
        import multiprocessing
        from laizi.common import atomic_copy_file, atomic_torch_save
        from laizi.player import TrainPlayer
        from laizi.reward_calculator import create_shared_stats, reset_shared_stats

        # 1. create_shared_stats must NOT spawn multiprocessing child processes
        before_children = len(multiprocessing.active_children())
        ss = create_shared_stats()
        after_children = len(multiprocessing.active_children())
        self.assertEqual(before_children, after_children)
        ss["count"].value = 10
        ss["mean"].value = 5.0
        reset_shared_stats(ss)
        self.assertEqual(ss["count"].value, 0)
        self.assertEqual(ss["mean"].value, 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 2. Atomic save & copy leave no temp files and write valid checkpoints
            p1 = os.path.join(tmpdir, "a.pth")
            p2 = os.path.join(tmpdir, "b.pth")
            atomic_torch_save({"k": 123}, p1)
            atomic_copy_file(p1, p2)
            self.assertEqual(torch.load(p2, weights_only=True)["k"], 123)
            leftovers = [f for f in os.listdir(tmpdir) if f.startswith(".tmp_")]
            self.assertEqual(leftovers, [])

            # 3. Concurrent multi-client sampling sharing the same config log_dir must not race or collide seeds
            shared_tp_dir = os.path.join(tmpdir, "shared_tp")
            cfg = {
                "control": {"version": 4, "enable_amp": False, "device": "cpu"},
                "resnet": {"conv_channels": 32, "num_blocks": 1, "norm": "GN"},
                "train_play": {
                    "default": {
                        "games": 4,
                        "parallel_envs": 4,
                        "log_dir": shared_tp_dir,
                        "repeats": 1,
                        "explore_rate": 1.0,
                        "seed_start": 10000,
                    }
                },
                "baseline": {"train": {"type": "heuristic", "device": "cpu"}},
                "online": {
                    "history_window": 5,
                    "enable_compile": False,
                    "remote": {"host": "127.0.0.1", "port": 0},
                    "server": {
                        "buffer_dir": os.path.join(tmpdir, "buf"),
                        "drain_dir": os.path.join(tmpdir, "drn"),
                        "capacity": 32,
                        "min_drain_shards": 2,
                        "force_sequential": False,
                    },
                },
            }
            tp_a = TrainPlayer(cfg, randomize_seed=True)
            tp_b = TrainPlayer(cfg, randomize_seed=True)
            self.assertNotEqual(tp_a.log_dir, tp_b.log_dir)
            self.assertNotEqual(tp_a.train_seed, tp_b.train_seed)
            tp_a.cleanup()
            tp_b.cleanup()

            server = create_server(cfg)
            port = server.server_address[1]
            cfg["online"]["remote"]["port"] = port
            srv_t = threading.Thread(target=server.serve_forever, daemon=True)
            srv_t.start()
            try:
                b, p, v = build_models(cfg, torch.device("cpu"))
                submit_param_remote(("127.0.0.1", port), b, p, v, is_idle=True)
                errs = []

                def worker_fn(wid):
                    try:
                        run_client(cfg, max_iters=2, worker_id=wid)
                    except Exception as ex:
                        errs.append(ex)

                t1 = threading.Thread(target=worker_fn, args=("w1",))
                t2 = threading.Thread(target=worker_fn, args=("w2",))
                t1.start(); t2.start()
                t1.join(timeout=30.0); t2.join(timeout=30.0)
                self.assertEqual(errs, [])
                drained_dir = drain_remote(("127.0.0.1", port))
                self.assertEqual(len(os.listdir(drained_dir)), 4)
                # Worker private dirs cleaned up after exit
                self.assertFalse(os.path.exists(os.path.join(shared_tp_dir, "w1")))
                self.assertFalse(os.path.exists(os.path.join(shared_tp_dir, "w2")))
            finally:
                server.shutdown()
                server.server_close()

        # 4. LaiziBot.act_on_obs resolves unique concealed/add kong tile ID (and None when >= 2 candidates)
        class ConstActionEngine:
            def __init__(self, act_id: int):
                self.act_id = act_id

            def react_batch(self, obs_list, mask_list):
                return [self.act_id] * len(obs_list), [-0.1] * len(obs_list)

        bot = LaiziBot.__new__(LaiziBot)
        mask = np.ones(ACTION_SPACE, dtype=bool)

        obs_1_ankan = np.zeros((OBS_CHANNELS, NUM_TILES), dtype=np.float32)
        obs_1_ankan[166, 5] = 1.0
        bot.engine = ConstActionEngine(ActionLabelRange.ACTION_CONCEALED_GONG)
        _, info = bot.act_on_obs(obs_1_ankan, mask)
        self.assertEqual(info["type"], "concealed_gong")
        self.assertEqual(info["value"], 5)

        obs_2_ankan = obs_1_ankan.copy()
        obs_2_ankan[166, 8] = 1.0
        _, info = bot.act_on_obs(obs_2_ankan, mask)
        self.assertEqual(info["type"], "concealed_gong")
        self.assertIsNone(info["value"])

        obs_1_addkan = np.zeros((OBS_CHANNELS, NUM_TILES), dtype=np.float32)
        obs_1_addkan[167, 12] = 1.0
        bot.engine = ConstActionEngine(ActionLabelRange.ACTION_ADD_GONG)
        _, info = bot.act_on_obs(obs_1_addkan, mask)
        self.assertEqual(info["type"], "add_gong")
        self.assertEqual(info["value"], 12)

        obs_2_addkan = obs_1_addkan.copy()
        obs_2_addkan[167, 14] = 1.0
        _, info = bot.act_on_obs(obs_2_addkan, mask)
        self.assertEqual(info["type"], "add_gong")
        self.assertIsNone(info["value"])


if __name__ == "__main__":
    unittest.main()
