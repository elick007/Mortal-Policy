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


if __name__ == "__main__":
    unittest.main()
