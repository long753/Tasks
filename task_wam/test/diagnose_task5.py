"""Targeted offline and closed-loop diagnostics for LIBERO-Spatial Task 5 ("bowl on the ramekin")."""

import argparse
import importlib.util
import json
import random
import sys
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/eval"))

from task_wam.data import (
    CONTROL_HZ,
    dataset_layout,
    denormalize_actions,
    history_offsets,
    load_episodes,
    normalize_actions,
    normalize_state,
    task_names,
    window_observations,
)
from task_wam.flow import euler_sample
from task_wam.policy import ObservationHistory, WAMPolicy


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_script", ROOT / "scripts/eval/eval.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _first_grasp_step(actions: torch.Tensor) -> int:
    closed = (actions[:, 6] > 0).nonzero().flatten()
    return int(closed[0].item()) if len(closed) else min(40, len(actions) - 1)


@torch.no_grad()
def test1_text_sensitivity(policy: WAMPolicy, by_task: dict, val_ids: set[int]) -> dict:
    """Measure MiniLM prompt similarity and action shift when swapping Task 5 vs Task 1 prompts."""
    prompts = {idx: by_task[idx][0].task for idx in sorted(by_task)}
    idx_list = sorted(prompts)
    tokens, valid = policy.encoders.text([prompts[i] for i in idx_list])
    pooled = F.normalize((tokens * valid[..., None]).sum(1) / valid.sum(1, keepdim=True), dim=-1)
    sim_matrix = (pooled @ pooled.T).cpu()

    # idx 32 = "on the ramekin" (sim task 5), idx 37 = "next to the ramekin" (sim task 1), idx 35 = "on the cookie box"
    t_on, t_next, t_cookie = 32, 37, 35
    emb_map = {idx: (tokens[i : i + 1], valid[i : i + 1]) for i, idx in enumerate(idx_list)}
    emb_zero = (torch.zeros_like(tokens[:1]), valid[:1])
    pool_map = {idx: pooled[i : i + 1] for i, idx in enumerate(idx_list)}

    offsets = history_offsets(policy.model.history_length, policy.model.history_stride)
    results = {
        "cos_on_vs_next_to_ramekin": float(F.cosine_similarity(pool_map[t_on], pool_map[t_next]).item()),
        "cos_on_ramekin_vs_on_cookie_box": float(F.cosine_similarity(pool_map[t_on], pool_map[t_cookie]).item()),
        "min_pairwise_cos_in_spatial": float(sim_matrix.min().item()),
    }

    for label, task_idx, alt_idx in (("task5_on_ramekin", t_on, t_next), ("task1_next_to_ramekin", t_next, t_on)):
        val_eps = [e for e in by_task[task_idx] if e.index in val_ids]
        diffs_swap, diffs_cookie, diffs_zero, mse_true, mse_swap = [], [], [], [], []
        for ep in val_eps:
            assert ep.actions is not None
            g_step = _first_grasp_step(ep.actions)
            for t in sorted({0, max(0, g_step - 16), max(0, g_step - 8), g_step}):
                if t + policy.model.horizon > len(ep.actions):
                    continue
                item = window_observations(ep, t, None, offsets)
                imgs = policy.encoders.images(item["images"].unsqueeze(0).to(policy.device))
                st = normalize_state(item["state"].unsqueeze(0).to(policy.device), policy.stats)
                cur, prop = policy.model.observe(
                    imgs, st, item["times"].unsqueeze(0).to(policy.device), item["valid"].unsqueeze(0).to(policy.device)
                )
                gt = ep.actions[t : t + policy.model.horizon].to(policy.device)

                seed = 1000 + ep.index * 100 + t

                def sample_with(txt_emb, cur=cur, prop=prop, seed=seed):
                    gen = torch.Generator(device=policy.device).manual_seed(seed)
                    ctx = policy.model.condition(cur, prop, *txt_emb)
                    norm_a = policy.model.sample_actions(ctx, 8, gen)[0]
                    return denormalize_actions(norm_a, policy.stats)

                a_true = sample_with(emb_map[task_idx])
                a_swap = sample_with(emb_map[alt_idx])
                a_cookie = sample_with(emb_map[t_cookie])
                a_zero = sample_with(emb_zero)

                diffs_swap.append((a_true[:, :3] - a_swap[:, :3]).norm(dim=-1).mean().item())
                diffs_cookie.append((a_true[:, :3] - a_cookie[:, :3]).norm(dim=-1).mean().item())
                diffs_zero.append((a_true[:, :3] - a_zero[:, :3]).norm(dim=-1).mean().item())
                mse_true.append(F.mse_loss(a_true[:, :3], gt[:, :3]).item())
                mse_swap.append(F.mse_loss(a_swap[:, :3], gt[:, :3]).item())

        results[label] = {
            "windows": len(mse_true),
            "xyz_l2_diff_swap_on_vs_next": float(np.mean(diffs_swap)),
            "xyz_l2_diff_vs_cookie_box": float(np.mean(diffs_cookie)),
            "xyz_l2_diff_vs_zero_text": float(np.mean(diffs_zero)),
            "xyz_mse_true_prompt": float(np.mean(mse_true)),
            "xyz_mse_swapped_prompt": float(np.mean(mse_swap)),
        }
    return results


@torch.no_grad()
def test2_per_task_offline_errors(policy: WAMPolicy, by_task: dict, split: dict) -> pd.DataFrame:
    """Compare train vs val action prediction errors across all 10 spatial tasks, focusing on approach/grasp."""
    offsets = history_offsets(policy.model.history_length, policy.model.history_stride)
    rows = []
    for task_idx in sorted(by_task):
        prompt = by_task[task_idx][0].task
        txt = policy.encode_task(prompt)
        for phase in ("train", "val"):
            ids = set(split[phase])
            eps = [e for e in by_task[task_idx] if e.index in ids and e.actions is not None and len(e.actions) > 12]
            rng = random.Random(42 + task_idx)
            chosen = eps if phase == "val" else rng.sample(eps, min(8, len(eps)))
            norm_mses, approach_xyz_mses, grip_accs, grasp_z = [], [], [], []
            for ep in chosen:
                assert ep.actions is not None
                g_step = _first_grasp_step(ep.actions)
                grasp_z.append(float(ep.state[g_step, 2].item()))
                probe_ts = sorted({0, g_step // 2, max(0, g_step - 6), g_step, min(len(ep.actions) - 8, g_step + 20)})
                for t in probe_ts:
                    item = window_observations(ep, t, None, offsets)
                    imgs = policy.encoders.images(item["images"].unsqueeze(0).to(policy.device))
                    st = normalize_state(item["state"].unsqueeze(0).to(policy.device), policy.stats)
                    cur, prop = policy.model.observe(
                        imgs,
                        st,
                        item["times"].unsqueeze(0).to(policy.device),
                        item["valid"].unsqueeze(0).to(policy.device),
                    )
                    gen = torch.Generator(device=policy.device).manual_seed(500 + ep.index * 100 + t)
                    pred_norm = policy.sample_actions(cur, prop, txt, 8, generator=gen)[0]
                    gt_raw = ep.actions[t : t + 8].to(policy.device)
                    gt_norm = normalize_actions(gt_raw, policy.stats)
                    norm_mses.append(F.mse_loss(pred_norm, gt_norm).item())
                    if t <= g_step:
                        pred_raw = denormalize_actions(pred_norm, policy.stats)
                        approach_xyz_mses.append(F.mse_loss(pred_raw[:2, :3], gt_raw[:2, :3]).item())
                        grip_accs.append(float(((pred_raw[:2, 6] > 0) == (gt_raw[:2, 6] > 0)).float().mean().item()))
            rows.append(
                {
                    "dataset_task_index": task_idx,
                    "task": prompt,
                    "split": phase,
                    "episodes_total": len([e for e in by_task[task_idx] if e.index in ids]),
                    "mean_grasp_z_m": float(np.mean(grasp_z)),
                    "norm_action_mse": float(np.mean(norm_mses)),
                    "approach_xyz_raw_mse": float(np.mean(approach_xyz_mses)),
                    "approach_gripper_acc": float(np.mean(grip_accs)),
                }
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def test3_spatial_grid_probe(policy: WAMPolicy, by_task: dict, split: dict) -> dict:
    """Compare 4x4 vs 8x8 vs 16x16 main-camera pooled DINOv3 tokens for localizing 3D grasp target XYZ from t=0."""
    enc = policy.encoders
    vision = enc.vision
    train_ids, val_ids = set(split["train"]), set(split["val"])

    samples = {"train": [], "val": []}
    for task_idx, eps in sorted(by_task.items()):
        for ep in eps:
            assert ep.actions is not None
            group = "train" if ep.index in train_ids else ("val" if ep.index in val_ids else None)
            if group is None:
                continue
            g_step = _first_grasp_step(ep.actions)
            t0_main = window_observations(ep, 0, None)["images"][0]  # [3, H, W] main view at t=0
            grasp_xyz = ep.state[g_step, :3]
            samples[group].append((task_idx, t0_main, grasp_xyz))

    def extract_grids(items):
        grids = {4: [], 8: [], 16: []}
        for start in range(0, len(items), 32):
            imgs = torch.stack([x[1] for x in items[start : start + 32]]).to(policy.device)
            vals = enc.processor(imgs, input_data_format="channels_first", return_tensors="pt", device=policy.device)[
                "pixel_values"
            ]
            h = vals.size(-2) // enc.patch_size[0]
            w = vals.size(-1) // enc.patch_size[1]
            with torch.autocast(policy.device.type, torch.bfloat16, enabled=policy.device.type == "cuda"):
                toks = vision(pixel_values=vals).last_hidden_state[:, -(h * w) :].float()
            fmap = toks.transpose(1, 2).unflatten(-1, (h, w))
            for g in (4, 8, 16):
                pooled = F.adaptive_avg_pool2d(fmap, g).flatten(2).transpose(1, 2)
                if enc.projection is not None:
                    pooled = pooled @ enc.projection.float().to(policy.device)
                pooled = F.normalize(pooled, dim=-1).flatten(1)
                grids[g].append(pooled.cpu())
        return {g: torch.cat(parts) for g, parts in grids.items()}

    x_tr = extract_grids(samples["train"])
    x_va = extract_grids(samples["val"])
    y_tr = torch.stack([s[2] for s in samples["train"]])
    y_va = torch.stack([s[2] for s in samples["val"]])
    tasks_va = np.array([s[0] for s in samples["val"]])

    probe_out = {}
    for g in (4, 8, 16):
        ftr = F.normalize(x_tr[g], dim=-1)
        fva = F.normalize(x_va[g], dim=-1)
        mean_f = ftr.mean(0, keepdim=True)
        Xc = ftr - mean_f
        Xvc = fva - mean_f
        K = Xc @ Xc.T
        K.diagonal().add_(1.0)
        alpha = torch.linalg.solve(K, y_tr - y_tr.mean(0))
        pred = Xvc @ (Xc.T @ alpha) + y_tr.mean(0)
        err_cm = 100.0 * (pred - y_va).norm(dim=-1).numpy()
        z_err_cm = 100.0 * (pred[:, 2] - y_va[:, 2]).abs().numpy()
        mask_t5 = tasks_va == 32
        mask_t1 = tasks_va == 37
        probe_out[f"grid_{g}x{g}"] = {
            "overall_grasp_xyz_err_cm": float(err_cm.mean()),
            "task5_on_ramekin_xyz_err_cm": float(err_cm[mask_t5].mean()),
            "task5_on_ramekin_z_err_cm": float(z_err_cm[mask_t5].mean()),
            "task1_next_to_ramekin_xyz_err_cm": float(err_cm[mask_t1].mean()),
        }
    return probe_out


def test4_closed_loop_ablations(
    policy: WAMPolicy, eval_mod, by_task: dict, output: Path, episodes: int = 10
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run 6 zero-retraining closed-loop inference variants on Task 5 with MuJoCo 3D grasp/object tracking."""
    eval_mod.configure_libero()
    from imageio.v2 import get_writer
    from lerobot.processor.env_processor import LiberoProcessorStep
    from libero.libero import benchmark

    with redirect_stdout(StringIO()):
        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    processor = LiberoProcessorStep()
    prompt_t5 = suite.get_task(5).language
    prompt_t1 = suite.get_task(1).language
    txt_t5 = policy.encode_task(prompt_t5)
    txt_t1 = policy.encode_task(prompt_t1)

    # Save visual t=0 comparison: 4 train dataset frames vs 4 simulator init_state frames for Task 5
    sim_t0_imgs = []
    for ep in range(4):
        with closing(eval_mod.make_env(suite, 5, 42 + ep)) as env:
            env.init_state_id = ep
            obs, _ = env.reset(seed=42 + ep)
            sim_t0_imgs.append(eval_mod._camera_views(obs)[0])
    train_t0_imgs = [window_observations(e, 0, None)["images"][0].permute(1, 2, 0).numpy() for e in by_task[32][:4]]
    canvas = Image.new("RGB", (4 * 200, 2 * 220), "white")
    draw = ImageDraw.Draw(canvas)
    for col in range(4):
        for row, (title, arr) in enumerate(
            (("Dataset train t=0", train_t0_imgs[col]), ("Sim reset t=0", sim_t0_imgs[col]))
        ):
            draw.text((col * 200 + 6, row * 220 + 4), f"{title} #{col}", fill="black")
            canvas.paste(Image.fromarray(arr).resize((192, 192)), (col * 200 + 4, row * 220 + 22))
    canvas.save(output / "task5_train_vs_sim_t0.png")

    # Measure physics drift of the bowl on the ramekin during LiberoEnv.reset() (num_steps_wait=10 in MuJoCo 3.8)
    reset_drifts = []
    for ep in range(episodes):
        with closing(eval_mod.make_env(suite, 5, 42 + ep)) as env:
            sim = env._env.sim
            bowl_id = sim.model.body_name2id("akita_black_bowl_1_main")
            ram_id = sim.model.body_name2id("glazed_rim_porcelain_ramekin_1_main")
            env._env.set_init_state(env._init_states[ep])
            b_raw = sim.data.body_xpos[bowl_id].copy()
            r_raw = sim.data.body_xpos[ram_id].copy()
            env.init_state_id = ep
            env.reset(seed=42 + ep)
            sim = env._env.sim
            b_rst = sim.data.body_xpos[bowl_id].copy()
            r_rst = sim.data.body_xpos[ram_id].copy()
            reset_drifts.append(
                {
                    "raw_xy_bowl_ram_cm": float(100 * np.linalg.norm(b_raw[:2] - r_raw[:2])),
                    "post_reset_xy_bowl_ram_cm": float(100 * np.linalg.norm(b_rst[:2] - r_rst[:2])),
                    "raw_bowl_z_m": float(b_raw[2]),
                    "post_reset_bowl_z_m": float(b_rst[2]),
                    "reset_bowl_slip_3d_cm": float(100 * np.linalg.norm(b_rst - b_raw)),
                }
            )
    drift_summary = {k: float(np.mean([d[k] for d in reset_drifts])) for k in reset_drifts[0]}

    arms = [
        ("1_baseline", txt_t5, 8, 2, 1, False),
        ("2_swap_prompt_task1", txt_t1, 8, 2, 1, False),
        ("3_mean_sample_8", txt_t5, 8, 2, 8, False),
        ("4_ode_steps_16", txt_t5, 16, 2, 1, False),
        ("5_replan_1", txt_t5, 8, 1, 1, False),
        ("6_replan_1_mean_4", txt_t5, 8, 1, 4, False),
        ("7_stable_bowl_like_train", txt_t5, 8, 2, 1, True),
    ]

    video_dir = output / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for arm_name, txt_emb, ode_steps, replan, n_samples, stabilize_init in arms:
        arm_succ = 0
        for ep in range(episodes):
            seed = 42 + ep
            with closing(eval_mod.make_env(suite, 5, seed)) as env:
                random.seed(seed)
                torch.manual_seed(seed)
                sim = env._env.sim
                bowl_id = sim.model.body_name2id("akita_black_bowl_1_main")
                ram_id = sim.model.body_name2id("glazed_rim_porcelain_ramekin_1_main")
                plate_id = sim.model.body_name2id("plate_1_main")
                j_id = int(sim.model.body_jntadr[bowl_id])
                qadr = int(sim.model.jnt_qposadr[j_id])
                vadr = int(sim.model.jnt_dofadr[j_id])
                env._env.set_init_state(env._init_states[ep])
                raw_bowl_qpos = sim.data.qpos[qadr : qadr + 7].copy()

                env.init_state_id = ep
                obs, _ = env.reset(seed=seed)
                sim = env._env.sim
                released = not stabilize_init
                if stabilize_init:
                    sim.data.qpos[qadr : qadr + 7] = raw_bowl_qpos
                    sim.data.qvel[vadr : vadr + 6] = 0.0
                    sim.forward()
                    obs = env._format_raw_obs(env._env.env._get_observations(force_update=True))

                bowl_init = sim.data.body_xpos[bowl_id].copy()
                ram_init = sim.data.body_xpos[ram_id].copy()
                plate_pos = sim.data.body_xpos[plate_id].copy()

                history = ObservationHistory(policy, replan)
                rng = torch.Generator(device=policy.device).manual_seed(3 * seed)
                save_vid = ep < 2 and arm_name in (
                    "1_baseline",
                    "5_replan_1",
                    "6_replan_1_mean_4",
                    "7_stable_bowl_like_train",
                )
                vid_path = video_dir / f"{arm_name}_ep{ep:02d}.mp4" if save_vid else None
                writer = get_writer(vid_path, fps=CONTROL_HZ) if vid_path else None
                if writer is not None:
                    writer.append_data(np.concatenate(eval_mod._camera_views(obs), axis=1))

                step = 0
                success = False
                first_grasp = None
                max_bowl_dz = 0.0
                max_ram_dz = 0.0
                min_bowl_z = float(bowl_init[2])
                ram_near_plate = False

                try:
                    while step < 280:
                        with torch.inference_mode():
                            images, state = eval_mod.policy_inputs(obs, processor)
                            cur, prop = history.observe(images, state, step / CONTROL_HZ)
                            features, visible = policy.model.condition(cur, prop, *txt_emb)
                            ctx = (features.expand(n_samples, -1, -1), visible.expand(n_samples, -1))
                            noise = torch.randn(n_samples, policy.model.horizon, 7, device=policy.device, generator=rng)
                            chunk = euler_sample(policy.model, noise, ctx, ode_steps)
                            if n_samples > 1:
                                chunk = chunk.mean(dim=0, keepdim=True)
                            count = min(replan, 280 - step)
                            acts = denormalize_actions(chunk[0, :count], policy.stats).cpu().numpy()
                        acts = np.clip(acts, env.action_space.low, env.action_space.high)

                        for act in acts:
                            if first_grasp is None and act[6] > 0:
                                eef_now = obs["robot_state"]["eef"]["pos"].copy()
                                b_now = sim.data.body_xpos[bowl_id].copy()
                                r_now = sim.data.body_xpos[ram_id].copy()
                                first_grasp = {
                                    "grasp_step": step,
                                    "xy_dist_to_bowl_cm": float(100 * np.linalg.norm(eef_now[:2] - b_now[:2])),
                                    "xy_dist_to_ramekin_cm": float(100 * np.linalg.norm(eef_now[:2] - r_now[:2])),
                                    "eef_z_m": float(eef_now[2]),
                                    "bowl_z_at_grasp_m": float(b_now[2]),
                                }
                            obs, _, term, trunc, info = env.step(act)
                            step += 1
                            if writer is not None:
                                writer.append_data(np.concatenate(eval_mod._camera_views(obs), axis=1))
                            if term or trunc:
                                success = bool(info["is_success"])
                                break
                            if not released:
                                if obs["robot_state"]["eef"]["pos"][2] < 1.03:
                                    released = True
                                else:
                                    sim.data.qpos[qadr : qadr + 7] = raw_bowl_qpos
                                    sim.data.qvel[vadr : vadr + 6] = 0.0
                                    sim.forward()
                                    obs = env._format_raw_obs(env._env.env._get_observations(force_update=True))
                            b_pos = sim.data.body_xpos[bowl_id]
                            r_pos = sim.data.body_xpos[ram_id]
                            max_bowl_dz = max(max_bowl_dz, float(b_pos[2] - bowl_init[2]))
                            max_ram_dz = max(max_ram_dz, float(r_pos[2] - ram_init[2]))
                            min_bowl_z = min(min_bowl_z, float(b_pos[2]))
                            if np.linalg.norm(r_pos[:2] - plate_pos[:2]) < 0.09:
                                ram_near_plate = True
                        if success or step >= 280:
                            break
                finally:
                    if writer is not None:
                        writer.close()

                if success:
                    mode = "success"
                elif max_ram_dz > 0.03 or ram_near_plate:
                    mode = "grasped_ramekin"
                elif max_bowl_dz > 0.03:
                    mode = "lifted_bowl_failed_place"
                elif min_bowl_z < bowl_init[2] - 0.018:
                    mode = "knocked_bowl_off_ramekin"
                else:
                    mode = "missed_both"

                arm_succ += int(success)
                records.append(
                    {
                        "arm": arm_name,
                        "episode": ep,
                        "success": int(success),
                        "steps": step,
                        "outcome": mode,
                        "init_xy_bowl_ram_cm": float(100 * np.linalg.norm(bowl_init[:2] - ram_init[:2])),
                        "max_bowl_lift_cm": float(100 * max_bowl_dz),
                        "max_ramekin_lift_cm": float(100 * max_ram_dz),
                        **(
                            first_grasp
                            or {
                                "grasp_step": -1,
                                "xy_dist_to_bowl_cm": np.nan,
                                "xy_dist_to_ramekin_cm": np.nan,
                                "eef_z_m": np.nan,
                                "bowl_z_at_grasp_m": np.nan,
                            }
                        ),
                    }
                )
        print(f"[Closed-loop Task 5] {arm_name:25s}: {arm_succ}/{episodes} ({arm_succ / episodes:.0%})", flush=True)
    return pd.DataFrame(records), drift_summary


def save_plots(text_res: dict, offline_df: pd.DataFrame, probe_res: dict, cl_df: pd.DataFrame, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    # Panel 1: Per-task Val approach XYZ MSE
    ax = axes[0, 0]
    val_df = offline_df[offline_df["split"] == "val"].sort_values("dataset_task_index")
    tr_df = offline_df[offline_df["split"] == "train"].sort_values("dataset_task_index")
    labels = [f"idx{i}" + (" (T5)" if i == 32 else (" (T1)" if i == 37 else "")) for i in val_df["dataset_task_index"]]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, tr_df["approach_xyz_raw_mse"], width=0.35, label="Train")
    ax.bar(x + 0.18, val_df["approach_xyz_raw_mse"], width=0.35, label="Val")
    ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    ax.set_title("Test 2: Approach XYZ Action MSE by Task")
    ax.legend()
    ax.grid(alpha=0.25)

    # Panel 2: 4x4 vs 8x8 vs 16x16 Grasp XYZ Linear Probe Error (cm)
    ax = axes[0, 1]
    grids = list(probe_res.keys())
    gx = np.arange(len(grids))
    ax.bar(gx - 0.25, [probe_res[g]["overall_grasp_xyz_err_cm"] for g in grids], width=0.25, label="All 10 tasks")
    ax.bar(gx, [probe_res[g]["task5_on_ramekin_xyz_err_cm"] for g in grids], width=0.25, label="Task 5 (on ramekin)")
    ax.bar(
        gx + 0.25,
        [probe_res[g]["task1_next_to_ramekin_xyz_err_cm"] for g in grids],
        width=0.25,
        label="Task 1 (next to)",
    )
    ax.set_xticks(gx, grids)
    ax.set_ylabel("3D Grasp Target Probe Error (cm)")
    ax.set_title("Test 3: DINOv3 Spatial Grid Resolution Probe")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 3: Closed-Loop Ablation Success Rates on Task 5
    ax = axes[1, 0]
    sr = cl_df.groupby("arm", sort=False)["success"].mean() * 100
    bars = ax.barh(sr.index, sr.values, color="#2b6cb0")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Task 5 Success Rate (%)")
    ax.set_title(f"Test 4: Task 5 Closed-Loop Ablations (cos T1/T5={text_res['cos_on_vs_next_to_ramekin']:.4f})")
    ax.bar_label(bars, fmt="%.0f%%", padding=3)
    ax.grid(alpha=0.25, axis="x")

    # Panel 4: Physical Failure Mode Breakdown across Ablation Arms
    ax = axes[1, 1]
    modes = ["success", "grasped_ramekin", "knocked_bowl_off_ramekin", "lifted_bowl_failed_place", "missed_both"]
    colors = ["#2f855a", "#dd6b20", "#e53e3e", "#805ad5", "#718096"]
    pivot = cl_df.pivot_table(index="arm", columns="outcome", values="episode", aggfunc="count", fill_value=0)
    pivot = pivot.reindex(index=sr.index)
    left = np.zeros(len(pivot))
    for m, c in zip(modes, colors, strict=True):
        vals = pivot[m].values if m in pivot else np.zeros(len(pivot))
        if vals.sum() > 0:
            ax.barh(pivot.index, vals, left=left, label=m, color=c)
            left += vals
    ax.set_xlabel("Episodes (out of 10)")
    ax.set_title("Test 4: Physical Outcome Classification (3D MuJoCo)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25, axis="x")

    fig.savefig(output / "summary_plots.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/v3_spatial_b32/step_10000.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/lerobot_libero"))
    parser.add_argument("--output", type=Path, default=Path("outputs/task5_diagnostics"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    policy = WAMPolicy.from_checkpoint(args.checkpoint, device)

    info, rows = dataset_layout(args.dataset, video=True)
    by_task = load_episodes(args.dataset, info, rows, task_names(args.dataset), list(range(30, 40)))
    split = ckpt["split"]

    print("Running Test 1: Text conditioning sensitivity...", flush=True)
    text_res = test1_text_sensitivity(policy, by_task, set(split["val"]))

    print("Running Test 2: Per-task train vs val offline error breakdown...", flush=True)
    offline_df = test2_per_task_offline_errors(policy, by_task, split)
    offline_df.to_csv(args.output / "per_task_offline_errors.csv", index=False)

    print("Running Test 3: 4x4 vs 8x8 vs 16x16 spatial resolution probe...", flush=True)
    probe_res = test3_spatial_grid_probe(policy, by_task, split)

    print(f"Running Test 4: Closed-loop Task 5 ablations ({args.episodes} episodes x 7 arms)...", flush=True)
    eval_mod = _load_eval_module()
    cl_df, drift_summary = test4_closed_loop_ablations(policy, eval_mod, by_task, args.output, args.episodes)
    cl_df.to_csv(args.output / "closed_loop_ablations.csv", index=False)

    arm_summary = {}
    for arm, group in cl_df.groupby("arm", sort=False):
        arm_summary[str(arm)] = {
            "success_rate": float(group["success"].mean()),
            "outcomes": group["outcome"].value_counts().to_dict(),
            "mean_grasp_xy_dist_to_bowl_cm": float(group["xy_dist_to_bowl_cm"].dropna().mean()),
            "mean_grasp_xy_dist_to_ramekin_cm": float(group["xy_dist_to_ramekin_cm"].dropna().mean()),
            "mean_grasp_eef_z_m": float(group["eef_z_m"].dropna().mean()),
        }

    report = {
        "checkpoint": str(args.checkpoint),
        "test1_text_sensitivity": text_res,
        "test3_spatial_grid_probe": probe_res,
        "test4_reset_physics_drift": drift_summary,
        "test4_closed_loop_summary": arm_summary,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    save_plots(text_res, offline_df, probe_res, cl_df, args.output)
    print(f"All diagnostics saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
