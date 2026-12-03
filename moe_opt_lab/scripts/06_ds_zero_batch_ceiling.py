"""06 —— DeepSpeed ZeRO（2 卡）下重测标准 MoE 的 batch 天花板。

背景（为什么 02 里"batch 5→8"判未复现）：
    单卡 80GiB 上，Qwen1.5-MoE 的 14.32B 参数本身就是瓶颈：
    参数 26.7 + 梯度 26.7 = 53.4GiB，只剩 ~26GiB 给激活；
    而且 AdamW 全参训练要 213GiB/卡，根本跑不起来，02 只能用 SGD(无动量)。
    结果是两种实现的 batch 上限都被"参数+梯度"钉死在同一档，MoE 实现之间的
    激活/碎片差异（<1.5GiB）完全被淹没 —— 这不是"没复现"，是"测不出"。

本脚本用 DeepSpeed ZeRO-2/3 把参数、梯度、优化器状态切到 2 张卡（+CPU offload），
让卡上固定开销从 53.4GiB 降到 ~27GiB（ZeRO-2 + offload_optimizer 实测，梯度也去了 CPU），
且能用**真正的 AdamW**：
    * 双卡可用显存用 ballast 拉平（GPU0 被别人的进程占了 ~8GiB）；
    * 两卡同 seed 同数据，扫描时任何一卡 OOM 就整体停（all_reduce MIN），不会挂死；
    * 每个 (seq, batch) 记录峰值 allocated / reserved —— reserved-allocated 就是碎片量，
      HF 逐专家路径每层 180 次小分配，碎片差异正是"上限差一档"的可能来源；
    * 扫描点只跑 fwd+bwd（优化器步的暂存与 batch 无关），完整 step 的峰值/耗时在
      calibration 里单独量一次，两者相加即为真实训练峰值。

用法：
    torchrun --nproc_per_node=2 scripts/06_ds_zero_batch_ceiling.py --impl hf
    torchrun --nproc_per_node=2 scripts/06_ds_zero_batch_ceiling.py --impl grouped
    torchrun --nproc_per_node=2 scripts/06_ds_zero_batch_ceiling.py --impl grouped --tiny   # 秒级自检
"""
from __future__ import annotations

import argparse
import pathlib
import statistics
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from moeopt.bench import env_info, tokens_per_s, write_json  # noqa: E402
from moeopt.parallel import ds_zero  # noqa: E402

DEFAULT_MODEL = "/home/gdf/models/Qwen1.5-MoE-A2.7B-Chat"


def load_model(path: str, tiny: bool):
    from transformers import AutoModelForCausalLM

    if tiny:
        from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
        from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM

        cfg = Qwen2MoeConfig(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            moe_intermediate_size=128, shared_expert_intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
            num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
            norm_topk_prob=True, max_position_embeddings=2048,
        )
        return Qwen2MoeForCausalLM(cfg).train()

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map=None, low_cpu_mem_usage=True,
    )
    return model.cuda().train()


def make_batch(batch: int, seq: int, vocab: int, seed: int = 0):
    """两卡都从这里取数据：同 seed ⇒ 同一条样本，梯度 all-reduce 后仍等价于大 batch。"""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, seq), generator=g).cuda()
    return ids, ids.clone()


def build_engine(args, env):
    torch.manual_seed(0)  # 两卡同 seed ⇒ 同一份初始权重
    model = load_model(args.model, args.tiny)
    patched = 0
    if args.impl == "grouped":
        from moeopt.models.qwen_moe_grouped import patch_model

        patched = patch_model(model, impl="grouped")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    cfg = ds_zero.zero_config(
        world_size=env["world_size"], micro_batch=args.batch, stage=args.stage,
        offload_optimizer=not args.no_offload_optimizer, offload_param=args.offload_param,
    )
    engine, opt, _, _ = ds_zero.wrap(model, params, cfg, optimizer=opt)
    engine.train()
    return engine, params, opt, patched


def probe_step(engine, ids, labels, do_step: bool = False):
    """一次前向+反向（可选带优化器步），返回 loss 与几个峰值（GiB）。

    默认不跑优化器步：offload 的 fp32 状态与 step 的暂存都是**与 batch 无关的常量**，
    每点都跑一遍只会把 14B 参数的 CPU AdamW 重复几十次（本机 ~2 分钟/次）。
    常量部分单独在标定点上量一次（见 main 里的 calibration），因此 batch 上限的
    判定不受影响。

    同时记录**纯前向**的峰值：它把"激活"和"反向里为梯度/通信分配的部分"分开，
    方便和 02 的单卡口径对账（02 用的是 SGD，梯度在卡上；这里梯度 offload 到 CPU）。
    """
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    out = engine(input_ids=ids, labels=labels)
    loss = out.loss
    fwd_peak = torch.cuda.max_memory_allocated() / 2**30
    engine.backward(loss)
    if do_step:
        engine.step()
    else:
        engine.zero_grad()
    torch.cuda.synchronize()
    return {
        "loss": float(loss.detach()),
        "fwd_peak_gib": round(fwd_peak, 2),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    }


def sweep(args, engine, env, vocab):
    """逐 seq 升序扫 batch，遇到 OOM 就停（两卡用 all_reduce MIN 对齐）。"""
    sweeps = []
    for seq in args.seqs:
        rows, ceiling = [], 0
        for batch in args.batches:
            ids, labels = make_batch(batch, seq, vocab)
            ok, err, loss, peak, res, fwd = 1, None, None, None, None, None
            try:
                st = probe_step(engine, ids, labels)
                loss, peak, res, fwd = (st["loss"], st["peak_alloc_gib"],
                                       st["peak_reserved_gib"], st["fwd_peak_gib"])
            except Exception as exc:  # noqa: BLE001
                ok, err = 0, f"{type(exc).__name__}: {str(exc)[:120]}"
                peak = torch.cuda.max_memory_allocated() / 2**30
                res = torch.cuda.max_memory_reserved() / 2**30
            torch.cuda.empty_cache()
            ok = ds_zero.agree([ok])[0]   # 任一卡失败 → 全体判失败
            if env["rank"] == 0:
                rows.append({
                    "batch": batch, "ok": bool(ok),
                    "loss": None if loss is None else round(loss, 4),
                    "peak_alloc_gib": round(peak, 2), "peak_reserved_gib": round(res, 2),
                    "fwd_peak_gib": fwd,
                    "frag_gib": round(res - peak, 2), "err": err, "phase": "fwd_bwd",
                })
                print(f"[{args.impl}] seq={seq} batch={batch} ok={bool(ok)} "
                      f"peak={peak:.1f}GiB res={res:.1f}GiB"
                      + (f" fwd={fwd:.1f}GiB" if fwd else "")
                      + ("" if ok else f"  {err}"), flush=True)
            if not ok:
                break
            ceiling = batch
        sweeps.append({"seq": seq, "rows": rows, "max_batch_ok": ceiling})
    return sweeps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--impl", choices=["hf", "grouped"], default="grouped")
    parser.add_argument("--seqs", default="512,2048")
    parser.add_argument("--batches", default="2,3,4,5,6,7,8,10,12,16")
    parser.add_argument("--stage", type=int, choices=[0, 1, 2, 3], default=2,
                        help="0/1 只用于对照实验（不切分参数与梯度）")
    parser.add_argument("--no-offload-optimizer", action="store_true",
                        help="不把优化器状态放 CPU（stage2 下 2 卡放不下 14B 的全参 AdamW）")
    parser.add_argument("--offload-param", action="store_true", help="stage3 下连参数也放 CPU")
    parser.add_argument("--batch", type=int, default=5, help="DS 配置里的 micro batch")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--time-seq", type=int, default=512)
    parser.add_argument("--time-batch", type=int, default=5)
    parser.add_argument("--time-iters", type=int, default=1)
    parser.add_argument("--skip-calibration", action="store_true",
                        help="跳过完整 step 标定（对照实验用，省下 CPU AdamW 的几分钟）")
    parser.add_argument("--tiny", action="store_true", help="tiny Qwen2Moe 自检（秒级）")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    args.seqs = [int(s) for s in str(args.seqs).split(",") if s]
    args.batches = sorted({int(b) for b in str(args.batches).split(",") if b})

    env = ds_zero.init_dist()
    engine, params, _, patched = build_engine(args, env)
    n_params = sum(p.numel() for p in params)
    vocab = engine.module.config.vocab_size

    # 权重指纹：两卡必须从同一份初始权重出发，否则 loss 对比没意义
    fp = ds_zero.fingerprint(params)
    fp_all = [None] * env["world_size"]
    if env["world_size"] > 1:
        torch.distributed.all_gather_object(fp_all, fp)
    same_init = all(x == fp for x in fp_all) if env["world_size"] > 1 else True

    # 固定开销（参数 + 梯度 + DS flat buffer）在补 ballast 之前量：
    # ballast 只是把两卡可用显存拉平，不属于模型开销
    fixed = torch.cuda.memory_allocated() / 2**30
    snap = ds_zero.mem_snapshot()
    ballast = ds_zero.equalize_free_memory()
    ballast_all = ballast
    if env["world_size"] > 1:
        t = torch.tensor([ballast], dtype=torch.float32, device="cuda")
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        ballast_all = float(t.item())

    sweeps = sweep(args, engine, env, vocab)

    # 标定点：量一次"完整 step（含 CPU offload 的 AdamW 更新）"的峰值与耗时，
    # 用来证明扫描点的 fwd+bwd 峰值只差一个与 batch 无关的常量
    ids, labels = make_batch(args.time_batch, args.time_seq, vocab)
    cal = {"seq": args.time_seq, "batch": args.time_batch}
    if args.skip_calibration:
        cal["skipped"] = True
    try:
        if args.skip_calibration:
            raise RuntimeError("skipped")
        st = probe_step(engine, ids, labels, do_step=False)
        cal["peak_fwd_bwd_gib"] = st["peak_alloc_gib"]
        cal["peak_fwd_bwd_reserved_gib"] = st["peak_reserved_gib"]
        cal["fwd_only_peak_gib"] = st["fwd_peak_gib"]
        torch.cuda.empty_cache()
        times = []
        st = None
        for _ in range(max(1, args.time_iters)):
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            st = probe_step(engine, ids, labels, do_step=True)
            t1.record()
            torch.cuda.synchronize()
            times.append(t0.elapsed_time(t1))
        cal.update({
            "peak_full_step_gib": st["peak_alloc_gib"],
            "peak_full_step_reserved_gib": st["peak_reserved_gib"],
            "step_overhead_gib": round(st["peak_alloc_gib"] - cal["peak_fwd_bwd_gib"], 2),
            "ms_full_step_median": round(statistics.median(times), 1),
            "loss": round(st["loss"], 4),
            "note": "step 的暂存与 batch 无关，所以扫描点的 fwd+bwd 峰值 + 本差值 = 真实训练峰值",
        })
        ms = statistics.median(times)
    except Exception as exc:  # noqa: BLE001
        cal["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        ms = float("nan")
    torch.cuda.empty_cache()

    if env["rank"] == 0:
        tokens = args.time_batch * args.time_seq
        result = {
            "env": env_info(),
            "deepspeed": ds_zero.ds_version(),
            "world_size": env["world_size"],
            "impl": args.impl,
            "tiny": args.tiny,
            "patched_layers": patched,
            "trainable_params": n_params,
            "optimizer": f"AdamW(lr={args.lr}, betas=(0.9,0.95), eps=1e-8)",
            "zero": {
                "stage": args.stage,
                "offload_optimizer": not args.no_offload_optimizer,
                "offload_param": args.offload_param,
            },
            "same_init_across_ranks": same_init,
            "fingerprint": fp,
            "ballast_gib": round(ballast, 2),
            "ballast_max_gib": round(ballast_all, 2),
            "fixed_gib": round(fixed, 2),
            "mem_after_wrap": snap,
            "sweeps": sweeps,
            "calibration": cal,
            "time": {
                "seq": args.time_seq, "batch": args.time_batch, "iters": args.time_iters,
                "ms_median": round(ms, 1),
                "tokens_per_s": round(tokens_per_s(tokens, ms), 1) if ms == ms else None,
                "note": "含 CPU offload 的参数更新；与 02 的单卡 SGD 口径不同",
            },
        }
        name = f"ds_zero_{args.impl}{'_tiny' if args.tiny else ''}.json"
        out_path = args.out or str(ROOT / "results" / name)
        write_json(out_path, result)
        print(f"[{args.impl}] fixed={fixed:.1f}GiB ballast={ballast:.1f}GiB "
              f"max_batch={[(s['seq'], s['max_batch_ok']) for s in sweeps]} "
              f"time={ms:.1f}ms", flush=True)
        print(f"[out] {out_path}", flush=True)

    ds_zero.release_ballast()
    if env["world_size"] > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
