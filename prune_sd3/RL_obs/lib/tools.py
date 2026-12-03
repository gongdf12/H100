# 工具文件，各种工具类函数
import math
from prune import (
        _apply_sd3_attention_pruning,
        _apply_sd3_ffn_pruning,
        _apply_sdxl_attention_pruning,
        _apply_sdxl_ffn_pruning,
        _infer_attention_headsize,
        get_module_by_name,
        prune_OBS_Diff_Structured_sdxl,
        task_aware_prune,
        iter_prunable_blocks,
        iter_sdxl_transformer_blocks,
        resolve_model_family_from_pipe,
        get_prunable_root,
        find_layers,
        apply_concept,
    )
def project_exact(pd, layer_meta, total_target_params):
    """
    pd: {(block_idx, module_name): score}
    layer_meta: {
        key: {
            "total_units": int,   # attn=head数, ffn=channel数
            "unit_params": int,   # 剪1个unit减少多少参数
        }
    }
    total_target_params: 全局目标裁剪参数量
    """

    keys = [k for k in pd if k in layer_meta]
    if not keys:
        return {}, {}, 0

    pd_sum = sum(max(float(pd[k]), 0.0) for k in keys)
    # 先0上归一化
    if pd_sum <= 0:
        w = {k: 1.0 / len(keys) for k in keys}
    else:
        w = {k: max(float(pd[k]), 0.0) / pd_sum for k in keys}
    
    # 每层最大可剪unit，至少保留1个
    max_units = {
        k: max(int(layer_meta[k]["total_units"]) - 1, 0)
        for k in keys
    }

    unit_params = {
        k: int(layer_meta[k]["unit_params"])
        for k in keys
    }  

    # 最大可达到的总裁剪量
    max_total_params = sum(max_units[k] * unit_params[k] for k in keys)
    target = min(int(total_target_params), int(max_total_params))

    # 第一步：按pd比例分配“期望参数量”
    want_params = {
        k: w[k] * target
        for k in keys
    }

    # 第二步：转成unit，并向下取整
    prune_units = {}
    used = 0
    frac_list = []

    for k in keys:
        raw_units = want_params[k] / max(unit_params[k], 1)
        base_units = min(int(math.floor(raw_units)), max_units[k])

        prune_units[k] = base_units
        used += base_units * unit_params[k]

        frac = raw_units - math.floor(raw_units)
        frac_list.append((frac, k))

    remain = target - used

    # 第三步：按“最大余数 + 还有容量”继续补unit
    # 每次只能补1个unit，这样不会裁空，也更接近目标
    frac_list.sort(reverse=True, key=lambda x: x[0])

    changed = True
    while remain > 0 and changed:
        changed = False
        for _, k in frac_list:
            cost = unit_params[k]
            if prune_units[k] < max_units[k] and remain >= cost:
                prune_units[k] += 1
                remain -= cost
                changed = True

    actual_total = sum(prune_units[k] * unit_params[k] for k in keys)

    # 转回每层sparsity，供后面真正剪枝用
    pd_action = {
        k: prune_units[k] / max(int(layer_meta[k]["total_units"]), 1)
        for k in keys
    }

    return pd_action, prune_units, actual_total


def _metadata(pipe, model_family, maxlayer=None, minlayer=0):
    layer_meta = {}



    def _param_count(module):
        if module is None:
            return 0
        return int(sum(p.numel() for p in module.parameters(recurse=False)))
    def _row_prune_cost(module):
        # prune_linear_out_channels: 删除一行 weight + 对应 bias
        if module is None:
           return 0
        bias_cost = 1 if getattr(module, "bias", None) is not None else 0
        return int(getattr(module, "in_features", 0)) + bias_cost

    def _col_prune_cost(module):
        # prune_linear_in_channels: 删除一列 weight，不删 bias
        if module is None:
            return 0
        return int(getattr(module, "out_features", 0))

    if model_family == "sdxl":
        target_modules = ["attn1.to_out.0", "attn2.to_out.0", "ff.net.2"]

        for i, _, block in iter_sdxl_transformer_blocks(pipe.unet):
            if i < minlayer:
                continue
            if maxlayer is not None and i >= maxlayer:
                continue

            all_module_dict = find_layers(block)
            for name in target_modules:
                if name not in all_module_dict:
                    continue

                if name in {"attn1.to_out.0", "attn2.to_out.0"}:
                    attn_name = name.split(".")[0]
                    to_out = get_module_by_name(block, name)
                    to_q = get_module_by_name(block, f"{attn_name}.to_q")
                    to_k = get_module_by_name(block, f"{attn_name}.to_k")
                    to_v = get_module_by_name(block, f"{attn_name}.to_v")
                    attn_module = get_module_by_name(block, attn_name)

                    headsize = int(_infer_attention_headsize(attn_module, to_out))
                    inner_dim = int(getattr(to_out, "in_features", 0))
                    total_units = inner_dim // headsize if headsize > 0 else 0

                    per_channel_params = (
                        _col_prune_cost(to_out)
                        + _row_prune_cost(to_q)
                        + _row_prune_cost(to_k)
                        + _row_prune_cost(to_v)
                    )
                    unit_params = per_channel_params * headsize

                    current_params = (
                        _param_count(to_out)
                        + _param_count(to_q)
                        + _param_count(to_k)
                        + _param_count(to_v)
                    )

                    layer_meta[(i, name)] = {
                        "kind": "attention",
                        "current_params": current_params,
                        "total_units": int(total_units),
                        "max_prunable_units": max(int(total_units) - 1, 0),
                        "unit_params": int(unit_params),
                        "headsize": int(headsize),
                    }

                elif name == "ff.net.2":
                    fc2 = get_module_by_name(block, "ff.net.2")
                    fc1 = get_module_by_name(block, "ff.net.0.proj")

                    hidden_dim = int(getattr(fc2, "in_features", 0))
                    current_params = _param_count(fc2) + _param_count(fc1)

                    # SDXL FFN 是 GEGLU，剪 1 个 hidden channel，
                    # 需要同步剪 fc2 的 1 个输入通道 + fc1 的 2 个输出通道
                    unit_params = _col_prune_cost(fc2) + 2 * _row_prune_cost(fc1)

                    layer_meta[(i, name)] = {
                        "kind": "ffn",
                        "current_params": current_params,
                        "total_units": int(hidden_dim),
                        "max_prunable_units": max(int(hidden_dim) - 1, 0),
                        "unit_params": int(unit_params),
                    }

    elif model_family == "sd3":
        blocks = pipe.transformer.transformer_blocks
        if maxlayer is None:
            maxlayer = len(blocks)

        target_modules = ["attn.to_out.0", "ff.net.2", "ff_context.net.2"]

        for i in range(minlayer, maxlayer):
            block = blocks[i]
            all_module_dict = find_layers(block)

            for name in target_modules:
                if name not in all_module_dict:
                    continue

                if name == "attn.to_out.0":
                    to_out = get_module_by_name(block, "attn.to_out.0")
                    to_add_out = get_module_by_name(block, "attn.to_add_out")
                    to_q = get_module_by_name(block, "attn.to_q")
                    to_k = get_module_by_name(block, "attn.to_k")
                    to_v = get_module_by_name(block, "attn.to_v")
                    add_k = get_module_by_name(block, "attn.add_k_proj")
                    add_q = get_module_by_name(block, "attn.add_q_proj")
                    add_v = get_module_by_name(block, "attn.add_v_proj")
                    attn_module = get_module_by_name(block, "attn")

                    headsize = int(_infer_attention_headsize(attn_module, to_out))
                    inner_dim = int(getattr(to_out, "in_features", 0))
                    total_units = inner_dim // headsize if headsize > 0 else 0

                    per_channel_params = (
                        _col_prune_cost(to_out)
                        + _col_prune_cost(to_add_out)
                        + _row_prune_cost(to_q)
                        + _row_prune_cost(to_k)
                        + _row_prune_cost(to_v)
                        + _row_prune_cost(add_k)
                        + _row_prune_cost(add_q)
                        + _row_prune_cost(add_v)
                    )
                    unit_params = per_channel_params * headsize

                    current_params = (
                        _param_count(to_out)
                        + _param_count(to_add_out)
                        + _param_count(to_q)
                        + _param_count(to_k)
                        + _param_count(to_v)
                        + _param_count(add_k)
                        + _param_count(add_q)
                        + _param_count(add_v)
                    )

                    layer_meta[(i, name)] = {
                        "kind": "attention",
                        "current_params": current_params,
                        "total_units": int(total_units),
                        "max_prunable_units": max(int(total_units) - 1, 0),
                        "unit_params": int(unit_params),
                        "headsize": int(headsize),
                    }

                else:
                    fc2 = get_module_by_name(block, name)
                    if name == "ff.net.2":
                        fc1 = get_module_by_name(block, "ff.net.0.proj")
                    else:
                        fc1 = get_module_by_name(block, "ff_context.net.0.proj")

                    hidden_dim = int(getattr(fc2, "in_features", 0))
                    proj_out_dim = int(getattr(fc1, "out_features", 0))
                    current_params = _param_count(fc2) + _param_count(fc1)

                    # SD3 可能是 gated FFN，也可能不是
                    if proj_out_dim == hidden_dim * 2:
                        unit_params = _col_prune_cost(fc2) + 2 * _row_prune_cost(fc1)
                    else:
                        unit_params = _col_prune_cost(fc2) + _row_prune_cost(fc1)

                    layer_meta[(i, name)] = {
                        "kind": "ffn",
                        "current_params": current_params,
                        "total_units": int(hidden_dim),
                        "max_prunable_units": max(int(hidden_dim) - 1, 0),
                        "unit_params": int(unit_params),
                    }

    return layer_meta