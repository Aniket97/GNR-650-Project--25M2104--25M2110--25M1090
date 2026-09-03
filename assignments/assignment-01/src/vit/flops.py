"""Analytic MACs/FLOPs accounting for a forward pass of the ViT, given its
config and an input batch size. Counts multiply-accumulate ops for every
matmul in the model (patch projection, Q/K/V/out projections, the two
attention matmuls, and the MLP); a MAC = 1 multiply + 1 add = 2 FLOPs.
Elementwise ops (LayerNorm, GELU, softmax normalization, bias adds) are
comparatively negligible for a Transformer and are reported separately as
an auxiliary estimate rather than folded into the headline MACs number.
"""


def count_macs(config, batch_size=1):
    P = config["patch_size"]
    C = config["in_channels"]
    D = config["embed_dim"]
    L = config["depth"]
    mlp_hidden = int(D * config["mlp_ratio"])
    num_classes = config["num_classes"]

    grid = config["image_size"] // P
    num_patches = grid * grid
    N = num_patches + 1  # + CLS token
    patch_dim = C * P * P

    # Tokenizer: linear projection of each flattened patch.
    macs_patch_embed = num_patches * patch_dim * D

    # Per block:
    #   Q,K,V projections: 3 * N * D * D
    #   output projection: N * D * D
    #   attention scores (Q K^T) summed over all heads: N * N * D
    #   attention output (A V) summed over all heads:   N * N * D
    #   MLP (D->hidden->D):                              2 * N * D * hidden
    macs_qkvo = 4 * N * D * D
    macs_attn_matmuls = 2 * N * N * D
    macs_mlp = 2 * N * D * mlp_hidden
    macs_per_block = macs_qkvo + macs_attn_matmuls + macs_mlp

    macs_blocks = L * macs_per_block

    # Classification head.
    macs_head = D * num_classes

    macs_per_sample = macs_patch_embed + macs_blocks + macs_head
    total_macs = macs_per_sample * batch_size

    return {
        "macs_per_sample": macs_per_sample,
        "total_macs": total_macs,
        "flops_per_sample": 2 * macs_per_sample,
        "total_flops": 2 * total_macs,
        "breakdown_per_sample": {
            "patch_embed": macs_patch_embed,
            "transformer_blocks": macs_blocks,
            "per_block": macs_per_block,
            "head": macs_head,
        },
        "num_tokens": N,
    }


def format_flops_report(config, batch_size=1):
    r = count_macs(config, batch_size)
    lines = [
        f"Tokens per sample (incl. CLS): {r['num_tokens']}",
        f"MACs / sample:  {r['macs_per_sample']:,}",
        f"FLOPs / sample: {r['flops_per_sample']:,}",
        f"Total MACs  (batch={batch_size}): {r['total_macs']:,}",
        f"Total FLOPs (batch={batch_size}): {r['total_flops']:,}",
    ]
    return "\n".join(lines)
