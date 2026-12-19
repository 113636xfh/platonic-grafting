from q4_aut_vjp_train import *


def start(triple=False):
    c = build_vjp_tune_config(
        "1,2", profile="8k", resident_cpu_experts="off", pipe_chunk_override=256
    )
    c.prefill_chunk = 128
    c.max_context = 2048
    c.kv_resident = 512
    c.ple_row_cache = 65536
    c.vram_reserve_mib = c.vram_reserve_later_mib = 2800
    a, e = build_strata_args(c)
    e.update(STRATA_VJP_CKPT_INT8="0", STRATA_VJP_PIPELINE="0")
    e["STRATA_VJP_FFN_CHUNK"] = "2048"
    if triple:
        e["STRATA_VJP_TRIPLET_FROM"] = os.getenv("REPLAY_FROM", "6")
    return StrataVjpClient("./replay", a, e, tempfile.mkdtemp(dir="/dev/shm"))
