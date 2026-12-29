#!/usr/bin/env python3
"""Offline-compile all VitaGxm Cg shaders (Clear + all ProgramKeys.txt permutations) with Sony's psp2cgc.exe
into game/PortSystem/ShaderCache/v2/{v,f}/<top2>/<HASH>.gxp for bundling in deltasquad.vpk (app0:shader_cache/shaders.pak).
"""
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shader_pack  # reuses exact xxh3() matching ShaderPack.cpp

SALT_VERT = 0x46503332  # FP32
SALT_FRAG = 0x46503136  # FP16


def find_psp2cgc():
    env_sdk = os.environ.get("SCE_PSP2_SDK_DIR")
    candidates = []
    if env_sdk:
        candidates.append(os.path.join(env_sdk, "host_tools", "bin", "psp2cgc.exe"))
        candidates.append(os.path.join(env_sdk, "host_tools", "build", "bin", "psp2cgc.exe"))
    candidates.append(r"F:\SDK\NGP_SDK\host_tools\bin\psp2cgc.exe")
    which = shutil.which("psp2cgc")
    if which:
        candidates.insert(0, which)
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise SystemExit("ERROR: psp2cgc.exe not found (set SCE_PSP2_SDK_DIR or add to PATH)")


def extract_raw_literal(src, marker):
    idx = src.index(marker)
    start = src.index('R"(', idx) + 3
    end = src.index(')"', start)
    # C++ raw string literals normalize CRLF to LF in the compiled binary
    return src[start:end].replace("\r\n", "\n")


def unpack_vertex_defines(vk):
    bit = 0
    def get(bits):
        nonlocal bit
        v = (vk >> bit) & ((1 << bits) - 1)
        bit += bits
        return v

    attr = [get(1) for _ in range(7)]
    color_source = get(2)
    lit = get(1)
    lights = get(5)
    static_add = get(1)
    terrain = get(1)
    projector = get(2)
    proj_atten = get(1)
    cube_reflect = get(1)
    cube_gen = get(1)
    diffuse_gen = get(1)
    spec_gen = get(1)
    coords_gen = get(1)
    coords_to_refl = get(1)
    uv_split = get(2)
    camera = bool(cube_gen or diffuse_gen or spec_gen or coords_gen)

    d = []
    def flag(on, name):
        if on:
            d.append(f"#define {name}\n")
    def val(name, v):
        d.append(f"#define {name} {v}\n")

    names = ["A_POS", "A_NORMAL", "A_DIFFUSE", "A_SPECULAR", "A_UV", "A_UV2", "A_PROJ"]
    for i in range(7):
        flag(attr[i], names[i])
    val("COLOR_SOURCE", color_source)
    flag(lit, "LIT")
    val("N_LIGHTS", lights)
    flag(static_add, "STATIC_ADD")
    flag(terrain, "TERRAIN")
    val("PROJ_MODE", projector)
    flag(proj_atten, "PROJ_ATTEN")
    flag(cube_reflect, "CUBE_REFLECT")
    flag(cube_gen, "CUBE_GEN")
    flag(diffuse_gen, "DIFFUSE_GEN")
    flag(spec_gen, "SPEC_GEN")
    flag(coords_gen, "COORDS_GEN")
    flag(coords_to_refl, "COORDS_TO_REFL")
    flag(uv_split == 1, "BASE_FROM_UV2")
    flag(uv_split == 2, "SECOND_FROM_UV2")
    flag(camera, "CAMERA")
    flag(bool(lit or proj_atten or (cube_reflect and not cube_gen)), "WORLD")
    return "".join(d)


def unpack_fragment_defines(fk):
    bit = 0
    def get(bits):
        nonlocal bit
        v = (fk >> bit) & ((1 << bits) - 1)
        bit += bits
        return v

    d = []
    def flag(on, name):
        if on:
            d.append(f"#define {name}\n")
    def val(name, v):
        d.append(f"#define {name} {v}\n")

    projector = get(1)
    if projector:
        proj_fb = get(3)
        tex2 = get(1)
        proj_base = get(3)
        grad = get(1)
        fog = get(1)
        alpha_test = get(1)
        flag(fog, "FOG")
        flag(alpha_test, "ALPHA_TEST")
        flag(True, "PROJECTOR")
        val("PROJ_FB", proj_fb)
        flag(tex2, "BASE")
        val("PROJ_BASE", proj_base)
        flag(grad, "GRADIENT")
        flag(tex2, "V_UVB")
        flag(True, "V_PROJ")
        flag(grad, "V_GRAD")
        flag(fog, "V_FOG")
        return "".join(d)

    tex = get(1)
    combine = get(1)
    combine_op = get(3)
    alpha_op = get(3)
    mask_source = get(2)
    mask_tex = get(1)
    invert_mask = get(1)
    particle_mode = get(2)
    opacity = get(1)
    ignore_tex_alpha = get(1)
    terrain_weight = get(2)
    lightmap = get(1)
    modulate2x = get(1)
    mask_emission = get(1)
    denv = get(1)
    denv_cube = get(1)
    denv_op = get(1)
    bump = get(1)
    bump_luma = get(1)
    senv = get(1)
    senv_cube = get(1)
    s_op = get(2)
    s_mask = get(1)
    s_mask_from_base = get(1)
    detail = get(1)
    emissive = get(1)
    emissive_mask = get(1)
    emissive_color = get(1)
    cube = get(1)
    cube_mask = get(1)
    env_tex = get(1)
    fog = get(1)
    alpha_test = get(1)

    flag(fog, "FOG")
    flag(alpha_test, "ALPHA_TEST")
    flag(tex, "TEX")
    flag(combine, "COMBINE")
    val("COMBINE_OP", combine_op if combine else 0)
    val("ALPHA_OP", alpha_op if combine else 0)
    val("MASK_SOURCE", mask_source if combine else 0)
    flag(mask_tex, "MASK")
    flag(invert_mask, "INVERT_MASK")
    val("PARTICLE_MODE", particle_mode if tex else 0)
    flag(opacity, "OPACITY")
    flag(ignore_tex_alpha, "IGNORE_TEX_ALPHA")
    val("TERRAIN_WEIGHT", terrain_weight if mask_tex else 0)
    flag(lightmap, "LIGHTMAP")
    flag(modulate2x, "MODULATE_2X")
    flag(mask_emission, "MASK_EMISSION")
    flag(denv, "DENV")
    flag(denv_cube, "DENV_CUBE")
    val("DENV_OP", denv_op)
    flag(bump, "BUMP")
    flag(bump_luma, "BUMP_LUMA")
    flag(senv, "SENV")
    flag(senv_cube, "SENV_CUBE")
    val("S_OP", s_op)
    flag(s_mask, "S_MASK")
    flag(s_mask_from_base, "S_MASK_FROM_BASE")
    flag(detail, "DETAIL")
    flag(emissive, "EMISSIVE")
    flag(emissive_mask, "EMISSIVE_MASK")
    flag(emissive_color, "EMISSIVE_COLOR")
    flag(cube, "CUBE")
    flag(cube_mask, "CUBE_MASK")
    flag(env_tex, "ENV")
    flag(tex, "V_UV")
    flag(bool(lightmap or (mask_tex and terrain_weight) or (tex and particle_mode == 2)), "V_UV2")
    flag(combine, "V_UVB")
    flag(mask_tex, "V_UVM")
    flag(emissive, "V_UVE")
    flag(emissive_mask, "V_UVEM")
    flag(cube_mask, "V_UVCM")
    flag(bool(cube or env_tex), "V_REFL")
    flag(fog, "V_FOG")
    flag(detail, "V_UVD")
    flag(opacity, "V_UVO")
    flag(denv, "V_ENV")
    flag(bump, "V_UVBUMP")
    flag(senv, "V_SENV")
    flag(s_mask, "V_UVSM")
    return "".join(d)


def split_frag_and_vary(all_defs):
    frag_head = []
    vary_head = []
    next_slot = 0
    def alloc_sem():
        nonlocal next_slot
        if next_slot < 10:
            s = f"TEXCOORD{next_slot}"
            next_slot += 1
            return s
        return "COLOR1"

    for row in all_defs.splitlines(keepends=True):
        if row.startswith("#define V_"):
            vary_head.append(row)
            name = row[8:].strip()
            vary_head.append(f"#define SEM_{name} {alloc_sem()}\n")
            if name == "V_PROJ":
                vary_head.append(f"#define SEM_V_ATTEN {alloc_sem()}\n")
        else:
            frag_head.append(row)
    return "".join(frag_head), "".join(vary_head)


def hash_source(source, is_frag):
    data = source.encode("utf-8")
    if len(data) > 240:
        h = shader_pack.xxh3(data)
    else:
        # Match ShaderPack.cpp Hash() for <= 240 bytes (only Clear shaders are < 240 bytes)
        return None
    return h ^ (SALT_FRAG if is_frag else SALT_VERT)


def compile_one(args):
    psp2cgc, is_frag, h, source, cache_dir = args
    stage = "f" if is_frag else "v"
    out_dir = os.path.join(cache_dir, "v2", stage, f"{(h >> 56):02X}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{h:X}.gxp")
    if os.path.isfile(out_path) and os.path.getsize(out_path) >= 64:
        return ("cached", h, "")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".cg", delete=False, newline="\n") as tf:
        tf.write(source)
        cg_path = tf.name
    try:
        cmd = [psp2cgc, "-profile", "sce_fp_psp2" if is_frag else "sce_vp_psp2", "-O3", "-W0"]
        if is_frag:
            cmd.append("-fastprecision")
        cmd.extend(["-o", out_path, cg_path])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.isfile(out_path):
            return ("error", h, (res.stdout + res.stderr).strip())
        return ("ok", h, "")
    finally:
        try:
            os.unlink(cg_path)
        except OSError:
            pass


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vita_gxm = open(os.path.join(root, "src", "Port", "Vita", "VitaGxm.cpp"), "r", encoding="utf-8").read()
    keys_path = os.path.join(root, "src", "Port", "Vita", "ProgramKeys.txt")
    cache_dir = os.path.join(root, "game", "PortSystem", "ShaderCache")
    psp2cgc = find_psp2cgc()
    print(f"Using compiler: {psp2cgc}")

    g_vert = extract_raw_literal(vita_gxm, "const char* const GVertexCg =")
    g_frag = extract_raw_literal(vita_gxm, "const char* const GFragmentCg =")

    jobs = {}
    with open(keys_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            fk, vk = int(parts[0], 16), int(parts[1], 16)
            frag_head, vary_head = split_frag_and_vary(unpack_fragment_defines(fk))
            v_src = unpack_vertex_defines(vk) + vary_head + g_vert
            f_src = frag_head + vary_head + g_frag
            vh = hash_source(v_src, False)
            fh = hash_source(f_src, True)
            if vh is not None:
                jobs[(False, vh)] = v_src
            if fh is not None:
                jobs[(True, fh)] = f_src

    print(f"Unique shaders from ProgramKeys.txt: {len(jobs)} ({sum(1 for k in jobs if not k[0])} vertex, {sum(1 for k in jobs if k[0])} fragment)")
    work = [(psp2cgc, is_frag, h, src, cache_dir) for (is_frag, h), src in jobs.items()]

    ok = cached = errs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        for status, h, msg in ex.map(compile_one, work):
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                errs += 1
                if errs <= 5:
                    print(f"COMPILE ERROR {h:X}: {msg}")
    print(f"Done: {ok} compiled, {cached} already cached, {errs} errors")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
