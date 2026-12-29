#!/usr/bin/env python3
"""Extract every UHardwareShader & UHardwareShaderMacros from the Xbox ISO, translate via tools/hw_translate.exe
(exact HardwareShaderCg.cpp), and offline-compile every variant with Sony's psp2cgc.exe into
game/PortSystem/ShaderCache/v2/{v,f}/<top2>/<HASH>.gxp.
"""
import concurrent.futures
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shader_pack  # exact xxh3() matching ShaderPack.cpp
import offline_compile_shaders as ocs

SALT_VERT = 0x46503332
SALT_FRAG = 0x46503136

TARGET_PACKAGES = [
    "Textures/HardwareShaders.utx",
    "Textures/FrameFX.utx",
    "Textures/MarkerIconTextures.utx",
    "Textures/Shadow.utx",
    "Textures/KaminoTextures.utx",
    "Textures/HUDTextures.utx",
    "Textures/WeaponTextures.utx",
    "Textures/Arena_Textures.utx",
    "LinearMaps/Entry.ctm",
    "LinearMaps/PRO.ctm",
    "LinearMaps/RAS_01B.ctm",
    "LinearMaps/YYY_05C.ctm",
    "LinearMaps/YYY_05D.ctm",
    "LinearMaps/YYY_06C.ctm",
    "LinearMaps/GEO_01A.ctm",
    "LinearMaps/GEO_01B.ctm",
    "LinearMaps/GEO_03A.ctm",
]


def read_compact_index(buf, pos):
    b0 = buf[pos]; pos += 1
    neg = b0 & 0x80
    val = b0 & 0x3F
    if b0 & 0x40:
        b1 = buf[pos]; pos += 1
        val |= (b1 & 0x7F) << 6
        if b1 & 0x80:
            b2 = buf[pos]; pos += 1
            val |= (b2 & 0x7F) << 13
            if b2 & 0x80:
                b3 = buf[pos]; pos += 1
                val |= (b3 & 0x7F) << 20
                if b3 & 0x80:
                    b4 = buf[pos]; pos += 1
                    val |= b4 << 27
    return (-val if neg else val), pos


def read_fstring(buf, pos):
    length, pos = read_compact_index(buf, pos)
    if length == 0:
        return "", pos
    if length < 0:
        cnt = -length
        raw = buf[pos:pos + cnt * 2]
        pos += cnt * 2
        return raw.decode("utf-16le", "ignore").rstrip("\x00"), pos
    raw = buf[pos:pos + length]
    pos += length
    return raw.decode("latin1", "ignore").rstrip("\x00"), pos


def parse_ue2_package(data):
    if len(data) < 36:
        return [], []
    sig, ver, lic, flags, ncnt, noff, ecnt, eoff, icnt, ioff = struct.unpack_from("<IHHIIIIIII", data, 0)
    if sig != 0x9E2A83C1:
        return [], []

    # Name table
    names = []
    pos = noff
    for _ in range(ncnt):
        s, pos = read_fstring(data, pos)
        pos += 4  # flags
        names.append(s)

    # Import table
    imports = []
    pos = ioff
    for _ in range(icnt):
        cls_pkg, pos = read_compact_index(data, pos)
        cls_name, pos = read_compact_index(data, pos)
        pkg_idx, pos = struct.unpack_from("<i", data, pos)[0], pos + 4
        obj_name, pos = read_compact_index(data, pos)
        imports.append(names[obj_name] if 0 <= obj_name < len(names) else "")

    # Export table
    exports = []
    pos = eoff
    for _ in range(ecnt):
        cls_idx, pos = read_compact_index(data, pos)
        super_idx, pos = read_compact_index(data, pos)
        pkg_idx = struct.unpack_from("<i", data, pos)[0]; pos += 4
        if ver >= 159:
            _, pos = read_compact_index(data, pos)
        obj_name, pos = read_compact_index(data, pos)
        obj_flags = struct.unpack_from("<I", data, pos)[0]; pos += 4
        if ver < 151:
            serial_sz, pos = read_compact_index(data, pos)
            serial_off = 0
            if serial_sz > 0:
                serial_off, pos = read_compact_index(data, pos)
        else:
            serial_sz, serial_off = struct.unpack_from("<II", data, pos); pos += 8
        cls_str = ""
        if cls_idx < 0 and (-cls_idx - 1) < len(imports):
            cls_str = imports[-cls_idx - 1]
        exports.append((cls_str, names[obj_name] if 0 <= obj_name < len(names) else "", serial_off, serial_sz))

    def read_props(buf, start, end):
        props = {}
        p = start
        while p < end:
            nidx, p = read_compact_index(buf, p)
            if nidx < 0 or nidx >= len(names):
                break
            pname = names[nidx]
            if pname == "None":
                break
            if p >= end:
                break
            info = buf[p]; p += 1
            ptype = info & 0x0F
            size_code = (info >> 4) & 0x07
            is_arr = (info & 0x80) != 0
            if ptype == 10:  # StructProperty
                _, p = read_compact_index(buf, p)
            if ptype == 3:  # BoolProperty: value is in is_arr bit, 0 bytes payload
                props[pname] = 1 if is_arr else 0
                continue
            if size_code == 0: sz = 1
            elif size_code == 1: sz = 2
            elif size_code == 2: sz = 4
            elif size_code == 3: sz = 12
            elif size_code == 4: sz = 16
            elif size_code == 5: sz = buf[p]; p += 1
            elif size_code == 6: sz = struct.unpack_from("<H", buf, p)[0]; p += 2
            elif size_code == 7: sz = struct.unpack_from("<I", buf, p)[0]; p += 4
            if is_arr:
                b = buf[p]; p += 1
                if b >= 0x80:
                    if b >= 0xC0: p += 3
                    else: p += 1
            val_end = p + sz
            if ptype == 13:  # StrProperty
                s, _ = read_fstring(buf, p)
                props[pname] = s
            elif ptype == 9 and pname == "StreamMapping":  # ArrayProperty of bytes
                cnt, ap = read_compact_index(buf, p)
                props[pname] = list(buf[ap:ap + cnt])
            p = val_end
        return props

    shaders = []
    macros = []
    for cls_str, obj_name, off, sz in exports:
        if sz <= 0 or off <= 0 or off + sz > len(data):
            continue
        if cls_str == "HardwareShaderMacros":
            props = read_props(data, off, off + sz)
            if "Macros" in props:
                macros.append((obj_name, props["Macros"]))
        elif cls_str == "HardwareShader":
            props = read_props(data, off, off + sz)
            if any(k in props for k in ("XVertexShaderText", "VertexShaderText", "XPixelShaderText", "PixelShaderText")):
                props["_Name"] = obj_name
                shaders.append(props)
    return shaders, macros


def read_xiso_files(iso_path):
    files = {}
    with open(iso_path, "rb") as f:
        f.seek(32 * 2048)
        hdr = f.read(2048)
        root_sec, root_sz = struct.unpack("<II", hdr[20:28])
        def walk(sec, sz, prefix=""):
            f.seek(sec * 2048)
            data = f.read(sz)
            def visit(off):
                if off >= len(data): return
                l, r, fsec, fsz, attr, nlen = struct.unpack("<HHIIBB", data[off:off + 14])
                name = data[off + 14:off + 14 + nlen].decode("ascii", "ignore")
                if l: visit(l * 4)
                p = prefix + name
                if attr & 0x10:
                    if fsec and fsz: walk(fsec, fsz, p + "/")
                else:
                    files[p] = (fsec, fsz)
                if r: visit(r * 4)
            visit(0)
        walk(root_sec, root_sz)
    return files


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    iso_path = os.path.join(root, "game", "Star Wars - Republic Commando (USA).xiso.iso")
    cache_dir = os.path.join(root, "game", "PortSystem", "ShaderCache")
    translator = os.path.join(root, "tools", "hw_translate.exe")
    psp2cgc = ocs.find_psp2cgc()

    iso_files = read_xiso_files(iso_path)
    all_shaders = []
    all_macros = {}

    with open(iso_path, "rb") as f:
        for pkg_name in TARGET_PACKAGES:
            if pkg_name not in iso_files:
                continue
            sec, sz = iso_files[pkg_name]
            f.seek(sec * 2048)
            data = f.read(sz)
            sh, mc = parse_ue2_package(data)
            for mname, mtext in mc:
                all_macros[mname] = mtext
            for s in sh:
                s["_Pkg"] = pkg_name
                all_shaders.append(s)

    macro_text = ""
    for k, v in all_macros.items():
        if "hbump" in k.lower() or len(v) > len(macro_text):
            macro_text = v
    print(f"Found {len(all_shaders)} HardwareShader objects across {len(TARGET_PACKAGES)} packages; macros={list(all_macros.keys())} ({len(macro_text)} chars)")

    # Deduplicate by (v_text, p_text, color_inputs)
    unique_specs = {}
    for s in all_shaders:
        xv = s.get("XVertexShaderText", "")
        xp = s.get("XPixelShaderText", "")
        pv = s.get("VertexShaderText", "")
        pp = s.get("PixelShaderText", "")
        use_v = xv if len(xv) > 1 else pv
        use_p = xp if len(xp) > 1 else pp
        if not use_v or not use_p:
            continue
        sm = s.get("StreamMapping", [])
        color_inputs = 0
        for idx, fn in enumerate(sm[:16]):
            if fn in (2, 3):  # FVF_Diffuse, FVF_Specular
                color_inputs |= (1 << idx)
        # Detect likely cube stages (texm3x3vspec -> stage 2/3, or common cube masks)
        cube_candidates = [0]
        if "texm3x3vspec" in use_p.lower():
            cube_candidates.extend([4, 8])
        elif "texreg2rgb" in use_p.lower():
            cube_candidates.extend([2, 4, 8])
        elif "tex " in use_p.lower():
            # Some env/specular shaders bind a cubemap on stage 1, 2, or 3
            cube_candidates.extend([2, 4, 8])
        signed_candidates = [0]
        if "texbem" in use_p.lower() or "bump" in s.get("_Name", "").lower() or "distort" in s.get("_Name", "").lower():
            signed_candidates.extend([1, 2, 4, 8])
        alpha_candidates = [0, 1] if s.get("AlphaTest", 0) else [0, 1]
        for cs in sorted(set(cube_candidates)):
            for ss in sorted(set(signed_candidates)):
                for at in alpha_candidates:
                    key = (use_v, use_p, cs, color_inputs, at, ss)
                    unique_specs[key] = (s["_Name"], pv, pp)

    print(f"Translating {len(unique_specs)} shader variants via hw_translate.exe...")
    jobs = {}
    with tempfile.TemporaryDirectory() as td:
        mpath = os.path.join(td, "macros.txt")
        with open(mpath, "w", encoding="latin1", newline="\n") as mf:
            mf.write(macro_text)
        vpath = os.path.join(td, "v.txt")
        ppath = os.path.join(td, "p.txt")
        ov = os.path.join(td, "out_v.cg")
        op = os.path.join(td, "out_f.cg")
        translated = 0
        for (use_v, use_p, cs, ci, at, ss), (sname, pv, pp) in unique_specs.items():
            with open(vpath, "w", encoding="latin1", newline="\n") as f: f.write(use_v)
            with open(ppath, "w", encoding="latin1", newline="\n") as f: f.write(use_p)
            r = subprocess.run([translator, vpath, ppath, mpath, str(cs), str(ci), str(at), str(ss), ov, op],
                               capture_output=True)
            if r.returncode != 0 and pv and pp and (pv != use_v or pp != use_p):
                with open(vpath, "w", encoding="latin1", newline="\n") as f: f.write(pv)
                with open(ppath, "w", encoding="latin1", newline="\n") as f: f.write(pp)
                r = subprocess.run([translator, vpath, ppath, mpath, str(cs), str(ci), str(at), str(ss), ov, op],
                                   capture_output=True)
            if r.returncode != 0:
                continue
            translated += 1
            vs = open(ov, "r", encoding="utf-8").read()
            fs = open(op, "r", encoding="utf-8").read()
            vh = ocs.hash_source(vs, False)
            fh = ocs.hash_source(fs, True)
            if vh is not None:
                jobs[(False, vh)] = vs
            if fh is not None:
                jobs[(True, fh)] = fs

    print(f"Translated {translated} variants -> {len(jobs)} unique Cg shaders ({sum(1 for k in jobs if not k[0])} V, {sum(1 for k in jobs if k[0])} F)")
    work = [(psp2cgc, is_frag, h, src, cache_dir) for (is_frag, h), src in jobs.items()]
    ok = cached = errs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        for status, h, msg in ex.map(ocs.compile_one, work):
            if status == "ok": ok += 1
            elif status == "cached": cached += 1
            else:
                errs += 1
                if errs <= 5:
                    print(f"COMPILE ERROR {h:X}: {msg}")
    print(f"Hardware shaders done: {ok} compiled, {cached} already cached, {errs} errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
