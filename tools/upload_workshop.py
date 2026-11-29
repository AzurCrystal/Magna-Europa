"""Upload a HOI4 mod to Steam Workshop via the already-running Steam desktop client.

Uses an official Valve steam_api64.dll (ISteamUGC flat C API) over Steam's local IPC
pipe instead of steamcmd, so your desktop Steam client is NEVER logged out or kicked
offline, and no password or Steam Guard code is needed.

Usage:
    python tools/upload_workshop.py --changenote "v1.0.4 - ..."
    python tools/upload_workshop.py --dry-run
    python tools/upload_workshop.py --mod-prefix mods/Magna-Europa/ --item-id 3809580289 --changenote "..."
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

APP_ID = 394360
DEFAULT_ITEM_ID = 3809580289
DEFAULT_MOD_PREFIX = "mods/Magna-Europa/"
CALLBACK_SUBMIT_ITEM_UPDATE_RESULT = 3404  # k_iSteamUGCCallbacks (3400) + 4

STEAM_COMMON_DIRS = [
    Path(r"C:\Program Files (x86)\Steam\steamapps\common"),
    Path(r"D:\SteamLibrary\steamapps\common"),
    Path(r"E:\SteamLibrary\steamapps\common"),
    Path(r"D:\Steam\steamapps\common"),
]

PREFERRED_DLL_RELPATHS = [
    r"dota 2 beta\game\bin\win64\steam_api64.dll",
    r"Factorio\bin\x64\steam_api64.dll",
    r"Barotrauma\steam_api64.dll",
    r"Hearts of Iron IV\steam_api64.dll",
]

UPDATE_STATUS_NAMES = {
    0: "Invalid",
    1: "PreparingConfig",
    2: "PreparingContent",
    3: "UploadingContent",
    4: "UploadingPreviewFile",
    5: "CommittingChanges",
}

ERESULT_NAMES = {
    1: "OK",
    2: "Fail",
    3: "NoConnection",
    8: "InvalidParam",
    9: "FileNotFound",
    15: "AccessDenied",
    16: "Timeout",
    20: "ServiceUnavailable",
    21: "NotLoggedOn",
    25: "LimitExceeded",
    29: "DuplicateRequest",
    42: "NoMatch",
    44: "InsufficientPrivilege",
}


class SubmitItemUpdateResult(ctypes.Structure):
    _pack_ = 8  # VALVE_CALLBACK_PACK_LARGE on Windows
    _fields_ = [
        ("m_eResult", ctypes.c_int32),
        ("m_bUserNeedsToAcceptWorkshopLegalAgreement", ctypes.c_bool),
        ("m_nPublishedFileId", ctypes.c_uint64),
    ]


def list_pe_exports(dll_path: Path) -> list[str]:
    data = dll_path.read_bytes()
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off : pe_off + 4] != b"PE\0\0":
        return []
    num_sec = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_sz = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    if struct.unpack_from("<H", data, opt_off)[0] != 0x20B:  # PE32+
        return []
    exp_rva = struct.unpack_from("<I", data, opt_off + 112)[0]
    if not exp_rva:
        return []
    secs = [
        struct.unpack_from("<IIII", data, opt_off + opt_sz + i * 40 + 8)
        for i in range(num_sec)
    ]

    def rva2off(rva: int) -> int:
        for vsz, va, rsz, ra in secs:
            if va <= rva < va + max(vsz, rsz):
                return ra + (rva - va)
        raise ValueError(rva)

    eo = rva2off(exp_rva)
    num_names, _, names_rva = struct.unpack_from("<III", data, eo + 24)
    no = rva2off(names_rva)
    exports: list[str] = []
    for i in range(num_names):
        off = rva2off(struct.unpack_from("<I", data, no + i * 4)[0])
        exports.append(data[off : data.index(b"\0", off)].decode("ascii", errors="replace"))
    return exports


def is_usable_valve_dll(p: Path) -> tuple[bool, list[str]]:
    if not p.is_file():
        return False, []
    # Official Valve steam_api64.dll is ~220-360 KB; skip oversized proxy wrappers.
    if p.stat().st_size > 500_000:
        return False, []
    try:
        exps = list_pe_exports(p)
    except Exception:
        return False, []
    exp_set = set(exps)
    required = {
        "SteamAPI_InitFlat",
        "SteamAPI_Shutdown",
        "SteamAPI_RunCallbacks",
        "SteamAPI_ISteamUGC_StartItemUpdate",
        "SteamAPI_ISteamUGC_SetItemContent",
        "SteamAPI_ISteamUGC_SubmitItemUpdate",
        "SteamAPI_ISteamUGC_GetItemUpdateProgress",
        "SteamAPI_ISteamUtils_IsAPICallCompleted",
        "SteamAPI_ISteamUtils_GetAPICallResult",
        "SteamAPI_ISteamUser_BLoggedOn",
        "SteamAPI_ISteamUser_GetSteamID",
    }
    has_getters = (
        any(e.startswith("SteamAPI_SteamUGC_v") for e in exps)
        and any(e.startswith("SteamAPI_SteamUtils_v") for e in exps)
        and any(e.startswith("SteamAPI_SteamUser_v") for e in exps)
    )
    return (required.issubset(exp_set) and has_getters), exps


def find_steam_api_dll(explicit: str | None) -> tuple[Path, list[str]]:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            p = p / "steam_api64.dll"
        ok, exps = is_usable_valve_dll(p)
        if ok:
            return p, exps
        raise FileNotFoundError(f"Usable official steam_api64.dll not found at {explicit}")

    env_dll = os.environ.get("STEAM_API_DLL")
    if env_dll:
        p = Path(env_dll)
        ok, exps = is_usable_valve_dll(p)
        if ok:
            return p, exps

    for common in STEAM_COMMON_DIRS:
        if not common.is_dir():
            continue
        for rel in PREFERRED_DLL_RELPATHS:
            p = common / rel
            ok, exps = is_usable_valve_dll(p)
            if ok:
                return p, exps
        for p in common.glob("**/steam_api64.dll"):
            ok, exps = is_usable_valve_dll(p)
            if ok:
                return p, exps

    raise FileNotFoundError(
        "Could not locate an official Steamworks steam_api64.dll with SteamAPI_InitFlat; pass --steam-dll"
    )


def stage_tracked_mod(repo_root: Path, mod_prefix: str, stage_dir: Path) -> int:
    if not mod_prefix.endswith("/"):
        mod_prefix += "/"
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=str(repo_root))
    files = [
        f.decode("utf-8")
        for f in raw.split(b"\0")
        if f and f.decode("utf-8").startswith(mod_prefix)
    ]
    if not files:
        raise RuntimeError(f"No git-tracked files found under {mod_prefix}")

    banned = [f for f in files if f.endswith("hoi4_screen.png")]
    if banned:
        raise RuntimeError(f"Banned files tracked in git: {banned}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for rel_full in files:
        rel = rel_full[len(mod_prefix):]
        src = repo_root / rel_full
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return len(files)


def load_steam_api(dll_path: Path, exports: list[str]):
    os.environ["SteamAppId"] = str(APP_ID)
    os.environ["SteamGameId"] = str(APP_ID)
    api = ctypes.CDLL(str(dll_path))

    api.SteamAPI_InitFlat.argtypes = [ctypes.c_char_p]
    api.SteamAPI_InitFlat.restype = ctypes.c_int32
    api.SteamAPI_Shutdown.argtypes = []
    api.SteamAPI_Shutdown.restype = None
    api.SteamAPI_RunCallbacks.argtypes = []
    api.SteamAPI_RunCallbacks.restype = None

    ugc_getter_name = sorted(e for e in exports if e.startswith("SteamAPI_SteamUGC_v"))[-1]
    utils_getter_name = sorted(e for e in exports if e.startswith("SteamAPI_SteamUtils_v"))[-1]
    user_getter_name = sorted(e for e in exports if e.startswith("SteamAPI_SteamUser_v"))[-1]

    for name in (ugc_getter_name, utils_getter_name, user_getter_name):
        fn = getattr(api, name)
        fn.argtypes = []
        fn.restype = ctypes.c_void_p

    api.SteamAPI_ISteamUser_BLoggedOn.argtypes = [ctypes.c_void_p]
    api.SteamAPI_ISteamUser_BLoggedOn.restype = ctypes.c_bool
    api.SteamAPI_ISteamUser_GetSteamID.argtypes = [ctypes.c_void_p]
    api.SteamAPI_ISteamUser_GetSteamID.restype = ctypes.c_uint64

    api.SteamAPI_ISteamUGC_StartItemUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    api.SteamAPI_ISteamUGC_StartItemUpdate.restype = ctypes.c_uint64

    api.SteamAPI_ISteamUGC_SetItemContent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    api.SteamAPI_ISteamUGC_SetItemContent.restype = ctypes.c_bool

    api.SteamAPI_ISteamUGC_SetItemPreview.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    api.SteamAPI_ISteamUGC_SetItemPreview.restype = ctypes.c_bool

    api.SteamAPI_ISteamUGC_SubmitItemUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    api.SteamAPI_ISteamUGC_SubmitItemUpdate.restype = ctypes.c_uint64

    api.SteamAPI_ISteamUGC_GetItemUpdateProgress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    api.SteamAPI_ISteamUGC_GetItemUpdateProgress.restype = ctypes.c_int32

    api.SteamAPI_ISteamUtils_IsAPICallCompleted.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_bool),
    ]
    api.SteamAPI_ISteamUtils_IsAPICallCompleted.restype = ctypes.c_bool

    api.SteamAPI_ISteamUtils_GetAPICallResult.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_bool),
    ]
    api.SteamAPI_ISteamUtils_GetAPICallResult.restype = ctypes.c_bool

    return api, ugc_getter_name, utils_getter_name, user_getter_name


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload a HOI4 mod to Steam Workshop using the running Steam client (no steamcmd disconnect)."
    )
    parser.add_argument("--item-id", type=int, default=DEFAULT_ITEM_ID)
    parser.add_argument("--mod-prefix", default=DEFAULT_MOD_PREFIX)
    parser.add_argument("--changenote", default="")
    parser.add_argument("--update-preview", action="store_true", help="Also re-upload thumbnail.png")
    parser.add_argument("--steam-dll", default=None, help="Path to an official Valve steam_api64.dll")
    parser.add_argument("--dry-run", action="store_true", help="Stage files and verify Steam IPC only")
    parser.add_argument("--timeout", type=int, default=600, help="Upload timeout in seconds")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    dll_path, exports = find_steam_api_dll(args.steam_dll)
    print(f"Using Steamworks DLL: {dll_path}")

    api, ugc_getter, utils_getter, user_getter = load_steam_api(dll_path, exports)
    err = ctypes.create_string_buffer(1024)
    rc = api.SteamAPI_InitFlat(err)
    if rc != 0:
        msg = err.value.decode("utf-8", errors="replace")
        print(f"ERROR: SteamAPI_InitFlat failed (rc={rc}): {msg}", file=sys.stderr)
        print("Make sure desktop Steam.exe is running and logged in.", file=sys.stderr)
        return 1

    stage_dir = repo_root / "_dev" / "_workshop_stage"
    try:
        user = getattr(api, user_getter)()
        utils = getattr(api, utils_getter)()
        ugc = getattr(api, ugc_getter)()
        if not (user and utils and ugc):
            print(f"ERROR: Missing Steam interface (user={user}, utils={utils}, ugc={ugc})", file=sys.stderr)
            return 1

        logged_on = api.SteamAPI_ISteamUser_BLoggedOn(user)
        steam_id = api.SteamAPI_ISteamUser_GetSteamID(user)
        print(f"Connected to running Steam client: SteamID64={steam_id}, logged_on={logged_on}")
        if not logged_on:
            print("ERROR: Desktop Steam client is not logged in / online.", file=sys.stderr)
            return 1

        count = stage_tracked_mod(repo_root, args.mod_prefix, stage_dir)
        print(f"Staged {count} tracked files into {stage_dir}")

        if args.dry_run:
            print("Dry run succeeded (no upload submitted).")
            return 0

        handle = api.SteamAPI_ISteamUGC_StartItemUpdate(ugc, APP_ID, args.item_id)
        if not handle or handle == 0xFFFFFFFFFFFFFFFF:
            print(f"ERROR: StartItemUpdate returned invalid handle {hex(handle)}", file=sys.stderr)
            return 1

        content_bytes = str(stage_dir.resolve()).encode("utf-8")
        if not api.SteamAPI_ISteamUGC_SetItemContent(ugc, handle, content_bytes):
            print("ERROR: SetItemContent returned False", file=sys.stderr)
            return 1

        if args.update_preview:
            preview = stage_dir / "thumbnail.png"
            if preview.is_file():
                if not api.SteamAPI_ISteamUGC_SetItemPreview(ugc, handle, str(preview.resolve()).encode("utf-8")):
                    print("WARNING: SetItemPreview returned False", file=sys.stderr)

        note_bytes = args.changenote.encode("utf-8")
        call_handle = api.SteamAPI_ISteamUGC_SubmitItemUpdate(ugc, handle, note_bytes)
        if not call_handle:
            print("ERROR: SubmitItemUpdate returned 0", file=sys.stderr)
            return 1
        print(f"Submitted Workshop update for item {args.item_id} (handle={hex(handle)}, call={call_handle})...")

        start_ts = time.monotonic()
        last_log = ""
        failed = ctypes.c_bool(False)
        processed = ctypes.c_uint64(0)
        total = ctypes.c_uint64(0)

        while True:
            api.SteamAPI_RunCallbacks()
            status = api.SteamAPI_ISteamUGC_GetItemUpdateProgress(
                ugc, handle, ctypes.byref(processed), ctypes.byref(total)
            )
            sname = UPDATE_STATUS_NAMES.get(status, str(status))
            if total.value > 0:
                pct = processed.value * 100.0 / total.value
                line = f"  [{sname}] {processed.value / (1024*1024):.2f} / {total.value / (1024*1024):.2f} MB ({pct:.1f}%)"
            else:
                line = f"  [{sname}]"
            if line != last_log:
                print(line, flush=True)
                last_log = line

            done = api.SteamAPI_ISteamUtils_IsAPICallCompleted(utils, call_handle, ctypes.byref(failed))
            if done:
                break
            if time.monotonic() - start_ts > args.timeout:
                print("ERROR: Timed out waiting for Workshop upload completion.", file=sys.stderr)
                return 1
            time.sleep(0.25)

        res = SubmitItemUpdateResult()
        io_failed = ctypes.c_bool(False)
        got = api.SteamAPI_ISteamUtils_GetAPICallResult(
            utils,
            call_handle,
            ctypes.byref(res),
            ctypes.sizeof(res),
            CALLBACK_SUBMIT_ITEM_UPDATE_RESULT,
            ctypes.byref(io_failed),
        )
        if not got or io_failed.value or failed.value:
            print(
                f"ERROR: Steam API call failed (got={got}, failed={failed.value}, io_failed={io_failed.value})",
                file=sys.stderr,
            )
            return 1

        rname = ERESULT_NAMES.get(res.m_eResult, f"EResult({res.m_eResult})")
        print(
            f"Upload finished: EResult={res.m_eResult} ({rname}), "
            f"PublishedFileId={res.m_nPublishedFileId}, "
            f"needs_legal_agreement={res.m_bUserNeedsToAcceptWorkshopLegalAgreement}"
        )
        if res.m_eResult != 1:
            return 1
        print(f"Workshop URL: https://steamcommunity.com/sharedfiles/filedetails/?id={res.m_nPublishedFileId}")
        return 0
    finally:
        api.SteamAPI_Shutdown()
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
