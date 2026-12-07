"""Inspect real Magna Europa + Expert AI saves for full HOI4 Grand Strategy systems."""
import re
from pathlib import Path

ROOT = Path(r"d:\Projects\Magna-Europa\engine")
SAVES = [
    "data/eai_barbarossa/eai_1936_02.hoi4",
    "data/eai_barbarossa/eai_1939_09.hoi4",
    "data/eai_barbarossa/eai_1941_07.hoi4",
    "data/eai_barbarossa/eai_moscow_1942_09.hoi4",
]

for rel in SAVES:
    p = ROOT / rel
    if not p.exists():
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    print(f"\n================ {rel} ================")
    countries_pos = txt.find("\ncountries={\n")
    if countries_pos < 0:
        continue
    ctext = txt[countries_pos:]
    for tag in ("GER", "SOV"):
        m = re.search(rf"\n\t{tag}=\{{\n", ctext)
        if not m:
            continue
        # Bound to next country block
        nxt = re.search(r"\n\t[A-Z0-9]{3}=\{\n", ctext[m.end() :])
        end = m.end() + nxt.start() if nxt else m.end() + 400_000
        sub = ctext[m.start() : end]
        foc_m = re.search(r"focus=\{(.*?)\n\t\t\}", sub, re.S)
        foc = re.findall(r"completed=([^\s\}]+)", foc_m.group(1)) if foc_m else []
        if not foc and foc_m:
            foc = re.findall(r'"([^"]+)"', foc_m.group(1))
        pol = re.search(r"political_power=([0-9.\-]+)", sub)
        stab = re.search(r"stability=([0-9.\-]+)", sub)
        ws = re.search(r"war_support=([0-9.\-]+)", sub)
        axp = re.search(r"army_experience=([0-9.\-]+)", sub)
        airxp = re.search(r"air_experience=([0-9.\-]+)", sub)
        ideas_m = re.search(r"ideas=\{\s*([^\}]+)\}", sub)
        tech_m = re.search(r"technology=\{\s*technologies=\{(.*?)\n\t\t\t\}", sub, re.S)
        techs = re.findall(r"\n\t\t\t\t([a-zA-Z0-9_]+)=\{", tech_m.group(1)) if tech_m else []
        print(
            f"  {tag}: focuses={len(foc)} techs={len(techs)} "
            f"pp={pol.group(1) if pol else '?'} stab={stab.group(1) if stab else '?'} "
            f"ws={ws.group(1) if ws else '?'} army_xp={axp.group(1) if axp else '?'} air_xp={airxp.group(1) if airxp else '?'}"
        )
        print(f"    focuses ({len(foc)}): {foc}")
        if ideas_m:
            print(f"    ideas  : {ideas_m.group(1).strip().split()[:25]}")
        print(f"    techs ({len(techs)}): {techs[:45]}")
