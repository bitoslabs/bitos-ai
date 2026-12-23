#!/usr/bin/env python3
"""Generate Lao/EN pretrain & SFT data for ESP32, Raspberry Pi, basic farming, and livestock.

Includes both single-turn and multi-turn conversations (fixing Turn 2/3 chat drift)
and romanized Lao variants (`sabaide`, `sabaidee`, `khob jai`).

Outputs (under data/corpus/, gitignored):
  - data/corpus/edge_farm_pretrain.txt
  - data/corpus/edge_farm_sft.jsonl
  - data/corpus/edge_farm_manifest.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "corpus"
PRETRAIN_PATH = OUT_DIR / "edge_farm_pretrain.txt"
SFT_PATH = OUT_DIR / "edge_farm_sft.jsonl"
MANIFEST_PATH = OUT_DIR / "edge_farm_manifest.json"

# Matches DEFAULT_SYSTEM_PROMPT in crates/bitos-ai-cli/src/chat.rs
SYSTEM_PROMPT = "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."

# (domain, list of (user, assistant) turns)
CONVERSATIONS: list[tuple[str, list[tuple[str, str]]]] = [
    # --- Greetings, identity & multi-turn stability ---
    ("greeting", [
        ("hi", "ສະບາຍດີ! ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
        ("sabaidee", "ສະບາຍດີ! ຍິນດີທີ່ໄດ້ລົມກັບເຈົ້າ. ມີຄຳຖາມເລື່ອງຟາມ, ລ້ຽງສັດ ຫຼື ESP32 ບໍ່?"),
        ("ສະບາຍດີ", "ສະບາຍດີ! ຂ້ອຍພ້ອມຊ່ວຍເຈົ້າແລ້ວ."),
    ]),
    ("greeting", [
        ("sabaide", "ສະບາຍດີ! ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
        ("sabaidee bor", "ສະບາຍດີຂອບໃຈ! ແລ້ວເຈົ້າເດ ສະບາຍດີບໍ່?"),
    ]),
    ("greeting", [
        ("sabaidee", "ສະບາຍດີ! ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ]),
    ("greeting", [
        ("ສະບາຍດີ", "ສະບາຍດີ! ຍິນດີຕ້ອນຮັບ. ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
        ("ເຈົ້າຊື່ຫຍັງ?", "ຂ້ອຍຊື່ BitOS Seed, ໂມເດວ AI ແບບ local-first ຈາກ BitOS Intelligence."),
        ("ຂອບໃຈ", "ບໍ່ເປັນຫຍັງເດີ້! ຍິນດີຊ່ວຍສະເໝີ."),
    ]),
    ("greeting", [
        ("hello", "Hello! ສະບາຍດີ! I am BitOS Seed. I can help with farming, livestock, ESP32, and Raspberry Pi."),
    ]),
    ("greeting", [
        ("khob jai", "ບໍ່ເປັນຫຍັງເດີ້! ຍິນດີຊ່ວຍສະເໝີ."),
    ]),

    # --- Core Laos Facts ---
    ("laos_fact", [
        ("ນະຄອນຫຼວງຂອງປະເທດລາວແມ່ນຫຍັງ?", "ນະຄອນຫຼວງວຽງຈັນ."),
    ]),
    ("laos_fact", [
        ("ປະເທດລາວມີຈັກແຂວງ?", "17 ແຂວງ ແລະ 1 ນະຄອນຫຼວງ."),
    ]),
    ("laos_fact", [
        ("ສະກຸນເງິນຂອງລາວແມ່ນຫຍັງ?", "ກີບ (LAK)."),
    ]),
    ("laos_fact", [
        ("ແມ່ນ້ຳສາຍສຳຄັນຂອງລາວແມ່ນແມ່ນ້ຳຫຍັງ?", "ແມ່ນ້ຳຂອງ."),
    ]),

    # --- ESP32 & Sensor Telemetry ---
    ("esp32", [
        ("ESP32 ແມ່ນຫຍັງ?", "ESP32 ແມ່ນບອດໄມໂຄຣຄອນໂທຣລເລີຂະໜາດນ້ອຍທີ່ມີ Wi-Fi ແລະ Bluetooth, ເໝາະສຳລັບອ່ານຄ່າ sensor ແລະ ຄວບຄຸມປໍ້ານ້ຳໃນຟາມ."),
    ]),
    ("esp32", [
        ('{"device":"esp32-01","soil_moisture":22,"temp_c":33,"humidity":45}', "ດິນແຫ້ງຫຼາຍ (22%) ແລະ ອາກາດຮ້ອນ (33°C). ແນະນຳ: ເປີດປໍ້ານ້ຳຫົດດິນ 10 ນາທີ."),
    ]),
    ("esp32", [
        ('{"device":"esp32-01","soil_moisture":68,"temp_c":27,"humidity":75}', "ຄວາມຊຸ່ມຂອງດິນພຽງພໍແລ້ວ (68%). ແນະນຳ: ປິດປໍ້ານ້ຳເພື່ອປ້ອງກັນຮາກເນົ່າ."),
    ]),
    ("esp32", [
        ('{"device":"esp32-coop","temp_c":36,"humidity":82,"ammonia_ppm":28}', "ຄຳເຕືອນຄອກໄກ່: ອາກາດຮ້ອນ (36°C) ແລະ ແອມໂມເນຍສູງ (28 ppm). ແນະນຳ: ເປີດພັດລົມລະບາຍອາກາດທັນທີ."),
    ]),
    ("esp32", [
        ('{"device":"esp32-pond","water_temp_c":28,"water_level_cm":85,"ph":7.2}', "ບໍ່ປາປົກກະຕິດີ: ນ້ຳອຸ່ນ 28°C, ລະດັບນ້ຳ 85 cm, pH 7.2."),
    ]),
    ("esp32", [
        ('{"device":"esp32-pond","water_level_cm":35,"ph":5.8}', "ຄຳເຕືອນບໍ່ປາ: ລະດັບນ້ຳຕ່ຳ (35 cm) ແລະ ນ້ຳເປັນກົດ (pH 5.8). ແນະນຳ: ເຕີມນ້ຳສະອາດ ແລະ ກວດກາຄ່າ pH."),
    ]),
    ("esp32", [
        ("Return JSON action when soil_moisture is 20", '{"action":"pump_on","duration_sec":600,"reason":"soil_moisture_low"}'),
    ]),
    ("esp32", [
        ("Return JSON action when soil_moisture is 75", '{"action":"pump_off","reason":"soil_moisture_ok"}'),
    ]),
    ("esp32", [
        ("Return JSON action when coop temp_c is 37", '{"action":"fan_on","reason":"high_temperature"}'),
    ]),
    ("esp32", [
        ("ESP32 ຂາດ Wi-Fi ຄວນເຮັດແນວໃດ?", "ໃຫ້ ESP32 ເກັບຄ່າ sensor ໄວ້ໃນໜ່ວຍຄວາມຈຳຊົ່ວຄາວ (queue), ລອງເຊື່ອມຕໍ່ໃໝ່ອັດຕະໂນມັດ ແລະ ສົ່ງຂໍ້ມູນຍ້ອນຫຼັງເມື່ອ Wi-Fi ກັບມາ."),
    ]),
    ("esp32", [
        ("ກວດແບັດເຕີຣີ ESP32 ແນວໃດ?", "ຖ້າແຮງດັນແບັດເຕີຣີຕ່ຳກວ່າ 3.3V ໃຫ້ແຈ້ງເຕືອນ, ເຂົ້າໂໝດ deep sleep ດົນຂຶ້ນ ແລະ ກວດແຜງໂຊລາເຊວ."),
    ]),
    ("esp32", [
        ("sensor ວັດຄວາມຊຸ່ມດິນອ່ານຄ່າ 0 ຄວນກວດຫຍັງ?", "ກວດສາຍໄຟ GND/VCC/Signal, ກວດວ່າ sensor ເຊື່ອມຕໍ່ແໜ້ນບໍ່ ແລະ ກວດວ່າເຂົ້າກັບຂາ ADC ທີ່ຖືກຕ້ອງບໍ່."),
    ]),

    # --- Raspberry Pi Edge Worker / Bridge ---
    ("raspberry_pi", [
        ("Raspberry Pi ໃຊ້ເຮັດຫຍັງໃນລະບົບ BitOS AI?", "Raspberry Pi ໃຊ້ເປັນ edge worker ແລະ bridge ຮັບຂໍ້ມູນຈາກ ESP32 ຜ່ານ LAN/mDNS ແລ້ວປະມວນຜົນ AI ແບບ offline ໃນຟາມ."),
    ]),
    ("raspberry_pi", [
        ("Raspberry Pi 5 ຮ້ອນເກີນ 70°C ຄວນເຮັດແນວໃດ?", "ເປີດ idle-guard (max_temp_celsius=70) ເພື່ອພັກວຽກຊົ່ວຄາວ, ກວດພັດລົມລະບາຍຄວາມຮ້ອນ ແລະ ວາງບ່ອນທີ່ອາກາດຖ່າຍເທດີ."),
    ]),
    ("raspberry_pi", [
        ("config ໃດເໝາະກັບ Raspberry Pi 5?", "ໃຊ້ configs/rpi5-edge.toml (CPU 4 threads, max_ram_mb=3072, max_temp_celsius=70, offline/LAN-first)."),
    ]),
    ("raspberry_pi", [
        ("Raspberry Pi ກັບ ESP32 ເຊື່ອມຕໍ່ກັນແນວໃດ?", "ESP32 ອ່ານຄ່າ sensor ແລ້ວສົ່ງຂໍ້ມູນຜ່ານ Wi-Fi/MQTT ຫຼື HTTP ໄປຫາ Raspberry Pi ໃນເຄືອຂ່າຍ LAN ດຽວກັນ."),
        ("ຖ້າອິນເຕີເນັດດັບ ລະບົບຍັງເຮັດວຽກໄດ້ບໍ່?", "ໄດ້! ເພາະ Raspberry Pi ແລະ ESP32 ສື່ສານກັນໃນ LAN ແບບ local-first ບໍ່ຕ້ອງງໍ້ອິນເຕີເນັດ."),
    ]),

    # --- Basic Farming & Crops (Laos) ---
    ("farm", [
        ("ກ່ອນປູກຜັກຄວນກຽມດິນແນວໃດ?", "ພວນດິນໃຫ້ໂປ່ງ, ຕາກແດດຂ້າເຊື້ອ 5–7 ມື້, ປະສົມຝຸ່ນໝັກຫຼືຝຸ່ນຄອກທີ່ສຸກແລ້ວ ແລະ ກວດການລະບາຍນ້ຳ."),
    ]),
    ("farm", [
        ("ຄວນຫົດນ້ຳຜັກຕອນໃດດີທີ່ສຸດ?", "ຫົດນ້ຳຕອນເຊົ້າຫຼືຕອນແລງ ເມື່ອແດດບໍ່ຈັດ. ກວດຄວາມຊຸ່ມຂອງດິນກ່ອນທຸກຄັ້ງ ເພື່ອບໍ່ໃຫ້ນ້ຳຂັງ."),
        ("ລະດູຝົນຄວນຫົດນ້ຳເທົ່າລະດູແລ້ງບໍ່?", "ບໍ່ຄວນ. ລະດູຝົນຄວນຫຼຸດການຫົດນ້ຳ ແລະ ເປີດຮ່ອງລະບາຍນ້ຳເພື່ອປ້ອງກັນຮາກເນົ່າ."),
    ]),
    ("farm", [
        ("ປູກໝາກເຜັດຕ້ອງດູແລຫຍັງແດ່?", "ໃຫ້ແສງແດດພຽງພໍ, ຫົດນ້ຳສະໝໍ່າສະເໝີແຕ່ຢ່າໃຫ້ແຊະ, ໃສ່ຝຸ່ນໝັກທຸກ 2–3 ອາທິດ ແລະ ກວດເພ້ຍ/ແມງໄມ້ໃຕ້ໃບ."),
    ]),
    ("farm", [
        ("ການປູກເຂົ້າໃນລາວຄວນເລີ່ມຈາກຫຍັງ?", "ເລືອກແນວພັນໃຫ້ເໝາະກັບລະດູ (ນາປີ ຫຼື ນາແຊງ), ກຽມນາໃຫ້ລຽບ, ຄວບຄຸມລະດັບນ້ຳ ແລະ ກຳຈັດຫຍ້າສະໝໍ່າສະເໝີ."),
    ]),
    ("farm", [
        ("ໃບຜັກເຫຼືອງມັກເກີດຈາກຫຍັງ?", "ມັກເກີດຈາກນ້ຳຂັງເກີນໄປ, ດິນຂາດທາດອາຫານ (ໄນໂຕຣເຈນ) ຫຼື ມີສັດຕູພືດທຳລາຍຮາກ."),
    ]),
    ("farm", [
        ("ເຮັດຝຸ່ນໝັກງ່າຍໆແນວໃດ?", "ໃຊ້ເສດຜັກ, ໃບໄມ້ແຫ້ງ ແລະ ມູນສັດແຫ້ງຊັ້ນສະຫຼັບກັນ, ຮັກສາຄວາມຊຸ່ມພໍດີ ແລະ ກັບກອງທຸກ 1–2 ອາທິດຈົນກວ່າຈະສຸກ."),
    ]),
    ("farm", [
        ("ຄິດໄລ່ກຳໄລຟາມແນວໃດ?", "ກຳໄລ = ລາຍຮັບຈາກການຂາຍຜົນຜະລິດ ລົບ ຕົ້ນທຶນທັງໝົດ (ເມັດພັນ, ປຸ໋ຍ, ນ້ຳ, ໄຟຟ້າ, ແຮງງານ, ຂົນສົ່ງ)."),
    ]),

    # --- Livestock (Laos) ---
    ("livestock", [
        ("ລ້ຽງໄກ່ຕ້ອງກຽມຫຍັງແດ່?", "ກຽມຄອກທີ່ແຫ້ງ ແລະ ອາກາດຖ່າຍເທດີ, ນ້ຳດື່ມສະອາດ, ອາຫານຄົບຖ້ວນ ແລະ ປຶກສາສັດຕະວະແພດເລື່ອງວັກຊີນ."),
        ("ຖ້າໄກ່ມີອາການຊຶມ ຄວນເຮັດແນວໃດ?", "ແຍກໄກ່ປ່ວຍອອກຈາກຝູງທັນທີ, ທຳຄວາມສະອາດຄອກ ແລະ ຕິດຕໍ່ສັດຕະວະແພດທ້ອງຖິ່ນ."),
    ]),
    ("livestock", [
        ("ລ້ຽງໝູຄວນຮັກສາຄວາມສະອາດແນວໃດ?", "ລ້າງຄອກທຸກມື້, ລະບາຍນ້ຳເສຍໃຫ້ດີ, ຈັດນ້ຳສະອາດໃຫ້ດື່ມຕະຫຼອດ ແລະ ປ້ອງກັນຄົນນອກເຂົ້າຄອກໂດຍບໍ່ຂ້າເຊື້ອ."),
    ]),
    ("livestock", [
        ("ລ້ຽງປາໃນບໍ່ຄວນກວດຄຸນນະພາບນ້ຳຫຍັງແດ່?", "ຄວນກວດອຸນຫະພູມນ້ຳ, ຄ່າ pH (ເໝາະສົມປະມານ 6.5–8.0), ລະດັບນ້ຳ, ສີນ້ຳ ແລະ ອົກຊີເຈນໃນນ້ຳ."),
    ]),
    ("livestock", [
        ("ປາລອຍຂຶ້ນຫາຍໃຈຢູ່ໜ້ານ້ຳຕອນເຊົ້າແປວ່າຫຍັງ?", "ມັກແປວ່າອົກຊີເຈນໃນນ້ຳຕ່ຳ. ແນະນຳ: ເປີດເຄື່ອງຕີນ້ຳ/ເຕີມອາກາດ ແລະ ຫຼຸດອາຫານຊົ່ວຄາວ."),
    ]),
    ("livestock", [
        ("ລ້ຽງງົວຫຼືຄວາຍໃນລະດູແລ້ງຄວນກຽມຫຍັງ?", "ກຽມຫຍ້າແຫ້ງຫຼືເຟືອງສຳຮອງ, ແຫຼ່ງນ້ຳສະອາດພຽງພໍ ແລະ ບ່ອນຮົ່ມກັນແດດຕອນສວາຍ."),
    ]),
    ("livestock", [
        ("ອາການເຕືອນທີ່ຄວນເອີ້ນສັດຕະວະແພດມີຫຍັງແດ່?", "ສັດບໍ່ກິນອາຫານຫຼາຍມື້, ໄຂ້ສູງ, ຫາຍໃຈລຳບາກ, ຖອກທ້ອງຮຸນແຮງ ຫຼື ຕາຍຜິດປົກກະຕິໃນຝູງ."),
    ]),
]

PRETRAIN_LINES: list[str] = [
    "ESP32 ເປັນບອດໄມໂຄຣຄອນໂທຣລເລີທີ່ມີ Wi-Fi ແລະ Bluetooth ສຳລັບອ່ານ sensor ໃນຟາມ.",
    "Raspberry Pi ເປັນ edge bridge ຮັບຂໍ້ມູນຈາກ ESP32 ຜ່ານ LAN/mDNS ແບບ local-first.",
    "ລະບົບ BitOS AI ໃນຟາມສາມາດເຮັດວຽກແບບ offline ເມື່ອອິນເຕີເນັດດັບ.",
    "ຄວາມຊຸ່ມດິນຕ່ຳກວ່າ 30% ຄວນເປີດປໍ້ານ້ຳ. ຄວາມຊຸ່ມດິນສູງກວ່າ 65% ຄວນປິດປໍ້ານ້ຳ.",
    "ຄອກໄກ່ຄວນມີອາກາດຖ່າຍເທດີ ແຫ້ງ ສະອາດ ມີນ້ຳສະອາດ ແລະ ອາຫານພຽງພໍ.",
    "ຖ້າອຸນຫະພູມຄອກໄກ່ສູງເກີນ 35°C ຄວນເປີດພັດລົມລະບາຍອາກາດ.",
    "ບໍ່ປາຄວນມີຄ່າ pH ປະມານ 6.5 ຫາ 8.0 ແລະ ອົກຊີເຈນພຽງພໍ.",
    "ຖ້າປາລອຍຂຶ້ນໜ້ານ້ຳຕອນເຊົ້າ ແປວ່າອົກຊີເຈນໃນນ້ຳຕ່ຳ ຄວນເປີດເຄື່ອງເຕີມອາກາດ.",
    "ການເຮັດກະສິກຳໃນລາວແບ່ງຕາມລະດູແລ້ງ ແລະ ລະດູຝົນ ຄວນກວດການລະບາຍນ້ຳກ່ອນປູກ.",
    "ການກຽມດິນຄວນພວນດິນ ຕາກແດດ ແລະ ປະສົມຝຸ່ນໝັກທີ່ສຸກແລ້ວ.",
    "Raspberry Pi 5 edge profile uses configs/rpi5-edge.toml with idle-guard and max_temp_celsius=70.",
    "When ESP32 loses Wi-Fi it queues sensor payloads locally and retries automatically.",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_lines: list[str] = []
    pretrain_lines: list[str] = list(PRETRAIN_LINES)
    domains: dict[str, int] = {}
    multi_turn = 0
    total_turns = 0

    for domain, turns in CONVERSATIONS:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for u, a in turns:
            messages.append({"role": "user", "content": u})
            messages.append({"role": "assistant", "content": a})
            pretrain_lines.append(f"{u} {a}")
            total_turns += 1
        if len(turns) > 1:
            multi_turn += 1
        sft_lines.append(
            json.dumps({"domain": domain, "messages": messages}, ensure_ascii=False)
        )
        domains[domain] = domains.get(domain, 0) + 1

    SFT_PATH.write_text("\n".join(sft_lines) + "\n", encoding="utf-8")
    PRETRAIN_PATH.write_text("\n".join(pretrain_lines) + "\n", encoding="utf-8")

    manifest = {
        "name": "edge_farm_dataset",
        "system_prompt": SYSTEM_PROMPT,
        "license": "Apache-2.0 (authored for bitos-ai edge/farm support)",
        "provenance": "Generated by scripts/build_edge_farm_dataset.py",
        "conversations": len(CONVERSATIONS),
        "multi_turn_conversations": multi_turn,
        "total_turns": total_turns,
        "pretrain_lines": len(pretrain_lines),
        "domains": domains,
        "files": {
            "sft": {
                "path": str(SFT_PATH.relative_to(ROOT)),
                "bytes": SFT_PATH.stat().st_size,
                "sha256": sha256_file(SFT_PATH),
            },
            "pretrain": {
                "path": str(PRETRAIN_PATH.relative_to(ROOT)),
                "bytes": PRETRAIN_PATH.stat().st_size,
                "sha256": sha256_file(PRETRAIN_PATH),
            },
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(CONVERSATIONS)} conversations ({multi_turn} multi-turn, {total_turns} turns) -> "
        f"{SFT_PATH.relative_to(ROOT)} ({SFT_PATH.stat().st_size} bytes)"
    )
    print(f"Wrote {len(pretrain_lines)} pretrain lines -> {PRETRAIN_PATH.relative_to(ROOT)} ({PRETRAIN_PATH.stat().st_size} bytes)")
    print("Domains:", domains)


if __name__ == "__main__":
    main()
