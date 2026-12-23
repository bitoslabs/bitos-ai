#!/usr/bin/env python3
"""Build a complete, production-ready SFT dataset for BitOS Seed (Lao/TH/EN + Edge/Farm).

Combines and deduplicates existing clean local sources (`lao_facts_sft`, `edge_farm_sft`,
`seed_sft`, `lao_chat_mini`, `lao_domains`, `lao_chat`) and adds comprehensive real-world
coverage for:
  - Multi-turn Lao / English / romanized-Lao greetings & identity
  - ESP32 sensor telemetry across realistic numeric ranges (dry/ok/wet, hot/ok, pH, ammonia, battery)
  - Structured JSON actuator commands (pump_on/pump_off/fan_on/aerator_on/alert)
  - Raspberry Pi 5 edge bridge & `bitos-ai` operations
  - Practical Laos farming (rice, vegetables, fruit, compost, pests, costs)
  - Livestock & aquaculture (poultry, pigs, cattle, buffalo, fish ponds)
  - Core Laos facts, Thai-Lao-English translation, and everyday math

Outputs (under data/corpus/, gitignored):
  - data/corpus/bitos_edge_prod_sft.jsonl
  - data/corpus/bitos_edge_prod_manifest.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
OUT_PATH = CORPUS_DIR / "bitos_edge_prod_sft.jsonl"
MANIFEST_PATH = CORPUS_DIR / "bitos_edge_prod_manifest.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."
)

# Earlier sources win when two entries share the same normalized prompt.
EXISTING_SOURCES = [
    ("lao_facts_sft", CORPUS_DIR / "lao_facts_sft.jsonl"),
    ("edge_farm_sft", CORPUS_DIR / "edge_farm_sft.jsonl"),
    ("seed_sft", CORPUS_DIR / "seed_sft.jsonl"),
    ("lao_chat_mini", CORPUS_DIR / "lao_chat_mini.jsonl"),
    ("lao_domains", CORPUS_DIR / "lao_domains.jsonl"),
    ("lao_chat", CORPUS_DIR / "lao_chat.jsonl"),
    ("owner_chat", CORPUS_DIR / "owner_chat.jsonl"),
    ("local_chat", CORPUS_DIR / "local_chat.jsonl"),
]

PARALLEL_CSV = ROOT / "datasets" / "lao" / "vientiane-thaiembassy-sent.csv"
WIKI_TXT = CORPUS_DIR / "lao_wiki.txt"
LAO_RE = re.compile(r"[\u0E80-\u0EFF]")

TEXT_FIXES: list[tuple[str, str]] = [
    ("ຂໍຫ້ອຍໆ ", ""),
    ("ຂໍຫ້ອຍໆ", ""),
    ("BitOS Local", "BitOS Seed"),
    ("BitOS AI", "BitOS Seed"),
    ("lao-nano-1", "BitOS Seed"),
]

_PUNCT_RE = re.compile(r"[\s?!.,\"'\u201c\u201d]+")
_MULTISPACE_RE = re.compile(r"[ \t]{2,}")


def extra_conversations() -> list[tuple[str, list[tuple[str, str]]]]:
    rows: list[tuple[str, list[tuple[str, str]]]] = [
        # --- Multi-turn greetings & stability ---
        ("greeting_mt", [
            ("hi", "ສະບາຍດີ! ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
            ("sabaidee", "ສະບາຍດີ! ຍິນດີທີ່ໄດ້ລົມກັບເຈົ້າ. ມີຄຳຖາມເລື່ອງຟາມ, ລ້ຽງສັດ ຫຼື ESP32 ບໍ່?"),
            ("ສະບາຍດີ", "ສະບາຍດີ! ຂ້ອຍພ້ອມຊ່ວຍເຈົ້າແລ້ວ."),
        ]),
        ("greeting_mt", [
            ("ສະບາຍດີ", "ສະບາຍດີ! ຍິນດີຕ້ອນຮັບ. ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
            ("ເຈົ້າຊື່ຫຍັງ?", "ຂ້ອຍຊື່ BitOS Seed, ໂມເດວ AI ແບບ local-first ຈາກ BitOS Intelligence."),
            ("ຂອບໃຈ", "ບໍ່ເປັນຫຍັງເດີ້! ຍິນດີຊ່ວຍສະເໝີ."),
        ]),
        ("greeting_mt", [
            ("sabaide", "ສະບາຍດີ! ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
            ("ນະຄອນຫຼວງຂອງປະເທດລາວແມ່ນຫຍັງ?", "ນະຄອນຫຼວງວຽງຈັນ."),
            ("ຂອບໃຈຫຼາຍໆ", "ບໍ່ເປັນຫຍັງເດີ້! ຖ້າມີຄຳຖາມອີກ ຖາມໄດ້ທຸກເວລາ."),
        ]),
        ("greeting_mt", [
            ("hello", "Hello! I am BitOS Seed. How can I help you today?"),
            ("What can you do?", "I can chat in Lao, Thai, and English, and help with farming, livestock, ESP32 sensors, and Raspberry Pi edge nodes."),
        ]),

        # --- BitOS AI / CLI Operations ---
        ("bitos_ops", [
            ("ຄຳສັ່ງເບິ່ງລາຍຊື່ໂມເດວໃນ chat ແມ່ນຫຍັງ?", "ພິມ /models data ເພື່ອເບິ່ງໂມເດວໃນໂຟນເດີ data/ ຫຼື /models ເພື່ອເບິ່ງໂມເດວທີ່ import ໄວ້."),
        ]),
        ("bitos_ops", [
            ("ຄຳສັ່ງປ່ຽນໂມເດວໃນ chat ແມ່ນຫຍັງ?", "ພິມ /model <path-or-id> ເຊັ່ນ /model data/seed-edge-farm-best.safetensors."),
        ]),
        ("bitos_ops", [
            ("ຄຳສັ່ງເປີດ API server ແມ່ນຫຍັງ?", "ໃຊ້ bitos-ai --config configs/mac-m1.toml serve --bind 0.0.0.0:8090 --model default --enable-metrics."),
        ]),
        ("bitos_ops", [
            ("config ໃດເໝາະກັບ Mac M1?", "ໃຊ້ configs/mac-m1.toml ສຳລັບ nano (max_seq_len=512) ຫຼື configs/mac-m1-mini.toml ສຳລັບທົດສອບໄວ (max_seq_len=256)."),
        ]),
        ("bitos_ops", [
            ("config ໃດເໝາະກັບ Windows 11 i3?", "ໃຊ້ configs/windows-i3.toml (CPU 4 threads, batch_size=4) ຫຼື configs/windows-i3-mini.toml (max_seq_len=128)."),
        ]),
        ("bitos_ops", [
            ("quantize ໂມເດວສຳລັບ Raspberry Pi ແນວໃດ?", "ໃຊ້ bitos-ai quantize --input model.safetensors --output model-q4.btq --method q4_k ເພື່ອຫຼຸດ RAM."),
        ]),

        # --- Systematic ESP32 Sensor Telemetry (dry / normal / wet) ---
        ("esp32_action", [
            ("Return JSON action when soil_moisture is 10", '{"action":"pump_on","duration_sec":600,"reason":"soil_moisture_low"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when soil_moisture is 15", '{"action":"pump_on","duration_sec":600,"reason":"soil_moisture_low"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when soil_moisture is 25", '{"action":"pump_on","duration_sec":480,"reason":"soil_moisture_low"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when soil_moisture is 45", '{"action":"none","reason":"soil_moisture_ok"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when soil_moisture is 60", '{"action":"pump_off","reason":"soil_moisture_ok"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when soil_moisture is 80", '{"action":"pump_off","reason":"soil_moisture_high"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when coop temp_c is 38", '{"action":"fan_on","reason":"high_temperature"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when coop temp_c is 28", '{"action":"fan_off","reason":"temperature_normal"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when ammonia_ppm is 30", '{"action":"fan_on","reason":"high_ammonia"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when pond ph is 5.5", '{"action":"alert_farmer","reason":"water_ph_low"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when pond ph is 8.8", '{"action":"alert_farmer","reason":"water_ph_high"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when pond oxygen_mg_l is 2.5", '{"action":"aerator_on","reason":"low_oxygen"}'),
        ]),
        ("esp32_action", [
            ("Return JSON action when battery_v is 3.1", '{"action":"deep_sleep","duration_sec":3600,"reason":"low_battery"}'),
        ]),
        ("esp32_lao", [
            ("ຖ້າຄວາມຊຸ່ມດິນຕ່ຳກວ່າ 30% ຄວນເຮັດແນວໃດ?", "ດິນແຫ້ງເກີນໄປ ຄວນເປີດປໍ້ານ້ຳຫົດດິນ ແລ້ວກວດຄ່າຄວາມຊຸ່ມອີກຄັ້ງໃນ 15–30 ນາທີ."),
        ]),
        ("esp32_lao", [
            ("ຖ້າຄວາມຊຸ່ມດິນສູງກວ່າ 65% ຄວນເຮັດແນວໃດ?", "ດິນຊຸ່ມພຽງພໍແລ້ວ ຄວນປິດປໍ້ານ້ຳ ແລະ ກວດຮ່ອງລະບາຍນ້ຳເພື່ອປ້ອງກັນຮາກເນົ່າ."),
        ]),
        ("esp32_lao", [
            ("ຖ້າຄອກໄກ່ຮ້ອນເກີນ 35°C ຄວນເຮັດແນວໃດ?", "ເປີດພັດລົມລະບາຍອາກາດ, ກວດນ້ຳດື່ມໃຫ້ໄກ່ ແລະ ຫຼີກລ່ຽງແດດສ່ອງໂດຍກົງເຂົ້າຄອກ."),
        ]),
        ("esp32_lao", [
            ("ຖ້າບໍ່ປາມີອົກຊີເຈນຕ່ຳກວ່າ 4 mg/L ຄວນເຮັດແນວໃດ?", "ເປີດເຄື່ອງຕີນ້ຳຫຼືເຄື່ອງເຕີມອາກາດທັນທີ ແລະ ງົດໃຫ້ອາຫານຊົ່ວຄາວຈົນກວ່າອົກຊີເຈນຈະປົກກະຕິ."),
        ]),
        ("esp32_lao", [
            ("ESP32 ຕໍ່ກັບ Raspberry Pi ຜ່ານຫຍັງໄດ້ແດ່?", "ສາມາດຕໍ່ຜ່ານ Wi-Fi (HTTP/MQTT/WebSocket) ຫຼື UART/Serial ໃນເຄືອຂ່າຍ LAN ດຽວກັນ."),
        ]),

        # --- Practical Laos Farming & Crops ---
        ("farm_laos", [
            ("ນາປີ ກັບ ນາແຊງ ຕ່າງກັນແນວໃດ?", "ນາປີແມ່ນການປູກເຂົ້າໃນລະດູຝົນ (ພຶດສະພາ–ຕຸລາ) ສ່ວນນາແຊງແມ່ນການປູກໃນລະດູແລ້ງທີ່ຕ້ອງໃຊ້ນ້ຳຊົນລະປະທານ."),
        ]),
        ("farm_laos", [
            ("ປູກຜັກບົ່ງໃຊ້ເວລາຈັກມື້ຈຶ່ງເກັບກ່ຽວໄດ້?", "ປະມານ 20–30 ມື້ ຂຶ້ນກັບພັນ, ດິນ ແລະ ຄວາມຊຸ່ມສະໝໍ່າສະເໝີ."),
        ]),
        ("farm_laos", [
            ("ປູກຜັກກາດຊອມໃຊ້ເວລາຈັກມື້?", "ປະມານ 30–40 ມື້ຫຼັງຫວ່ານແກ່ນ ຫຼື ຍ້າຍກ້າ."),
        ]),
        ("farm_laos", [
            ("ປູກມັນຕົ້ນຕ້ອງລະວັງຫຍັງ?", "ເລືອກດິນທີ່ລະບາຍນ້ຳດີ ຢ່າໃຫ້ນ້ຳຂັງ, ກຳຈັດຫຍ້າຊ່ວງ 2–3 ເດືອນທຳອິດ ແລະ ໃຊ້ທ່ອນພັນທີ່ປອດໂລກ."),
        ]),
        ("farm_laos", [
            ("ປູກກາເຟໃນລາວນິຍົມປູກຢູ່ໃສ?", "ນິຍົມປູກຢູ່ພູພຽງບໍລະເວນ (ແຂວງຈຳປາສັກ, ສາລະວັນ, ເຊກອງ) ເພາະອາກາດເຢັນ ແລະ ດິນອຸດົມສົມບູນ."),
        ]),
        ("farm_laos", [
            ("ວິທີປ້ອງກັນເຊື້ອລາໃນສວນຜັກຊ່ວງລະດູຝົນ?", "ປູກໃຫ້ມີໄລຍະຫ່າງພໍດີເພື່ອໃຫ້ອາກາດຖ່າຍເທ, ຍົກໜານສູງ, ລະບາຍນ້ຳດີ ແລະ ຫຼີກລ່ຽງການຫົດນ້ຳຕອນແລງ."),
        ]),
        ("farm_laos", [
            ("ຖ້າຂາຍຜັກໄດ້ 300,000 ກີບ ຕົ້ນທຶນ 180,000 ກີບ ຈະໄດ້ກຳໄລເທົ່າໃດ?", "ໄດ້ກຳໄລ 120,000 ກີບ (300,000 - 180,000 = 120,000)."),
        ]),

        # --- Practical Livestock & Aquaculture ---
        ("livestock_laos", [
            ("ຄ່າ pH ທີ່ເໝາະສົມສຳລັບບໍ່ປາແມ່ນເທົ່າໃດ?", "ປະມານ 6.5 ຫາ 8.0."),
        ]),
        ("livestock_laos", [
            ("ຄວນໃຫ້ອາຫານປາວັນລະຈັກເທື່ອ?", "ປົກກະຕິ 2 ເທື່ອຕໍ່ມື້ (ຕອນເຊົ້າ ແລະ ຕອນແລງ), ໃຫ້ພໍດີກິນໝົດພາຍໃນ 10–15 ນາທີ."),
        ]),
        ("livestock_laos", [
            ("ຖ້າມີໄກ່ຕາຍຫຼາຍໂຕຜິດປົກກະຕິຄວນເຮັດແນວໃດ?", "ແຍກຝູງ, ຢຸດເຄື່ອນຍ້າຍສັດ, ທຳຄວາມສະອາດຂ້າເຊື້ອ ແລະ ແຈ້ງສັດຕະວະແພດທ້ອງຖິ່ນທັນທີ."),
        ]),
        ("livestock_laos", [
            ("ປ້ອງກັນໂລກລະບາດໃນຟາມໝູແນວໃດ?", "ຄວບຄຸມຄົນ ແລະ ລົດເຂົ້າອອກຟາມ, ລ້າງຂ້າເຊື້ອກ່ອນເຂົ້າຄອກ, ໃຫ້ນ້ຳ ແລະ ອາຫານສະອາດ ແລະ ກັກສັດໃໝ່ກ່ອນຮວມຝູງ."),
        ]),
        ("livestock_laos", [
            ("ງົວຫຼືຄວາຍບໍ່ກິນຫຍ້າຫຼາຍມື້ຄວນເຮັດແນວໃດ?", "ກວດໄຂ້, ກວດນ້ຳດື່ມ ແລະ ອາຫານ, ແຍກອອກສັງເກດອາການ ແລະ ປຶກສາສັດຕະວະແພດທ້ອງຖິ່ນ."),
        ]),

        # --- Quick Thai / Lao / English Practical Phrases ---
        ("translate", [
            ("แปลว่า 'ความชื้นในดินต่ำ' เป็นภาษาลาว", "ຄວາມຊຸ່ມຂອງດິນຕ່ຳ."),
        ]),
        ("translate", [
            ("แปลว่า 'เปิดปั๊มน้ำ' เป็นภาษาลาว", "ເປີດປໍ້ານ້ຳ."),
        ]),
        ("translate", [
            ("Translate 'soil moisture low' to Lao", "ຄວາມຊຸ່ມຂອງດິນຕ່ຳ."),
        ]),
        ("translate", [
            ("Translate 'turn on the water pump' to Lao", "ເປີດປໍ້ານ້ຳ."),
        ]),
        ("translate", [
            ("Translate 'feed the chickens' to Lao", "ໃຫ້ອາຫານໄກ່."),
        ]),

        # --- Expanded Real-World ESP32 / Pi 5 / Farm / Livestock ---
        ("esp32_lao", [
            ('{"device":"esp32-01","soil_moisture":18,"temp_c":35,"humidity":40}', "ດິນແຫ້ງຫຼາຍ (18%) ແລະ ອາກາດຮ້ອນ (35°C). ແນະນຳ: ເປີດປໍ້ານ້ຳຫົດດິນ 10 ນາທີ."),
        ]),
        ("esp32_lao", [
            ('{"device":"esp32-01","soil_moisture":52,"temp_c":29,"humidity":65}', "ຄວາມຊຸ່ມດິນປົກກະຕິ (52%). ບໍ່ຕ້ອງເປີດປໍ້ານ້ຳເທື່ອ."),
        ]),
        ("esp32_lao", [
            ('{"device":"esp32-01","soil_moisture":85,"temp_c":26,"humidity":88}', "ດິນຊຸ່ມເກີນໄປ (85%). ແນະນຳ: ປິດປໍ້ານ້ຳ ແລະ ກວດຮ່ອງລະບາຍນ້ຳ."),
        ]),
        ("esp32_lao", [
            ('{"device":"esp32-pond","oxygen_mg_l":2.8,"water_temp_c":30,"ph":7.0}', "ຄຳເຕືອນບໍ່ປາ: ອົກຊີເຈນຕ່ຳ (2.8 mg/L). ແນະນຳ: ເປີດເຄື່ອງເຕີມອາກາດທັນທີ."),
        ]),
        ("esp32_lao", [
            ('{"device":"esp32-solar","battery_v":3.1,"solar_ma":0}', "ແບັດເຕີຣີ ESP32 ຕ່ຳ (3.1V). ແນະນຳ: ເຂົ້າໂໝດ deep sleep ແລະ ກວດແຜງໂຊລາເຊວ."),
        ]),
        ("bitos_ops", [
            ("ກວດສະຖານະ API server ແນວໃດ?", "ໃຊ້ curl http://127.0.0.1:8090/health/ready ຖ້າໄດ້ {\"status\":\"ready\"} ແປວ່າພ້ອມໃຊ້ງານ."),
        ]),
        ("bitos_ops", [
            ("ກວດພື້ນທີ່ດິສໃນ Raspberry Pi ແນວໃດ?", "ໃຊ້ຄຳສັ່ງ df -h ແລະ du -sh data/ ເພື່ອເບິ່ງພື້ນທີ່ຫວ່າງ ແລະ ຂະໜາດໂມເດວ."),
        ]),
        ("bitos_ops", [
            ("ຖ້າບໍ່ມີອິນເຕີເນັດ Dashboard ໃຊ້ໄດ້ບໍ່?", "ໄດ້! ຕັ້ງ Base URL ເປັນ IP ໃນ LAN ເຊັ່ນ http://192.168.2.9:8090 ກໍ່ໃຊ້ Chat ແລະ Monitor ໄດ້ທັນທີ."),
        ]),
        ("bitos_ops", [
            ("ກວດເບິ່ງໂມເດວທີ່ໂຫຼດຢູ່ API ແນວໃດ?", "ເອີ້ນ GET http://192.168.2.9:8090/v1/models ຫຼື ເບິ່ງໃນໜ້າ Owner → Models ຂອງ Dashboard."),
        ]),
        ("farm_laos", [
            ("ລະບົບນ້ຳຢົດດີແນວໃດ?", "ລະບົບນ້ຳຢົດຊ່ວຍປະຢັດນ້ຳ, ສົ່ງຄວາມຊຸ່ມຕົງເຖິງຮາກພືດ, ຫຼຸດຫຍ້າ ແລະ ເຊື່ອມກັບປໍ້ານ້ຳ ESP32 ໄດ້ງ່າຍ."),
        ]),
        ("farm_laos", [
            ("ຄ່າ pH ຂອງດິນສຳລັບປູກຜັກຄວນເປັນເທົ່າໃດ?", "ປະມານ 6.0 ຫາ 7.0. ຖ້າດິນເປັນກົດຫຼາຍ ສາມາດໃສ່ປູນຂາວປັບສະພາບດິນຕາມຄຳແນະນຳ."),
        ]),
        ("farm_laos", [
            ("ຊື້ປຸ໋ຍ 3 ຖົງ ຖົງລະ 150,000 ກີບ ລວມເທົ່າໃດ?", "ລວມທັງໝົດ 450,000 ກີບ (3 × 150,000 = 450,000)."),
        ]),
        ("farm_laos", [
            ("ປູກໝາກກຽງຫຼືໝາກນາວຄວນໃສ່ໃຈຫຍັງ?", "ຕ້ອງມີແດດພຽງພໍ, ດິນບໍ່ຂັງນ້ຳ, ຕັດແຕ່ງກິ່ງທີ່ແຫ້ງ ແລະ ຫົດນ້ຳສະໝໍ່າສະເໝີຊ່ວງລະດູແລ້ງ."),
        ]),
        ("farm_laos", [
            ("ຝົນຕົກໜັກຕິດຕໍ່ກັນຫຼາຍມື້ຄວນກວດສວນແນວໃດ?", "ກວດຮ່ອງລະບາຍນ້ຳບໍ່ໃຫ້ອຸດຕັນ, ກວດຮາກ ແລະ ໂຄນຕົ້ນພືດ ແລະ ຢ່າໃຫ້ນ້ຳຂັງໃນແປງຜັກ."),
        ]),
        ("livestock_laos", [
            ("ລ້ຽງເປັດຄວນກຽມຫຍັງແດ່?", "ກຽມຄອກທີ່ແຫ້ງ, ບ່ອນຫຼິ້ນນ້ຳສະອາດ, ອາຫານຄົບຖ້ວນ ແລະ ກັນບໍ່ໃຫ້ນ້ຳເປື້ອນສະສົມ."),
        ]),
        ("livestock_laos", [
            ("ປາດຸກກັບປານິນລ້ຽງຕ່າງກັນແນວໃດ?", "ປາດຸກທົນນ້ຳອົກຊີເຈນຕ່ຳໄດ້ດີກວ່າ ສ່ວນປານິນຕ້ອງການນ້ຳສະອາດ ແລະ ອົກຊີເຈນສະໝໍ່າສະເໝີກວ່າ."),
        ]),
        ("livestock_laos", [
            ("ຄອກໝູມີກິ່ນແຮງຄວນແກ້ແນວໃດ?", "ລ້າງຄອກໃຫ້ສະອາດຂຶ້ນ, ເປີດລະບາຍອາກາດ, ປັບທາງລະບາຍນ້ຳເສຍ ແລະ ກວດຄວາມໜາແໜ້ນຂອງສັດ."),
        ]),
        ("livestock_laos", [
            ("ຖ້າໄກ່ອາຍຸ 1 ມື້ຄວນດູແລອຸນຫະພູມແນວໃດ?", "ຮັກສາຄວາມອົບອຸ່ນດ້ວຍໄຟກົກ, ກັນລົມພັດແຮງ, ໃຫ້ນ້ຳສະອາດ ແລະ ອາຫານລູກໄກ່ສະໝໍ່າສະເໝີ."),
        ]),
        ("translate", [
            ("แปลว่า 'ให้อาหารปลา' เป็นภาษาลาว", "ໃຫ້ອາຫານປາ."),
        ]),
        ("translate", [
            ("Translate 'check battery voltage' to Lao", "ກວດແຮງດັນແບັດເຕີຣີ."),
        ]),
    ]
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_text(text: str) -> tuple[str, int]:
    fixes = 0
    out = text.strip()
    for bad, good in TEXT_FIXES:
        if bad in out:
            out = out.replace(bad, good)
            fixes += 1
    out = _MULTISPACE_RE.sub(" ", out)
    return out.strip(), fixes


def prompt_key(messages: list[dict[str, str]]) -> str:
    first_user = _PUNCT_RE.sub("", messages[1]["content"].lower())
    return f"{len(messages)}:{first_user}"


def normalize_messages(raw_messages: list[dict]) -> tuple[list[dict[str, str]], int]:
    total_fixes = 0
    cleaned: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    for msg in raw_messages:
        role = str(msg.get("role", "")).strip()
        if role in ("user", "assistant", "tool"):
            content, fixes = clean_text(str(msg.get("content", "")))
            total_fixes += fixes
            if content:
                cleaned.append({"role": role, "content": content})
    return cleaned, total_fixes


def main() -> None:
    seen_prompts: set[str] = set()
    output_rows: list[str] = []
    source_counts: dict[str, int] = {}
    duplicates = 0
    total_fixes = 0
    multi_turn = 0

    def try_add(source_name: str, raw_msgs: list[dict]) -> bool:
        nonlocal duplicates, total_fixes, multi_turn
        msgs, fixes = normalize_messages(raw_msgs)
        total_fixes += fixes
        if len(msgs) < 3 or len(msgs) % 2 != 1:
            return False
        if not all(
            msgs[i]["role"] == ("user" if i % 2 == 1 else "assistant")
            for i in range(1, len(msgs))
        ):
            return False
        key = prompt_key(msgs)
        if key in seen_prompts:
            duplicates += 1
            return False
        seen_prompts.add(key)
        if len(msgs) > 3:
            multi_turn += 1
        output_rows.append(
            json.dumps({"source": source_name, "messages": msgs}, ensure_ascii=False)
        )
        source_counts[source_name] = source_counts.get(source_name, 0) + 1
        return True

    # 1. New curated production edge/farm/ops conversations first (highest priority)
    for domain, turns in extra_conversations():
        raw = []
        for u, a in turns:
            raw.append({"role": "user", "content": u})
            raw.append({"role": "assistant", "content": a})
        try_add(domain, raw)

    # 2. Existing clean sources
    for name, path in EXISTING_SOURCES:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                raw_msgs = rec.get("messages")
                if isinstance(raw_msgs, list):
                    try_add(name, raw_msgs)

    # 3. Real CC0-1.0 Thai <-> Lao parallel translation pairs (concise, fits 512 ctx)
    if PARALLEL_CSV.is_file():
        with PARALLEL_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                lo = str(row.get("lao_sent", "")).strip()
                th = str(row.get("thai_sent", "")).strip()
                if 15 <= len(lo) <= 220 and 15 <= len(th) <= 220 and LAO_RE.search(lo):
                    try_add(
                        "thai_lao_parallel_cc0",
                        [
                            {"role": "user", "content": f"แปลเป็นภาษาลาว: {th}"},
                            {"role": "assistant", "content": lo},
                        ],
                    )
                    try_add(
                        "thai_lao_parallel_cc0",
                        [
                            {"role": "user", "content": f"ແປເປັນພາສາໄທ: {lo}"},
                            {"role": "assistant", "content": th},
                        ],
                    )

    # 4. Clean concise Lao Wikipedia summary Q&A (CC-BY-SA-4.0, up to 250 real docs)
    if WIKI_TXT.is_file():
        wiki_added = 0
        with WIKI_TXT.open("r", encoding="utf-8") as f:
            for raw in f:
                if wiki_added >= 250:
                    break
                line = raw.strip()
                if not (60 <= len(line) <= 260) or len(LAO_RE.findall(line)) < 30:
                    continue
                # Strip leading "<Title>: " prefix and bullet markers from Wikipedia lines
                if ": " in line:
                    title, body = line.split(": ", 1)
                    body = body.lstrip("*•- ").strip()
                    if 2 <= len(title) <= 40 and 40 <= len(body) <= 260 and LAO_RE.search(title):
                        line = body
                if any(ch in line for ch in ("*", "•", "{", "}", "|", "http://", "https://", "==", "[[")):
                    continue
                # Look for clean definitional sentence: "<topic> ແມ່ນ <definition>"
                if " ແມ່ນ " in line:
                    topic = line.split(" ແມ່ນ ", 1)[0].strip()
                    if 2 <= len(topic) <= 40 and "," not in topic and LAO_RE.search(topic):
                        if try_add(
                            "lao_wiki_qa",
                            [
                                {"role": "user", "content": f"{topic} ແມ່ນຫຍັງ?"},
                                {"role": "assistant", "content": line},
                            ],
                        ):
                            wiki_added += 1

    OUT_PATH.write_text("\n".join(output_rows) + "\n", encoding="utf-8")

    manifest = {
        "name": "bitos_edge_prod_sft",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "license": "Apache-2.0 / CC0-1.0 (local curated & existing seed sources)",
        "provenance": "Generated by scripts/build_bitos_edge_prod_dataset.py",
        "total_conversations": len(output_rows),
        "multi_turn_conversations": multi_turn,
        "duplicates_removed": duplicates,
        "text_fixes_applied": total_fixes,
        "sources": source_counts,
        "recommended_sizes": {
            "stage1_pretrain_shard": "data/shards/lao_train.bin (30 MB, ~7.5M tokens) for nano (12.9M)",
            "stage2_sft_rows": "350-500 clean deduplicated rows (currently ready)",
            "mac_m1_context": "max_seq_len=512 (nano) or 256 (mini)",
            "rpi5_context": "max_seq_len=256-512 with q4_k quantization",
        },
        "file": {
            "path": str(OUT_PATH.relative_to(ROOT)),
            "bytes": OUT_PATH.stat().st_size,
            "sha256": sha256_file(OUT_PATH),
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(output_rows)} unique conversations ({multi_turn} multi-turn, "
        f"{duplicates} duplicates removed, {total_fixes} text fixes) -> "
        f"{OUT_PATH.relative_to(ROOT)} ({OUT_PATH.stat().st_size} bytes)"
    )
    print("Sources:", source_counts)


if __name__ == "__main__":
    main()
