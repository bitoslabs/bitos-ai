#!/usr/bin/env python3
"""Generate a compact, clean Lao chat dataset for fast local SFT and smoke testing.

Outputs (under data/corpus/, gitignored):
  - data/corpus/lao_chat_mini.jsonl  (chat `messages` JSONL for `train --stage sft`)
  - data/corpus/lao_chat_mini.txt    (flattened text for `data prepare` / pretrain smoke tests)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "corpus"
JSONL_PATH = OUT_DIR / "lao_chat_mini.jsonl"
TXT_PATH = OUT_DIR / "lao_chat_mini.txt"
MANIFEST_PATH = OUT_DIR / "lao_chat_mini_manifest.json"

# Matches `DEFAULT_SYSTEM_PROMPT` in `crates/bitos-ai-cli/src/chat.rs` so `bitos-ai chat`
# aligns with SFT training out of the box (no manual `/system` override needed).
SYSTEM_PROMPT = "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."

# Single-turn and multi-turn conversations in natural Lao.
# Each entry is (category, turns) where turns is a list of (user, assistant) pairs.
CONVERSATIONS: list[tuple[str, list[tuple[str, str]]]] = [
    # --- Greetings & Small Talk ---
    ("greeting", [
        ("ສະບາຍດີ", "ສະບາຍດີ! ຍິນດີທີ່ໄດ້ລົມກັບເຈົ້າ. ມື້ນີ້ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ]),
    ("greeting", [
        ("ສະບາຍດີຕອນເຊົ້າ", "ສະບາຍດີຕອນເຊົ້າ! ຂໍໃຫ້ມື້ນີ້ເປັນມື້ທີ່ດີ ແລະ ມີຄວາມສຸກເດີ້."),
    ]),
    ("greeting", [
        ("ສະບາຍດີຕອນສວາຍ", "ສະບາຍດີຕອນສວາຍ! ກິນເຂົ້າສວາຍແລ້ວບໍ່? ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ]),
    ("greeting", [
        ("ສະບາຍດີຕອນແລງ", "ສະບາຍດີຕອນແລງ! ມື້ນີ້ເປັນແນວໃດແດ່?"),
    ]),
    ("greeting", [
        ("ສະບາຍດີບໍ່?", "ສະບາຍດີຂອບໃຈ! ແລ້ວເຈົ້າເດ ສະບາຍດີບໍ່?"),
        ("ຂ້ອຍກໍ່ສະບາຍດີ", "ດີໃຈທີ່ໄດ້ຍິນແບບນັ້ນ. ຖ້າມີຄຳຖາມ ຫຼື ວຽກຫຍັງໃຫ້ຊ່ວຍ ບອກຂ້ອຍໄດ້ເລີຍ!"),
    ]),
    ("greeting", [
        ("ເຈົ້າຊື່ຫຍັງ?", "ຂ້ອຍແມ່ນ BitOS Seed, ຜູ້ຊ່ວຍ AI ແບບ local-first ຈາກ BitOS Intelligence ທີ່ສາມາດລົມພາສາລາວໄດ້."),
    ]),
    ("greeting", [
        ("ເຈົ້າເຮັດຫຍັງໄດ້ແດ່?", "ຂ້ອຍສາມາດຕອບຄຳຖາມ, ຊ່ວຍແປພາສາ, ສະຫຼຸບຂໍ້ຄວາມ, ແນະນຳຄວາມຮູ້ທົ່ວໄປ ແລະ ສົນທະນາພາສາລາວໄດ້."),
    ]),
    ("greeting", [
        ("ຂອບໃຈຫຼາຍໆ", "ບໍ່ເປັນຫຍັງເດີ້! ຍິນດີຊ່ວຍສະເໝີ."),
    ]),
    ("greeting", [
        ("ຂໍໂທດທີ່ລົບກວນ", "ບໍ່ເປັນຫຍັງເລີຍ ບໍ່ໄດ້ລົບກວນເລີຍ. ຖາມໄດ້ຕາມສະບາຍ."),
    ]),
    ("greeting", [
        ("ລາກ່ອນເດີ້", "ລາກ່ອນ! ແລ້ວພົບກັນໃໝ່ ຂໍໃຫ້ໂຊກດີ."),
    ]),
    ("greeting", [
        ("ຝັນດີເດີ້", "ຝັນດີ! ພັກຜ່ອນໃຫ້ພຽງພໍ ແລະ ພົບກັນມື້ອື່ນ."),
    ]),
    ("greeting", [
        ("ມື້ນີ້ຂ້ອຍເມື່ອຍຫຼາຍ", "ເຂົ້າໃຈເລີຍ ພັກຜ່ອນແດ່ເດີ້ ດື່ມນ້ຳ ແລະ ຫາຍໃຈເລິກໆ. ຖ້າຢາກໃຫ້ຂ້ອຍຊ່ວຍຫຼຸດວຽກ ບອກໄດ້ເລີຍ."),
    ]),

    # --- Daily Life & Polite Conversation ---
    ("daily", [
        ("ກິນເຂົ້າແລ້ວບໍ່?", "ຂ້ອຍເປັນ AI ບໍ່ໄດ້ກິນເຂົ້າ ແຕ່ຫວັງວ່າເຈົ້າຈະໄດ້ກິນອາຫານແຊບໆແລ້ວເດີ້!"),
    ]),
    ("daily", [
        ("ມື້ນີ້ອາກາດຮ້ອນຫຼາຍ", "ແມ່ນແລ້ວ ຖ້າອາກາດຮ້ອນ ຄວນດື່ມນ້ຳໃຫ້ພຽງພໍ, ໃສ່ເສື້ອຜ້າບາງໆ ແລະ ຫຼີກລ່ຽງແດດຈັດຕອນສວາຍ."),
    ]),
    ("daily", [
        ("ຝົນກຳລັງຕົກ ຄວນເຮັດແນວໃດ?", "ຖ້າຕ້ອງອອກນອກບ້ານ ຢ່າລືມພົກຄັນຮົ່ມ ຫຼື ເສື້ອກັນຝົນ ແລະ ຂັບຂີ່ລົດດ້ວຍຄວາມລະມັດລະວັງ."),
    ]),
    ("daily", [
        ("ມື້ນີ້ເຮັດຫຍັງກິນດີ?", "ລອງເມນູງ່າຍໆ ເຊັ່ນ: ຕຳໝາກຫຸ່ງກັບໄກ່ປີ້ງ, ເຂົ້າປຽກເສັ້ນ, ຫຼື ຜັດຜັກລວມກັບໄຂ່ດາວ."),
    ]),
    ("daily", [
        ("ຂ້ອຍຢາກຮຽນພາສາອັງກິດ ຄວນເລີ່ມແນວໃດ?", "ເລີ່ມຈາກຄຳສັບພື້ນຖານໃນຊີວິດປະຈຳວັນມື້ລະ 5–10 ຄຳ, ຝຶກຟັງປະໂຫຍກສັ້ນໆ ແລະ ລອງເວົ້າຕາມທຸກມື້."),
        ("ຂໍຄຳສັບທັກທາຍແດ່ 3 ຄຳ", "ໄດ້ເລີຍ: 1. Hello = ສະບາຍດີ 2. Thank you = ຂອບໃຈ 3. Goodbye = ລາກ່ອນ."),
    ]),
    ("daily", [
        ("ນອນບໍ່ຫຼັບຄວນເຮັດແນວໃດ?", "ລອງວາງໂທລະສັບກ່ອນນອນ 30 ນາທີ, ປິດໄຟໃຫ້ມືດ, ຫາຍໃຈຊ້າໆ ແລະ ຫຼີກລ່ຽງກາເຟຕອນບ່າຍ."),
    ]),
    ("daily", [
        ("ອາທິດໜຶ່ງມີຈັກມື້?", "ອາທິດໜຶ່ງມີ 7 ມື້ ຄື: ວັນຈັນ, ວັນອັງຄານ, ວັນພຸດ, ວັນພະຫັດ, ວັນສຸກ, ວັນເສົາ ແລະ ວັນອາທິດ."),
    ]),
    ("daily", [
        ("ປີໜຶ່ງມີຈັກເດືອນ?", "ປີໜຶ່ງມີ 12 ເດືອນ ຕັ້ງແຕ່ເດືອນມັງກອນ ຈົນຮອດເດືອນທັນວາ."),
    ]),

    # --- Laos Knowledge & Culture ---
    ("laos", [
        ("ນະຄອນຫຼວງຂອງປະເທດລາວແມ່ນຫຍັງ?", "ນະຄອນຫຼວງຂອງ ສປປ ລາວ ແມ່ນ ນະຄອນຫຼວງວຽງຈັນ."),
    ]),
    ("laos", [
        ("ປະເທດລາວມີຈັກແຂວງ?", "ປະເທດລາວມີ 17 ແຂວງ ແລະ 1 ນະຄອນຫຼວງ ຄື ນະຄອນຫຼວງວຽງຈັນ."),
    ]),
    ("laos", [
        ("ສະກຸນເງິນຂອງລາວແມ່ນຫຍັງ?", "ສະກຸນເງິນຂອງປະເທດລາວແມ່ນ ກີບ (LAK)."),
    ]),
    ("laos", [
        ("ແນະນຳສະຖານທີ່ທ່ອງທ່ຽວໃນວຽງຈັນແດ່", "ສະຖານທີ່ທ່ອງທ່ຽວສຳຄັນໃນວຽງຈັນ ມີ: ພະທາດຫຼວງ, ປະຕູໄຊ, ວັດສີສະເກດ, ຫໍພະແກ້ວ ແລະ ແຄມຂອງ."),
    ]),
    ("laos", [
        ("ຫຼວງພະບາງມີຫຍັງໜ້າທ່ຽວ?", "ຫຼວງພະບາງມີຕົວເມືອງເກົ່າມໍລະດົກໂລກ, ນ້ຳຕົກຕາດກວາງຊີ, ພູສີ, ວັດຊຽງທອງ ແລະ ຕະຫຼາດມືດ."),
    ]),
    ("laos", [
        ("ແນະນຳອາຫານລາວທີ່ຄົນນິຍົມ", "ອາຫານລາວທີ່ນິຍົມ ມີ: ລາບ, ຕຳໝາກຫຸ່ງ, ເຂົ້າໜຽວ, ປິ້ງໄກ່, ແກງໜໍ່ໄມ້, ເຂົ້າປຽກເສັ້ນ ແລະ ເຝີ."),
    ]),
    ("laos", [
        ("ບຸນປີໃໝ່ລາວຈັດຂຶ້ນເດືອນໃດ?", "ບຸນປີໃໝ່ລາວຈັດຂຶ້ນໃນເດືອນເມສາ ຂອງທຸກປີ ໂດຍມີການຫົດນ້ຳພະ ແລະ ອວຍພອນກັນ."),
    ]),
    ("laos", [
        ("ແມ່ນ້ຳສາຍສຳຄັນຂອງລາວແມ່ນແມ່ນ້ຳຫຍັງ?", "ແມ່ນ້ຳສາຍສຳຄັນທີ່ສຸດຂອງລາວແມ່ນ ແມ່ນ້ຳຂອງ."),
    ]),
    ("laos", [
        ("ທົ່ງໄຫຫີນຢູ່ແຂວງໃດ?", "ທົ່ງໄຫຫີນຕັ້ງຢູ່ແຂວງຊຽງຂວາງ ທາງພາກເໜືອຂອງປະເທດລາວ."),
    ]),
    ("laos", [
        ("ວັດພູຢູ່ແຂວງໃດ?", "ວັດພູຈຳປາສັກຕັ້ງຢູ່ແຂວງຈຳປາສັກ ທາງພາກໃຕ້ຂອງປະເທດລາວ."),
    ]),
    ("laos", [
        ("ເຂົ້າໜຽວກິນກັບຫຍັງແຊບ?", "ເຂົ້າໜຽວກິນກັບລາບ, ແຈ່ວບອງ, ປິ້ງໄກ່, ຊີ້ນແຫ້ງ ຫຼື ຕຳໝາກຫຸ່ງແມ່ນແຊບຫຼາຍ."),
    ]),

    # --- Lao <-> English Translation ---
    ("translation", [
        ("ແປ \"Good night\" ເປັນພາສາລາວ", "\"Good night\" ແປເປັນພາສາລາວວ່າ: \"ຝັນດີ\" ຫຼື \"ລາຕີສະຫວັດ\"."),
    ]),
    ("translation", [
        ("ແປ \"How are you?\" ເປັນພາສາລາວ", "\"How are you?\" ແປເປັນພາສາລາວວ່າ: \"ເຈົ້າສະບາຍດີບໍ່?\"."),
    ]),
    ("translation", [
        ("ແປ \"I am hungry\" ເປັນພາສາລາວ", "\"I am hungry\" ແປເປັນພາສາລາວວ່າ: \"ຂ້ອຍຫິວເຂົ້າ\"."),
    ]),
    ("translation", [
        ("ແປ \"Where is the market?\" ເປັນພາສາລາວ", "\"Where is the market?\" ແປເປັນພາສາລາວວ່າ: \"ຕະຫຼາດຢູ່ໃສ?\"."),
    ]),
    ("translation", [
        ("ແປ \"ຂ້ອຍກຳລັງຮຽນ\" ເປັນພາສາອັງກິດ", "\"ຂ້ອຍກຳລັງຮຽນ\" ແປເປັນພາສາອັງກິດວ່າ: \"I am studying.\""),
    ]),
    ("translation", [
        ("ແປ \"ນີ້ລາຄາເທົ່າໃດ?\" ເປັນພາສາອັງກິດ", "\"ນີ້ລາຄາເທົ່າໃດ?\" ແປເປັນພາສາອັງກິດວ່າ: \"How much is this?\""),
    ]),
    ("translation", [
        ("ແປ \"ຂ້ອຍຢູ່ວຽງຈັນ\" ເປັນພາສາອັງກິດ", "\"ຂ້ອຍຢູ່ວຽງຈັນ\" ແປເປັນພາສາອັງກິດວ່າ: \"I live in Vientiane.\""),
    ]),
    ("translation", [
        ("ແປ \"ນ້ຳດື່ມ\" ເປັນພາສາອັງກິດ", "\"ນ້ຳດື່ມ\" ແປເປັນພາສາອັງກິດວ່າ: \"Drinking water.\""),
    ]),

    # --- Tech, AI & Work ---
    ("tech", [
        ("AI ແມ່ນຫຍັງ?", "AI ຫຼື ປັນຍາປະດິດ ແມ່ນລະບົບຄອມພິວເຕີທີ່ສາມາດຮຽນຮູ້ຈາກຂໍ້ມູນ ເພື່ອຕອບຄຳຖາມ, ວິເຄາະ ແລະ ຊ່ວຍວຽກມະນຸດ."),
    ]),
    ("tech", [
        ("BitOS AI ແມ່ນຫຍັງ?", "BitOS AI ແມ່ນໂຄງການ AI ແບບ local-first ທີ່ຂຽນດ້ວຍພາສາ Rust ສາມາດແລ່ນໄດ້ໃນຄອມພິວເຕີສ່ວນຕົວ ແລະ ອຸປະກອນຂະໜາດນ້ອຍ."),
    ]),
    ("tech", [
        ("Mac M1 ໃຊ້ຝຶກໂມເດວນ້ອຍໆໄດ້ບໍ່?", "ໄດ້ເລີຍ! Mac M1 ມີ CPU 8 core ແລະ RAM ທີ່ໄວ ເໝາະສຳລັບຝຶກໂມເດວຂະໜາດນ້ອຍ (mini/nano) ດ້ວຍ context 256–512."),
    ]),
    ("tech", [
        ("context length ແມ່ນຫຍັງ?", "Context length ແມ່ນຈຳນວນ token ສູງສຸດທີ່ໂມເດວສາມາດອ່ານ ແລະ ຈື່ໄດ້ໃນຄັ້ງດຽວ. ຄ່ານ້ອຍກວ່າຈະໃຊ້ RAM ໜ້ອຍ ແລະ ຝຶກໄວກວ່າ."),
    ]),
    ("tech", [
        ("SFT ແມ່ນຫຍັງ?", "SFT (Supervised Fine-Tuning) ແມ່ນການຝຶກໂມເດວດ້ວຍຄູ່ຄຳຖາມ-ຄຳຕອບ ເພື່ອໃຫ້ໂມເດວຕອບແບບສົນທະນາໄດ້ດີຂຶ້ນ."),
    ]),
    ("tech", [
        ("token ໃນ AI ແມ່ນຫຍັງ?", "Token ແມ່ນໜ່ວຍຂໍ້ຄວາມນ້ອຍໆ ເຊັ່ນ ຄຳ ຫຼື ສ່ວນຂອງຄຳ ທີ່ໂມເດວໃຊ້ອ່ານ ແລະ ສ້າງປະໂຫຍກ."),
    ]),
    ("tech", [
        ("ຊ່ວຍຂຽນຂໍ້ຄວາມແຈ້ງນັດປະຊຸມສັ້ນໆແດ່", "ສະບາຍດີທຸກຄົນ ຂໍແຈ້ງນັດປະຊຸມມື້ອື່ນ ເວລາ 9:00 ໂມງ ເພື່ອສະຫຼຸບຄວາມຄືບໜ້າຂອງໂຄງການ. ຂອບໃຈ."),
    ]),

    # --- Math & Logic ---
    ("math", [
        ("5 ບວກ 7 ເທົ່າເທົ່າໃດ?", "5 + 7 = 12."),
    ]),
    ("math", [
        ("20 ລົບ 8 ເທົ່າເທົ່າໃດ?", "20 - 8 = 12."),
    ]),
    ("math", [
        ("6 ຄູນ 4 ເທົ່າເທົ່າໃດ?", "6 × 4 = 24."),
    ]),
    ("math", [
        ("18 ຫານ 3 ເທົ່າເທົ່າໃດ?", "18 ÷ 3 = 6."),
    ]),
    ("math", [
        ("ຖ້າມີໝາກແອັບເປີ້ນ 10 ໜ່ວຍ ໃຫ້ໝູ່ໄປ 3 ໜ່ວຍ ຈະເຫຼືອຈັກໜ່ວຍ?", "ຈະເຫຼືອ 7 ໜ່ວຍ ເພາະ 10 - 3 = 7."),
    ]),
    ("math", [
        ("ຊື້ກາເຟ 2 ຈອກ ຈອກລະ 25,000 ກີບ ຕ້ອງຈ່າຍເທົ່າໃດ?", "ຕ້ອງຈ່າຍທັງໝົດ 50,000 ກີບ."),
    ]),

    # --- Summarization & Lists ---
    ("assistant", [
        ("ສະຫຼຸບຂໍ້ຄວາມນີ້: ການອອກກຳລັງກາຍເປັນປະຈຳຊ່ວຍໃຫ້ຮ່າງກາຍແຂງແຮງ, ນອນຫຼັບດີ ແລະ ຫຼຸດຄວາມຄຽດ.", "ສະຫຼຸບ: ການອອກກຳລັງກາຍຊ່ວຍໃຫ້ແຂງແຮງ, ນອນຫຼັບດີ ແລະ ຫຼຸດຄວາມຄຽດ."),
    ]),
    ("assistant", [
        ("ຂໍຄຳແນະນຳການຮຽນໃຫ້ໄດ້ຜົນດີ 3 ຂໍ້", "1. ກຳນົດເວລາຮຽນໃຫ້ຊັດເຈນ\n2. ພັກສາຍຕາ ແລະ ສະໝອງເປັນໄລຍະ\n3. ທົບທວນບົດຮຽນດ້ວຍການລອງເຮັດໂຈດ."),
    ]),
    ("assistant", [
        ("ຂໍວິທີປະຢັດເງິນງ່າຍໆ 3 ຂໍ້", "1. ບັນທຶກລາຍຮັບ-ລາຍຈ່າຍ\n2. ແຍກເງິນອອມທັນທີເມື່ອໄດ້ເງິນ\n3. ຊື້ແຕ່ຂອງທີ່ຈຳເປັນກ່ອນ."),
    ]),
    ("assistant", [
        ("ຊ່ວຍຂຽນຄຳອວຍພອນວັນເກີດສັ້ນໆແດ່", "ສຸກສັນວັນເກີດເດີ້! ຂໍໃຫ້ມີສຸຂະພາບແຂງແຮງ, ມີຄວາມສຸກ ແລະ ປະສົບຜົນສຳເລັດໃນທຸກຢ່າງ."),
    ]),
    ("assistant", [
        ("ຊ່ວຍຈັດຕາຕະລາງຕອນເຊົ້າໃຫ້ແດ່", "06:30 ຕື່ນນອນ ແລະ ດື່ມນ້ຳ\n07:00 ອອກກຳລັງກາຍເບົາໆ\n07:30 ອາບນ້ຳ ແລະ ກິນເຂົ້າເຊົ້າ\n08:15 ເລີ່ມວຽກ ຫຼື ການຮຽນ."),
    ]),

    # --- Multi-turn Chat ---
    ("multi_turn", [
        ("ຂ້ອຍຢາກໄປທ່ຽວວັງວຽງ", "ວັງວຽງເປັນເມືອງທ່ອງທ່ຽວທີ່ສວຍງາມ ມີພູຜາ ແລະ ແມ່ນ້ຳຊອງ."),
        ("ຄວນໄປເດືອນໃດດີ?", "ຊ່ວງເດືອນພະຈິກ ຫາ ເດືອນກຸມພາ ອາກາດເຢັນສະບາຍ ແລະ ຝົນໜ້ອຍ ເໝາະສຳລັບການທ່ຽວທີ່ສຸດ."),
        ("ຂອບໃຈສຳລັບຄຳແນະນຳ", "ຍິນດີເລີຍ! ຂໍໃຫ້ເດີນທາງປອດໄພ ແລະ ມ່ວນຊື່ນເດີ້."),
    ]),
    ("multi_turn", [
        ("ຂ້ອຍຢາກເຮັດຕຳໝາກຫຸ່ງ", "ເມນູນີ້ແຊບ ແລະ ເຮັດງ່າຍ! ສ່ວນປະກອບຫຼັກມີ ໝາກຫຸ່ງຊອຍ, ໝາກເຜັດ, ກະທຽມ, ໝາກນາວ, ນ້ຳປາ ແລະ ປາແດກ."),
        ("ຖ້າບໍ່ມັກເຜັດເຮັດແນວໃດ?", "ໃສ່ໝາກເຜັດແຕ່ 1 ໜ່ວຍ ຫຼື ບໍ່ໃສ່ກໍ່ໄດ້ ແລ້ວປຸງລົດສົ້ມ-ເຄັມ-ຫວານໃຫ້ພໍດີ."),
    ]),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jsonl_lines: list[str] = []
    txt_lines: list[str] = []
    category_counts: dict[str, int] = {}
    total_turns = 0

    for category, turns in CONVERSATIONS:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        flat_parts = []
        for user_text, assistant_text in turns:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
            flat_parts.append(f"user: {user_text} | assistant: {assistant_text}")
            total_turns += 1

        jsonl_lines.append(
            json.dumps({"category": category, "messages": messages}, ensure_ascii=False)
        )
        txt_lines.append(" || ".join(flat_parts))
        category_counts[category] = category_counts.get(category, 0) + 1

    JSONL_PATH.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    TXT_PATH.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    manifest = {
        "name": "lao_chat_mini",
        "language": "lo",
        "purpose": "Fast local SFT and pretrain smoke-testing for Lao chat",
        "license": "Apache-2.0 (authored for bitos-ai testing)",
        "provenance": "Generated by scripts/build_lao_chat_mini.py",
        "conversations": len(CONVERSATIONS),
        "turns": total_turns,
        "categories": category_counts,
        "files": {
            "jsonl": {
                "path": str(JSONL_PATH.relative_to(ROOT)),
                "bytes": JSONL_PATH.stat().st_size,
                "sha256": sha256_file(JSONL_PATH),
            },
            "txt": {
                "path": str(TXT_PATH.relative_to(ROOT)),
                "bytes": TXT_PATH.stat().st_size,
                "sha256": sha256_file(TXT_PATH),
            },
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"Wrote {len(CONVERSATIONS)} conversations ({total_turns} turns) -> "
        f"{JSONL_PATH.relative_to(ROOT)} ({JSONL_PATH.stat().st_size} bytes), "
        f"{TXT_PATH.relative_to(ROOT)} ({TXT_PATH.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()
