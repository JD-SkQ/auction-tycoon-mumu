"""Change the selected role only from a verified auction lobby."""

from __future__ import annotations

import time

from mumu_auction import MuMu, ScreenReader, Stage, Text, find_text, recognize
from mumu_auction_entry import role_selector_open
from mumu_clue_observer import ROLE_BY_SKILL, lobby_role


def role_card(texts: list[Text], role: str) -> Text | None:
    labels = ("星见雅", "雅") if role == "星见雅" else (role,)
    return find_text(texts, labels, (.108, .26, .55, .867))


def confirm_role(texts: list[Text], role: str) -> Text | None:
    skills = tuple(skill for skill, owner in ROLE_BY_SKILL.items() if owner == role)
    if role_selector_open(texts) and skills and find_text(texts, skills, (.59, .377, .88, .457)):
        return find_text(texts, "确定", (.65, .775, .86, .855))
    return None


def change_role(device: MuMu, reader: ScreenReader, role: str, *, expected_current: str = "佩洛伊斯") -> bool:
    frame = device.screenshot()
    texts = reader.read(frame)
    if recognize(frame, texts).stage is not Stage.LOBBY or lobby_role(texts) != expected_current:
        return False
    if expected_current == role:
        return True
    device.tap_at(1188, 540)
    saw_selector = False
    chosen = False
    scrolled = False
    deadline = time.monotonic()+10
    while time.monotonic() < deadline:
        time.sleep(.35)
        frame = device.screenshot()
        texts = reader.read(frame)
        if not role_selector_open(texts):
            if saw_selector and recognize(frame, texts).stage is Stage.LOBBY and lobby_role(texts) == role:
                return True
            continue
        saw_selector = True
        if confirm := confirm_role(texts, role):
            fresh = reader.read(device.screenshot())
            if confirm_role(fresh, role):
                device.tap_at(round(confirm.x*1280),round(confirm.y*720))
            continue
        if not chosen and (card := role_card(texts, role)):
            fresh = reader.read(device.screenshot())
            current = role_card(fresh, role) if role_selector_open(fresh) else None
            if current and abs(current.x-card.x) < .02 and abs(current.y-card.y) < .02:
                device.tap_at(round(current.x*1280),round(current.y*720))
                chosen = True
        elif not scrolled and not chosen:
            device.adb_run("shell", "input", "swipe", "429", "559", "429", "294", "360")
            scrolled = True
    if role_selector_open(reader.read(device.screenshot())):
        device.tap_at(1110, 110)
    return False
