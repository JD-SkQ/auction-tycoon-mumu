"""Bounded, alternating revenue comparison between eligible live rooms."""

from dataclasses import dataclass, field


ELITE = "新贵场"
ROYAL = "富豪场"
ROOM_ORDER = (ELITE, ROYAL, ROYAL, ELITE, ROYAL, ELITE, ELITE, ROYAL) * 2
ROOM_TRIAL_FIELD = "room_profit_trial"
ROOM_TRIAL_EVENT = "选场净收益交错对照"
UPPER_WALLET = 14_000_000


@dataclass
class RoomProfitTrial:
    trial_id: str
    entry: int
    order: tuple[str, ...] = ROOM_ORDER
    upper_wallet: int | None = UPPER_WALLET
    cycle: int = 0
    starts: dict[str, dict] = field(default_factory=dict)
    completed: set[int] = field(default_factory=set)

    @classmethod
    def restore(cls, trial_id: str, entry: int, journal: list[dict], *, continued: bool = False) -> "RoomProfitTrial":
        if continued:
            launch = next((row for row in reversed(journal) if row["event"] == ROOM_TRIAL_EVENT and (
                row.get("room_profit_series") == trial_id or row.get("trial_id") == trial_id)), None)
        else:
            launch = next((row for row in reversed(journal) if row["event"] == ROOM_TRIAL_EVENT
                           and row.get("trial_id") == trial_id), None)
        trial = (cls(launch["trial_id"], launch["wallet_band"][0], tuple(launch.get("room_order", ROOM_ORDER)),
                     launch["wallet_band"][1], launch.get("cycle", 0)) if launch else cls(trial_id, entry))
        for row in journal:
            assignment = row.get(ROOM_TRIAL_FIELD) or {}
            if assignment.get("id") != trial.trial_id:
                continue
            match = row["folder"]
            if row["event"] == "开始一局":
                trial.start(match, assignment)
            elif row["event"] == "完成一局":
                verified = trial.check_receipt(match, row["room"], row.get("observed_wallet_delta"),
                                               (row.get("settlement") or {}).get("my_delta"))
                if assignment == verified:
                    trial.confirm(verified)
        return trial

    def next_round(self, wallet: int | None) -> dict | None:
        if type(wallet) is not int or wallet < self.entry or (self.upper_wallet is not None and wallet > self.upper_wallet):
            return None
        slot = next((i for i in range(1, len(self.order) + 1) if i not in self.completed), None)
        if slot is None:
            return None
        return {"id": self.trial_id, "slot": slot, "block": (slot - 1) // 4 + 1, "room": self.order[slot - 1]}

    @property
    def finished(self) -> bool:
        return len(self.completed) == len(self.order)

    def start(self, match: str, assignment: dict) -> None:
        self.starts[match] = assignment

    def check_receipt(self, match: str, room: str, wallet_delta: int | None, settlement_delta: int | None) -> dict | None:
        assignment = self.starts.get(match)
        if (assignment and assignment["slot"] not in self.completed and room == assignment["room"]
                and type(wallet_delta) is int and wallet_delta == settlement_delta):
            return assignment
        return None

    def confirm(self, assignment: dict) -> None:
        self.completed.add(assignment["slot"])


def preferred_profit_room(report: dict) -> str | None:
    blocks = report.get("paired_blocks", ())
    if (report.get("verified_settlements") != len(ROOM_ORDER) or len(blocks) != 4
            or len({block["character"] for block in blocks}) != 1
            or len({block.get("policy_version") for block in blocks}) != 1
            or any(block.get("rooms", {}).get(room, {}).get("rounds") != 2
                   for block in blocks for room in (ELITE, ROYAL))
            or any(len({block["models"][room] for block in blocks}) != 1 for room in (ELITE, ROYAL))):
        return None
    differences = [block["elite_minus_royal_per_hour"] for block in blocks]
    for direction, room in ((1, ELITE), (-1, ROYAL)):
        relative = [direction * difference for difference in differences]
        if sum(value > 0 for value in relative) >= 3 and sum(relative) - max(relative) > 0:
            return room
    return None


def next_profit_trial(series: str, previous: RoomProfitTrial, entry: int, report: dict) -> RoomProfitTrial:
    chosen = preferred_profit_room(report)
    if chosen is None:
        order = ROOM_ORDER
    else:
        alternate = ROYAL if chosen == ELITE else ELITE
        order = tuple(alternate if (index // 4 + 1) % 4 == index % 4 else chosen for index in range(len(ROOM_ORDER)))
    cycle = previous.cycle + 1
    return RoomProfitTrial(f"{series}-{cycle}", entry, order, None, cycle)
