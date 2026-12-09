"""Load the public Windows package's static inference data."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from mumu_auction import BID_JUMP, BID_STEP
from mumu_auction_sim import DEFAULT_OPENING
from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_clue_sim import CluePrior, GroupPrior
from mumu_elite_rollout import EliteGuide
from mumu_live_policy import BargainRoundPolicy, ProfitRoundPolicy


ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tuple_key(value):
    return tuple(map(tuple_key, value)) if isinstance(value, list) else value


def load_prior(data):
    prior = CluePrior.__new__(CluePrior)
    prior.categories = tuple(data["categories"])
    prior.catalog_prices = frozenset(data["catalog_prices"])
    prior.item_prices = {tuple_key(key): value for key, value in data["item_prices"]}
    prior.pool_floor = {tuple_key(key): value for key, value in data["pool_floor"]}
    prior.groups = {tuple_key(key): GroupPrior(*value) for key, value in data["groups"]}
    prior.average_observations = {
        tuple_key(key): Counter({tuple_key(bucket): count for bucket, count in observations})
        for key, observations in data["average_observations"]
    }
    return prior


class PublishedPolicy:
    def __init__(self, config: Path, active: Path):
        self.data = read_json(config)
        self.release = read_json(ROOT / self.data["release"])
        self.maximize_profit = self.data["maximize_profit"]
        self.require_floor = False
        self.entry_fee = self.data["entry_fee"]
        self.parts = None
        self.ranker = None

    def model(self, room):
        if self.parts is None:
            import torch
            from mumu_generic_selfplay import Encoder, checkpoint_clue_model, load_weights, weight_arrays
            from mumu_role_learning import RoleEncoder

            path = ROOT / self.release["model"]
            if sha256(path.read_bytes()).hexdigest() != self.release["model_sha256"]:
                raise ValueError(f"{room}模型文件校验失败")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            encoder_type = RoleEncoder if saved["schema"] == 2 else Encoder
            encoder = encoder_type(saved["categories"], coin_scale=saved.get("coin_scale", 1.0))
            network = weight_arrays(load_weights(path, encoder, room))
            extra = checkpoint_clue_model(saved)
            self.clue_auctions_trained = bool(saved.get("clue_auctions_trained"))
            self.heterogeneous_aggression = bool(saved.get("heterogeneous_aggression"))
            self.clue_weights = weight_arrays(extra) if extra is not None else None
            self.parts = (
                encoder, network, load_prior(self.release["prior"]), read_catalog(CATALOG_PATH), self.release["base"]
            )
        return self.parts

    def guide_for(self, room, role, *, opening, step, jump, purchase_ranker=None):
        return EliteGuide(
            *self.model(room),
            0,
            role=role,
            opening=opening,
            step=step,
            jump=jump,
            clue_auctions_trained=self.clue_auctions_trained,
            clue_weights=self.clue_weights,
            heterogeneous_aggression=self.heterogeneous_aggression,
            totals=tuple(self.release["box_value_samples"]),
            rival_prices=tuple(self.release["rival_price_samples"]),
            reply_delays=tuple(self.release["rival_reply_samples"]),
            value_errors=tuple(self.release["value_error_samples"]),
            model_digest=self.release["model_sha256"],
            reference_lower_only=room == "大众场",
            reference_upper_retention=self.data.get("reference_upper_retention", 0.0),
            forecast_width=self.data.get("forecast_width", 1.0),
            avoid_paid_outlines=role in self.data.get("avoid_paid_outlines_for", ()),
            purchase_order=self.data.get("purchase_order") if purchase_ranker else None,
            purchase_ranker=purchase_ranker,
        )


class PublicClueRollout(PublishedPolicy):
    def guide(self, history, role, *, trial_model=None):
        if trial_model is not None:
            raise ValueError("此版本仅加载随附模型")
        return self.guide_for("大众场", role, opening=DEFAULT_OPENING, step=BID_STEP, jump=BID_JUMP)


class EliteRollout(PublishedPolicy):
    def policy(self, cap, journal, *, role="通用角色"):
        guide_options = {}
        status = {
            "trained_model": self.release["model_sha256"],
            "model_stage": "随附模型",
            "bid_objective": "平均净收益",
            "cap": None,
        }
        if config := self.data.get("purchase_ranker"):
            artifact = read_json(ROOT / config["path"])
            if artifact["role"] == role:
                from mumu_clue_purchase_rank import PurchaseRanker

                if self.ranker is None:
                    self.ranker = PurchaseRanker(
                        artifact["model"], artifact["step"], matching_draws_only=artifact["matching_draws_only"]
                    )
                guide_options["purchase_ranker"] = self.ranker
                status["purchase_ranker"] = {"variant": config["model"]}

        opening, step, jump = BargainRoundPolicy.OPENING, BargainRoundPolicy.STEP, BargainRoundPolicy.JUMP
        guide = self.guide_for("新贵场", role, opening=opening, step=step, jump=jump, **guide_options)
        return ProfitRoundPolicy(
            guide,
            opening=opening,
            step=step,
            jump=jump,
            entry_fee=self.entry_fee,
            guard_first_bid=self.data["guard_first_bid"],
            prepare_while_leading=self.data["prepare_while_leading"],
            leading_prefill_steps=self.data["leading_prefill_steps"],
            restrict_final_bid=self.data["restrict_final_bid"],
        ), status
