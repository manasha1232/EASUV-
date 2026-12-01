"""
attacks.py
----------
Low-and-slow injection protocol (paper Sec IV.D):
  - after the warm-up period, insert one adversarial message every
    `attack_every_n` positions
  - alternate between CAI (cross-author impersonation) and STDI (spam/topic-drift)

Returns a single chronological stream per victim, each entry labeled
0 = legitimate, 1 = adversarial, plus the attack subtype for CAI/STDI-specific
scoring (Sec 14 of the review notes).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import random


@dataclass
class StreamEntry:
    text: str
    is_attack: bool
    attack_type: str  # "" | "CAI" | "STDI"


def build_attack_stream(
    victim_posts: List[str],
    attacker_posts: List[str],
    spam_messages: List[str],
    warmup_size: int,
    attack_every_n: int,
    seed: int = 0,
) -> List[StreamEntry]:
    """
    First `warmup_size` entries are always legitimate victim posts (never attacked).
    After that, every `attack_every_n`-th position is replaced by an attack,
    alternating CAI / STDI, drawn from attacker_posts / spam_messages respectively.
    """
    rng = random.Random(seed)
    stream: List[StreamEntry] = []

    warmup = victim_posts[:warmup_size]
    remainder = victim_posts[warmup_size:]

    for t in warmup:
        stream.append(StreamEntry(t, False, ""))

    attacker_pool = list(attacker_posts)
    spam_pool = list(spam_messages)
    rng.shuffle(attacker_pool)
    rng.shuffle(spam_pool)
    cai_i, stdi_i = 0, 0
    attack_toggle = 0  # alternates CAI (0) / STDI (1)

    for pos, post in enumerate(remainder, start=1):
        if attack_every_n > 0 and pos % attack_every_n == 0:
            if attack_toggle == 0 and attacker_pool:
                text = attacker_pool[cai_i % len(attacker_pool)]
                cai_i += 1
                stream.append(StreamEntry(text, True, "CAI"))
            elif spam_pool:
                text = spam_pool[stdi_i % len(spam_pool)]
                stdi_i += 1
                stream.append(StreamEntry(text, True, "STDI"))
            attack_toggle = 1 - attack_toggle
        else:
            stream.append(StreamEntry(post, False, ""))

    return stream


def build_all_streams(
    authors: Dict[str, List[str]],
    spam_messages: List[str],
    warmup_size: int,
    attack_every_n: int,
    seed: int = 0,
) -> Dict[str, List[StreamEntry]]:
    """
    For each victim author, picks a different author's posts as the CAI
    attacker pool (paper: "introduce linguistic features of target author
    U2 into the profile of victim user U1").
    """
    author_ids = list(authors.keys())
    streams = {}
    for i, victim_id in enumerate(author_ids):
        attacker_id = author_ids[(i + 1) % len(author_ids)]  # deterministic round-robin pairing
        streams[victim_id] = build_attack_stream(
            victim_posts=authors[victim_id],
            attacker_posts=authors[attacker_id],
            spam_messages=spam_messages,
            warmup_size=warmup_size,
            attack_every_n=attack_every_n,
            seed=seed + i,
        )
    return streams
