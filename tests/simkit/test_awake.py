# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit/awake.py without a card: when the work beside a simulation starts, stops and stays away."""

import time

import pytest

from orrunfx.simkit import awake


@pytest.fixture
def card(monkeypatch):
    class Pretend:
        made, works, closed = 0, 0, 0

        def __init__(self, adapter, uuid):
            if "nvidia" not in adapter.lower():
                raise OSError("no NVIDIA card")
            Pretend.made += 1

        def work(self):
            Pretend.works += 1
            time.sleep(1e-3)

        def close(self):
            Pretend.closed += 1

    monkeypatch.setattr(awake, "Card", Pretend)
    for name, value in (("STEADY", 0.1), ("REST", 0.1), ("LEAVE", 0.3), ("_off", False), ("_since", 0.0), ("_last", 0.0), ("_beside", None), ("_jobs", 0)):
        monkeypatch.setattr(awake, name, value)
    yield Pretend
    if (t := awake._beside) is not None:
        t.join(10.0)


NV = "NVIDIA GeForce RTX 4080", bytes(16)


def simulate(seconds, card=NV):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        awake.begun(card)
        time.sleep(0.005)
        awake.over(card)


def until(what):
    end = time.monotonic() + 10.0
    while not what() and time.monotonic() < end:
        time.sleep(0.01)
    assert what()


def test_steady_work_wakes_the_card_and_its_end_gives_everything_back(card):
    simulate(0.4)
    until(lambda: card.works > 0)
    until(lambda: card.closed == 1)
    assert card.made == 1 and awake._beside is None
    simulate(0.4)  # and again
    until(lambda: card.made == 2)


def test_a_single_job_does_not_wake_it(card):
    simulate(0.001)
    time.sleep(0.25)
    simulate(0.001)
    assert card.made == 0 and awake._beside is None


def test_one_long_job_at_a_time_counts_as_steady_work(card):
    awake.begun(NV)
    time.sleep(0.5)  # longer than STEADY, REST and LEAVE
    awake.over(NV)
    awake.begun(NV)
    until(lambda: card.works > 0)
    time.sleep(0.5)
    works = card.works
    until(lambda: card.works > works)  # still kept awake in the middle of it
    assert card.closed == 0
    awake.over(NV)
    until(lambda: card.closed == 1)


def test_other_cards_and_turned_off_are_left_alone(card, monkeypatch):
    simulate(0.4, ("AMD Radeon RX 7900 XTX", bytes(16)))
    until(lambda: awake._beside is None)
    assert awake._off and card.made == 0  # it does not try again
    monkeypatch.setattr(awake, "_off", True)
    simulate(0.3)
    assert card.made == 0


def test_the_real_one_refuses_what_is_no_nvidia_card():
    with pytest.raises(OSError, match="no NVIDIA card"):
        awake.Card("llvmpipe (LLVM 20.1.2, 256 bits)", bytes(16))
