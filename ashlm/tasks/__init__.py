"""Conversation datasets for SFT and evaluation. See base.py for the Task interface."""

from ashlm.tasks.arc import ARC
from ashlm.tasks.arithmetic import Arithmetic
from ashlm.tasks.base import Mixture, Task
from ashlm.tasks.gsm8k import GSM8K
from ashlm.tasks.identity import Identity
from ashlm.tasks.mmlu import MMLU
from ashlm.tasks.smoltalk import SmolTalk
from ashlm.tasks.spelling import SimpleSpelling, SpellingBee

__all__ = ["Task", "Mixture", "SmolTalk", "MMLU", "ARC", "GSM8K", "Identity", "SpellingBee", "SimpleSpelling", "Arithmetic"]
