"""Other ways to say each task: ten for training, five that only eval uses. Every one names the colours in the
order they go in the bin."""

from __future__ import annotations

# (the first block's clause, each later block's, the end)
TRAIN = (
    ("place the {} block in the bin", ", then place the {} one there", ""),
    ("move the {} block into the bin", ", followed by the {} block", ""),
    ("drop the {} cube in the bin", ", then the {} cube", ""),
    ("pick up the {} block and bin it", ", then do the same with the {} one", ""),
    ("the {} block goes in the bin", ", and after that the {} one", ""),
    ("bin the {} block", ", next the {} block", ""),
    ("please put the {} cube into the bin", " and then the {} cube", ""),
    ("take the {} block to the bin", ", after it the {} block", ""),
    ("into the bin with the {} block", ", then the {} block", ""),
    ("I want the {} block in the bin", ", then the {} one", ""),
)
HELD_OUT = (
    ("can you get the {} block into the bin", " and afterwards the {} one", "?"),
    ("toss the {} cube in the bin", ", and only then the {} cube", ""),
    ("first stow the {} block in the bin", ", and later the {} block", ""),
    ("the bin needs the {} block", ", and then it needs the {} one", ""),
    ("transfer the {} block to the bin", ", followed by moving the {} block over", ""),
)


def _say(templates, order: tuple[str, ...]) -> list[str]:
    first, *rest = order
    return [head.format(first) + "".join(link.format(c) for c in rest) + end for head, link, end in templates]


def train_wordings(order: tuple[str, ...]) -> list[str]:
    return _say(TRAIN, order)


def held_out_wordings(order: tuple[str, ...]) -> list[str]:
    return _say(HELD_OUT, order)
