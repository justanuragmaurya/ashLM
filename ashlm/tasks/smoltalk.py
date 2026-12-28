"""SmolTalk: general multi-turn chat, the bulk of SFT (HuggingFaceTB/smol-smoltalk).

The "smol" version was built for small models: shorter, simpler conversations than full SmolTalk.
It teaches the basic shape of being an assistant: answer the user, follow instructions, stop.
"""

import pyarrow.compute as pc

from ashlm.tasks.base import Task, load_hf, shuffled_order


def valid_roles(roles: list[str]) -> bool:
    """Optional system message, then user/assistant alternating, starting with user, ending with assistant.

    Our renderer requires exactly this shape. A conversation ending on a user turn would teach nothing
    (user text is never graded), so it is dropped too.
    """
    if roles and roles[0] == "system":
        roles = roles[1:]
    return (len(roles) >= 2 and len(roles) % 2 == 0
            and all(role == ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(roles)))


def _roles_per_row(ds):
    """The list of roles of every row, read straight from the Arrow columns.

    Going through Python rows would decode every message's text (~half a GB); this touches only roles.
    """
    for chunk in ds.data.table.column("messages").chunks:
        roles = pc.struct_field(chunk.flatten(), "role").to_pylist()
        pos = 0
        for n in pc.list_value_length(chunk).to_pylist():
            n = n or 0  # a null list counts as empty
            yield roles[pos:pos + n]
            pos += n


class SmolTalk(Task):
    """smol-smoltalk conversations; malformed ones are filtered out once, at load time."""

    kind = "chat"

    def __init__(self, split: str = "train", start: int = 0, stop: int | None = None):
        super().__init__(start, stop)
        assert split in ("train", "test"), f"SmolTalk split must be train|test, got {split}"
        self.name = f"smoltalk-{split}"
        self.ds = load_hf("HuggingFaceTB/smol-smoltalk", None, split)
        keep = [i for i, roles in enumerate(_roles_per_row(self.ds)) if valid_roles(roles)]
        self.num_dropped = len(self.ds) - len(keep)  # kept on the object so scripts can report it
        self._order = shuffled_order(keep)

    def _size(self) -> int:
        return len(self._order)

    def _example(self, i: int) -> dict:
        row = self.ds[int(self._order[i])]
        return {"messages": [{"role": m["role"], "content": m["content"]} for m in row["messages"]]}
