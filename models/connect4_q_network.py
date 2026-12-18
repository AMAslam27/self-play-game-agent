"""Map a Connect Four board to action values for its seven columns."""

from collections.abc import Sequence

from torch import Tensor, nn

from games.connect4.rules import COLUMNS, ROWS
from models.blocks import build_blocks


class Connect4QNetwork(nn.Module):
    def __init__(
        self,
        hidden_sizes: Sequence[int] = (128, 128),
        block_types: Sequence[str] = ("dense", "dense"),
        activations: Sequence[str] = ("relu", "relu"),
        dropout_probability: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = build_blocks(
            input_size=ROWS * COLUMNS,
            hidden_sizes=hidden_sizes,
            block_types=block_types,
            activations=activations,
            dropout_probability=dropout_probability,
        )
        self.output = nn.Linear(hidden_sizes[-1], COLUMNS)

    def forward(self, board: Tensor) -> Tensor:
        return self.output(self.blocks(board))
