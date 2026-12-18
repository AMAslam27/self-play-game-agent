"""Connect Four board encoding for the shared saved-agent player."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from games.connect4.rules import Connect4
from models.connect4_q_network import Connect4QNetwork
from training.connect4.environment import encode_board


class Connect4PlayerAdapter:
    def encode(self, game: Connect4) -> Tensor:
        board = encode_board(game.board, game.current_player)
        return torch.tensor([board], dtype=torch.float32)

    def legal_actions(self, game: Connect4) -> list[int]:
        return game.legal_actions()

    def decode_action(self, _game: Connect4, index: int) -> int:
        return index


def build_connect4_model(config: Mapping[str, Any]) -> Connect4QNetwork:
    return Connect4QNetwork(**config["network"])
