import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch as th

from omnigibson.learning.utils.array_tensor_utils import torch_to_numpy
from omnigibson.learning.utils.network_utils import WebsocketClientPolicy


__all__ = [
    "LocalPolicy",
    "WebsocketPolicy",
    "ReplayPolicy",
]


class LocalPolicy:
    """
    Local policy that directly queries action from policy,
        outputs zero delta action if policy is None.
    """

    def __init__(self, *args, action_dim: Optional[int] = None, **kwargs) -> None:
        self.policy = None  # To be set later
        self.action_dim = action_dim

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        """
        Directly return a zero action tensor of the specified action dimension.
        """
        if self.policy is not None:
            return self.policy.act(obs).detach().cpu()
        else:
            assert self.action_dim is not None
            return th.zeros(self.action_dim, dtype=th.float32)

    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()


class WebsocketPolicy:
    """
    Websocket policy for controlling the robot over a websocket connection.
    """

    def __init__(
        self,
        *args,
        host: Optional[str] = None,
        port: Optional[int] = None,
        **kwargs,
    ) -> None:
        logging.info(f"Creating websocket client policy with host: {host}, port: {port}")
        self.policy = WebsocketClientPolicy(host=host, port=port)

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        # convert observation to numpy
        obs = torch_to_numpy(obs)
        return self.policy.act(obs).detach().cpu()

    def reset(self) -> None:
        self.policy.reset()


class ReplayPolicy:
    """
    Policy that replays pre-recorded joint-space actions stored in a parquet file.
    """

    def __init__(
        self,
        *args,
        demo_path: Optional[str] = None,
        action_key: str = "action",
        repeat_last_action: bool = True,
        **kwargs,
    ) -> None:
        """
        Args:
            demo_path: Path to the parquet demonstration file containing an ``action`` column.
            action_key: Name of the column that stores the robot actions. Defaults to ``action``.
            repeat_last_action: If True, once the demonstration finishes we keep returning the last action.
        """
        if demo_path is None:
            raise ValueError("ReplayPolicy requires a demo_path pointing to a parquet file.")

        self.demo_path = Path(demo_path).expanduser()
        self.action_key = action_key
        self.repeat_last_action = repeat_last_action

        logging.info(f"Creating replay policy with demo_path: {self.demo_path}")
        self.actions = self._load_actions()
        self.action_dim = int(self.actions.shape[1])
        logging.info(f"Loaded {len(self.actions)} actions (dim={self.action_dim}) from {self.demo_path.name}")

        self._last_action = self.actions[0]
        self.reset()

    def _load_actions(self) -> th.Tensor:
        if not self.demo_path.is_file():
            raise FileNotFoundError(f"Demonstration file not found: {self.demo_path}")

        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("ReplayPolicy requires pandas to read parquet files.") from exc

        df = pd.read_parquet(self.demo_path, columns=[self.action_key])
        if self.action_key not in df.columns:
            raise KeyError(f"Column '{self.action_key}' not found in {self.demo_path}")

        raw_actions = df[self.action_key].tolist()
        if len(raw_actions) == 0:
            raise ValueError(f"No actions found in {self.demo_path}")

        action_list = []
        for idx, entry in enumerate(raw_actions):
            arr = np.asarray(entry, dtype=np.float32)
            if arr.ndim != 1:
                raise ValueError(
                    f"Action at timestep {idx} has invalid shape {arr.shape}. "
                    "ReplayPolicy expects 1-D action vectors."
                )
            action_list.append(arr)

        try:
            stacked = np.stack(action_list, axis=0)
        except ValueError as exc:
            raise ValueError(
                f"Inconsistent action dimensions detected while loading {self.demo_path}"
            ) from exc

        return th.from_numpy(stacked)

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        if self._timestep < len(self.actions):
            action = self.actions[self._timestep]
            self._last_action = action
        else:
            if self.repeat_last_action:
                action = self._last_action
            else:
                action = th.zeros(self.action_dim, dtype=th.float32)
        self._timestep += 1
        return action.clone()

    def reset(self) -> None:
        self._timestep = 0
        if len(self.actions) > 0:
            self._last_action = self.actions[0]
