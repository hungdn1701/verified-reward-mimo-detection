"""Gymnasium environments for MIMO detection."""

from gymnasium.envs.registration import register

register(
    id="MIMODetect-v1",
    entry_point="dqn_mimo.envs.mimo_env:MIMODetectionEnv",
)

register(
    id="MIMODetect-multi-v1",
    entry_point="dqn_mimo.envs.mimo_env:MIMODetectionEnvMulti",
)
