"""Blue Bot walking RL (simulation only). Architecture adapted from "Juan learns to walk" (Apache-2.0)."""
from gymnasium.envs.registration import register

register(id='BlueBot-v0', entry_point='blue_bot_rl.env:BlueBotEnv')
