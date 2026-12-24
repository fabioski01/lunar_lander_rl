import gymnasium as gym


def make_env(wind_power=0.0, render_mode=None):
    """Lunar Lander with optional wind. Turbulence scales with wind (1.0 at wind 15)."""
    return gym.make("LunarLander-v3", enable_wind=wind_power > 0, wind_power=wind_power,
                    turbulence_power=wind_power / 15.0, render_mode=render_mode)
