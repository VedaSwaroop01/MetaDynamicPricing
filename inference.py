import os
from openai import OpenAI

# REQUIRED ENV VARIABLES
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# OpenAI client (MANDATORY)
client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

# Import your environment
from server.dynamic_pricing_env_environment import DynamicPricingEnvironment
from models import DynamicPricingAction


# SIMPLE BASELINE POLICY (deterministic, fast, reproducible)
def choose_action(obs):
    demand = obs.demand_factor

    if demand > 1.0:
        return 1.2   # increase price
    elif demand < 0.8:
        return 0.7   # heavy discount
    else:
        return 0.9   # mild discount


def run_episode(task_name="hard"):
    env = DynamicPricingEnvironment()

    rewards = []
    step_count = 0
    done = False
    success = False

    print(f"[START] task={task_name} env=dynamic_pricing model={MODEL_NAME}")

    try:
        obs = env.reset(task=task_name)

        while not done and step_count < 50:
            step_count += 1

            multiplier = choose_action(obs)
            action = DynamicPricingAction(price_multiplier=multiplier)

            result = env.step(action)

            reward = result.reward if result.reward is not None else 0.0
            done = result.done

            rewards.append(reward)

            print(
                f"[STEP] step={step_count} action=price_multiplier={multiplier} "
                f"reward={reward:.2f} done={'true' if done else 'false'} error=null"
            )

            obs = result

        # Compute score (must be 0–1)
        if len(rewards) > 0:
            score = sum(rewards) / len(rewards)
        else:
            score = 0.0

        score = min(max(score, 0.0), 1.0)

        success = True if done else False

    except Exception as e:
        # ❗ MUST still emit STEP + END even on error
        print(
            f"[STEP] step={step_count} action=error reward=0.00 done=true error={str(e)}"
        )
        score = 0.0
        success = False

    finally:
        reward_str = ",".join([f"{r:.2f}" for r in rewards])

        print(
            f"[END] success={'true' if success else 'false'} "
            f"steps={step_count} score={score:.2f} rewards={reward_str}"
        )


if __name__ == "__main__":
    run_episode("easy")