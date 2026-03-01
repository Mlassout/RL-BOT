import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # évite que numpy fasse exploser les threads CPU

from typing import Tuple
import numpy as np

from rlgym.api import RLGym, ActionParser, AgentID
from rlgym.rocket_league import common_values
from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.reward_functions import CombinedReward, GoalReward, TouchReward
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

from rlgym_learn import (
    BaseConfigModel,
    LearningCoordinator,
    LearningCoordinatorConfigModel,
    ProcessConfigModel,
    PyAnySerdeType,
    SerdeTypesModel,
)
from rlgym_learn.rocket_league import GameStatePythonSerde

from rlgym_learn_algos.ppo import (
    BasicCritic,
    ExperienceBufferConfigModel,
    GAETrajectoryProcessor,
    GAETrajectoryProcessorConfigModel,
    MultiDiscreteFF,
    NumpyExperienceBuffer,
    PPOAgentController,
    PPOAgentControllerConfigModel,
    PPOLearnerConfigModel,
)

# -----------------------------
# Action parser "MultiDiscrete 8"
# throttle/steer/pitch/yaw/roll en {0,1,2} -> {-1,0,1}
# jump/boost/handbrake en {0,1}
# -----------------------------
class MultiDiscrete8Action(ActionParser[AgentID, np.ndarray, np.ndarray, "GameStatePythonSerde", Tuple[str, int]]):
    def get_action_space(self, agent: AgentID) -> Tuple[str, int]:
        # On renvoie juste une "signature" (type, taille). Le reste est géré côté policy.
        return ("multi_discrete_8", 8)

    def reset(self, agents, initial_state, shared_info):
        pass

    def parse_actions(self, actions, state, shared_info):
        # actions: Dict[agent_id] -> np.ndarray shape (8,) int
        parsed = {}
        for agent_id, a in actions.items():
            a = np.asarray(a, dtype=np.float32).reshape(8)
            out = np.zeros(8, dtype=np.float32)

            # 0..4 : 3 bins => -1,0,1
            out[:5] = (a[:5] - 1.0)  # 0->-1, 1->0, 2->1

            # 5..7 : binaire
            out[5:] = (a[5:] > 0).astype(np.float32)

            # Format attendu par RocketSim: (n,8)
            parsed[agent_id] = out.reshape(1, 8)

        return parsed


def build_env():
    spawn_opponents = True
    team_size = 1  # 1v1
    blue_team_size = team_size
    orange_team_size = team_size if spawn_opponents else 0

    action_repeat = 8
    no_touch_timeout_seconds = 30
    game_timeout_seconds = 300

    action_parser = MultiDiscrete8Action()

    termination_condition = GoalCondition()
    truncation_condition = AnyCondition(
        NoTouchTimeoutCondition(timeout_seconds=no_touch_timeout_seconds),
        TimeoutCondition(timeout_seconds=game_timeout_seconds),
    )

    # Reward simple pour démarrer (ça apprend "marquer" + "toucher la balle")
    reward_fn = CombinedReward(
        (GoalReward(), 10.0),
        (TouchReward(), 0.1),
    )

    obs_builder = DefaultObs(
        zero_padding=team_size,
        pos_coef=np.asarray([
            1 / common_values.SIDE_WALL_X,
            1 / common_values.BACK_NET_Y,
            1 / common_values.CEILING_Z,
        ]),
        ang_coef=1 / np.pi,
        lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
        ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
        boost_coef=1 / 100.0,
    )

    state_mutator = MutatorSequence(
        FixedTeamSizeMutator(blue_size=blue_team_size, orange_size=orange_team_size),
        KickoffMutator(),
    )

    return RLGym(
        state_mutator=state_mutator,
        obs_builder=obs_builder,
        action_parser=action_parser,
        reward_fn=reward_fn,
        termination_cond=termination_condition,
        truncation_cond=truncation_condition,
        transition_engine=RocketSimEngine(),
    )


# Types pour rlgym-learn (obs/action space “décrites”)
ObsSpaceType = Tuple[str, int]
ActionSpaceType = Tuple[str, int]


def actor_factory(obs_space: ObsSpaceType, action_space: ActionSpaceType, device: str):
    # MultiDiscreteFF = 8 distributions (3/3/3/3/3/2/2/2) parfait pour RL
    return MultiDiscreteFF(obs_space[1], (256, 256, 256), device)


def critic_factory(obs_space: ObsSpaceType, device: str):
    return BasicCritic(obs_space[1], (256, 256, 256), device)


if __name__ == "__main__":
    config = LearningCoordinatorConfigModel(
        base_config=BaseConfigModel(
            serde_types=SerdeTypesModel(
                agent_id_serde_type=PyAnySerdeType.STRING(),
                action_serde_type=PyAnySerdeType.NUMPY(np.int64),       # actions = int
                obs_serde_type=PyAnySerdeType.NUMPY(np.float64),
                reward_serde_type=PyAnySerdeType.FLOAT(),
                obs_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
                action_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
            ),
            timestep_limit=200_000_000,  # 200M pour commencer (tu peux monter ensuite)
        ),
        process_config=ProcessConfigModel(
            n_proc=8,  # commence à 8 (augmente si ton CPU/RAM suivent)
        ),
        agent_controllers_config={
            "PPO1": PPOAgentControllerConfigModel(
                learner_config=PPOLearnerConfigModel(
                    ent_coef=0.01,
                    actor_lr=5e-5,
                    critic_lr=5e-5,
                ),
                experience_buffer_config=ExperienceBufferConfigModel(
                    max_size=150_000,
                    trajectory_processor_config=GAETrajectoryProcessorConfigModel(),
                ),
            )
        },
        agent_controllers_save_folder="checkpoints",
    )

    learning_coordinator = LearningCoordinator(
        build_env,
        agent_controllers={
            "PPO1": PPOAgentController(
                actor_factory=actor_factory,
                critic_factory=critic_factory,
                experience_buffer=NumpyExperienceBuffer(GAETrajectoryProcessor()),
                metrics_logger=None,  # simple
                obs_standardizer=None,
            )
        },
        config=config,
    )

    learning_coordinator.start()