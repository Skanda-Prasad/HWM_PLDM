from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch
import random

from pldm.configs import ConfigBase
from pldm.models.jepa import JEPA, JEPAConfig, ForwardResult as JEPAForwardResult
from pldm.models.query_generator import QueryGenerator
from pldm.models.segmentation import SoftSegmentation
from pldm.losses.consistency import consistency_loss
from pldm.losses.contiguity import contiguity_loss


@dataclass
class HJEPAConfig(ConfigBase):
    level1: JEPAConfig = JEPAConfig()
    level2: JEPAConfig = JEPAConfig()
    step_skip: int = 4
    disable_l2: bool = False
    freeze_l1: bool = False
    train_l1: bool = False
    l1_n_steps: int = 17
    correct_l2_merge: bool = False
    idm_hidden_dim: int = 512
    idm_num_heads: int = 8
    num_high_level_queries: int = 4
    segmentation_temperature: float = 1.0
    segmentation_threshold: float = 0.3
    consistency_loss_weight: float = 0.5
    contiguity_loss_weight: float = 0.1


class ForwardResult(NamedTuple):
    level1: JEPAForwardResult
    level2: Optional[JEPAForwardResult]
    action_free_loss: Optional["ActionFreeLossInfo"] = None


class ActionFreeLossInfo(NamedTuple):
    total_loss: torch.Tensor
    consistency_loss: torch.Tensor
    contiguity_loss: torch.Tensor
    loss_name: str = "action_free"
    name_prefix: str = "l2"

    def build_log_dict(self):
        return {
            f"{self.name_prefix}/consistency": self.consistency_loss.item(),
            f"{self.name_prefix}/contiguity": self.contiguity_loss.item(),
        }


class HJEPA(torch.nn.Module):
    def __init__(
        self,
        config: JEPAConfig,
        input_dim,
        normalizer=None,
        ppos_dim=0,
        pvel_dim=0,
        loc_dim=0,
    ):
        super().__init__()
        self.config = config
        self.level1 = JEPA(
            config.level1,
            input_dim=input_dim,
            ppos_dim=ppos_dim,
            pvel_dim=pvel_dim,
            loc_dim=loc_dim,
            normalizer=normalizer,
            action_free=True,
            infer_actions_with_idm=True,
            idm_hidden_dim=config.idm_hidden_dim,
            idm_num_heads=config.idm_num_heads,
        )
        if not self.config.disable_l2:
            # For L2, use obs_component dimensions, not full encoding (which includes proprio)
            l2_input_dim = (
                self.level1.backbone.output_obs_dim
                if hasattr(self.level1.backbone, "output_obs_dim")
                else self.level1.backbone.output_dim
            )

            # L1's proprio component (, 2, 35, 35), L2 will downsample to (, 2, 16, 16)
            l1_output_proprio_dim = self.level1.backbone.output_proprio_dim
            if isinstance(l1_output_proprio_dim, tuple):
                l2_input_proprio_dim = l1_output_proprio_dim
            else:
                l2_input_proprio_dim = (
                    l1_output_proprio_dim if l1_output_proprio_dim else 0
                )

            self.level2 = JEPA(
                config.level2,
                input_dim=l2_input_dim,
                input_obs_dim=self.level1.backbone.output_obs_dim,
                input_proprio_dim=l2_input_proprio_dim,
                l1_action_dim=config.level1.action_dim,
                step_skip=config.step_skip,
                l2=True,
                normalizer=normalizer,
                action_free=True,
                latent_action_dim=self.level1.latent_action_dim,
                num_high_level_queries=config.num_high_level_queries,
            )
            self.query_generator = QueryGenerator(
                latent_dim=self.level1.latent_action_dim,
                num_queries=config.num_high_level_queries,
                hidden_dim=config.idm_hidden_dim,
            )
            self.segmentation = SoftSegmentation(
                tau=config.segmentation_temperature,
                eps=config.segmentation_threshold,
            )
        else:
            self.level2 = None
            self.query_generator = None
            self.segmentation = None
        self.normalizer = normalizer

    @staticmethod
    def _slice_optional_sequence(x, start: int, end: int):
        if x is None or x.numel() == 0:
            return x
        return x[start:end]

    def encode_actions(self, actions: torch.Tensor):
        """
        encode primitive actions into higher level actions by summing them up.
        ONLY works for Wall dataset.
        Parameters:
            actions: Tensor shape T x bs x action_dim
        Return:
            l2_actions: Tensor shape T // step_skip, bs, action_dim
        """
        T, bs, action_dim = actions.shape
        assert T % self.config.step_skip == 0

        if self.config.correct_l2_merge:
            # unnormalize l1 actions before summing them up
            actions = self.normalizer.unnormalize_action(actions).view(
                T // self.config.step_skip, self.config.step_skip, bs, action_dim
            )
        else:
            actions = actions.view(
                T // self.config.step_skip, self.config.step_skip, bs, action_dim
            )

        l2_actions = actions.sum(dim=1)

        l2_actions = self.normalizer.normalize_l2_action(l2_actions)  # norm mean = 1.86
        return l2_actions

    def forward_prior(
        self,
        input_states: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        T: Optional[int] = None,
    ) -> ForwardResult:
        if not self.config.disable_l2:
            raise NotImplementedError(
                "forward_prior should be called for each level individually."
            )
        else:
            return ForwardResult(
                level1=self.level1.forward_prior(input_states, actions, T),
                level2=None,
            )

    def forward_posterior(
        self,
        input_states: Optional[torch.Tensor] = None,
        actions: Optional[torch.Tensor] = None,
        proprio_pos: Optional[torch.Tensor] = None,
        proprio_vel: Optional[torch.Tensor] = None,
        locations: Optional[torch.Tensor] = None,
        chunked_locations: Optional[torch.Tensor] = None,
        chunked_proprio_pos: Optional[torch.Tensor] = None,
        chunked_proprio_vel: Optional[torch.Tensor] = None,
        goal: Optional[torch.Tensor] = None,
        l2_states: Optional[torch.Tensor] = None,
        l2_locations: Optional[torch.Tensor] = None,
        l2_actions: Optional[torch.Tensor] = None,
        l2_proprio_vel: Optional[torch.Tensor] = None,
        l2_proprio_pos: Optional[torch.Tensor] = None,
        l2_dense_states: Optional[torch.Tensor] = None,
        l2_dense_locations: Optional[torch.Tensor] = None,
        l2_dense_proprio_vel: Optional[torch.Tensor] = None,
        l2_dense_proprio_pos: Optional[torch.Tensor] = None,
    ) -> ForwardResult:
        forward_result_l1 = None
        action_free_loss = None

        if self.config.train_l1:
            # sample a subsequence of length l1_n_steps
            sub_idx = random.randint(0, input_states.shape[0] - self.config.l1_n_steps)
            sub_end = sub_idx + self.config.l1_n_steps
            l1_input_states = input_states[sub_idx:sub_end]

            forward_result_l1 = self.level1.forward_posterior(
                l1_input_states,
                actions=None,
                proprio_pos=self._slice_optional_sequence(
                    proprio_pos, sub_idx, sub_end
                ),
                proprio_vel=self._slice_optional_sequence(
                    proprio_vel, sub_idx, sub_end
                ),
                locations=self._slice_optional_sequence(locations, sub_idx, sub_end),
                chunked_locations=chunked_locations,
                chunked_proprio_pos=chunked_proprio_pos,
                chunked_proprio_vel=chunked_proprio_vel,
                encode_only=False,
            )

        if not self.config.disable_l2:
            forward_result_l1_for_l2 = self.level1.forward_posterior(
                l2_states,
                actions=None,
                proprio_pos=l2_proprio_pos,
                proprio_vel=l2_proprio_vel,
                locations=l2_locations,
                chunked_locations=chunked_locations,
                chunked_proprio_pos=chunked_proprio_pos,
                chunked_proprio_vel=chunked_proprio_vel,
                encode_only=True,
            )

            # For L2, use obs_component from L1 if L2 uses proprio (to separate obs from proprio),
            # otherwise use encodings (for wall)
            if self.level2.backbone.using_proprio:
                encodings = forward_result_l1_for_l2.backbone_output.obs_component
            else:
                encodings = forward_result_l1_for_l2.backbone_output.encodings

            if l2_dense_states is None or l2_dense_states.numel() == 0:
                dense_states = l2_states
                dense_proprio_pos = l2_proprio_pos
                dense_proprio_vel = l2_proprio_vel
                dense_locations = l2_locations
                low_steps_per_high = 1
            else:
                dense_states = l2_dense_states
                dense_proprio_pos = l2_dense_proprio_pos
                dense_proprio_vel = l2_dense_proprio_vel
                dense_locations = l2_dense_locations
                low_steps_per_high = self.config.step_skip

            dense_l1_result = self.level1.forward_posterior(
                dense_states,
                actions=None,
                proprio_pos=dense_proprio_pos,
                proprio_vel=dense_proprio_vel,
                locations=dense_locations,
                encode_only=True,
            )
            dense_l1_encodings = dense_l1_result.backbone_output.encodings
            low_level_actions = self.level1.infer_latent_actions(dense_l1_encodings)

            high_level_actions = []
            low_level_action_sequences = []
            spreads = []
            num_high_steps = l2_states.shape[0] - 1

            for high_idx in range(num_high_steps):
                low_start = high_idx * low_steps_per_high
                low_end = low_start + low_steps_per_high
                a_low_seq = low_level_actions[low_start:low_end].transpose(0, 1)

                z_start = dense_l1_encodings[low_start]
                z_end = dense_l1_encodings[low_end]
                q = self.query_generator(
                    self.level1.pool_state_tokens(z_start),
                    self.level1.pool_state_tokens(z_end),
                )
                a_high, _gates, _alpha, _mu, spread = self.segmentation(
                    q,
                    a_low_seq,
                    tau=self.config.segmentation_temperature,
                    eps=self.config.segmentation_threshold,
                )
                high_level_actions.append(a_high)
                low_level_action_sequences.append(a_low_seq)
                spreads.append(spread)

            l2_actions = torch.stack(high_level_actions, dim=0)

            l2_kwargs = {"actions": l2_actions, "goal": goal}
            if self.level2.backbone.using_proprio:
                # L1's proprio component (, 2, 35, 35), L2 will downsample to (, 2, 16, 16)
                l1_proprio = forward_result_l1_for_l2.backbone_output.proprio_component
                l1_obs = forward_result_l1_for_l2.backbone_output.obs_component
                forward_result_l2 = self.level2.forward_posterior(
                    l1_obs, proprio=l1_proprio, **l2_kwargs
                )
            else:
                forward_result_l2 = self.level2.forward_posterior(
                    encodings, **l2_kwargs
                )

            consistency_losses = []
            for high_idx, a_low_seq in enumerate(low_level_action_sequences):
                z_pred_high = forward_result_l2.pred_output.predictions[high_idx + 1]
                z_start = dense_l1_encodings[high_idx * low_steps_per_high]
                if z_pred_high.shape == z_start.shape:
                    consistency_losses.append(
                        consistency_loss(
                            z_pred_high,
                            z_start,
                            a_low_seq,
                            self.level1,
                        )
                    )

            if consistency_losses:
                consistency = torch.stack(consistency_losses).mean()
            else:
                consistency = encodings.new_zeros(())

            contiguity = contiguity_loss(torch.stack(spreads, dim=0))
            total_action_free = (
                self.config.consistency_loss_weight * consistency
                + self.config.contiguity_loss_weight * contiguity
            )
            action_free_loss = ActionFreeLossInfo(
                total_loss=total_action_free,
                consistency_loss=consistency,
                contiguity_loss=contiguity,
            )

        else:
            forward_result_l2 = None

        return ForwardResult(
            level1=forward_result_l1,
            level2=forward_result_l2,
            action_free_loss=action_free_loss,
        )

    def subsampling_ratio(self):
        return self.level2.subsampling_ratio()

    def load_state_dict(self, state_dict, strict=True):
        """
        Override load_state_dict() to add a post-call hook.
        """
        res = super().load_state_dict(state_dict, strict)  # Call original method
        self.post_load_hook()  # Run custom post-load logic
        return res

    def post_load_hook(self):
        # vmap the predictor if its an ensemble
        for model in [self.level1, self.level2]:
            if model is None:
                continue

            model.post_load_hook()
