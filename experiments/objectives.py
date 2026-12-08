"""Explicit actor objectives for frozen-data controls."""
import jax
import jax.numpy as jnp


def frozen_actor_objective(mode, online_loss, q_values, mean_actions, data_actions, bc_coeff):
    bc = jnp.mean((mean_actions - data_actions) ** 2)
    if mode == "gcbc":
        loss = bc
    elif mode == "normalized_crl_bc":
        scale = jax.lax.stop_gradient(jnp.maximum(jnp.mean(jnp.abs(q_values)), 1e-3))
        loss = -jnp.mean(q_values) / scale + bc_coeff * bc
    elif mode == "crl_bc":
        loss = online_loss + bc_coeff * bc
    else:
        raise ValueError(f"Unknown frozen-data actor objective: {mode}")
    return loss, bc
