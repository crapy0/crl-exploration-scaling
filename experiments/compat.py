"""Small API bridges; keep Brax/MJX physics at the paper's versions."""


def install():
    import jax
    from mujoco import mjx

    # Brax 0.10.1 uses aliases removed in JAX 0.6.0.
    for name in ("tree_map", "tree_leaves", "tree_flatten", "tree_unflatten", "tree_structure"):
        if not hasattr(jax, name):
            setattr(jax, name, getattr(jax.tree_util, name))
    # Equivalent to the contact.py workaround documented by this repo.
    if not hasattr(mjx, "ncon"):
        mjx.ncon = lambda system: mjx.make_data(system).ncon
