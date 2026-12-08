"""Training scalars, one evaluation score, and scheduled episode videos."""

SUCCESS_METRIC = "success step/1000"


def training_log_payload(metrics,video=None):
    """Paper time-at-goal: mean successful steps in a fixed 1,000-step episode.

    This is a count (0..1000), not a success probability or a fraction divided
    by the surviving episode length. Other evaluation diagnostics stay local.
    """
    payload = {key: value for key, value in metrics.items() if key.startswith("training/")}
    payload[SUCCESS_METRIC] = metrics["eval/time_at_goal_1000"]
    if video is not None:
        import wandb
        payload['video/evaluation_episode']=wandb.Video(video['path'],format='mp4')
    return payload
