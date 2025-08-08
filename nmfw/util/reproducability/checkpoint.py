from pathlib import Path
from typing import Tuple, Optional

import torch

from nmfw.util.experiment.config import Config
from nmfw.util.reproducability import current_rng_state
from nmfw.util.reproducability.state import current_model_state, current_loader_state, set_rng_state
from torch.utils.data import DataLoader


def store_checkpoint(model: torch.nn.Module,
                     optimizer: torch.optim.Optimizer,
                     inner_optimizer: torch.optim.Optimizer,
                     data_loader: DataLoader,
                     meta_epoch: int,
                     config: Config,
                     suffix: Optional[str] = None):

    random_state = current_rng_state()
    model_state = current_model_state(model, optimizer, inner_optimizer)

    result = {
        'random': random_state,
        'model': model_state,
        'epoch': meta_epoch
    }

    path = config.checkpoint_path(meta_epoch, t=suffix)

    torch.save(result, path)


def load_checkpoint(
        path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer
) -> Tuple[torch.nn.Module, int, torch.optim.Optimizer, Optional[torch.optim.Optimizer]]:
    """
    Helper function to restore state after aborting/continueing work.
    Args:
        path ():
        model ():
        optimizer ():

    Returns:
        Model (partially rained).
        Epoch index (integer).
        None (Dataloader not supported and should be reproducible).
        Statedict

    """
    checkpoint_dict = torch.load(str(path))

    set_rng_state(checkpoint_dict['random'])
    # Fixme: put into different function mirroring getter.
    model.load_state_dict(checkpoint_dict['model']['model'])
    optimizer.load_state_dict(checkpoint_dict['model']['optimizer'])
    inner_optimizer = checkpoint_dict['model'].get('inner_optimizer', None)

    epoch = checkpoint_dict['epoch']
    return model, epoch, optimizer, inner_optimizer


def get_checkpoint_paths(path: Path):
    """
    Option to load and sort the contents from a checkpoint directory/Path.
    Args:
        path:

    Returns:

    """
    CONF_FILE = "config.json"
    conf_path = path.joinpath(CONF_FILE)
    try:
        with open(str(conf_path)) as f:
            conf = Config.from_json(f.read())
    except:
        return
    check_point_paths = list(path.glob("*checkpoint*"))
    return sorted( check_point_paths, key=lambda x: str(x).split('_')[-1]), conf
