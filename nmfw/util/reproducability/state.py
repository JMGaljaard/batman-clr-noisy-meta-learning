import logging
import random
from typing import Tuple, Dict, Any, Type, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from nmfw.dataset.benchmarks import get_dataset_size
from nmfw.dataset.benchmarks import get_noisy_taskset
from nmfw.dataset.noisy.noisy_meta_dataset import SymmetricNoiseTransform, LabelNoiseTransform, \
    UnsupervisedNoiseTransform
from nmfw.util.dataset import MetaDataLoader
from nmfw.util.experiment import Loss
from nmfw.util.experiment.config import Config, _create_or_verify
from nmfw.util.experiment.definitions import get_dataloader_class, NoiseSource, TargetNoise

import pytorch_lightning as pl

def set_reproducible_state(config: Config) -> None:
    """
    Function to set the reproducible states according to a configuration file. Allowing for rapid deployment of tests
    as well as a configurable randomness for reproducibility of experiments.
    Args:
        config (Config): Parsed experiment configuration object containing information about the run of the experiment
        to be performed.

    Returns: None

    """
    training_seed = config.get_seed()
    cuda = config.get_gpu()
    init_reproducibility(training_seed, cuda)


def get_noise(config, split: str = 'train') -> LabelNoiseTransform:
    __lookup = {
        TargetNoise.UNIFORM: SymmetricNoiseTransform,
        TargetNoise.UNSUPERVISED: UnsupervisedNoiseTransform
    }

    if split == 'train':
        return __lookup[config.training_config.experiment_config.label_noise.type](
            **config.training_config.experiment_config.label_noise.config)
    elif split == 'test':
        return __lookup[config.training_config.experiment_config.label_noise.type](epsilon=0.0)
    raise Exception(f'Cannot retrieve noise for split: {split}')


def get_contrastive_views(config: Config):
    if config.learner_config.loss_fn is not Loss.CrossEntropy:
        if (views := config.training_config.hyper_param_config.contrastive_views):
            return views
        return 2
    return 0


def l2l_meta_dataloader(
        config: Config,
        **kwargs
) -> (DataLoader, DataLoader, DataLoader):
    """
    Helper function to get Batched MetaDataLoaders containing L2L NOISY dataset.
    Args:
        config (Config): Configuration object containing the experiment description.

    Returns:
        Tuple of dataloaders for training, validiation, and testing purposes. These are all generated to be disjoint.

    """
    experiment_config = config.training_config.experiment_config

    test_h_config = config.training_config.test_hyper_param_config
    train_h_config = config.training_config.hyper_param_config

    # (TR, VA, TE), (TR, VA, TE)
    task_sets = get_noisy_taskset(
            name=experiment_config.dataset,
            train_ways=experiment_config.ways,
            train_support_samples=experiment_config.shots,
            train_query_samples=experiment_config.test_samples,
            test_support_samples=experiment_config.test_shots,
            num_tasks=experiment_config.meta_batches * train_h_config.meta_bs,
            train_noise=get_noise(config, 'train'),
            validation_noise=get_noise(config, 'test'),
            root=config.runtime_config.data,
            **kwargs
    )
    directory = f"{config.training_config.execution_config.save_model_path}/{config.stable_hash()}"
    _create_or_verify(directory + "/config.json", config)
    task_sets.train.dataset.record_bookkeeping(f"{directory}/train.pkl")
    task_sets.validation.dataset.record_bookkeeping(f"{directory}/validation.pkl")
    task_sets.test.dataset.record_bookkeeping(f"{directory}/test.pkl")

    # Create MetaDataloader from pytorch meta without Batch Collation (which is already done by l2l like implementation)
    trn_loader = MetaDataLoader(dataset=task_sets.train, batch_size=train_h_config.meta_bs, num_workers=10)
    vld_loader = MetaDataLoader(dataset=task_sets.validation, batch_size=test_h_config.meta_bs)
    tst_loader = MetaDataLoader(dataset=task_sets.test, batch_size=test_h_config.meta_bs)

    return trn_loader, vld_loader, tst_loader


def reproducible_dataloaders(config: Config, resize: Optional[int] = None, **kwargs) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Function to load reproducible DataLoader(s) for training, testing and validation in a generic fashion. Will
    dynamically select the appropriate configuration of dataloader (being either with Noise or without noise).

    In case an experiment is configured with a noisy labeling/otherwise, only the training dataset will be loaded with
    noise currently. A future implementation is likely to change this functionality.
    (train/test/val).
    Args:
        config (Config): Experiment configuration object containing specifics to

    Returns:
        BatchMetaDataloaders (train, val, test) containing the dataset as described in the provided configuration.

    """

    if resize is None:
        resize = get_dataset_size(config)
    if not (
            noise_source := config.training_config.experiment_config.label_noise) or noise_source == NoiseSource.INSTANCE_LEVEL:
        return torch_meta_dataloader(config)
    else:
        logging.info(f"Starting experiment with l2l style dataloader. This is new functionality!")
        return l2l_meta_dataloader(config, resize=resize, **kwargs)


def torch_meta_dataloader(config):
    """
    Helper function to instantiate dataloaders for (py)torch meta. See also l2l_meta_dataloader.
    Args:
        config (Config): Configuration object for experiment.
        dataset_helper: Experiment data

    Returns:

    """

    dataset_helper = config.get_dataset()
    seed = config.get_seed()

    experiment_config = config.training_config.experiment_config
    hyper_param_config = config.training_config.hyper_param_config

    test_hyper_param_config = config.training_config.test_hyper_param_config
    data_loader_class: Type[MetaDataLoader] = DataLoader

    def getMetaLoader(arg: str, kw: str) -> DataLoader:
        kw_lookup = {'train': ({'meta_train': True}, {'batch_size': hyper_param_config.meta_bs}),
                     'test': ({'meta_test': True}, {'batch_size': test_hyper_param_config.meta_bs}),
                     'val': ({'meta_val': True}, {'batch_size': test_hyper_param_config.meta_bs}),
                     }
        dict_data, dict_loader = kw_lookup[kw]
        meta_train_dataset = dataset_helper(arg, ways=experiment_config.ways,
                                            shots=experiment_config.shots,
                                            test_shots=experiment_config.test_samples,
                                            download=config.runtime_config.download,
                                            seed=seed, **dict_data)
        return data_loader_class(meta_train_dataset, num_workers=experiment_config.number_workers, **dict_loader)

    test_loader = getMetaLoader('data', 'test')
    validation_loader = getMetaLoader('data', 'val')
    if (noise_config := config.training_config.experiment_config.label_noise):
        data_loader_class = get_dataloader_class(noise_config.type, noise_config.config)
    train_loader = getMetaLoader('data', 'train')
    # train_loader.__iter__()
    return train_loader, test_loader, validation_loader


def cuda_reproducible_backend(cuda: bool) -> None:
    """
    Function to set the CUDA backend to reproducible (i.e. deterministic) or to default configuration (per PyTorch
    1.9.1).
    @param cuda: Parameter to set or unset the reproducability of the PyTorch CUDA backend.
    @type cuda: bool
    @return: None
    @rtype: None
    """
    if cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def init_reproducibility(seed: int = 42, cuda: bool = False) -> None:
    """
    Function to pre-set all seeds for libraries used during training. Allows for re-producible network initialization,
    and non-deterministic number generation. Allows to prevent 'lucky' draws in network initialization.
    @param seed: Integer seed to use for the PyTorch PRNG and CUDA PRNG.
    @type seed: int
    @param cuda: Flag to indicate whether the CUDA backend needs to be
    @type cuda: bool
    @return: None
    @rtype: None
    """
    pl.seed_everything(seed)

def current_rng_state() -> Dict[str, Any]:
    np_rng_state = np.random.get_state()
    T_rng_state = torch.get_rng_state()
    python_rng_state = random.getstate()

    result = {
        'numpy': np_rng_state,
        'torch': T_rng_state,
        'python': python_rng_state
    }
    return result


def set_rng_state(state_dict: Dict[str, Any]) -> None:
    """
    Set RNG state back to training state provided withthe
    Args:
        state_dict ():

    Returns:

    """
    np.random.set_state(state_dict['numpy'])
    torch.set_rng_state(state_dict['torch'])
    random.setstate(state_dict['python'])


def current_model_state(model: torch.nn.Module,
                        optimizer: torch.optim.Optimizer,
                        inner_optimizer: torch.optim.Optimizer) -> Dict[str, Dict]:
    model_dict = model.state_dict()
    optimizer_dict = optimizer.state_dict()

    result = {
        'model': model_dict,
        'optimizer': optimizer_dict,
        'inner_optimizer': inner_optimizer
    }

    return result


def current_loader_state(data_loader: DataLoader):
    return data_loader
