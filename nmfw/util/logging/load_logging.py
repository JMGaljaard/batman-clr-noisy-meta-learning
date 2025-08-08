import re as re
from pathlib import Path
from typing import List

import pandas as pd
from tensorflow.python.summary.summary_iterator import summary_iterator

from nmfw.util.experiment import Config


def config_from_dir(path):
    return Config.from_json(open(path.joinpath('0/experiment.conf.json')).read())


def convert_dict(path: Path):
    return {**(cf := config_from_dir(path)).to_dict(), 'experiment': cf.stable_hash()}


def load_experiment_configs(path: Path):
    experiments = list(filter(lambda x: x.is_dir(), path.glob('*_*')))
    return pd.concat([pd.json_normalize(convert_dict(exp_path)) for exp_path in experiments])



glob_event = None


def iterator(event_acc, experiment, path: Path, extract):
    meta_epoch = None
    if (group := extract.search(str(path))):
        meta_epoch = int(group.group(1))
    for event in event_acc:
        for v in event.summary.value:
            yield {"metric": f"{path.parent.name}/{v.tag}", "value": v.simple_value, "step": event.step,
                   'wall_time': event.wall_time, "meta_epoch": meta_epoch, 'experiment': experiment}


def logs_to_pandas(path: Path, conf: Config) -> pd.DataFrame:
    """convert single tensorflow log file to pandas DataFrame
    Parameters
    ----------
    path : str
        path to tensorflow log file
    Returns
    -------
    pd.DataFrame
        converted dataframe
    """
    event_acc = summary_iterator(str(path))
    extract = re.compile(r"inner_(?:train|test)_/([0-9]+)/")
    df = pd.DataFrame(iterator(event_acc, conf.stable_hash(), path, extract),
                      columns=["metric", "value", "step", "wall_time", "meta_epoch", 'experiment'])
    return df


def experiment_dir_to_pandas(path: Path):
    print(path)
    config = config_from_dir(path)
    exp_files = path.rglob('*event*')
    return pd.concat([logs_to_pandas(pth, config) for pth in exp_files], ignore_index=True)


def logging_to_pandas(paths: List[Path]):
    return pd.concat([experiment_dir_to_pandas(pt) for pt in paths if pt.is_dir()])