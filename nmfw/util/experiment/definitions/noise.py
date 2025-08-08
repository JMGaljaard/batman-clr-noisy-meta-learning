from enum import unique, Enum


@unique
class TargetNoise(Enum):
     """
     Definition to define type of noise to generate. Currently support Uniform label target/label noise. Used in
     conjunction with NoiseSource to define how and where noise is to be generated.

     Referer also to the reproducibility tools to see how experiments can be run in a reproducible manner.
     """
     UNIFORM = 'uniform'
     UNSUPERVISED = 'unsupervised'

@unique
class NoiseSource(Enum):
     """
     Definition to define origin of noise. Currently, this supports Instance level noise (adding inter-task noise by
     shuffling labels within FSL sample). Or Source level, effectively making the underlying dataset noise.

     Note, this only used for generating label noise. For input noise, refer to transformations in torchvision. See also
     TargetNoise for types of noise to be added to the Targets.
     """
     INSTANCE_LEVEL = 'instance_level'
     SOURCE_LEVEL = 'source_level'
