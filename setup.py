from setuptools import setup, find_packages

__version__ = '0.1.2'

setup(
        name='nmfw',
        version=__version__,
        packages=find_packages(exclude=['test']),
        url='https://gitlab.ewi.tudelft.nl/dmls/publications/batman-clr-noisy-meta-learning',
        license='MIT',
        author='Jeroen Galjaard',
        author_email='J.M.Galjaard@tudelft.nl',
        description='Package containing implementations of meta-learning algorithms and training loop in an unified'
                    'manner. Moreover, allows for complex \'noisy\' training and comparing SOTA algorithms with ease.',
        python_requires='>=3.9,<3.11',
        install_requires=[
            'dataclasses-json==0.5.6',
            'frozendict==2.2.0',
            'frozenlist==1.2.0',
            'learn2learn==0.1.7',
            'opt-einsum==3.3.0',
            'Jinja2==3.1.2',
            'pytorch-lightning==1.7.7',
            'typing-inspect==0.7.1',
            'typing_extensions==4.0.1',
            'torchmeta',
            'torchvision==0.12.0+cu113',
            'torch==1.11.0+cu113',
            'torchaudio==0.11.0',
            'tensorboardX>=2.5.1',
            'tensorboard>=2.10.0',
            'PyYAML==6.0',
        ]
)
