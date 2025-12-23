from setuptools import setup, find_packages

setup(
    name='repeaterfinder',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'cubiomespi',
        'numpy',
        'matplotlib',
        'tqdm',
    ],
    entry_points={
        'console_scripts': [
            'repeaterfinder = repeaterfinder:main',
        ],
    },
    author='GitHub Copilot',
    description='A tool for hunting repeating Minecraft world seeds.',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/repeaterfinder',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.11',
)