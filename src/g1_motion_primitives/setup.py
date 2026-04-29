import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'g1_motion_primitives'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='engram',
    maintainer_email='engram@todo.todo',
    description='Motion backend nodes for G1 robot',
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'holosama_controller_node = g1_motion_primitives.holosama_controller_node:main',
            'nav_joy_bridge = g1_motion_primitives.nav_joy_bridge:main',
        ],
    },
)
