from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'g1_motion_modes'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob("launch/*")),
        (os.path.join('share', package_name, 'config'), glob("config/*")),
    ],
    install_requires=['setuptools', 'msgpack'],
    zip_safe=True,
    maintainer='engram',
    maintainer_email='engram@todo.todo',
    description='Plugin-based motion mode manager for the Unitree G1',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'motion_mode_manager = g1_motion_modes.manager_node:main',
            'sonic_state_bridge = g1_motion_modes.sonic_state_bridge:main',
        ],
    },
)
