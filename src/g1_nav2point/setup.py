from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'g1_nav2point'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob("launch/*.launch.py")),
        (os.path.join('share', package_name, 'config'), glob("config/*")),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='engram',
    maintainer_email='engram@todo.todo',
    description='Dijkstra path planner and point navigation for the Unitree G1',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'dijkstra_planner = g1_nav2point.dijkstra_planner:main',
            'nav2point = g1_nav2point.nav2point:main',
        ],
    },
)
