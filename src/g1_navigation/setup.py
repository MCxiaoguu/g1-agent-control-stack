from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'g1_navigation'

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
        (os.path.join('share', package_name, 'urdf'), glob("urdf/*.urdf") + glob("urdf/*.xacro")),
        (os.path.join('share', package_name, 'urdf', 'meshes'), glob("urdf/meshes/*")),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='engram',
    maintainer_email='engram@todo.todo',
    description='Navigation stack for the Unitree G1',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'dijkstra_planner = g1_navigation.dijkstra_planner:main',
            'nav2point = g1_navigation.nav2point:main',
            'pixel_to_pose = g1_navigation.pixel_to_pose:main',
        ],
    },
)
