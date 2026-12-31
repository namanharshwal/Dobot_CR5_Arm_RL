# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
from setuptools import find_packages, setup

package_name = 'cr5_py_tasks'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='NAMAN HARSHWAL',
    maintainer_email='namanharshwal@users.noreply.github.com',
    description='Autonomous Python multi-task package for Dobot CR5',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'safe_multi_task_py = cr5_py_tasks.safe_multi_task_py:main',
            'run_assembly_task = cr5_py_tasks.run_assembly_task:main',
        ],
    },
)
