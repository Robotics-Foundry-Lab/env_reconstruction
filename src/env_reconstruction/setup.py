from setuptools import find_packages, setup

package_name = 'env_reconstruction'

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
    maintainer='labor',
    maintainer_email='labor@todo.todo',
    description='Records 3D scans for the NVBLOX pipeline on a PC.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'scan_monitor = env_reconstruction.scan_monitor:main',
            'infrared_pairs = env_reconstruction.infrared_pairs:main',
        ],
    },
)
