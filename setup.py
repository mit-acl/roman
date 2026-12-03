from setuptools import setup, find_packages

project_description = """
ROMAN is a view-invariant global localization method that maps open-set objects and uses the
geometry, shape, and semantics of objects to find the transformation between a current pose and
previously created object map. This enables loop closure between robots even when a scene is
observed from opposite views.
"""

setup(
    name='roman',
    version='0.1.5',
    description=project_description,
    url='https://acl.mit.edu/roman',
    author='Mason Peterson, Lucas Jia, Yulun Tian, and Andy Li',
    author_email='masonbp@mit.edu, yixuany@mit.edu, yut034@ucsd.edu, andyli27@mit.edu',
    license='BSD-3-Clause',
    packages=find_packages(),
    install_requires=[
        'numpy<2',
        'scipy',
        'matplotlib',
        'gtsam',
        'scikit-image',
        'open3d>=0.18.0',
        'shapely',
        'opencv-python>=4.6.0',
        'pyyaml',
        'torch>=2.4.0',
        'torchvision>=0.19.0',
        'setuptools<70', # CLIP (via FastSAM) imports pkg_resources.packaging at runtime, removed in setuptools 70
        'robotdatapy>=1.1.8',
        'gdown',
        'transformers'
    ],
    extras_require={
        # roman.tensorrt: export to ONNX and compile TensorRT engines.
        'tensorrt': ['tensorrt', 'onnx', 'onnxsim'],
    },
)

