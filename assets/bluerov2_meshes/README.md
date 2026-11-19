# BlueROV2 meshes

These meshes are used only to render the BlueROV2 environment (`rjepa/envs/bluerov2.py`).

They come from the BlueRobotics BlueROV2 COLLADA model `BlueRov2.dae`:
- published in [patrickelectric/bluerov_ros_playground](https://github.com/patrickelectric/bluerov_ros_playground), at `model/BlueRov2/meshes/BlueRov2.dae`, whose `package.xml` declares the LGPL-3.0;
- and redistributed unchanged in [gokulp01/bluerov2_gym](https://github.com/gokulp01/bluerov2_gym).

We split that model by material colour into the STL files listed in `bluerov2_meshes.json`, which also records each part's colour. The original `.dae` is not included.

The meshes remain under the GNU Lesser General Public License v3.0. Its text is in `COPYING.LESSER` and the GNU GPL v3.0 it extends is in `COPYING`. The MIT license of this repository does not cover these files.
