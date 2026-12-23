# LIBERO 模型

来源：[Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/assets)，固定版本 `8f1084e3132a39270c3a13ebe37270a43ece2a01`。保留上游 [MIT LICENSE](LICENSE)。目录分类沿用上游的 HOPE、Google Scanned Objects 和 TurboSquid 等资产分组。

上游全部 **106 份 XML** 中，81 份通过完整性和 MuJoCo 4.0.1 编译检查。按用户的展示编号筛选后删除 55 个模型，当前保留 **26 个模型**，以及它们和共享桌面材质所需的网格、纹理。保留的原始 XML 和依赖文件保持上游内容；校验值、逐模型路径、碰撞边界、质量、25 项编译/完整性排除原因及用户删除记录见 [manifest.json](manifest.json)。[selection.json](selection.json) 保存删除编号和路径，供后续筛选核对。

| 上游目录 | 保留 XML | 可移动物体 | 固定模型/组件 | 完整环境 |
|---|---:|---:|---:|---:|
| `stable_hope_objects/` | 2 | 2 | 0 | 0 |
| `stable_scanned_objects/` | 5 | 5 | 0 | 0 |
| `turbosquid_objects/` | 12 | 12 | 0 | 0 |
| `articulated_objects/` | 6 | 0 | 6 | 0 |
| `scenes/` | 1 | 0 | 1 | 0 |
| 合计 | **26** | **19** | **7** | **0** |

## 剩余模型明细

编号沿用筛选展示中的原编号。尺寸为原生挂载模型在默认朝向、默认关节位置下的碰撞包围盒，顺序是 **X × Y × Z**，单位为毫米；展示场景中的缩放不计入这些尺寸。质量为模型中当前使用的总质量参数，单位为克；其中 22 个偏轻模型已按用户要求改为直觉估计值，见 [mass_profile.json](mass_profile.json)，并非实测重量。

“内部关节”不包含可移动物体根节点的自由关节。可移动模型带一个自由关节；固定模型的根节点固定，内部关节仍可运动。

| 编号 | 名称 | 类型 | 碰撞包围盒 X × Y × Z（mm） | 模型质量（g） | 内部关节 |
|---:|---|---|---:|---:|---|
| 09 | 木柜下层把手 | 固定组件 | 88.9 × 36.4 × 16.3 | 40.00 | 0 |
| 10 | 木柜中层抽屉 | 固定组件 | 218.7 × 172.3 × 68.5 | 429.25 | 0 |
| 11 | 木柜中层把手 | 固定组件 | 88.9 × 36.4 × 16.3 | 40.00 | 0 |
| 12 | 木柜上层抽屉 | 固定组件 | 218.7 × 172.3 × 68.5 | 429.25 | 0 |
| 13 | 木柜上层把手 | 固定组件 | 88.9 × 36.4 × 16.3 | 40.00 | 0 |
| 14 | 完整木柜 | 固定柜体 | 254.6 × 221.0 × 218.4 | 11240.92 | 3 个滑动关节 |
| 15 | 黑书背景版 | 固定物体 | 75.5 × 283.3 × 345.5 | 2507.38 | 0 |
| 41 | 烧烤酱 | 可移动物体 | 47.0 × 29.1 × 107.1 | 150.00 | 0 |
| 46 | 番茄酱瓶 | 可移动物体 | 56.2 × 145.6 × 36.8 | 250.00 | 0 |
| 56 | 平底锅 | 可移动物体 | 356.1 × 204.4 × 57.9 | 600.00 | 0 |
| 57 | 瓷烤盅 | 可移动物体 | 89.3 × 89.1 × 42.0 | 150.00 | 0 |
| 58 | 盘子 | 可移动物体 | 137.6 × 137.5 × 18.9 | 160.00 | 0 |
| 59 | 红碗 | 可移动物体 | 81.3 × 81.1 × 34.5 | 80.00 | 0 |
| 61 | 白碗 | 可移动物体 | 81.3 × 81.1 × 34.5 | 80.00 | 0 |
| 62 | 黑书 | 可移动物体 | 28.7 × 110.4 × 134.4 | 250.00 | 0 |
| 63 | 沥水架 | 可移动物体 | 204.6 × 232.5 × 144.1 | 450.00 | 0 |
| 64 | 桌面收纳盒 | 可移动物体 | 151.0 × 433.8 × 166.9 | 1000.00 | 0 |
| 68 | 白瓷杯 | 可移动物体 | 124.6 × 96.3 × 106.1 | 350.00 | 0 |
| 69 | 红咖啡杯 | 可移动物体 | 122.9 × 93.2 × 132.7 | 450.00 | 0 |
| 70 | 白色收纳盒 | 可移动物体 | 140.7 × 116.6 × 140.2 | 300.00 | 0 |
| 71 | 白黄马克杯 | 可移动物体 | 139.7 × 106.1 × 103.2 | 400.00 | 0 |
| 72 | 葡萄酒瓶 | 可移动物体 | 42.6 × 44.2 × 156.9 | 350.00 | 0 |
| 77 | 木柜柜体 | 可移动物体 | 256.4 × 190.9 × 217.0 | 1200.00 | 0 |
| 78 | 木架 | 可移动物体 | 256.4 × 190.9 × 217.0 | 1200.00 | 0 |
| 80 | 双层木架 | 可移动物体 | 351.5 × 190.9 × 210.4 | 1500.00 | 0 |
| 81 | 黄书 | 可移动物体 | 23.5 × 97.7 × 122.2 | 200.00 | 0 |

14 号完整木柜的三个滑动关节分别控制上、中、下层抽屉，沿局部 Y 轴运动，范围为 −160～10 mm。10、12 号独立抽屉以及 9、11、13 号把手是固定组件，不包含自由关节。15 号黑书背景版与 62 号可移动黑书来自不同模型，尺寸和质量也不同。77 号木柜柜体与 78 号木架是两个独立条目，当前碰撞包围盒和质量参数相同。

## 模型文件路径

所有路径相对于 `sim/scenes/models/libero/`。原始 XML 保持上游内容；可直接用于项目 `<attach>` 的版本位于 **`mjcf/` + 原始 XML 相对路径**。点击模型 ID 可打开对应挂载版，根节点统一为 `object`。

| 编号 | 模型 ID（原生挂载版） | 原始 XML 相对路径 |
|---:|---|---|
| 09 | [wooden_cabinet_bottom_handle](mjcf/articulated_objects/wooden_cabinet/wooden_cabinet_bottom_handle/wooden_cabinet_bottom_handle.xml) | [articulated_objects/wooden_cabinet/wooden_cabinet_bottom_handle/wooden_cabinet_bottom_handle.xml](articulated_objects/wooden_cabinet/wooden_cabinet_bottom_handle/wooden_cabinet_bottom_handle.xml) |
| 10 | [wooden_cabinet_middle](mjcf/articulated_objects/wooden_cabinet/wooden_cabinet_middle/wooden_cabinet_middle.xml) | [articulated_objects/wooden_cabinet/wooden_cabinet_middle/wooden_cabinet_middle.xml](articulated_objects/wooden_cabinet/wooden_cabinet_middle/wooden_cabinet_middle.xml) |
| 11 | [wooden_cabinet_middle_handle](mjcf/articulated_objects/wooden_cabinet/wooden_cabinet_middle_handle/wooden_cabinet_middle_handle.xml) | [articulated_objects/wooden_cabinet/wooden_cabinet_middle_handle/wooden_cabinet_middle_handle.xml](articulated_objects/wooden_cabinet/wooden_cabinet_middle_handle/wooden_cabinet_middle_handle.xml) |
| 12 | [wooden_cabinet_top](mjcf/articulated_objects/wooden_cabinet/wooden_cabinet_top/wooden_cabinet_top.xml) | [articulated_objects/wooden_cabinet/wooden_cabinet_top/wooden_cabinet_top.xml](articulated_objects/wooden_cabinet/wooden_cabinet_top/wooden_cabinet_top.xml) |
| 13 | [wooden_cabinet_top_handle](mjcf/articulated_objects/wooden_cabinet/wooden_cabinet_top_handle/wooden_cabinet_top_handle.xml) | [articulated_objects/wooden_cabinet/wooden_cabinet_top_handle/wooden_cabinet_top_handle.xml](articulated_objects/wooden_cabinet/wooden_cabinet_top_handle/wooden_cabinet_top_handle.xml) |
| 14 | [wooden_cabinet](mjcf/articulated_objects/wooden_cabinet.xml) | [articulated_objects/wooden_cabinet.xml](articulated_objects/wooden_cabinet.xml) |
| 15 | [black_book](mjcf/scenes/black_book/black_book.xml) | [scenes/black_book/black_book.xml](scenes/black_book/black_book.xml) |
| 41 | [bbq_sauce](mjcf/stable_hope_objects/bbq_sauce/bbq_sauce.xml) | [stable_hope_objects/bbq_sauce/bbq_sauce.xml](stable_hope_objects/bbq_sauce/bbq_sauce.xml) |
| 46 | [ketchup](mjcf/stable_hope_objects/ketchup/ketchup.xml) | [stable_hope_objects/ketchup/ketchup.xml](stable_hope_objects/ketchup/ketchup.xml) |
| 56 | [chefmate_8_frypan](mjcf/stable_scanned_objects/chefmate_8_frypan/chefmate_8_frypan.xml) | [stable_scanned_objects/chefmate_8_frypan/chefmate_8_frypan.xml](stable_scanned_objects/chefmate_8_frypan/chefmate_8_frypan.xml) |
| 57 | [glazed_rim_porcelain_ramekin](mjcf/stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.xml) | [stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.xml](stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.xml) |
| 58 | [plate](mjcf/stable_scanned_objects/plate/plate.xml) | [stable_scanned_objects/plate/plate.xml](stable_scanned_objects/plate/plate.xml) |
| 59 | [red_bowl](mjcf/stable_scanned_objects/red_bowl/red_bowl.xml) | [stable_scanned_objects/red_bowl/red_bowl.xml](stable_scanned_objects/red_bowl/red_bowl.xml) |
| 61 | [white_bowl](mjcf/stable_scanned_objects/white_bowl/white_bowl.xml) | [stable_scanned_objects/white_bowl/white_bowl.xml](stable_scanned_objects/white_bowl/white_bowl.xml) |
| 62 | [black_book](mjcf/turbosquid_objects/black_book/black_book.xml) | [turbosquid_objects/black_book/black_book.xml](turbosquid_objects/black_book/black_book.xml) |
| 63 | [bowl_drainer](mjcf/turbosquid_objects/bowl_drainer/bowl_drainer.xml) | [turbosquid_objects/bowl_drainer/bowl_drainer.xml](turbosquid_objects/bowl_drainer/bowl_drainer.xml) |
| 64 | [desk_caddy](mjcf/turbosquid_objects/desk_caddy/desk_caddy.xml) | [turbosquid_objects/desk_caddy/desk_caddy.xml](turbosquid_objects/desk_caddy/desk_caddy.xml) |
| 68 | [porcelain_mug](mjcf/turbosquid_objects/porcelain_mug/porcelain_mug.xml) | [turbosquid_objects/porcelain_mug/porcelain_mug.xml](turbosquid_objects/porcelain_mug/porcelain_mug.xml) |
| 69 | [red_coffee_mug](mjcf/turbosquid_objects/red_coffee_mug/red_coffee_mug.xml) | [turbosquid_objects/red_coffee_mug/red_coffee_mug.xml](turbosquid_objects/red_coffee_mug/red_coffee_mug.xml) |
| 70 | [white_storage_box](mjcf/turbosquid_objects/white_storage_box/white_storage_box.xml) | [turbosquid_objects/white_storage_box/white_storage_box.xml](turbosquid_objects/white_storage_box/white_storage_box.xml) |
| 71 | [white_yellow_mug](mjcf/turbosquid_objects/white_yellow_mug/white_yellow_mug.xml) | [turbosquid_objects/white_yellow_mug/white_yellow_mug.xml](turbosquid_objects/white_yellow_mug/white_yellow_mug.xml) |
| 72 | [wine_bottle](mjcf/turbosquid_objects/wine_bottle/wine_bottle.xml) | [turbosquid_objects/wine_bottle/wine_bottle.xml](turbosquid_objects/wine_bottle/wine_bottle.xml) |
| 77 | [wooden_cabinet_base](mjcf/turbosquid_objects/wooden_cabinet_base/wooden_cabinet_base.xml) | [turbosquid_objects/wooden_cabinet_base/wooden_cabinet_base.xml](turbosquid_objects/wooden_cabinet_base/wooden_cabinet_base.xml) |
| 78 | [wooden_shelf](mjcf/turbosquid_objects/wooden_shelf/wooden_shelf.xml) | [turbosquid_objects/wooden_shelf/wooden_shelf.xml](turbosquid_objects/wooden_shelf/wooden_shelf.xml) |
| 80 | [wooden_two_layer_shelf](mjcf/turbosquid_objects/wooden_two_layer_shelf/wooden_two_layer_shelf.xml) | [turbosquid_objects/wooden_two_layer_shelf/wooden_two_layer_shelf.xml](turbosquid_objects/wooden_two_layer_shelf/wooden_two_layer_shelf.xml) |
| 81 | [yellow_book](mjcf/turbosquid_objects/yellow_book/yellow_book.xml) | [turbosquid_objects/yellow_book/yellow_book.xml](turbosquid_objects/yellow_book/yellow_book.xml) |

固定组件被删除为独立模型时，其网格若仍被完整木柜引用，会作为依赖保留。当前没有保留完整环境模型；桌面木纹纹理和材质是本地场景的共享资产。

## 在当前项目使用

`mjcf/` 提供 **26 份原生挂载版本**，使用相同的上游子目录结构。这些版本不需要安装 LIBERO 或 robosuite。它们提取上游 `object` 子树，将根位置归零，保留内部关节、几何和区域 site，并用相对路径引用本目录中的资产。

19 个可移动物体加入了 LIBERO 原本由 Python 创建的自由关节，阻尼为 `0.0005`。19 个可移动物体和三个独立把手使用显式 `<inertial>` 设置估计质量，保持原质心位置，惯量按质量同比例放大。碰撞几何中保留的上游密度不再用于这些根节点的质量推断。固定模型保持固定根节点和上游内部关节。模型尺寸和碰撞形状保持上游值。

估计质量覆盖空杯/餐具、含内容物的小酱料瓶和小酒瓶、桌面木架等。独立抽屉、完整柜和大号背景书原本不偏轻，保留原质量。用 `python scripts/apply_libero_masses.py` 重新应用清单；脚本验证编译质量、质心、惯量和碰撞尺寸后，更新挂载 XML、manifest 和展示目录元数据。上游原始 XML、网格和纹理不受影响。

在引用 `tabletop.xml` 的场景中声明模型，然后用 `<attach>` 放入 `worldbody`：

```xml
<asset>
  <model name="bowl"
         file="../models/libero/mjcf/stable_scanned_objects/white_bowl/white_bowl.xml"/>
</asset>
<worldbody>
  <frame pos="-0.22 -0.20 0.76544">
    <attach model="bowl" body="object" prefix="libero_bowl_"/>
  </frame>
</worldbody>
```

`file` 相对于当前场景 XML。每个实例使用不同的 `libero_` 前缀，项目会将挂载根节点及其所有子部件注册为一个可观察实例。`manifest.json` 中的 `collision_bounds_m` 是根位置归零、默认朝向和关节位置下的碰撞包围盒。摆在本地 0.765 米台面上时，按 `0.765 - 最低碰撞点 z + 0.001` 设置高度；旋转物体后需重新计算最低点。

[示例场景](../../libero/libero.xml) 摆放筛选后剩余的红杯、盘子和黄书，支持当前项目的双 X5 与双 Piper：

```bash
python run.py --scene libero
python run.py --scene libero --robot piper
python scripts/render_piper.py --scene libero --output-dir artifacts/libero
```

[模型展示清单](../../libero/gallery.md) 对应独立的 `sim/scenes/libero/gallery.xml`：剩余 26 个模型保留原来的编号和位置，摆在 8.4 × 11.4 米的大桌面上，没有机械臂。各模型仅在展示副本中缩放并固定，原始资产保持不变。使用 `python scripts/view_libero_gallery.py` 打开可旋转、缩放的 MuJoCo 窗口。编号与原始模型路径保存在 `gallery.catalog.json`，可继续按编号筛选。

## 桌面材质

[table_material.xml](table_material.xml) 复用上游 `scenes/libero_tabletop_base_style.xml` 的 `tex-table` 和 `table_texture`，并调整本地桌面的亮度与高光：

- 纹理：`textures/martin_novak_wood_table.png`，`type="cube"`。
- 本地参数：`rgba="0.72 0.72 0.72 1"`、`specular="0.08"`，使桌面颜色更自然并减弱高光。
- 沿用上游的 `texrepeat="1 1"`、`shininess="0.0"`、`reflectance="0.0"`。

项目的共享双臂桌面和 Franka 桌面都引用这份材质。桌面尺寸、台面高度、摩擦参数和本地照明保持原有设置，因此不同照明下的渲染亮度仍可能不同。Franka 生成器在输出到其他目录时会重新计算引用路径。纹理文件保持上游内容。

## 筛选与验证

25 项排除分为：15 项外部/缺失文件引用，9 项 MuJoCo 编译错误，1 项只有不可见 site 的 XML。典型问题包括作者电脑上的绝对纹理路径、缺失 `template.png` 或 `linen_wall_texture.png`、重复纹理名、非法 `<region>`、缺失材料，以及运动部件的质量/惯量不满足 MuJoCo 要求。没有补造这些缺失资产。

已验证保留资产的 SHA-256 与 XML 编译、26 份挂载版本的双实例组合和短时仿真、固定模型子部件注册、本地桌面间材质的一致性与纹理像素、异地生成 Franka 场景，以及 X5/Piper 示例中三个物体的桌面支撑和相机可见性。另有下述原尺寸物理核查；整臂逐物体抓取任务尚未全部验证。

## 原尺寸与物理功能核查

[物理场景](../../libero/physics.xml) 将剩余 26 个模型按原尺寸摆在 3.0 × 3.7 米台面上，开启重力，保留 19 个自由物体和完整柜的三个滑动关节。它与缩放、固定的 `gallery.xml` 展示场景不同。运行：

```bash
python scripts/audit_libero_physics.py --render --robot-tests x5 piper
python scripts/view_libero_gallery.py --physics
python -m unittest tests.test_libero_physics
```

[核查报告](../../../../artifacts/libero_physics/report.md) 给出视觉网格尺寸、碰撞尺寸、逐模型外力、夹持接触、杯中颗粒、抽屉载荷与行程记录。数值保存在 `artifacts/libero_physics/results.json`；红杯和中层抽屉的接触仿真回放是同目录下的 `mug_69.gif`、`drawer_middle.gif`。脚本不调用语言模型或外部服务。

- 19 个自由物体在台面上受外力后都移动；7 个固定根节点保持不动。独立把手/抽屉组件没有运动关节，须使用 14 号完整柜测试开抽屉。
- 三只杯子上调为 350/450/400 g 后，重新通过杯把夹取、抬升和倾转接触测试，能承接并倒出独立刚体小球。上、中、下抽屉都能夹把手拉开约 120 mm、推回关闭，并保留球体载荷。
- 600 g 平底锅采用靠近锅体的抓柄位置并提高抬升距离，可整体离开台面；大角度翻转仍会滑转。白色收纳盒顶面有碰撞面，顶部落球会停在顶面；它不是向上开口的容器。
- 尺寸核查是量级判断，未获得同型号实物标定。盘、碗、酒瓶、书带有上游缩小比例；柜架为桌面迷你尺寸。当前质量是按日常用途估计的负载，质心和惯量分布也未做实物标定。
- 原资产没有液体，颗粒倒出不验证水流、黏性或表面张力。完整 X5 能夹杯把并抬杯，但所测大角度倒杯轨迹发生自身碰撞/滑移；Piper 的所试竖直抓取预备姿态未找到 IK 解。

原始上游资产与挂载模型尺寸保持不变，挂载版质量和惯量已按上述清单更新。仿真每臂额定物体负载为 **2 kg**，19 个自由物体的估计质量最高为 1.5 kg；2 kg 实际夹取/抬升检查、执行器力矩及夹力记录见 [负载说明](../../../../docs/robot_payload.md)。真实硬件载荷规格与仿真设置应区分。回归检查见 [test_libero_physics.py](../../../../tests/test_libero_physics.py) 和 [test_robot_payload.py](../../../../tests/test_robot_payload.py)。
